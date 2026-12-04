import hashlib
from types import SimpleNamespace

import pytest
import torch
from test_qwen3_bd_integration import tiny_model

from dinfer import Qwen3BDInference
from dinfer.qwen3_bd.engine import resolve_checkpoint, tokenizer_backend_sha256


class Tokenizer:
    def __init__(self):
        self.messages = None
        self.rendered = None
        self.chat_template = "toy template"
        self.backend_tokenizer = SimpleNamespace(to_str=lambda: '{"model": "toy"}')

    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]

    def __len__(self):
        return 48

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))

    def apply_chat_template(self, messages, **kwargs):
        self.messages = (messages, kwargs)
        return [1, 2, 3]

    def __call__(self, text, **kwargs):
        self.rendered = (text, kwargs)
        return SimpleNamespace(input_ids=[1, 2, 3])


def engine(eos=False):
    model = tiny_model()
    if eos:
        model.model.lm_head = torch.nn.Linear(32, 48, bias=True)
        with torch.no_grad():
            model.model.lm_head.weight.zero_()
            model.model.lm_head.bias.zero_()
            model.model.lm_head.bias[46] = 20
    tokenizer = Tokenizer()
    model.config.qwen3_bd_prompt = toy_contract(tokenizer, "toy prefix")
    return Qwen3BDInference(model, tokenizer, prefill_chunk_size=4)


def toy_contract(tokenizer, prefix):
    return {
        "schema": "qwen3-pretokenized-prompt-v1",
        "profile": "qwen3_step35_thinking",
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "tokenizer_backend_sha256": tokenizer_backend_sha256(tokenizer),
        "training_generation_prefix": prefix,
        "training_prefix_ids": [tokenizer.encode(prefix, add_special_tokens=False)],
        "nonthinking_generation_prefix": prefix,
        "nonthinking_prefix_ids": tokenizer.encode(prefix, add_special_tokens=False),
    }


def test_immediate_eos_and_zero_length_reset_statistics():
    runtime = engine(eos=True)
    output = runtime.generate_tokens([1, 2, 3, 4, 5], max_new_tokens=3)
    assert output.stop_reason == "eos" and output.token_ids == [] and output.generated_tokens == 0
    assert output.prefill_forwards == 1 and output.denoising_forwards == 1 and output.commit_forwards == 0
    zero = runtime.generate_tokens([1, 2, 3, 4, 5], max_new_tokens=0)
    assert zero.stop_reason == "length" and zero.token_ids == []
    assert zero.prefill_forwards == zero.denoising_forwards == zero.commit_forwards == 0


def test_native_chat_template_and_rendered_input_are_distinct():
    runtime = engine()
    result = runtime.generate_text("hello", max_new_tokens=3)
    assert result.generated_tokens <= 3 and result.stop_reason in {"eos", "length"}
    assert runtime.tokenizer.messages == (
        [{"role": "user", "content": "hello"}],
        {
            "tokenize": True,
            "return_dict": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        },
    )
    runtime.tokenizer.messages = None
    runtime.generate_text("native rendered prompt", rendered=True, max_new_tokens=0)
    assert runtime.tokenizer.messages is None
    assert runtime.tokenizer.rendered == ("native rendered prompt", {"add_special_tokens": False})
    with pytest.raises(ValueError, match="LLaDA"):
        runtime.generate_text("<role>HUMAN</role>hello", rendered=True)


def test_cache_lm_projection_keeps_only_one_output_position():
    runtime = engine()
    sizes = []
    hook = runtime.model.model.register_forward_hook(lambda module, args, output: sizes.append(output.logits.shape[1]))
    cache = runtime.model.prefill(torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]), chunk_size=4)
    hook.remove()
    assert sizes == [1, 1] and cache.get_seq_length() == 8
    reference = runtime.model(torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])).past_key_values
    for actual, expected in zip(cache.layers, reference.layers):
        torch.testing.assert_close(actual.keys, expected.keys, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual.values, expected.values, atol=2e-6, rtol=2e-5)


def test_real_transformers_tokenizer_chat_works_with_v5_return_dict_default():
    from tokenizers import Tokenizer as Backend
    from tokenizers import models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Backend(models.WordLevel({f"tok{i}": i for i in range(48)}, unk_token="tok0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="tok0", eos_token="tok46", pad_token="tok0", mask_token="tok47"
    )
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}tok3"
    model = tiny_model()
    model.config.qwen3_bd_prompt = toy_contract(tokenizer, "tok3")
    runtime = Qwen3BDInference(model, tokenizer, prefill_chunk_size=4)
    output = runtime.chat([{"role": "user", "content": "tok1 tok2"}], max_new_tokens=2)
    assert output.prompt_tokens == 3 and output.generated_tokens <= 2
    # Template text alone cannot detect a changed token-to-ID mapping.
    swapped = {f"tok{i}": i for i in range(48)}
    swapped.update(tok3=4, tok4=3)
    runtime.tokenizer.backend_tokenizer.model = models.WordLevel(swapped, unk_token="tok0")
    with pytest.raises(ValueError, match="Tokenizer backend differs"):
        runtime.chat([{"role": "user", "content": "tok1 tok2"}], max_new_tokens=0)


def test_prompt_contract_and_explicit_thinking_mode():
    runtime = engine()
    runtime.chat([{"role": "user", "content": "hello"}], enable_thinking=True, max_new_tokens=0)
    assert runtime.tokenizer.messages[1]["enable_thinking"] is True
    runtime.tokenizer.chat_template = "changed template"
    with pytest.raises(ValueError, match="template differs"):
        runtime.chat([{"role": "user", "content": "hello"}], max_new_tokens=0)
    del runtime.model.config.qwen3_bd_prompt
    with pytest.raises(ValueError, match="no verified prompt contract"):
        runtime.chat([{"role": "user", "content": "hello"}], max_new_tokens=0)
    # Existing checkpoints retain an explicit token/rendered-input path.
    runtime.generate_text("already rendered", rendered=True, max_new_tokens=0)


def test_bad_token_types_messages_and_unqualified_dtype_fail():
    runtime = engine()
    for ids in ([1.2, 3], [True], torch.tensor([[1.0, 2.0]]), []):
        with pytest.raises(ValueError):
            runtime.generate_tokens(ids)
    for messages in ([], [{"role": "assistant", "content": "hello"}], [{"role": "user", "content": 5}]):
        with pytest.raises(ValueError):
            runtime.chat(messages)
    with pytest.raises(ValueError):
        runtime.generate_tokens([1, 2], max_new_tokens=1.5)
    with pytest.raises(ValueError, match="float32"):
        Qwen3BDInference(tiny_model().bfloat16(), Tokenizer(), prefill_chunk_size=4)


def test_unknown_profile_saved_id_drift_and_tokenizer_backend_drift_fail():
    messages = [{"role": "user", "content": "hello"}]
    runtime = engine()
    runtime.model.config.qwen3_bd_prompt["profile"] = "unknown"
    with pytest.raises(ValueError, match="Unsupported checkpoint prompt contract"):
        runtime.chat(messages, max_new_tokens=0)
    for thinking, key, wrong in [(True, "training_prefix_ids", [[9]]), (False, "nonthinking_prefix_ids", [9])]:
        runtime = engine()
        runtime.model.config.qwen3_bd_prompt[key] = wrong
        with pytest.raises(ValueError, match="saved token IDs"):
            runtime.chat(messages, enable_thinking=thinking, max_new_tokens=0)
    runtime = engine()
    runtime.tokenizer.backend_tokenizer = SimpleNamespace(to_str=lambda: '{"model": "changed vocabulary"}')
    with pytest.raises(ValueError, match="Tokenizer backend differs"):
        runtime.chat(messages, max_new_tokens=0)


def test_explicit_checkpoint_selection_never_chooses_latest_implicitly(tmp_path):
    hf = tmp_path / "global_step_1250/hf_ckpt"
    hf.mkdir(parents=True)
    (hf / "config.json").write_text("{}")
    assert resolve_checkpoint(hf.parent) == hf
    with pytest.raises(ValueError):
        resolve_checkpoint(tmp_path)


def test_outer_autocast_cannot_silently_change_precision():
    runtime = engine()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="autocast"):
            runtime.generate_tokens([1, 2, 3], max_new_tokens=2)
        with pytest.raises(ValueError, match="autocast"):
            runtime.model(torch.tensor([[1, 2, 3]]))


def test_concurrent_engines_keep_results_and_compiler_state_independent():
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    first, second = engine(), engine()
    expected = first.generate_tokens([1, 2, 3, 4, 5], max_new_tokens=7).token_ids
    # Requests must neither require a compiler context nor mutate its global
    # state; this was previously unsafe across two independently locked engines.
    with patch("torch.compiler.set_stance", side_effect=AssertionError("global compiler state was changed")):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(runtime.generate_tokens, [1, 2, 3, 4, 5], max_new_tokens=7) for runtime in (first, second)
            ]
            assert all(future.result().token_ids == expected for future in futures)
