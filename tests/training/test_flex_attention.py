"""Mask equivalence and CUDA forward/backward regression for the training class."""

import copy
from pathlib import Path

import pytest
import torch
from torch.nn.attention.flex_attention import create_mask

from reanchor.training.collator import ReAnchorCollator
from reanchor.training.losses import same_position_denoising_loss
from reanchor.training.masks import build_visibility_mask
from reanchor.training.qwen_masking import build_qwen_flex_block_mask


@pytest.mark.parametrize(
    "backend,mask_dtype,use_dict,disabled",
    [
        ("sdpa", "flex_block_mask", True, False),
        ("flex_attention", "float32", True, False),
        ("flex_attention", "flex_block_mask", False, False),
        ("flex_attention", "flex_block_mask", True, True),
    ],
)
def test_flex_configuration_rejects_incompatible_mask_or_disabled_compiler(
    monkeypatch, backend, mask_dtype, use_dict, disabled
):
    import yaml

    from reanchor.training.config import ReAnchorArguments
    from veomni.arguments.parser import _instantiate_recursive

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1" if disabled else "0")
    path = Path(__file__).parents[2] / "configs/train.base.yaml"
    config = yaml.safe_load(path.read_text())
    config["run"] = {"long_run": False, "use_wandb": False}
    config["model"]["ops_implementation"]["attn_implementation"] = backend
    config["reanchor"].update(mask_dtype=mask_dtype, use_qwen_mask_dict=use_dict)
    with pytest.raises(ValueError, match="FlexAttention requires"):
        _instantiate_recursive(ReAnchorArguments, config)


@pytest.mark.parametrize("mode", ["ar", "bd", "reanchor"])
@pytest.mark.parametrize("length", [1, 33, 129])
def test_flex_visibility_matches_dense_with_padding_and_partial_blocks(mode, length):
    valid = torch.ones(3, length, dtype=torch.long)
    valid[1, : length // 3] = 0
    valid[1, -max(1, length // 4) :] = 0
    valid[2] = 0
    mask = build_qwen_flex_block_mask(mode, valid)["full_attention"]
    expected = build_visibility_mask(mode, valid)
    actual = create_mask(mask.mask_mod, 3, 1, expected.size(1), expected.size(2), device="cpu")[:, 0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Flex kernels may evaluate tile positions beyond the logical sequence.
    end = expected.size(1)
    assert not mask.mask_mod(torch.tensor(0), torch.tensor(0), torch.tensor(end), torch.tensor(end)).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FlexAttention qualification")
@pytest.mark.parametrize("mode", ["bd", "reanchor"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_actual_training_class_sdpa_flex_forward_backward(mode, dtype):
    from transformers import Qwen3Config

    from veomni.models.transformers.qwen3.generated.patched_modeling_qwen3_gpu import Qwen3ForCausalLM

    torch.manual_seed(43)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        attention_dropout=0.0,
        pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    reference = Qwen3ForCausalLM(copy.deepcopy(config)).cuda().train()
    config._attn_implementation = "flex_attention"
    actual = Qwen3ForCausalLM(copy.deepcopy(config)).cuda().train()
    actual.load_state_dict(reference.state_dict(), strict=True)
    for model in (reference, actual):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    examples = [
        {"input_ids": list(range(1, length + 1)), "labels": [-100] * 17 + list(range(18, length + 1))}
        for length in (129, 97)
    ]
    dense_batch = ReAnchorCollator(mode, 256, 0, block_size=32, mask_token_id=255, seed=43)(examples)
    flex_batch = ReAnchorCollator(
        mode, 256, 0, block_size=32, mask_token_id=255, seed=43, mask_dtype="flex_block_mask"
    )(examples)
    for name in ("input_ids", "position_ids", "labels", "target_mask"):
        torch.testing.assert_close(dense_batch[name], flex_batch[name], rtol=0, atol=0)
    kwargs = {
        "input_ids": dense_batch["input_ids"].cuda(),
        "position_ids": dense_batch["position_ids"].cuda(),
        "logits_to_keep": torch.arange(129, device="cuda"),
        "use_cache": False,
    }
    masks = [
        {key: value.cuda() for key, value in dense_batch["qwen_attention_mask"].items()},
        build_qwen_flex_block_mask(mode, flex_batch["attention_mask"].cuda()),
    ]
    labels = dense_batch["labels"].cuda()
    outputs, losses = [], []
    for model, mask in zip((reference, actual), masks):
        with torch.autocast("cuda", dtype=dtype, enabled=dtype == torch.bfloat16):
            logits = model(**kwargs, attention_mask=mask).logits
        loss = same_position_denoising_loss(logits, labels)
        loss.backward()
        outputs.append(logits.detach().float())
        losses.append(loss.detach().float())
    # Fixed tolerances, set before execution. Padded query outputs have no loss
    # and need not match the finite-min dense-mask convention.
    atol, rtol = (3e-5, 3e-4) if dtype == torch.float32 else (0.02, 0.03)
    valid = dense_batch["attention_mask"].cuda().bool()
    torch.testing.assert_close(outputs[1][valid], outputs[0][valid], atol=atol, rtol=rtol)
    torch.testing.assert_close(losses[1], losses[0], atol=atol, rtol=rtol)
    reference_grads = dict(reference.named_parameters())
    grad_error = 0.0
    for name, parameter in actual.named_parameters():
        target = reference_grads[name].grad
        assert parameter.grad is not None and target is not None
        assert torch.isfinite(parameter.grad).all()
        torch.testing.assert_close(parameter.grad, target, atol=atol, rtol=rtol)
        grad_error = max(grad_error, (parameter.grad - target).abs().max().item())
    print(
        f"FLEX_PARITY mode={mode} dtype={dtype} "
        f"logits_max_abs={(outputs[1][valid] - outputs[0][valid]).abs().max().item()} "
        f"loss_abs={(losses[1] - losses[0]).abs().item()} grad_max_abs={grad_error}"
    )
