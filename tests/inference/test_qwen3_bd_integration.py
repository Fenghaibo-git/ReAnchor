"""Numerical checks of the training/inference boundary, without serving mocks."""

import copy
import unittest

import torch
from reanchor.training.collator import ReAnchorCollator
from reanchor.training.losses import same_position_denoising_loss
from transformers import Qwen3Config, Qwen3ForCausalLM

from dinfer.decoding.qwen3_bd import Qwen3BlockDiffusionLLM
from dinfer.qwen3_bd.contract import BDContract
from dinfer.qwen3_bd.model import Qwen3BDModel


def tiny_model(mode="bd", attention="eager"):
    torch.manual_seed(7)
    config = Qwen3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        eos_token_id=46,
        pad_token_id=0,
        attention_dropout=0.0,
    )
    config._attn_implementation = attention
    return Qwen3BDModel(Qwen3ForCausalLM(config).eval(), BDContract(mode, 4, 47, 46))


def collator(mode, noise=0.5):
    return ReAnchorCollator(mode, 64, 0, block_size=4, mask_token_id=47, noise_prob_low=noise, noise_prob_high=noise)


class TrainingInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_two_view_training_matches_cached_block_inference(self):
        for mode in ("bd", "reanchor"):
            for attention in ("eager", "sdpa"):
                with self.subTest(mode=mode, attention=attention):
                    runtime = tiny_model(mode, attention)
                    batch = collator(mode)([{"input_ids": list(range(1, 12))}])
                    n = batch["labels"].shape[1]
                    with torch.no_grad():
                        trained = runtime.model(
                            batch["input_ids"],
                            attention_mask=batch["qwen_attention_mask"],
                            position_ids=batch["position_ids"],
                            use_cache=False,
                        ).logits
                    clean = batch["clean_input_ids"]
                    full = runtime(clean, use_cache=False).logits
                    torch.testing.assert_close(trained[:, n:], full, atol=2e-6, rtol=2e-5)
                    for start in (0, 4, 8):
                        end = min(start + 4, n)
                        prefix = runtime.prefill(clean[:, :start], chunk_size=4)
                        result = runtime(batch["noisy_input_ids"][:, start:end], past_key_values=prefix)
                        torch.testing.assert_close(trained[:, start:end], result.logits, atol=2e-6, rtol=2e-5)

    def test_clean_current_and_future_targets_cannot_leak(self):
        for mode in ("bd", "reanchor"):
            runtime = tiny_model(mode)
            batch = collator(mode, 1.0)([{"input_ids": list(range(1, 13))}])
            changed = batch["input_ids"].clone()
            changed[:, 12 + 4 :] = 29
            with torch.no_grad():
                kwargs = dict(
                    attention_mask=batch["qwen_attention_mask"], position_ids=batch["position_ids"], use_cache=False
                )
                a = runtime.model(batch["input_ids"], **kwargs).logits[:, 4:8]
                b = runtime.model(changed, **kwargs).logits[:, 4:8]
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_denoising_does_not_mutate_committed_cache(self):
        runtime = tiny_model("reanchor")
        clean = torch.tensor([[1, 2, 3, 4]])
        prefix = runtime.prefill(clean, chunk_size=4)
        saved = [(x.keys.clone(), x.values.clone()) for x in prefix.layers]
        for tokens in ([47, 47, 47, 47], [7, 47, 9, 47], [7, 8, 9, 10]):
            block = torch.tensor([tokens])
            a = runtime(block, past_key_values=prefix).logits
            b = runtime(torch.cat([clean, block], 1), use_cache=False).logits[:, 4:]
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        self.assertEqual(prefix.get_seq_length(), 4)
        for layer, (k, v) in zip(prefix.layers, saved):
            torch.testing.assert_close(layer.keys, k, atol=0, rtol=0)
            torch.testing.assert_close(layer.values, v, atol=0, rtol=0)

    def test_generation_cache_parity_partial_blocks_and_length_limit(self):
        for mode in ("bd", "reanchor"):
            runtime = tiny_model(mode)
            for prompt_length in (1, 3, 4, 7, 8):
                prompt = torch.arange(1, prompt_length + 1)[None]
                cached = Qwen3BlockDiffusionLLM(runtime, prefill_chunk_size=4)
                reference = Qwen3BlockDiffusionLLM(runtime, cache=False, prefill_chunk_size=4)
                a = cached.generate(prompt, gen_length=7)
                b = reference.generate(prompt, gen_length=7)
                torch.testing.assert_close(a, b, atol=0, rtol=0)
                self.assertLessEqual(a.shape[1], prompt_length + 7)
                self.assertFalse((a == 47).any())
                torch.testing.assert_close(a[:, :prompt_length], prompt)

    def test_padding_does_not_change_noising_or_accumulated_gradient(self):
        features = [{"input_ids": list(range(1, 7))}, {"input_ids": list(range(3, 14))}]
        c = collator("reanchor")
        batches = [c([f]) for f in features]
        together = c(features)
        for row, item in enumerate(batches):
            n = item["labels"].shape[1]
            torch.testing.assert_close(item["labels"][0], together["labels"][row, :n])
        full = tiny_model("reanchor").model
        accumulated = copy.deepcopy(full)

        def loss(model, batch, select_noisy=False):
            n = batch["labels"].shape[1]
            logits = model(
                batch["input_ids"],
                attention_mask=batch["qwen_attention_mask"],
                position_ids=batch["position_ids"],
                use_cache=False,
                logits_to_keep=torch.arange(n) if select_noisy else 0,
            ).logits[:, :n]
            return same_position_denoising_loss(logits, batch["labels"])

        loss(full, together).backward()
        total = sum((b["labels"] != -100).sum().item() for b in batches)
        for batch in batches:
            count = (batch["labels"] != -100).sum().item()
            (loss(accumulated, batch, select_noisy=True) * count / total).backward()
        for a, b in zip(full.parameters(), accumulated.parameters()):
            self.assertTrue(torch.isfinite(a.grad).all())
            torch.testing.assert_close(a.grad, b.grad, atol=3e-6, rtol=3e-4)

    def test_force_one_mask_is_padding_invariant(self):
        short, long = {"input_ids": [2, 3, 4]}, {"input_ids": list(range(1, 9))}
        for low, high in ((0.0, 0.0), (0.3, 0.8)):
            c = ReAnchorCollator("bd", 64, 0, block_size=4, mask_token_id=47, noise_prob_low=low, noise_prob_high=high)
            single, batch = c([short]), c([short, long])
            torch.testing.assert_close(single["labels"][0], batch["labels"][0, :3])
            self.assertGreater((single["labels"] != -100).sum().item(), 0)

    def test_contract_mismatch_and_bad_inputs_fail_closed(self):
        runtime = tiny_model()
        runtime.config.qwen3_bd = runtime.contract.to_dict()
        with self.assertRaises(ValueError):
            BDContract("reanchor", 4, 47, 46).validate_model(runtime.config)
        dlm = Qwen3BlockDiffusionLLM(runtime, prefill_chunk_size=4)
        for prompt in (torch.tensor([[1, 47]]), torch.tensor([[48]]), torch.ones(2, 4, dtype=torch.long)):
            with self.assertRaises(ValueError):
                dlm.generate(prompt)
        with self.assertRaises(ValueError):
            dlm.generate(torch.tensor([[1]]), block_length=8)
        with self.assertRaises(ValueError):
            collator("bd")([{"input_ids": [1, 2], "attention_mask": [0, 1]}])


if __name__ == "__main__":
    unittest.main()
