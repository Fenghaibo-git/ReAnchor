import os
from reanchor.paths import storage_root
TEST_MODEL = os.environ.get("REANCHOR_TEST_MODEL", str(storage_root() / "models/Qwen3-1.7B"))
TEST_TOKENIZER = os.environ.get("REANCHOR_TEST_TOKENIZER", str(storage_root() / "models/ReAnchor-Qwen3-1.7B-tokenizer"))
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoConfig, AutoTokenizer

from reanchor.training.config import ReAnchorTaskConfig
from reanchor.training.pretokenized import transform_pretokenized
from reanchor.training.prompt_contract import (
    HEADER,
    NO_THINK,
    PROFILE,
    THINK,
    configure_pretokenized_prompt,
)
from reanchor.training.trainer import ReAnchorTrainer


class PromptContractTests(unittest.TestCase):
    def setUp(self):
        if not Path(TEST_TOKENIZER).is_dir(): self.skipTest("Set REANCHOR_TEST_TOKENIZER for real-tokenizer integration tests")
        if not Path(TEST_TOKENIZER).is_dir():
            self.skipTest("Local Qwen3 tokenizer integration assets are unavailable")
        self.tokenizer = AutoTokenizer.from_pretrained(
            TEST_TOKENIZER, local_files_only=True
        )
        self.config = SimpleNamespace(model_type="qwen3")

    def test_export_reload_preserves_both_explicit_modes(self):
        contract = configure_pretokenized_prompt(self.tokenizer, self.config, PROFILE)
        # Configuration is idempotent, including on an exported tokenizer.
        self.assertEqual(contract, configure_pretokenized_prompt(self.tokenizer, self.config, PROFILE))
        with tempfile.TemporaryDirectory() as directory:
            self.tokenizer.save_pretrained(directory)
            loaded = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            for thinking, suffix in [(True, THINK), (False, NO_THINK)]:
                prompt = loaded.apply_chat_template(
                    [{"role": "user", "content": "Answer 42"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
                self.assertTrue(prompt.endswith(HEADER + suffix))

    def test_record_prefix_is_checked_before_training(self):
        contract = configure_pretokenized_prompt(self.tokenizer, self.config, PROFILE)
        for suffix in (THINK, THINK + "\n"):
            prefix = self.tokenizer.encode(HEADER + suffix, add_special_tokens=False)
            ids = prefix + self.tokenizer.encode("reasoning</think>\\n42<|im_end|>", add_special_tokens=False)
            mask = [0] * len(prefix) + [1] * (len(ids) - len(prefix))
            result = transform_pretokenized(
                {"input_ids": ids, "loss_mask": mask},
                max_seq_len=128,
                vocab_size=len(self.tokenizer),
                mask_token_id=151669,
                prompt_contract=contract,
            )[0]
            self.assertEqual(result["labels"][: len(prefix)].tolist(), [-100] * len(prefix))
            # Omitting the input-only opener cannot silently become training data.
            wrong = self.tokenizer.encode(HEADER, add_special_tokens=False)
            with self.assertRaisesRegex(ValueError, "declared training prefix"):
                transform_pretokenized(
                    {"input_ids": wrong + [42], "loss_mask": [0] * len(wrong) + [1]},
                    max_seq_len=128,
                    vocab_size=len(self.tokenizer),
                    mask_token_id=151669,
                    prompt_contract=contract,
                )

    def test_unknown_or_implicit_profiles_fail_closed(self):
        with self.assertRaises(ValueError):
            ReAnchorTaskConfig(input_format="pretokenized")
        with self.assertRaises(ValueError):
            ReAnchorTaskConfig(pretokenized_prompt_profile=PROFILE)
        with self.assertRaises(ValueError):
            configure_pretokenized_prompt(self.tokenizer, self.config, "unknown")

    def test_real_trainer_exports_tokenizer_without_generic_chatml_replacement(self):
        config = AutoConfig.from_pretrained(TEST_MODEL, local_files_only=True)
        task = ReAnchorTaskConfig(mode="bd", input_format="pretokenized", pretokenized_prompt_profile=PROFILE)
        trainer = ReAnchorTrainer.__new__(ReAnchorTrainer)
        trainer.base = SimpleNamespace(
            args=SimpleNamespace(
                reanchor=task,
                model=SimpleNamespace(tokenizer_path=TEST_TOKENIZER),
                data=SimpleNamespace(data_type="conversation", chat_template="chatml"),
            ),
            model_config=config,
            model=SimpleNamespace(config=config),
        )
        trainer._build_model_assets()
        self.assertIsNone(trainer.base.chat_template)
        self.assertIs(trainer.base.model_assets[1], trainer.base.tokenizer)
        with tempfile.TemporaryDirectory() as directory:
            for asset in trainer.base.model_assets:
                asset.save_pretrained(directory)
            loaded = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            restored = AutoConfig.from_pretrained(directory, local_files_only=True)
            prompt = loaded.apply_chat_template(
                [{"role": "user", "content": "42"}], tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            self.assertTrue(prompt.endswith(restored.qwen3_bd_prompt["training_generation_prefix"]))


if __name__ == "__main__":
    unittest.main()
