import os
from reanchor.paths import storage_root
TEST_MODEL = os.environ.get("REANCHOR_TEST_MODEL", str(storage_root() / "models/Qwen3-1.7B"))
TEST_TOKENIZER = os.environ.get("REANCHOR_TEST_TOKENIZER", str(storage_root() / "models/ReAnchor-Qwen3-1.7B-tokenizer"))
"""The real repaired training assets must render correctly through dInfer."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import AutoConfig, AutoTokenizer

from dinfer.qwen3_bd.engine import Qwen3BDInference

prompt_assets = pytest.importorskip("reanchor.training.prompt_contract")


def test_training_export_to_inference_modes_and_bad_declared_prefix():
    if not Path(TEST_TOKENIZER).is_dir():
        pytest.skip("Local Qwen3 tokenizer integration assets are unavailable")
    tokenizer = AutoTokenizer.from_pretrained(TEST_TOKENIZER, local_files_only=True)
    config = AutoConfig.from_pretrained(TEST_MODEL, local_files_only=True)
    contract = prompt_assets.configure_pretokenized_prompt(tokenizer, config, "qwen3_step35_thinking")
    with tempfile.TemporaryDirectory() as directory:
        tokenizer.save_pretrained(directory)
        config.save_pretrained(directory)
        engine = Qwen3BDInference.__new__(Qwen3BDInference)
        engine.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        engine.model = SimpleNamespace(config=AutoConfig.from_pretrained(directory, local_files_only=True))
        engine.generate_tokens = lambda ids, **kwargs: ids
        for thinking, key in [(True, "training_generation_prefix"), (False, "nonthinking_generation_prefix")]:
            ids = engine.chat([{"role": "user", "content": "Answer 42"}], enable_thinking=thinking)
            prefix = tokenizer.encode(contract[key], add_special_tokens=False)
            assert ids[-len(prefix) :] == prefix
        engine.model.config.qwen3_bd_prompt["training_generation_prefix"] = "wrong prefix"
        with pytest.raises(ValueError, match="saved token IDs"):
            engine.chat([{"role": "user", "content": "Answer 42"}], enable_thinking=True)
