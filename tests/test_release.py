"""Release invariants: shifted anchors, strict input identity and artifact reuse."""
import copy
import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from dinfer.qwen3_bd.contract import BDContract
from dinfer.qwen3_bd.model import Qwen3BDModel
from dinfer.qwen3_bd.evaluation import atomic_json, score_ruler, sha256
from reanchor.evaluate import inference_valid
from reanchor.training.collator import ReAnchorCollator


def test_shifted_anchor_changes_only_row_four_and_preserves_anchor_column():
    positions = torch.arange(24)
    bd = BDContract("bd", 8, 63, 62).inference_mask(positions, positions)
    ra = BDContract("reanchor", 8, 63, 62, anchor_policy="fixed_position", anchor_index=4)
    mask = ra.inference_mask(positions, positions)
    changed_rows = (mask != bd).any(dim=-1).nonzero()[:, -1].tolist()
    assert changed_rows == [4]
    assert torch.equal(mask[..., 4], bd[..., 4])
    assert torch.isfinite(mask[0, 0, 4]).nonzero().flatten().tolist() == [4]


def test_shifted_anchor_training_matches_native_cached_inference():
    torch.manual_seed(42)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                        max_position_embeddings=64, eos_token_id=62, pad_token_id=0)
    config._attn_implementation = "eager"
    contract = BDContract("reanchor", 8, 63, 62, anchor_policy="fixed_position", anchor_index=4)
    runtime = Qwen3BDModel(Qwen3ForCausalLM(config).eval(), contract)
    batch = ReAnchorCollator("reanchor", 32, 0, block_size=8, mask_token_id=63,
                             anchor_policy="fixed_position", anchor_index=4)([{"input_ids": list(range(1, 21))}])
    n = batch["labels"].size(1)
    with torch.no_grad():
        training = runtime.model(batch["input_ids"], attention_mask=batch["qwen_attention_mask"],
                                 position_ids=batch["position_ids"], use_cache=False).logits
        clean = runtime(batch["clean_input_ids"], use_cache=False).logits
        torch.testing.assert_close(training[:, n:], clean, atol=2e-6, rtol=2e-5)
        for start in (0, 8, 16):
            cache = runtime.prefill(batch["clean_input_ids"][:, :start], chunk_size=8)
            inferred = runtime(batch["noisy_input_ids"][:, start:min(start + 8, n)], past_key_values=cache)
            torch.testing.assert_close(training[:, start:min(start + 8, n)], inferred.logits, atol=2e-6, rtol=2e-5)


def test_complete_inference_rejects_dependency_or_artifact_drift(tmp_path):
    request = {"dataset_sha256": "source"}
    atomic_json(tmp_path / "request.json", request)
    (tmp_path / "predictions.jsonl").write_text('{"id": 1}\n')
    atomic_json(tmp_path / "resolved_config.json", {"seed": 42})
    marker = {"dataset_sha256": "source", "prediction_sha256": sha256(tmp_path / "predictions.jsonl"),
              "config_sha256": sha256(tmp_path / "resolved_config.json")}
    atomic_json(tmp_path / "inference_success.json", marker)
    assert inference_valid(tmp_path, request)
    with pytest.raises(ValueError, match="different dependencies"):
        inference_valid(tmp_path, {"dataset_sha256": "changed"})
    (tmp_path / "predictions.jsonl").write_text("corrupted")
    with pytest.raises(ValueError, match="modified"):
        inference_valid(tmp_path, request)


def test_ruler_score_is_unrounded_and_missing_predictions_never_disappear():
    inputs = [{"id": 1, "prompt": "question", "gold": ["one", "two", "three"]}]
    predictions = [{"id": 1, "prompt": "question", "prediction": "one"}]
    score = score_ruler(inputs, predictions, "fwe")
    assert score["avg_score"] == pytest.approx(100 / 3)
    assert score["avg_score"] != score["oc_score"]
    with pytest.raises(ValueError, match="exactly once"):
        score_ruler(inputs, [], "fwe")

