import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from reanchor.training.checkpoint_contract import (
    BDCheckpointCallback,
    BDHuggingfaceCallback,
    metric_prefix,
    validate_training_contract,
)
from veomni.trainer.callbacks.checkpoint_callback import CheckpointerCallback, HuggingfaceCkptCallback


def signed(payload):
    return {"payload": payload, "sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()}


class CheckpointContractTests(unittest.TestCase):
    def test_saved_prefix_survives_a_torn_later_step(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoints/global_step_2"
            metrics = root / "train_metrics.jsonl"
            valid = '{"step": 1, "loss": 2.0}\n{"step": 2, "loss": 1.0}\n'
            metrics.write_text(valid)
            original = metric_prefix(checkpoint, 2)
            metrics.write_text(valid + '{"step": 3, "loss":')
            self.assertEqual(metric_prefix(checkpoint, 2), original)
            self.assertTrue(metrics.read_text().endswith('"loss":'))
            with self.assertRaises(ValueError):
                metric_prefix(checkpoint, 3)

    def test_hf_final_save_dispatches_through_contract_callback(self):
        with tempfile.TemporaryDirectory() as temporary:
            events = []
            trainer = SimpleNamespace(
                args=SimpleNamespace(train=SimpleNamespace(checkpoint=SimpleNamespace(save_path=temporary))),
                checkpointer_callback=SimpleNamespace(_save_checkpoint=lambda state: events.append("contract_dcp")),
            )
            callback = BDHuggingfaceCallback.__new__(BDHuggingfaceCallback)
            callback.trainer = trainer
            callback.save_hf_weights, callback._last_saved_step = True, -1
            with patch.object(
                HuggingfaceCkptCallback, "_save_checkpoint", side_effect=lambda *a, **k: events.append("hf")
            ):
                callback.on_train_end(SimpleNamespace(global_step=3))
            self.assertEqual(events, ["contract_dcp", "hf"])

    def test_resume_rejects_objective_data_topology_or_optimizer_changes(self):
        original = signed({"objective": {"noise_prob_low": 0.3}, "data": "abc", "world_size": 2, "lr": 1e-5})
        validate_training_contract(original, copy.deepcopy(original))
        for key, value in (("data", "changed"), ("world_size", 1), ("lr", 2e-5), ("objective", {})):
            changed = copy.deepcopy(original["payload"])
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_training_contract(original, signed(changed))
        corrupt = copy.deepcopy(original)
        corrupt["payload"]["lr"] = 3e-5
        with self.assertRaises(ValueError):
            validate_training_contract(corrupt, original)

    def test_epoch_only_async_dcp_gets_contract_after_save_completes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "checkpoints"
            root.mkdir()
            checkpoint = root / "global_step_2"
            (root.parent / "train_metrics.jsonl").write_text('{"step": 1, "loss": 2.0}\n{"step": 2, "loss": 1.0}\n')
            events = []

            def wait():
                events.append("wait")
                checkpoint.mkdir()
                (checkpoint / ".metadata").write_bytes(b"completed mock DCP")

            trainer = SimpleNamespace(
                args=SimpleNamespace(train=SimpleNamespace(checkpoint=SimpleNamespace(save_path=str(root)))),
                checkpointer=SimpleNamespace(wait_for_pending_save=wait),
                model_config=SimpleNamespace(qwen3_bd={"mode": "bd"}),
                bd_training_contract=signed({"world_size": 2}),
            )
            callback = BDCheckpointCallback.__new__(BDCheckpointCallback)
            callback.trainer = trainer
            callback.every_n_epochs, callback.every_n_steps, callback._last_saved_step = 1, 0, -1
            state = SimpleNamespace(global_step=2, epoch=0)
            with patch.object(
                CheckpointerCallback, "_save_checkpoint", side_effect=lambda state: events.append("save")
            ):
                with patch("torch.distributed.barrier"), patch("torch.distributed.get_rank", return_value=0):
                    callback.on_epoch_end(state)
            self.assertEqual(events, ["save", "wait"])
            self.assertFalse((checkpoint / "hf_ckpt").exists())
            self.assertEqual(
                json.loads((checkpoint / "training_contract.json").read_text()), trainer.bd_training_contract
            )
            self.assertTrue((checkpoint / "bd_contract.json").exists())
            self.assertTrue((checkpoint / "checkpoint_success.json").exists())


if __name__ == "__main__":
    unittest.main()
