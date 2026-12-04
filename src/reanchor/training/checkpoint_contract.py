"""Exact resume contract and complete-checkpoint metadata for BD training."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from dinfer.qwen3_bd.evaluation import atomic_json, sha256

from veomni.data.dataset import get_data_files
from veomni.trainer.callbacks.checkpoint_callback import CheckpointerCallback, HuggingfaceCkptCallback


def training_contract(args, model_config):
    """Hash source payloads, objective, optimizer schedule and rank topology."""
    data_files, _ = get_data_files(args.data.train_path)

    def model_files(path):
        root = Path(path).resolve()
        if not root.is_dir():
            raise ValueError("Resume qualification requires a local model/tokenizer directory")
        return {
            str(p.relative_to(root)): sha256(p)
            for p in sorted(root.iterdir())
            if p.is_file() and p.suffix in {".safetensors", ".json", ".jinja", ".model", ".txt"}
        }

    train = asdict(args.train)
    for key in ("checkpoint", "wandb", "profile", "eval_steps", "eval_epochs", "empty_cache_steps", "gc_steps"):
        train.pop(key, None)
    payload = {
        "schema": "qwen3-bd-training-v3",
        "objective": asdict(args.reanchor),
        "inference_contract": getattr(model_config, "qwen3_bd", None),
        "prompt_contract": getattr(model_config, "qwen3_bd_prompt", None),
        "model": asdict(args.model),
        "model_files": model_files(args.model.model_path),
        "tokenizer_files": model_files(args.model.tokenizer_path),
        "data": asdict(args.data),
        "data_files": {str(Path(p).resolve()): sha256(p) for p in sorted(data_files)},
        "train": train,
        "adamw_execution": asdict(args.adamw_execution),
        "world_size": args.train.world_size,
    }
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "payload": payload}


def validate_training_contract(saved, current):
    encoded = json.dumps(saved["payload"], sort_keys=True, allow_nan=False).encode()
    if saved["sha256"] != hashlib.sha256(encoded).hexdigest():
        raise ValueError("Checkpoint training contract hash is invalid")
    if saved != current:
        raise ValueError("Resume changes data, model, objective, optimizer schedule or training topology")


def metric_prefix(checkpoint, step):
    rows = []
    with (Path(checkpoint).parent.parent / "train_metrics.jsonl").open() as stream:
        for expected in range(1, step + 1):
            row = json.loads(next(stream, "null"))
            if not isinstance(row, dict) or row.get("step") != expected:
                raise ValueError("Checkpoint has no continuous metric prefix")
            rows.append(row)
    encoded = json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    return rows, hashlib.sha256(encoded).hexdigest()


def audit_checkpoint(checkpoint, current_contract=None):
    """Fail closed on incomplete model/optimizer, rank state, metrics or contracts."""
    from torch.distributed.checkpoint import FileSystemReader

    checkpoint = Path(checkpoint)
    saved = json.loads((checkpoint / "training_contract.json").read_text())
    validate_training_contract(saved, saved if current_contract is None else current_contract)
    marker = json.loads((checkpoint / "checkpoint_success.json").read_text())
    if marker["training_contract_sha256"] != saved["sha256"] or marker["metadata_sha256"] != sha256(
        checkpoint / ".metadata"
    ):
        raise ValueError("Checkpoint marker differs from its contract or metadata")
    metadata = FileSystemReader(checkpoint).read_metadata()
    keys = list(metadata.state_dict_metadata)
    if not any(key.startswith("model.") for key in keys) or not any(
        key.startswith("optimizer.state.") for key in keys
    ):
        raise ValueError("DCP lacks model or optimizer metadata")
    for storage in metadata.storage_data.values():
        path = checkpoint / storage.relative_path
        if not path.is_file() or path.stat().st_size < storage.offset + storage.length:
            raise ValueError(f"Incomplete DCP shard: {path}")
    expected = {f"extra_state_rank_{rank}.pt" for rank in range(saved["payload"]["world_size"])}
    paths = {p.name: p for p in (checkpoint / "extra_state").glob("extra_state_rank_*.pt")}
    if (
        paths.keys() != expected
        or {name: sha256(path) for name, path in paths.items()} != marker["extra_state_sha256"]
    ):
        raise ValueError("Checkpoint extra-state topology or hashes differ")
    required = {
        "global_step",
        "lr_scheduler",
        "train_dataloader",
        "torch_rng_state",
        "cuda_rng_state",
        "python_rng_state",
        "numpy_rng_state",
    }
    for path in paths.values():
        extra = torch.load(path, map_location="cpu", weights_only=False)
        if not required <= extra.keys() or extra["global_step"] != marker["step"]:
            raise ValueError("Checkpoint extra state is incomplete or has a different step")
    prefix, digest = metric_prefix(checkpoint, marker["step"])
    if digest != marker["metrics_prefix_sha256"]:
        raise ValueError("Checkpoint metric prefix changed")
    if json.loads((checkpoint / "bd_contract.json").read_text()) != saved["payload"]["inference_contract"]:
        raise ValueError("Checkpoint inference contract differs from training")
    return {
        "passed": True,
        "step": marker["step"],
        "training_contract_sha256": saved["sha256"],
        "metrics_prefix_sha256": digest,
    }


class BDCheckpointCallback(CheckpointerCallback):
    """Attach contracts to every step/epoch DCP save after async completion."""

    def _save_checkpoint(self, state):
        super()._save_checkpoint(state)
        self.trainer.checkpointer.wait_for_pending_save()
        dist.barrier()
        if dist.get_rank() == 0:
            checkpoint = Path(self.trainer.args.train.checkpoint.save_path) / f"global_step_{state.global_step}"
            if not (checkpoint / ".metadata").is_file():
                raise ValueError("DCP save completed without metadata")
            atomic_json(checkpoint / "training_contract.json", self.trainer.bd_training_contract)
            if hasattr(self.trainer.model_config, "qwen3_bd"):
                atomic_json(checkpoint / "bd_contract.json", self.trainer.model_config.qwen3_bd)
            atomic_json(
                checkpoint / "checkpoint_success.json",
                {
                    "step": state.global_step,
                    "training_contract_sha256": self.trainer.bd_training_contract["sha256"],
                    "metadata_sha256": sha256(checkpoint / ".metadata"),
                    "metrics_prefix_sha256": metric_prefix(checkpoint, state.global_step)[1],
                    "extra_state_sha256": {
                        p.name: sha256(p) for p in (checkpoint / "extra_state").glob("extra_state_rank_*.pt")
                    },
                },
            )
        dist.barrier()


class BDHuggingfaceCallback(HuggingfaceCkptCallback):
    """Ensure final/HF-triggered DCP saves use the same contract lifecycle."""

    def _save_checkpoint(self, state, stage="step_end"):
        checkpoint = Path(self.trainer.args.train.checkpoint.save_path) / f"global_step_{state.global_step}"
        if not (checkpoint / "checkpoint_success.json").is_file():
            self.trainer.checkpointer_callback._save_checkpoint(state)
        super()._save_checkpoint(state, stage=stage)
