"""Qwen3 -> BD/ReAnchor SFT -> DCP/HF export -> RULER Mean-8."""
import argparse
import copy
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import yaml

from dinfer.qwen3_bd.evaluation import atomic_json, is_authorized_run_path, sha256
from .common import ROOT, digest, lock, read_json, source_manifest, training_source_manifest, verify_files
from .paths import catalog, runtime_environment, storage_root

CONDITIONS = {"bd": ("bd", 0), "reanchor0": ("reanchor", 0), "reanchor4": ("reanchor", 4)}


def doctor():
    import torch
    versions = {name: importlib.metadata.version(name) for name in (
        "torch", "transformers", "datasets", "torchdata", "numpy", "pyarrow", "wandb", "huggingface-hub")}
    # Import the actual vendored trainer, not an installed checkout.
    from .training.trainer import ReAnchorTrainer
    import veomni
    result = {"python": sys.version.split()[0], "versions": versions, "veomni": veomni.__file__,
              "cuda_available": torch.cuda.is_available(), "gpu_count": torch.cuda.device_count(),
              "storage": str(storage_root())}
    print(json.dumps(result, indent=2))
    return result


def resolved(config, records, world):
    from transformers import AutoConfig, AutoTokenizer
    from veomni.arguments.parser import _instantiate_recursive
    from .training.config import ReAnchorArguments
    from .training.checkpoint_contract import training_contract
    from .training.prompt_contract import configure_pretokenized_prompt
    from dinfer.qwen3_bd.contract import BDContract
    env = {k: os.environ.get(k) for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "RANK", "LOCAL_RANK")}
    try:
        os.environ.update(WORLD_SIZE=str(world), LOCAL_WORLD_SIZE=str(world), RANK="0", LOCAL_RANK="0")
        parsed = _instantiate_recursive(ReAnchorArguments, copy.deepcopy(config))
        parsed.compute_train_steps(dataset_length=records / world)
        model = AutoConfig.from_pretrained(parsed.model.config_path, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(parsed.model.tokenizer_path, local_files_only=True)
        task = parsed.reanchor
        model.qwen3_bd = BDContract.from_checkpoint(model, tokenizer, mode=task.mode,
            block_size=task.block_size, anchor_index=task.anchor_index).to_dict()
        configure_pretokenized_prompt(tokenizer, model, task.pretokenized_prompt_profile)
        return parsed, training_contract(parsed, model)
    finally:
        for key, value in env.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value


def make_config(args, model, tokenizer, data, output, condition, *, qualification=False):
    config = yaml.safe_load((ROOT / "configs/train.base.yaml").read_text())
    smoke = args.profile == "smoke" or qualification
    count = 8 if smoke else 10000
    world = len(args.gpus.split(","))
    mode, anchor = CONDITIONS[condition]
    config["model"].update(model_path=str(model), tokenizer_path=str(tokenizer))
    config["data"].update(train_path=str(data), train_sample=count, max_seq_len=512 if args.profile == "smoke" else 16384)
    config["reanchor"].update(mode=mode, anchor_index=anchor,
                             anchor_policy="first_valid_token" if anchor == 0 else "fixed_position")
    config["train"].update(seed=42, max_steps=None, num_train_epochs=2, global_batch_size=8)
    config["train"]["accelerator"]["dp_shard_size"] = world
    config["train"]["profile"]["trace_dir"] = str(output / "profile")
    config["train"]["optimizer"].update(lr_warmup_ratio=75 / (count // 8 * 2), lr_decay_ratio=2500 / (count // 8 * 2))
    config["train"]["checkpoint"].update(output_dir=str(output), save_epochs=0, save_steps=(1 if condition == "bd" else 2) if smoke else 1250,
                                          hf_save_epochs=0, hf_save_steps=2 if smoke else 2500, load_path=None)
    config["run"] = {"long_run": False, "use_wandb": False}
    config["train"]["wandb"] = {"enable": False}
    if not smoke:
        entity = os.environ.get("WANDB_ENTITY", "").strip()
        if not entity: raise ValueError("Set WANDB_ENTITY and run wandb login before full training")
        name = f"{args.run_name}-{condition}"
        run_id = digest({"run": str(args.run_root), "condition": condition})[:12]
        config["run"].update(use_wandb=True, wandb_entity=entity,
            wandb_project=os.environ.get("WANDB_PROJECT", "reanchor"), wandb_name=name,
            wandb_group=args.run_name, wandb_tags=["qwen3-1.7b", "sft", "n10000", "epochs2", "seed42", condition],
            wandb_run_id=run_id)
        config["train"]["wandb"] = {"enable": True, "project": config["run"]["wandb_project"], "name": name, "id": run_id}
    return config, count


def validate_metrics(output, steps):
    rows = [json.loads(line) for line in (output / "train_metrics.jsonl").read_text().splitlines()]
    if [row["step"] for row in rows] != list(range(1, steps + 1)):
        raise ValueError("Training did not finish the exact requested optimizer steps")
    if any(not math.isfinite(row["loss"]) or row["eligible_tokens"] <= 0 for row in rows):
        raise ValueError("Training contains nonfinite loss or missing supervision")
    return rows


def supervise(cmd, env, output):
    """The owner and watchdog are separate OS processes; failures never auto-restart training."""
    with (output / "train.log").open("x") as log:
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        watcher = subprocess.Popen([sys.executable, "-m", "reanchor.watch", "--pid", str(process.pid),
                                    "--output", str(output)], env=env)
        try:
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            watcher.wait(timeout=30)
    if code:
        raise RuntimeError(f"Training exited {code}; evidence retained at {output / 'train.log'}")


def train_condition(args, model, tokenizer, data, condition, *, qualification=False):
    from .training.checkpoint_contract import audit_checkpoint
    root = args.run_root / ("qualification" if qualification else "training") / condition
    output = root / "attempt_0"
    config, records = make_config(args, model, tokenizer, data, output, condition, qualification=qualification)
    world = len(args.gpus.split(","))
    parsed, contract = resolved(config, records, world)
    steps = parsed.train_steps * parsed.train.num_train_epochs
    signature = {"training_contract_sha256": contract["sha256"], "implementation_sha256": digest(training_source_manifest())}
    success = root / "TRAINING_SUCCESS.json"
    if success.exists():
        saved = read_json(success)
        if saved["request"] != signature: raise ValueError(f"Completed training has different dependencies: {root}")
        audit_checkpoint(saved["checkpoint"], contract)
        verify_files(saved["hf_export"], saved["hf_files"])
        return Path(saved["hf_export"])
    resume = args.resume_from if not qualification else None
    if resume:
        resume = Path(resume).resolve()
        audit_checkpoint(resume, contract)
        n = 1
        while (root / f"attempt_{n}").exists(): n += 1
        output = root / f"attempt_{n}"
        config["train"]["checkpoint"].update(output_dir=str(output), load_path=str(resume))
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Failed/incomplete attempt retained at {output}; use --resume-from with a verified DCP")
    catalog(output, "ReAnchor training attempt. Logs, DCP, exports, per-step metrics and completion audits are retained.")
    if config["run"]["use_wandb"]:
        config["run"].update(long_run=True, training_contract_sha256=contract["sha256"])
    checked, check_contract = resolved(config, records, world)
    if check_contract != contract: raise ValueError("Preflight and final training contracts differ")
    if not qualification and args.profile == "paper":
        # This is the fail-closed long-run gate. Qualification uses the longest eight sampled records.
        gate = read_json(args.run_root / "qualification" / condition / "TRAINING_SUCCESS.json")
        if gate["request"]["implementation_sha256"] != signature["implementation_sha256"]:
            raise ValueError("Implementation changed after real-weight qualification")
        if gate["step_seconds"] <= 0: raise ValueError("Invalid measured recomputation window")
        import wandb
        api = wandb.Api(timeout=30)
        if not api.viewer: raise RuntimeError("Online W&B authentication failed")
        atomic_json(output / "preflight_success.json", {"request": signature, "use_wandb": True,
            "dcp_save_steps": 1250, "measured_step_seconds": gate["step_seconds"],
            "recomputation_window_seconds": 1250 * gate["step_seconds"],
            "qualification_sha256": sha256(args.run_root / "qualification" / condition / "TRAINING_SUCCESS.json")})
        print(f"{condition}: DCP interval 1250 updates; measured recomputation window {1250 * gate['step_seconds'] / 3600:.2f} h", flush=True)
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    atomic_json(output / "resolved_config.json", asdict(checked))
    atomic_json(output / "expected_training_contract.json", contract)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpus
    env.pop("TORCHDYNAMO_DISABLE", None)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
           "--module", "reanchor.train", str(config_path)]
    atomic_json(output / "launch.json", {"command": cmd, "request": signature, "gpu_ids": args.gpus})
    print(f"Train {condition}: {steps} updates on {world} GPUs; {output / 'train.log'}", flush=True)
    supervise(cmd, env, output)
    validate_metrics(output, steps)
    checkpoint = output / "checkpoints" / f"global_step_{steps}"
    audit = audit_checkpoint(checkpoint, contract)
    exported = checkpoint / "hf_ckpt"
    hf_files = {p.name: sha256(p) for p in exported.iterdir() if p.is_file()}
    if not any(p.endswith(".safetensors") for p in hf_files): raise ValueError("Final HF export is missing")
    timings = [json.loads(line)["seconds"] for line in (output / "step_timing.jsonl").read_text().splitlines()]
    result = {"request": signature, "checkpoint": str(checkpoint), "hf_export": str(exported), "hf_files": hf_files,
              "steps": steps, "step_seconds": max(timings), "audit": audit,
              "metrics_sha256": sha256(output / "train_metrics.jsonl")}
    atomic_json(root / "TRAINING_AUDIT_SUCCESS.json", result)
    atomic_json(success, result)
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "doctor", "download", "prepare", "qualify", "train", "evaluate"), default="all")
    parser.add_argument("--profile", choices=("paper", "smoke"), default="paper")
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--model", help="Reuse a local Qwen3-1.7B directory")
    parser.add_argument("--compiled-data", help="Reuse compiled/qwen3/general with manifest + all 140 shards")
    parser.add_argument("--ruler-raw", help="Reuse original RULER source directory")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume-from", help="Explicit verified DCP; requires exactly one condition")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without downloading, training or writing artifacts")
    args = parser.parse_args()
    args.run_name = args.run_name or f"qwen3-1.7b-{args.profile}-seed42"
    if Path(args.run_name).name != args.run_name or args.run_name in {".", ".."}: parser.error("run-name must be a single directory name")
    args.run_root = storage_root() / "ckpts" / args.run_name
    gpu_ids = args.gpus.split(",")
    if len(set(gpu_ids)) != len(gpu_ids) or not all(x.isdigit() for x in gpu_ids): parser.error("gpus must be unique integer IDs")
    if args.resume_from and len(args.conditions) != 1: parser.error("resume-from requires exactly one condition")
    if len(args.conditions) != len(set(args.conditions)): parser.error("conditions must be unique")
    if args.profile == "paper" and len(gpu_ids) != 8: parser.error("The paper profile requires one node with eight GPUs")
    if 8 % len(gpu_ids): parser.error("GPU count must divide global batch size 8")
    if args.dry_run:
        print(json.dumps({"run": str(args.run_root), "profile": args.profile, "conditions": args.conditions,
            "stages": ["download", "prepare", "qualify", "train", "evaluate"],
            "records": 10000 if args.profile == "paper" else 8, "epochs": 2,
            "optimizer_updates": 2500 if args.profile == "paper" else 2,
            "max_training_tokens": 16384 if args.profile == "paper" else 512,
            "evaluation": "RULER eight tasks, direct mean of unrounded task scores", "gpus": gpu_ids}, indent=2))
        return
    runtime_environment()
    if args.stage == "doctor": doctor(); return
    if args.profile == "paper" and args.stage in {"all", "train"}:
        if not os.environ.get("WANDB_ENTITY", "").strip():
            parser.error("Set WANDB_ENTITY and run wandb login before the paper training workflow")
        if os.environ.get("WANDB_MODE", "online") != "online":
            parser.error("Paper training requires online W&B; remove the offline/disabled WANDB_MODE override")
    from .assets import download, prepare_tokenizer
    from .data import prepare as prepare_data
    from .prepare_eval import prepare as prepare_eval
    model, compiled, raw = download(args.model, args.compiled_data, args.ruler_raw)
    if args.stage == "download": return
    tokenizer = prepare_tokenizer(model, storage_root() / "models/ReAnchor-Qwen3-1.7B-tokenizer")
    data_root = storage_root() / "datasets/processed" / f"reanchor-{args.profile}-seed42"
    train_data = prepare_data(compiled, tokenizer, model, data_root / "sft",
        count=10000 if args.profile == "paper" else 8, max_length=16384 if args.profile == "paper" else 512)
    inputs = prepare_eval(tokenizer, raw, data_root / "ruler", count=100 if args.profile == "paper" else 2,
                          length=16384 if args.profile == "paper" else 2048)
    if args.stage == "prepare": return
    catalog(args.run_root, "ReAnchor reproducibility run. See stage-specific success markers; smoke is a functional check only.")
    with lock(args.run_root / ".pipeline.lock"):
        if args.stage in {"all", "qualify", "train"}:
            if args.profile == "paper":
                for condition in args.conditions:
                    train_condition(args, model, tokenizer, data_root / "sft/timing.parquet", condition, qualification=True)
            if args.stage == "qualify": return
            for condition in args.conditions:
                train_condition(args, model, tokenizer, train_data, condition)
        if args.stage == "train": return
        from .evaluate import evaluate_many
        checkpoints = {}
        for condition in args.conditions:
            marker = read_json(args.run_root / "training" / condition / "TRAINING_SUCCESS.json")
            verify_files(marker["hf_export"], marker["hf_files"])
            checkpoints[condition] = marker["hf_export"]
        summaries = evaluate_many(checkpoints, inputs, args.run_root / "evaluation", gpus=gpu_ids)
        summary = {"profile": args.profile, "results": {c: s["mean_8"] for c, s in summaries.items()},
                   "paper_scores_are_historical_references": True}
        atomic_json(args.run_root / "summary.json", summary)
        atomic_json(args.run_root / "SUMMARY_SUCCESS.json", {"summary_sha256": sha256(args.run_root / "summary.json"),
            "training": {c: sha256(args.run_root / "training" / c / "TRAINING_SUCCESS.json") for c in args.conditions},
            "evaluation": {c: sha256(args.run_root / "evaluation" / c / "EVALUATION_SUCCESS.json") for c in args.conditions}})
        print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
