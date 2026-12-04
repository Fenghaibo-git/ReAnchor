"""Qwen3 BD benchmark entry point with checkpoint-bound decoding semantics."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

from dinfer.decoding.qwen3_bd import Qwen3BlockDiffusionLLM
from dinfer.qwen3_bd.contract import BDContract
from dinfer.qwen3_bd.engine import inference_manifest, render_chat_tokens
from dinfer.qwen3_bd.evaluation import atomic_json, is_authorized_run_path, load_records, sha256
from dinfer.qwen3_bd.model import Qwen3BDModel


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model_name", required=True)
    result.add_argument("--dataset", required=True)
    result.add_argument("--output_dir", required=True)
    result.add_argument("--mode", choices=("bd", "reanchor"))
    result.add_argument("--block_length", type=int)
    result.add_argument("--threshold", type=float, default=0.95)
    result.add_argument("--gen_len", type=int, default=128)
    result.add_argument("--gpu", default="0")
    result.add_argument(
        "--config",
        type=int,
        choices=(40,),
        default=40,
        help="40 is explicitly Qwen3 block diffusion + threshold decoding",
    )
    result.add_argument("--cache", choices=("prefix", "none"), default="prefix")
    result.add_argument("--prefilling_limit", type=int, default=2048)
    result.add_argument("--batch_size", type=int, choices=(1,), default=1)
    result.add_argument("--mini_batch_size", type=int, choices=(1,), default=1)
    result.add_argument("--prompt_format", choices=("rendered", "raw"), default="rendered")
    result.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    result.add_argument("--exp_name", default="qwen3_bd")
    return result


def main(args=None):
    args = parser().parse_args(args)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.prompt_format == "rendered" and args.thinking:
        raise ValueError("Rendered prompts already select their thinking mode")
    if "," in args.gpu:
        raise ValueError("This qualified backend uses one GPU; tensor-parallel SGLang is not silently substituted")
    if args.gen_len <= 0:
        raise ValueError("gen_len must be positive")
    device = "cpu" if args.gpu == "cpu" else f"cuda:{int(args.gpu)}"
    output = Path(args.output_dir).resolve()
    if not is_authorized_run_path(output):
        raise ValueError("Evaluation outputs require canonical or explicitly authorized run storage")
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "predictions.jsonl"
    temporary = output / "predictions.jsonl.partial"
    if prediction_path.exists() or temporary.exists():
        raise FileExistsError("Case already has predictions; validate its marker or preserve it before retry")
    rows = load_records(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model_name, local_files_only=True)
    contract = BDContract.from_checkpoint(config, tokenizer, mode=args.mode, block_size=args.block_length)
    model = Qwen3BDModel.from_pretrained(
        args.model_name,
        contract,
        device=device,
        dtype=torch.float32,
    )
    generator = Qwen3BlockDiffusionLLM(
        model,
        threshold=args.threshold,
        cache=args.cache == "prefix",
        prefill_chunk_size=args.prefilling_limit,
        vocab_size=len(tokenizer),
    )
    metadata = {
        "arguments": vars(args),
        "contract": contract.to_dict(),
        "dataset_sha256": sha256(args.dataset),
        "inference_implementation": inference_manifest(),
    }
    atomic_json(output / "resolved_config.json", metadata)
    with temporary.open("x", encoding="utf-8") as stream:
        for row in rows:
            prompt = row["prompt"]
            if args.prompt_format == "raw":
                ids = render_chat_tokens(
                    tokenizer, config, [{"role": "user", "content": prompt}], enable_thinking=args.thinking
                )
                tokens = torch.tensor([ids], dtype=torch.long, device=device)
            elif "<role>HUMAN</role>" in prompt or "<|role_end|>" in prompt:
                raise ValueError("Rendered input uses LLaDA chat syntax; reconstruct native Qwen3 prompts")
            else:
                tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            if device != "cpu":
                torch.cuda.synchronize()
            started = time.perf_counter()
            result = generator.generate(tokens, gen_length=args.gen_len)
            if device != "cpu":
                torch.cuda.synchronize()
            generated = result[0, tokens.shape[1] :].tolist()
            record = {
                "id": row["id"],
                "prompt": row["prompt"],
                "prediction": tokenizer.decode(generated, skip_special_tokens=True),
                "generated_token_ids": generated,
                "input_tokens": tokens.shape[1],
                "generated_tokens": len(generated),
                "seconds": time.perf_counter() - started,
                "denoising_forwards": generator.num_forwards,
                "prefill_forwards": generator.num_prefill_forwards,
                "commit_forwards": generator.num_commit_forwards,
                "stop_reason": generator.stop_reason,
            }
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(prediction_path)
    atomic_json(
        output / "inference_success.json",
        {
            "dataset_sha256": metadata["dataset_sha256"],
            "prediction_sha256": sha256(prediction_path),
            "config_sha256": sha256(output / "resolved_config.json"),
            "count": len(rows),
        },
    )


if __name__ == "__main__":
    main()
