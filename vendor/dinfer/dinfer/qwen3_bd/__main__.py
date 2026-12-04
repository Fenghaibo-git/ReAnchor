"""Run native Qwen3 BD/ReAnchor@0 inference from a trained HF checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from .engine import Qwen3BDInference, inference_manifest
from .evaluation import atomic_json, is_authorized_run_path, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--messages-json", type=Path)
    parser.add_argument("--rendered", action="store_true", help="Prompt already contains native Qwen chat markup")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=["bd", "reanchor"])
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--cache", choices=["prefix", "none"], default="prefix")
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument("--output", type=Path, help="Optional new JSON artifact in an authorized run directory")
    args = parser.parse_args()
    if args.rendered and args.messages_json:
        parser.error("--rendered applies only to --prompt")
    if args.rendered and args.thinking:
        parser.error("Rendered prompts already select their thinking mode")
    if args.output and (not is_authorized_run_path(args.output) or args.output.exists()):
        parser.error("Use a new output path in authorized run storage")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Qwen3BDInference.from_pretrained(
        args.checkpoint,
        device=args.device,
        mode=args.mode,
        block_size=args.block_size,
        threshold=args.threshold,
        cache=args.cache == "prefix",
        prefill_chunk_size=args.prefill_chunk_size,
    )
    if args.messages_json:
        result = engine.chat(
            json.loads(args.messages_json.read_text()),
            max_new_tokens=args.max_new_tokens,
            enable_thinking=args.thinking,
        )
    else:
        result = engine.generate_text(
            args.prompt, rendered=args.rendered, max_new_tokens=args.max_new_tokens, enable_thinking=args.thinking
        )
    report = {
        **result.to_dict(),
        "checkpoint": str(engine.checkpoint),
        "contract": engine.contract.to_dict(),
        "checkpoint_config_sha256": sha256(engine.checkpoint / "config.json"),
        "dtype": "float32",
        "prompt_contract": getattr(engine.model.config, "qwen3_bd_prompt", None),
        "prompt_mode": "rendered" if args.rendered else ("thinking" if args.thinking else "nonthinking"),
        "inference_implementation": inference_manifest(),
    }
    if args.output:
        atomic_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
