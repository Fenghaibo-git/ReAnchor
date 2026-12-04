"""Validate prediction IDs and score a complete RULER case."""

import argparse
from pathlib import Path

from dinfer.qwen3_bd.evaluation import atomic_json, load_json_objects, load_records, score_ruler, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--subtask", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = score_ruler(load_records(args.input, require_gold=True), load_json_objects(args.pred), args.subtask)
    atomic_json(args.out, result)
    atomic_json(
        Path(args.out).with_name("scoring_success.json"),
        {
            "input_sha256": sha256(args.input),
            "prediction_sha256": sha256(args.pred),
            "score_sha256": sha256(args.out),
            "count": result["num_questions"],
        },
    )


if __name__ == "__main__":
    main()
