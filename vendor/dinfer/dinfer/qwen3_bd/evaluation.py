"""Strict RULER IO, scoring and resumable stage evidence."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

SUBTASKS = (
    "cwe",
    "fwe",
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multiquery",
    "niah_multivalue",
    "qa_1",
    "qa_2",
    "vt",
)


def is_authorized_run_path(path) -> bool:
    """Public release: all generated results live below the configured storage root."""
    from reanchor.paths import storage_root
    resolved = Path(path).resolve()
    return resolved.is_relative_to(storage_root() / "ckpts")


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_records(path, *, require_gold=False):
    data = json.loads(Path(path).read_text())
    records = data.get("details", data.get("judge_details"))
    if isinstance(records, dict):
        records = [dict(value, id=value.get("id", key)) for key, value in records.items()]
    if not isinstance(records, list) or not records:
        raise ValueError("Input must contain a nonempty details/judge_details list")
    normalized, seen = [], set()
    for i, record in enumerate(records):
        record = dict(record)
        record.setdefault("id", i)
        key = str(record["id"])
        if key in seen:
            raise ValueError(f"Duplicate sample ID: {key}")
        seen.add(key)
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError(f"Missing prompt for {key}")
        if require_gold:
            gold = record.get("gold")
            if isinstance(gold, str):
                gold = [gold]
            if not isinstance(gold, list) or not gold or not all(isinstance(x, str) and x for x in gold):
                raise ValueError(f"Missing or empty gold answers for {key}")
            record["gold"] = gold
        normalized.append(record)
    return normalized


def load_json_objects(path):
    """Parse JSONL or concatenated pretty JSON without modifying string values."""
    text = Path(path).read_text()
    decoder, records, position = json.JSONDecoder(), [], 0
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            break
        record, position = decoder.raw_decode(text, position)
        if not isinstance(record, dict):
            raise ValueError("Prediction records must be JSON objects")
        records.append(record)
    return records


def score_ruler(inputs, predictions, subtask):
    """Match the local OpenCompass RULER evaluators: QA any, others recall."""
    if subtask not in SUBTASKS:
        raise ValueError(f"Unknown RULER subtask: {subtask}")
    expected = {str(row["id"]): row for row in inputs}
    actual = {str(row["id"]): row for row in predictions}
    if len(expected) != len(inputs) or len(actual) != len(predictions) or actual.keys() != expected.keys():
        raise ValueError("Predictions must match all input IDs exactly once")
    scores = []
    for key, row in expected.items():
        prediction = actual[key]
        if prediction.get("prompt") != row["prompt"]:
            raise ValueError(f"Prediction prompt mismatch for {key}")
        answer = prediction["prediction"]
        if not isinstance(answer, str):
            raise ValueError("Prediction must be a string")
        hits = [float(ref.lower() in answer.lower()) for ref in row["gold"]]
        scores.append(max(hits) if subtask.startswith("qa_") else sum(hits) / len(hits))
    mean = 100 * sum(scores) / len(scores)
    return {
        "subtask": subtask,
        "evaluator": "OpenCompass_RULER_substring_v1",
        "oc_score": round(mean, 2),
        "avg_score": mean,
        "num_questions": len(scores),
    }


def preserve_incomplete(case_dir):
    """Move a failed case intact, leaving completed inference reusable."""
    case_dir = Path(case_dir)
    if not case_dir.exists():
        return
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = case_dir.parent / "recovery" / f"attempt_{timestamp}_{case_dir.name}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    case_dir.rename(destination)
