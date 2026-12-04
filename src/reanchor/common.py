import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from dinfer.qwen3_bd.evaluation import atomic_json, sha256

ROOT = Path(__file__).resolve().parents[2]
PAPER_TASKS = ("niah_single_2", "niah_multikey_1", "niah_multiquery", "niah_multivalue", "qa_1", "vt", "fwe", "cwe")


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_manifest():
    files = []
    for folder in ("src", "vendor", "scripts", "configs"):
        files.extend(p for p in (ROOT / folder).rglob("*") if p.suffix in {".py", ".yaml", ".json", ".sh"})
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)}


def training_source_manifest():
    files = list((ROOT / "src/reanchor/training").glob("*.py"))
    files += list((ROOT / "vendor/veomni").rglob("*.py"))
    files += [ROOT / "src/reanchor/train.py", ROOT / "vendor/dinfer/dinfer/qwen3_bd/contract.py"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)}


def inference_source_manifest():
    files = list((ROOT / "vendor/dinfer").rglob("*.py"))
    files += [ROOT / "scripts/internal/benchmark_dataset_qwen3_bd.py"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)}


def verify_files(root, files):
    for name, expected in files.items():
        if sha256(Path(root) / name) != expected:
            raise ValueError(f"Artifact changed: {Path(root) / name}")


@contextmanager
def lock(path):
    """One execution owner per run; a crashed process releases the kernel lock."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process owns {path}") from exc
        yield


def generation_budget(task):
    return 192 if task == "cwe" else (160 if task.startswith("niah_") else 64)


def command(module, *args):
    return [sys.executable, "-m", module, *map(str, args)]

