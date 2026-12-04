"""Portable, external storage for datasets, caches and checkpoints."""
import os
from pathlib import Path


def storage_root():
    default = "/mgData4" if Path("/mgData4").is_dir() else "~/.local/share/reanchor"
    return Path(os.environ.get("REANCHOR_STORAGE", default)).expanduser().resolve()


def catalog(path, description):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    readme = path / "README.md"
    if not readme.exists():
        readme.write_text(f"# {path.name}\n\n{description}\n", encoding="utf-8")
    else:
        readme.read_text(encoding="utf-8")
    return path


def runtime_environment():
    cache = catalog(storage_root() / "datasets/cache/reanchor", "ReAnchor download and compiler cache.")
    for key, suffix in {"HF_HOME": "hf", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg",
                        "WANDB_CACHE_DIR": "wandb", "TRITON_CACHE_DIR": "triton",
                        "TORCHINDUCTOR_CACHE_DIR": "inductor"}.items():
        os.environ.setdefault(key, str(cache / suffix))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("PYTHONHASHSEED", "42")

