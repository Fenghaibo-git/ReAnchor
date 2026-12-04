"""Download immutable upstream assets; never copy local model payloads."""
import json
import shutil
import urllib.request
from pathlib import Path

from dinfer.qwen3_bd.evaluation import atomic_json, sha256
from .common import ROOT, read_json, verify_files
from .paths import catalog, storage_root


def snapshot(kind, spec, destination, patterns):
    from huggingface_hub import snapshot_download
    catalog(destination, f"Upstream {spec['repo_id']} at immutable revision {spec['revision']}.")
    snapshot_download(repo_id=spec["repo_id"], repo_type=kind, revision=spec["revision"],
                      local_dir=destination, allow_patterns=patterns, max_workers=4)
    files = {str(p.relative_to(destination)): sha256(p) for p in sorted(destination.rglob("*"))
             if p.is_file() and ".cache" not in p.parts and p.name != "DOWNLOAD_SUCCESS.json"}
    atomic_json(destination / "DOWNLOAD_SUCCESS.json", {"upstream": spec, "files": files})


def download(model=None, compiled=None, raw=None):
    specs = read_json(ROOT / "configs/assets.lock.json")
    storage = storage_root()
    model = Path(model) if model else storage / "models/Qwen3-1.7B"
    compiled = Path(compiled) if compiled else storage / "datasets/raw/Step-3.5-Flash-SFT/compiled/qwen3/general"
    raw = Path(raw) if raw else storage / "datasets/raw/ruler"
    if not (model / "config.json").is_file():
        snapshot("model", specs["model"], model, ["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE", "README.md"])
    if "files" in specs["model"]:
        verify_files(model, specs["model"]["files"])
    if not (compiled / "compiled_dataset.pkl").is_file():
        snapshot("dataset", specs["sft"], compiled.parents[2],
                 ["compiled/qwen3/general/**", "tokenizers/qwen3/**", "README.md", "LICENSE*"])
    if sha256(compiled / "compiled_dataset.pkl") != specs["sft"]["manifest_sha256"]:
        raise ValueError("Compiled SFT manifest differs from the pinned release")
    catalog(raw, "Upstream RULER sources. File identities and download URLs: configs/assets.lock.json.")
    for name, spec in specs["ruler"].items():
        path = raw / name
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".partial")
            with urllib.request.urlopen(spec["url"], timeout=120) as source, partial.open("wb") as out:
                shutil.copyfileobj(source, out)
            if sha256(partial) != spec["sha256"]:
                raise ValueError(f"Downloaded source checksum mismatch: {name}")
            partial.replace(path)
        if sha256(path) != spec["sha256"]:
            raise ValueError(f"RULER source checksum mismatch: {path}")
    return model.resolve(), compiled.resolve(), raw.resolve()


def prepare_tokenizer(model, output):
    from transformers import AutoConfig, AutoTokenizer
    from .training.prompt_contract import configure_pretokenized_prompt
    output = Path(output)
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tokenizer.add_special_tokens({"mask_token": "<|mask|>"})
    if tokenizer.mask_token_id != 151669 or len(tokenizer) > config.vocab_size:
        raise ValueError("Qwen3 mask token must use existing embedding row 151669; refusing to resize weights")
    contract = configure_pretokenized_prompt(tokenizer, config, "qwen3_step35_thinking")
    expected = {"model": str(Path(model).resolve()), "base_config_sha256": sha256(Path(model) / "config.json"),
                "prompt_contract": contract}
    marker = output / "TOKENIZER_SUCCESS.json"
    if marker.is_file():
        saved = read_json(marker)
        if saved["request"] != expected:
            raise ValueError("Existing tokenizer has different source/semantics")
        verify_files(output, saved["files"])
        return output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Incomplete tokenizer directory: {output}; preserve it and use a new path")
    catalog(output, "Derived Qwen3 tokenizer only. No pretrained weight copy; mask token uses reserved row 151669.")
    tokenizer.save_pretrained(output)
    files = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    atomic_json(marker, {"request": expected, "files": files})
    return output
