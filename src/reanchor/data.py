"""Length-filter then uniformly sample the public Qwen3 compiled record pool."""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoConfig, AutoTokenizer

from dinfer.qwen3_bd.evaluation import atomic_json, sha256
from .common import ROOT, digest, read_json, verify_files
from .paths import catalog
from .training.prompt_contract import configure_pretokenized_prompt, validate_supervision_prefix


def verify_selection(output, request):
    """Bind the public paper-profile sample identities, independently of filesystem paths."""
    if (request["count"], request["seed"], request["max_length"]) == (10000, 42, 16384):
        expected = read_json(ROOT / "configs/paper_selection.lock.json")
        if request["source_manifest_sha256"] != expected["source_manifest_sha256"]:
            raise ValueError("The selected source is not the pinned paper-profile corpus")
        if sha256(Path(output) / "selected_records.json") != expected["selected_records_sha256"]:
            raise ValueError("Sample identities/content differ from the published paper-profile selection")


def prepare(source, tokenizer_path, model, output, *, count=10000, seed=42, max_length=16384):
    source, output = Path(source), Path(output)
    manifest_path = source / "compiled_dataset.pkl"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    prompt = configure_pretokenized_prompt(tokenizer, config, "qwen3_step35_thinking")
    request = {"source_manifest_sha256": sha256(manifest_path), "count": count, "seed": seed,
               "max_length": max_length, "prompt_contract": prompt,
               "algorithm": "length_filter_then_numpy_PCG64_permutation_v1"}
    marker = output / "DATA_SUCCESS.json"
    if marker.is_file():
        saved = read_json(marker)
        if saved["request"] != request:
            raise ValueError("Existing sampled data was prepared with a different protocol")
        verify_files(output, saved["files"])
        verify_selection(output, request)
        return output / "train.parquet"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Incomplete data preparation at {output}; preserve before retrying")
    catalog(output, "Uniform sample of public Step-3.5 Qwen3 compiled occurrences. No truncation or deduplication.")
    # Only use the checksum-pinned upstream compiled assets. They contain numpy pickles.
    with manifest_path.open("rb") as stream:
        manifest = pickle.load(stream)
    lengths = np.asarray(manifest["sample_meta"])
    shards = manifest["shards"]
    if lengths.ndim != 1 or len(lengths) != manifest["length"] or sum(x["size"] for x in shards) != len(lengths):
        raise ValueError("Invalid compiled manifest")
    if [x["path"] for x in shards] != [f"shard-{i:05d}" for i in range(len(shards))]:
        raise ValueError("Compiled shards must retain round-robin order")
    indices = []
    index_hashes = {}
    for shard in shards:
        path = source / shard["path"]
        with np.load(path / "index.npz", allow_pickle=False) as index:
            offsets, sizes = index["offsets"].copy(), index["sizes"].copy()
        if len(offsets) != shard["size"] or len(sizes) != len(offsets):
            raise ValueError("Index length differs from manifest")
        if len(offsets) and int(offsets[-1]) + int(sizes[-1]) > (path / "data.bin").stat().st_size:
            raise ValueError("Incomplete compiled data shard")
        indices.append((offsets, sizes))
        index_hashes[shard["path"]] = sha256(path / "index.npz")
    eligible = np.flatnonzero((lengths > 0) & (lengths <= max_length))
    order = np.random.Generator(np.random.PCG64(seed)).permutation(eligible)
    selected = []
    for gid in order:
        shard_id, local_id = int(gid) % len(shards), int(gid) // len(shards)
        offsets, sizes = indices[shard_id]
        with (source / shards[shard_id]["path"] / "data.bin").open("rb") as stream:
            stream.seek(int(offsets[local_id]))
            payload = stream.read(int(sizes[local_id]))
        item = pickle.loads(payload)
        ids, mask = np.asarray(item["tokens"]), np.asarray(item["loss_mask"])
        if ids.ndim != 1 or ids.shape != mask.shape or len(ids) != lengths[gid]:
            raise ValueError(f"Record {gid} shape differs from manifest")
        if not np.isin(mask, [0, 1]).all():
            raise ValueError(f"Non-binary loss mask at {gid}")
        if not mask[1:].any():
            continue
        if ids.min() < 0 or ids.max() >= len(tokenizer) or (ids == tokenizer.mask_token_id).any():
            raise ValueError(f"Invalid token IDs at {gid}")
        validate_supervision_prefix(torch.tensor(ids.astype(np.int64)), torch.tensor(mask.astype(np.int64)), prompt)
        import hashlib
        selected.append({"id": int(gid), "input_ids": ids.astype(np.int64).tolist(),
                         "loss_mask": mask.astype(np.int8).tolist(), "num_tokens": len(ids),
                         "record_sha256": hashlib.sha256(payload).hexdigest()})
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} eligible records; requested {count}")
    schema = pa.schema([("id", pa.int64()), ("input_ids", pa.list_(pa.int64())),
                        ("loss_mask", pa.list_(pa.int8())), ("num_tokens", pa.int64()), ("record_sha256", pa.string())])
    pq.write_table(pa.Table.from_pylist(selected, schema=schema), output / "train.parquet", compression="zstd")
    atomic_json(output / "selected_records.json", [{k: r[k] for k in ("id", "num_tokens", "record_sha256")} for r in selected])
    verify_selection(output, request)
    timing = sorted(selected, key=lambda row: (-row["num_tokens"], row["id"]))[:8]
    pq.write_table(pa.Table.from_pylist(timing, schema=schema), output / "timing.parquet", compression="zstd")
    stats = {"min_tokens": min(r["num_tokens"] for r in selected), "max_tokens": max(r["num_tokens"] for r in selected),
             "mean_tokens": sum(r["num_tokens"] for r in selected) / count,
             "source_occurrences": len(lengths), "length_eligible": len(eligible),
             "unique_payloads": len({r["record_sha256"] for r in selected})}
    atomic_json(marker, {"request": request, "stats": stats, "source_indices": index_hashes,
                        "files": {n: sha256(output / n) for n in ("train.parquet", "timing.parquet", "selected_records.json")}})
    print(f"Prepared {count} records: {stats}", flush=True)
    return output / "train.parquet"
