"""Freeze exactly the paper's eight RULER task families using public generators."""
import concurrent.futures
from pathlib import Path

from transformers import AutoTokenizer

from dinfer.qwen3_bd.evaluation import atomic_json, sha256
from .common import PAPER_TASKS, generation_budget, read_json, verify_files
from .paths import catalog


def build_task(task, tokenizer_path, raw, output, count, length, seed):
    from .ruler.ruler_niah import RulerNiahDataset
    from .ruler.ruler_qa import RulerQaDataset
    from .ruler.ruler_vt import RulerVtDataset
    from .ruler.ruler_fwe import RulerFweDataset
    from .ruler.ruler_cwe import RulerCweDataset
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    options = {"max_seq_length": length - 32, "tokens_to_generate": generation_budget(task),
               "tokenizer_model": str(tokenizer_path), "num_samples": count, "random_seed": seed}
    if task.startswith("niah_"):
        loader = RulerNiahDataset.load
        options.update(base_path=str(raw), file_path="PaulGrahamEssays.jsonl", type_haystack="essay",
                       type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=1, num_needle_q=1)
        if task == "niah_multikey_1": options["num_needle_k"] = 4
        if task == "niah_multiquery": options["num_needle_q"] = 4
        if task == "niah_multivalue": options["num_needle_v"] = 4
    elif task == "qa_1":
        loader = RulerQaDataset.load
        options.update(path=str(Path(raw) / "dev-v2.0.json"), dataset="squad")
    else:
        loader = {"vt": RulerVtDataset.load, "fwe": RulerFweDataset.load, "cwe": RulerCweDataset.load}[task]
    attempts = []
    for _ in range(8):
        rows = []
        for index, example in enumerate(loader(**options)):
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": example["prompt"]}],
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            gold = example["answer"]
            rows.append({"id": index, "prompt": prompt, "input_tokens": len(ids),
                         "gold": [gold] if isinstance(gold, str) else gold})
        if len(rows) != count: raise ValueError(f"Incorrect row count for {task}")
        maximum = max((r["input_tokens"] + generation_budget(task) + 31) // 32 * 32 for r in rows)
        attempts.append({"generator_budget": options["max_seq_length"], "max_aligned_total": maximum})
        if maximum <= length: break
        options["max_seq_length"] -= maximum - length + 64
    else:
        raise ValueError(f"Cannot fit {task} without truncation: {attempts}")
    path = Path(output) / f"RULER_{task}.json"
    atomic_json(path, {"subtask": task, "generator_kwargs": options, "budget_attempts": attempts, "details": rows})
    print(f"Prepared {task}: {count} questions, max aligned length {maximum}", flush=True)
    return path.name, sha256(path)


def prepare(tokenizer_path, raw, output, *, count=100, length=16384, seed=42, workers=4):
    output = Path(output)
    generator_root = Path(__file__).parent / "ruler"
    request = {"count": count, "length": length, "seed": seed, "tasks": list(PAPER_TASKS),
               "prompt_mode": "native_qwen3_explicit_nonthinking", "tokenizer_sha256": sha256(Path(tokenizer_path) / "tokenizer.json"),
               "template_files": {p.name: sha256(p) for p in Path(tokenizer_path).iterdir() if p.suffix in {".jinja", ".json"}},
               "source_files": {n: sha256(Path(raw) / n) for n in ("PaulGrahamEssays.jsonl", "dev-v2.0.json")},
               "generator_files": {p.name: sha256(p) for p in generator_root.glob("*.py")},
               "preparer_sha256": sha256(__file__)}
    marker = output / "INPUTS_SUCCESS.json"
    if marker.is_file():
        saved = read_json(marker)
        if saved["request"] != request: raise ValueError("Frozen RULER input protocol differs")
        verify_files(output, saved["files"])
        return output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Incomplete RULER preparation at {output}; preserve it before retry")
    catalog(output, "Frozen eight-task RULER inputs. Complete prompts; no truncation or answer-dependent filtering.")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(build_task, task, tokenizer_path, raw, output, count, length, seed) for task in PAPER_TASKS]
        files = dict(f.result() for f in futures)
    atomic_json(marker, {"request": request, "files": files})
    return output

