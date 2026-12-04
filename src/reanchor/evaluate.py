"""One independent task per GPU, with separate inference and scoring markers."""
import argparse
from contextlib import ExitStack
import concurrent.futures
import os
import queue
import subprocess
import sys
from pathlib import Path

from dinfer.qwen3_bd.evaluation import (atomic_json, is_authorized_run_path, load_json_objects,
                                      load_records, preserve_incomplete, score_ruler, sha256)
from .common import ROOT, PAPER_TASKS, digest, generation_budget, lock, read_json, inference_source_manifest, verify_files
from .paths import catalog, runtime_environment


def inference_valid(case, request):
    if not (case / "inference_success.json").exists(): return False
    if read_json(case / "request.json") != request:
        raise ValueError(f"Completed case has different dependencies: {case}; use a new evaluation directory")
    marker = read_json(case / "inference_success.json")
    if marker["prediction_sha256"] != sha256(case / "predictions.jsonl") or marker["config_sha256"] != sha256(case / "resolved_config.json"):
        raise ValueError(f"Completed inference artifacts were modified: {case}")
    if marker["dataset_sha256"] != request["dataset_sha256"]:
        raise ValueError("Inference marker refers to a different dataset")
    return True


def run_case(task, model, inputs, output, gpu, checkpoint_hash, implementation_hash):
    data = inputs / f"RULER_{task}.json"
    case = output / task
    request = {"dataset_sha256": sha256(data), "model_sha256": checkpoint_hash,
               "implementation_sha256": implementation_hash, "subtask": task,
               "dtype": "float32", "threshold": 0.95, "seed": 42,
               "generation_budget": generation_budget(task), "cache": "prefix"}
    with lock(output / ".locks" / f"{task}.lock"):
        if not inference_valid(case, request):
            preserve_incomplete(case)
            case.mkdir(parents=True)
            atomic_json(case / "request.json", request)
            env = os.environ.copy()
            if gpu != "cpu": env["CUDA_VISIBLE_DEVICES"] = gpu
            cmd = [sys.executable, str(ROOT / "scripts/internal/benchmark_dataset_qwen3_bd.py"),
                   "--model_name", str(model), "--dataset", str(data), "--output_dir", str(case),
                   "--gpu", "cpu" if gpu == "cpu" else "0", "--gen_len", str(generation_budget(task))]
            print(f"GPU {gpu}: {output.name}/{task}", flush=True)
            with (case / "inference.log").open("x") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not inference_valid(case, request): raise RuntimeError(f"Missing inference success: {case}")
        # Never restart complete inference because scoring or aggregation failed.
        rows = load_records(data, require_gold=True)
        predictions = load_json_objects(case / "predictions.jsonl")
        result = score_ruler(rows, predictions, task)
        atomic_json(case / "score.json", result)
        atomic_json(case / "scoring_success.json", {"input_sha256": sha256(data),
                    "prediction_sha256": sha256(case / "predictions.jsonl"), "score_sha256": sha256(case / "score.json"),
                    "request_sha256": digest(request)})
        return result


def prepare_case_group(model, inputs, output):
    model, inputs, output = Path(model).resolve(), Path(inputs).resolve(), Path(output).resolve()
    if not is_authorized_run_path(output): raise ValueError("Output must be below REANCHOR_STORAGE/ckpts")
    catalog(output, "ReAnchor RULER inference, scoring, per-question outputs and direct unrounded Mean-8.")
    input_marker = read_json(inputs / "INPUTS_SUCCESS.json")
    if input_marker["request"]["tasks"] != list(PAPER_TASKS): raise ValueError("Expected the paper's exact eight tasks")
    verify_files(inputs, input_marker["files"])
    files = {p.name: sha256(p) for p in sorted(model.iterdir()) if p.suffix in {".safetensors", ".json", ".jinja", ".txt"}}
    if not any(name.endswith(".safetensors") for name in files): raise ValueError("Missing exported model weights")
    return model, inputs, output, files


def summarize(inputs, output, files, implementation_hash):
    results = [read_json(output / task / "score.json") for task in PAPER_TASKS]
    mean = sum(r["avg_score"] for r in results) / len(PAPER_TASKS)
    summary = {"tasks": list(PAPER_TASKS), "results": results, "mean_8": mean,
               "model_files": files, "input_manifest_sha256": sha256(inputs / "INPUTS_SUCCESS.json"),
               "implementation_sha256": implementation_hash}
    atomic_json(output / "summary.json", summary)
    text = "# RULER results\n\n| Task | Questions | Score (%) |\n|---|---:|---:|\n"
    text += "".join(f"| {r['subtask']} | {r['num_questions']} | {r['avg_score']:.4f} |\n" for r in results)
    text += f"\nDirect Mean-8 (unrounded task scores): **{mean:.4f}**.\n"
    (output / "RESULTS.md").write_text(text)
    atomic_json(output / "EVALUATION_SUCCESS.json", {"summary_sha256": sha256(output / "summary.json"),
                "dependencies": {task: sha256(output / task / "scoring_success.json") for task in PAPER_TASKS}})
    return summary


def evaluate_many(checkpoints, inputs, output, *, gpus=("0",)):
    """Conditions determine queue priority; workers have no condition-wide barrier."""
    if not gpus or len(set(gpus)) != len(gpus): raise ValueError("GPU workers must be nonempty and unique")
    groups = {name: prepare_case_group(model, inputs, Path(output) / name) for name, model in checkpoints.items()}
    implementation_hash = digest(inference_source_manifest())
    jobs = queue.Queue()
    for name in groups:
        for task in PAPER_TASKS: jobs.put((name, task))
    def worker(gpu):
        while True:
            try: name, task = jobs.get_nowait()
            except queue.Empty: return
            model, inputs_path, destination, files = groups[name]
            run_case(task, model, inputs_path, destination, gpu, digest(files), implementation_hash)
    with ExitStack() as stack:
        for _, _, destination, _ in groups.values(): stack.enter_context(lock(destination / ".owner.lock"))
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = [pool.submit(worker, gpu) for gpu in gpus]
            for future in futures: future.result()
        return {name: summarize(inp, dest, files, implementation_hash) for name, (_, inp, dest, files) in groups.items()}


def evaluate(model, inputs, output, *, gpus=("0",)):
    output = Path(output).resolve()
    return evaluate_many({output.name: model}, inputs, output.parent, gpus=gpus)[output.name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", default="0", help="Comma-separated idle GPU IDs, or cpu")
    args = parser.parse_args()
    runtime_environment()
    result = evaluate(args.model, args.inputs, args.output, gpus=tuple(args.gpus.split(",")))
    print(f"Mean-8: {result['mean_8']:.4f}")


if __name__ == "__main__": main()
