# ReAnchor

Code for **Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor** (AAAI 2027).

[中文说明](README.zh-CN.md) · [Protocol and provenance](docs/PROTOCOL.md) · [Recovery](docs/RECOVERY.md) · [Validation](docs/VALIDATION.md)

This release provides a complete Qwen3-1.7B example: prepare public SFT data,
train standard block diffusion (BD), ReAnchor@0 and ReAnchor@4, export model
weights, and evaluate the same eight RULER tasks. ReAnchor changes one query
row to self-only attention; other query rows and the visible anchor column
are preserved. Training applies the change to both views of `[noisy, clean]`.

## Results

**Qwen3-1.7B, three-seed SFT experiment.** Standard BD and ReAnchor@0 were
trained separately for 2,500 updates on the same 10,000 long-context records
(12K–16K). Evaluation uses eight RULER-16K tasks with 100 questions per task
and a maximum of 1,024 new tokens. Higher Mean-8 is better.

| Training seed | Standard BD | ReAnchor@0 | Gain (percentage points) |
|---|---:|---:|---:|
| 43 | 61.18 | **71.70** | +10.52 |
| 44 | 64.52 | **71.77** | +7.25 |
| 45 | 64.55 | **71.79** | +7.24 |
| **Mean ± SD** | **63.42 ± 1.94** | **71.75 ± 0.05** | **+8.34 ± 1.89** |

Mean-8 averages eight task percentages. Cross-run statistics use full-precision
scores; SD is the sample standard deviation across the three runs. These results are
from the experiment completed on November 1, 2026. Per-task scores,
checkpoint identities and settings are in [Results and protocol](docs/RESULTS.md).
The one-command `paper` profile below uses the paper's uniform ≤16K data
selection; its configuration is documented in [PROTOCOL.md](docs/PROTOCOL.md).

## Install

Use Linux, Python 3.10, a CUDA 12.6 compatible NVIDIA driver, and a C/C++ compiler
for PyTorch/Triton. The paper profile uses **one node with eight GPUs**. The
release validation uses eight A100 80 GB GPUs. Training uses FSDP2, BF16 and
FlexAttention; inference uses one GPU per task, FP32 and prefix caching.
FlashAttention, SGLang and vLLM are not required.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
bash scripts/setup.sh
```

The tested dependencies are pinned in `requirements.lock`; `requirements.txt`
lists the main dependencies. A source snapshot of the required VeOmni and
dInfer runtime is included under `vendor/`. No private checkout is required.

## One-command reproduction

Choose an **external** asset directory. Model weights, datasets, caches and
training outputs are excluded from the Git repository.

```bash
export REANCHOR_STORAGE=/path/to/reanchor-assets
export WANDB_ENTITY=your-wandb-entity
export WANDB_PROJECT=reanchor
wandb login

bash scripts/reproduce.sh --profile paper --run-name qwen3-paper-seed42
```

The command downloads the pinned upstream assets if needed, uniformly selects
10,000 complete records of at most 16,384 tokens, generates RULER inputs,
qualifies the training path on the eight longest selected records, then trains
and evaluates all three conditions. Training is sequential because each
condition uses all eight GPUs. Evaluation shares a dynamic queue across
conditions and tasks; a free GPU immediately takes the next ready case.

The public Qwen3 compiled SFT source is about **93 GiB**, in addition to model,
runtime and checkpoint storage. Reserve substantial space for DCP model and
optimizer states; allow approximately **400 GiB** for the source data and the
complete three-condition workflow. Downloads use immutable revisions and
checksums from `configs/assets.lock.json`. Upstream datasets and models retain
their own licenses; see [NOTICE](NOTICE).

To run only standard BD:

```bash
bash scripts/reproduce.sh --profile paper --conditions bd --run-name qwen3-bd-seed42
```

To reuse existing assets without copying model or dataset payloads:

```bash
bash scripts/reproduce.sh --profile paper \
  --model /path/to/Qwen3-1.7B \
  --compiled-data /path/to/Step-3.5-Flash-SFT/compiled/qwen3/general \
  --ruler-raw /path/to/ruler \
  --run-name qwen3-paper-seed42
```

`--compiled-data` must contain the complete public manifest and all 140 shard
groups. It is not a preselected Router training pool. The stored token IDs and
assistant supervision masks are preserved; no lower length cutoff, additional
truncation, deduplication or reasoning-text removal is applied.

## Check the pipeline first

```bash
bash scripts/reproduce.sh --dry-run
bash scripts/test.sh -q
bash scripts/reproduce.sh --profile smoke --run-name qwen3-smoke
```

The smoke profile uses the real Qwen3-1.7B weights, eight sampled records of at
most 512 tokens, two optimizer updates per condition, and two questions for
each of eight RULER tasks at a 2K context budget. It tests training, DCP/HF
exports, inference, scoring and summary. **Its scores are not paper results.**
It reuses the same public compiled source, so the first download is still large.
Online W&B is mandatory for the paper profile and disabled for these short
checks. Use `--gpus 0,1` with the smoke profile to check a smaller GPU allocation;
the global batch remains eight and accumulation changes explicitly.

## Separate stages

Keep the same profile, run name and asset arguments across stages:

```bash
bash scripts/reproduce.sh --stage download
bash scripts/reproduce.sh --stage prepare
bash scripts/reproduce.sh --stage qualify
bash scripts/train.sh --run-name qwen3-paper-seed42
bash scripts/reproduce.sh --stage evaluate --run-name qwen3-paper-seed42
```

To evaluate an explicit exported checkpoint independently:

```bash
bash scripts/evaluate.sh \
  --model "$REANCHOR_STORAGE/ckpts/qwen3-paper-seed42/training/bd/attempt_0/checkpoints/global_step_2500/hf_ckpt" \
  --inputs "$REANCHOR_STORAGE/datasets/processed/reanchor-paper-seed42/ruler" \
  --output "$REANCHOR_STORAGE/ckpts/my-bd-evaluation" \
  --gpus 0,1,2,3,4,5,6,7
```

Finished inference is validated and reused. Missing/duplicate sample IDs,
changed prompts and altered artifacts are errors, not silently omitted rows.
Scoring failures rerun scoring; they do not restart training or complete
inference. See [RECOVERY.md](docs/RECOVERY.md) for explicit DCP resume.

## Outputs

```text
$REANCHOR_STORAGE/
  models/                              # pretrained weights and tokenizer derivative
  datasets/raw/                        # upstream downloads
  datasets/processed/reanchor-paper-seed42/
    sft/                               # train.parquet, selected IDs/hashes, DATA_SUCCESS.json
    ruler/                             # eight complete prompt/gold files, INPUTS_SUCCESS.json
  datasets/cache/reanchor/              # library/download/compiler caches
  ckpts/<run-name>/
    qualification/<condition>/         # real-weight timing and checkpoint audit
    training/<condition>/attempt_0/     # config, logs, metrics, DCP and HF export
    evaluation/<condition>/<task>/      # predictions, config and separate inference/scoring markers
    evaluation/<condition>/RESULTS.md   # per-task scores and unrounded Mean-8
    summary.json                       # one Mean-8 per trained condition
    SUMMARY_SUCCESS.json               # hashes binding all completed stages
```

## Recipe

| Item | Paper profile in this release |
|---|---|
| Initialization | `Qwen/Qwen3-1.7B`, pinned revision; full model SFT |
| Data | 10,000 uniformly sampled eligible compiled records; seed 42; max 16K |
| Training | 2 epochs, 2,500 updates; GB8 / MB1 / DP8 / accumulation 1 |
| Optimizer | Fused AdamW, LR 1e-5, betas (0.9, 0.999), WD 0.1, clip 1 |
| Schedule | 75 warmup updates, cosine to update 2,500; release floor 1e-7 |
| Denoising | Block 32; one probability per document in [0.3, 0.8]; assistant tokens only |
| Objective | Same-position masked-token CE; global masked-token mean |
| Conditions | BD, ReAnchor@0, ReAnchor@4; matched data, ordering and corruption |
| Checkpoints | Resumable DCP at 1,250 and 2,500; final HF export |
| Evaluation | Greedy threshold 0.95; seed 42; explicit nonthinking prompt; FP32 |
| Aggregation | Direct arithmetic mean of eight **unrounded** task scores |

The recipe is materialized from `configs/train.base.yaml`. Actual parsed
configs, the selected-record manifest, model/data hashes, optimizer settings
and per-step metrics are saved with each run. The template is not a standalone
launch config; the one-command entry point resolves its paths and freezes its
training contract before `torchrun`.

## Code map

- `src/reanchor/training/`: masks, corruption, loss, FSDP2 training and DCP audits.
- `vendor/dinfer/dinfer/qwen3_bd/`: checkpoint contract and native Qwen3 inference.
- `src/reanchor/data.py`: deterministic uniform sampling of compiled records.
- `src/reanchor/ruler/`: vendored OpenCompass RULER generators.
- `src/reanchor/evaluate.py`: dynamic task queue, strict scoring and aggregation.
- `src/reanchor/pipeline.py`: one-command orchestration and stage dependencies.
- `tests/`: visibility, cache parity, noising, supervision, recovery and evaluation regressions.

## Acknowledgments

We thank the following projects for their code and methods:

| Project | Role in ReAnchor |
|---|---|
| [dFactory](https://github.com/inclusionAI/dFactory) | Block-diffusion training reference, including the `[noisy, clean]` two-view attention layout. |
| [dInfer](https://github.com/inclusionAI/dInfer) | Inference framework behind our Qwen3 block-diffusion integration, packaged in `vendor/dinfer`. |
| [VeOmni](https://github.com/ByteDance-Seed/VeOmni) | Distributed training runtime and checkpoint management, packaged in `vendor/veomni`. |
| [Transformers](https://github.com/huggingface/transformers) | Qwen3 model implementation, tokenizer and model loading. |
| [PyTorch](https://github.com/pytorch/pytorch) | FSDP2, FlexAttention, SDPA and distributed checkpointing. |
| [OpenCompass](https://github.com/open-compass/opencompass) | RULER task generators adapted in `src/reanchor/ruler`. |
| [RULER](https://github.com/NVIDIA/RULER) | Original long-context evaluation benchmark. |

The example uses [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) model
weights and [Step-3.5-Flash-SFT](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT)
training data. We thank their authors for making these resources available.

Code is licensed under Apache-2.0. Original copyright notices and third-party
licenses are retained; see [NOTICE](NOTICE).
[VENDORED_SOURCES.json](VENDORED_SOURCES.json) records imported source hashes;
release changes are described in [PROTOCOL.md](docs/PROTOCOL.md).
