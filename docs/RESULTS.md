# Qwen3-1.7B three-seed SFT results

This page reports the completed October 29, 2026 experiment with training
seeds 43, 44 and 45. Standard BD and ReAnchor@0 are separately trained models.
Each uses the same 10,000 SFT records, two epochs and 2,500 optimizer updates.

## Overall results

| Training seed | Standard BD | ReAnchor@0 | Gain (percentage points) |
|---|---:|---:|---:|
| 43 | 63.85 | **71.67** | +7.83 |
| 44 | 64.51 | **71.76** | +7.25 |
| 45 | 64.55 | **71.79** | +7.24 |
| **Mean ± SD** | **64.30 ± 0.40** | **71.74 ± 0.06** | **+7.44 ± 0.34** |

Scores are percentages. Each run's Mean-8 is the direct arithmetic mean of
eight unrounded task scores. Across-run statistics use the three unrounded
Mean-8 values. SD is the sample standard deviation with `ddof=1`; the gain
column uses the three paired ReAnchor-minus-BD differences before rounding.

## Experiment settings

| Setting | Three-seed experiment |
|---|---|
| Initialization | Qwen/Qwen3-1.7B |
| Training conditions | Standard BD; ReAnchor@0 during SFT and inference |
| Training data | Same 10,000 Step-3.5-Flash-SFT records; native lengths 12,288–16,383 tokens |
| Training | Two epochs; 2,500 updates; GB8 / MB1 / DP8 / accumulation 1 |
| Optimizer schedule | Peak LR 1e-5; 75-step warmup; cosine decay |
| Evaluation checkpoint | Final step 2,500 |
| Evaluation set | Same eight RULER tasks × 100 fixed questions; evaluation seed 42 |
| Prompt and decoding | Explicit Qwen3 nonthinking; FP32; greedy; block 32; threshold 0.95 |
| Generation | At most 1,024 new tokens on every task; natural EOS stopping |
| Context | 16K input; up to 17,344 tokens after adding output and block alignment |
| Coverage | Six models × eight tasks × 100 questions = 4,800 predictions |

The reported cohort preserves the original checkpoints: seed 43 used SDPA
for the first epoch and FlexAttention after checkpoint migration; seeds 44
and 45 used FlexAttention throughout. The SD therefore describes these three
completed runs, rather than isolating training-seed variation under an
identical kernel history. Later all-Flex seed-43 retraining is a separate
experiment and is not substituted into this cohort.

The repository's `paper` example uses a uniform sample from all records up
to 16K and task-specific generation budgets of 64/160/192 tokens. This
three-seed table uses the long-record subset and the 1,024-token cap specified
above. The two configurations are recorded separately.

## Recorded results and provenance

[The machine-readable results](results/qwen3_1_7b_sft_three_seeds.json)
include all 48 unrounded task scores, per-seed means, sample standard
deviations, evaluated-checkpoint file hashes, input hashes and source
completion-marker hashes. Publication of this table verified the completed
cohort's artifact hashes and recomputed all six Mean-8 values from the
individual task summaries.

Source experiment identifier:
`qwen3_1_7b_bd_reanchor_seed43_44_45_original_ruler16k_gen1024_20261028`.
Its `RULER16K_ALL_PASSED.json` and `ANALYSIS_PASSED.json` record successful
completion of all 48 cases and 4,800 predictions.
