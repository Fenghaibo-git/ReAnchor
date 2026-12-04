# Release validation

Validation date: **2026-12-04**. Hardware: one Linux host with eight NVIDIA
A100-SXM4 80 GB GPUs. Python 3.10, PyTorch 2.12.1+cu126, Transformers 5.9.0.
The checks below validate this release's executable procedure. They are not
a rerun of the paper's complete training or a new quality comparison.

## Completed checks

| Check | Result |
|---|---|
| CPU and CUDA regression suite | 78 passed, no skipped tests; 16 upstream deprecation warnings |
| Real Qwen3-1.7B training | BD, ReAnchor@0 and ReAnchor@4; each completed two optimizer updates on eight GPUs |
| Checkpoint/export audits | DCP model/optimizer metadata, extra state, metric continuity, training contract and final HF files passed |
| Long-context execution | BD completed two updates using the eight longest records from the formal 10,000-record subset, with a 16,384-token cap |
| DCP recovery | Restored BD step 1 into a separate attempt and completed step 2; original attempt retained |
| End-to-end evaluation | All three smoke checkpoints completed eight tasks × two questions; 48 predictions scored with exact ID/prompt checks |
| Formal data preparation | 10,000 SFT records and eight × 100 RULER questions prepared and hash-checked |
| Completed-inference reuse | All 24 prediction files retained identical bytes and modification times on reentry |
| Portable source archive | Extracted elsewhere; local runtime imports verified; 69 tests passed and 9 skipped without CUDA access or model assets |
| Formal config preflight | Parsed two epochs × 1,250 updates with online W&B and periodic DCP requirements enforced |

Regression tests cover BD/ReAnchor visibility, both training views, anchor
positions 0/4, prefix-cache parity, corruption and supervision masks, loss
reduction, prompt/checkpoint contracts, checkpoint corruption detection,
strict scoring and completed-artifact reuse.

The smoke profile uses a 512-token training cap and 2K evaluation budget.
All three smoke Mean-8 values were **0.0**. Two optimizer updates at the start
of a 75-step warmup are a functional check, not a trained-model evaluation;
these scores are retained honestly and are not evidence for method quality.

## Data identity

The pinned compiled corpus contains 1,819,536 occurrences, of which 1,561,989
have lengths in 1–16,384. The selected 10,000 have lengths 55–16,381, mean
4,193.1894, and 9,957 unique serialized payloads. Repeated source occurrences
are retained. `configs/paper_selection.lock.json` fixes the selected-record
manifest hash, and preparation refuses a different selection or payload.

All 10,000 selected IDs matched an existing uniform seed-42 subset in the
author's records. This supports the sampling implementation; it does not
recover the missing original checkpoint-to-table mapping. The formal RULER
inputs include 800 complete questions within the 16K context budget.

## Recovery and timing

The resumed run produced the same per-step loss and eligible-token counts as
the uninterrupted two-step run. Final HF weights were **not bitwise equal**:
16,227 of 2,031,739,904 exported tensor elements differed, maximum absolute
difference 2.3842e-7, relative L2 difference 5.5711e-9. All values were finite.
This validates the tested recovery path without claiming bitwise determinism.

The longest-record BD qualification measured a maximum optimizer-step time of
26.263 seconds, including compilation. With the release's 1,250-step DCP
interval, that gives a conservative recomputation window of approximately
9.12 hours. The launcher measures and records this separately for each full
run before training. This measurement is not a steady-state throughput claim.

## Dependency validation

The existing test environment contained `fsspec==2026.6.0`, outside the range
declared by Datasets 5.0.0. The release pins `fsspec==2026.4.0`. That version
was installed into an isolated overlay without modifying the author's
environment. With the overlay, all 78 CPU/CUDA tests passed again, and Datasets
loaded the complete 10,000-record Parquet training set successfully.

The real-weight training/evaluation checks above used the original environment;
the dependency correction was checked with the full regression suite and data
loading. A full training run in a newly installed environment has not been
performed. Installation resolution and portable source-package checks are
recorded in `release_validation.json` alongside artifact hashes.

The initial root-pinned specification resolved successfully from the public
package indexes. The final lock adds exact transitive pins from the tested
environment: all 110 locked versions match that environment with the fsspec
overlay, and pip's final dependency dry-run passed. A second clean-resolution
attempt using direct wheel URLs was stopped during large wheel downloads;
this is not claimed as a completed fresh installation.

## Not established by these checks

- Complete 2,500-step training, final 800-question inference, or the historical
  paper scores.
- Online W&B creation/resume in the short validation runs. The paper launcher
  requires online credentials and performs an authenticated preflight; short
  checks intentionally disabled W&B.
- 16K real-weight qualification for ReAnchor@0/@4 in this validation session.
  The one-command paper workflow runs the qualification for each requested
  condition before its formal training.
- Multi-seed stability, cross-hardware bitwise identity, NPU execution or other
  Qwen model sizes.

Full-run success is emitted only after the corresponding training, checkpoint
audit, inference, scoring and summary stages actually complete.
