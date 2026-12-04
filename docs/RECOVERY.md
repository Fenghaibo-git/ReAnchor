# Stage validation and recovery

Reenter a completed run with the same command. Matching data/implementation
hashes allow completed training and inference to be reused. A changed protocol
requires a new run name; do not edit stored configs or success markers.

## Training

Each DCP includes model/optimizer metadata, rank-specific RNG/scheduler/data
cursor state, the frozen training contract and a hash of the continuous metric
prefix. The loader checks these before training resumes. `watchdog_state.json`
distinguishes a live owner with progress, a live owner without recent progress,
an exited owner with a verified checkpoint and an exited owner without one.
It does not restart training automatically.

If a training attempt exits, inspect its log and watchdog state. Resume an
explicit safe checkpoint with the **same run name and condition**:

```bash
bash scripts/train.sh --profile paper --conditions bd \
  --run-name qwen3-paper-seed42 \
  --resume-from "$REANCHOR_STORAGE/ckpts/qwen3-paper-seed42/training/bd/attempt_0/checkpoints/global_step_1250"
```

Repeat any custom `--model`, `--compiled-data`, `--ruler-raw` and `--gpus`
arguments from the original command. Recovery creates `attempt_1`, then
`attempt_2`, etc. It copies only the verified metric prefix, preserves the old
attempt and uses the same W&B identity with `resume="must"`. W&B retains
abandoned attempts; use `optimizer_step` and `recovery_attempt` to interpret
replayed steps. The final successful attempt's local metrics are authoritative.

If there is no safe checkpoint, preserve the failed attempt and start a new run
name from initialization. An incomplete checkpoint or partial metric log is
never treated as a recovery point. Kernel-level floating point ordering can
cause differences on resumed FlexAttention updates; exact bitwise equality
across different hardware/runtime versions is not promised.

## Evaluation

Each task has separate `inference_success.json` and `scoring_success.json`.
Completed inference is reused only when checkpoint, input, runtime and artifact
hashes agree. An incomplete case is moved intact to `recovery/attempt_*` before
retry. Complete predictions survive scoring and summary failures. A completed
case with changed dependencies fails rather than being silently overwritten.

Training success does not depend on evaluation success. Rerun
`scripts/reproduce.sh --stage evaluate` with the same profile/run/assets after
an evaluation failure. The dynamic queue resumes unfinished work. Final
`SUMMARY_SUCCESS.json` binds the training and evaluation capability markers;
PID or tmux-session existence is not accepted as completion evidence.

## Data preparation

`DATA_SUCCESS.json` binds the selected records and derived Parquet files;
`INPUTS_SUCCESS.json` binds every RULER prompt/gold file. Preparation reuses only
matching complete artifacts. An incomplete preparation directory is retained
and causes a clear error. Move that incomplete directory to a recovery location
under the same asset root before rerunning preparation; keep its logs. Never
modify or remove the upstream compiled corpus to recover a failed conversion.
