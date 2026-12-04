#!/usr/bin/env bash
# Source this file; paths are resolved from the checkout, never from the caller.
REANCHOR_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$REANCHOR_REPO/src:$REANCHOR_REPO/vendor/veomni:$REANCHOR_REPO/vendor/dinfer${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONHASHSEED=42
if [[ -x "$REANCHOR_REPO/.venv/bin/python" ]]; then
  REANCHOR_PYTHON="${REANCHOR_PYTHON:-$REANCHOR_REPO/.venv/bin/python}"
else
  REANCHOR_PYTHON="${REANCHOR_PYTHON:-python}"
fi

