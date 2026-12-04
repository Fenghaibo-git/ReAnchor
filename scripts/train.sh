#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_env.sh"
exec "$REANCHOR_PYTHON" -m reanchor.pipeline --stage train "$@"

