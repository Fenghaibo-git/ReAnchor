#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_env.sh"
cd "$REANCHOR_REPO"
exec "$REANCHOR_PYTHON" -m pytest tests "$@"

