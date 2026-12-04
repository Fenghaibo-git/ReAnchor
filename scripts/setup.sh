#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_env.sh"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$("$REANCHOR_PYTHON" -c 'from reanchor.paths import catalog, storage_root; print(catalog(storage_root() / "datasets/cache/reanchor/pip", "ReAnchor package download cache."))')}"
"$REANCHOR_PYTHON" -m pip install -r "$REANCHOR_REPO/requirements.lock"
"$REANCHOR_PYTHON" -m reanchor.pipeline --stage doctor
