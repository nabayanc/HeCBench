#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT_DIR/setup_backends_zenith.sh"
sanitize_host_include_env

exec "$ROOT_DIR/run_smoke_matrix.py" "$@"
