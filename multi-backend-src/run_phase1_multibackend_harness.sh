#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_ID_PREFIX="${RUN_ID_PREFIX:-$(date +%Y%m%d_%H%M%S)_phase1}"

source "$ROOT_DIR/setup_backends_zenith.sh"
sanitize_host_include_env

cd "$ROOT_DIR"

compile_id="${RUN_ID_PREFIX}_compile"
smoke_id="${RUN_ID_PREFIX}_smoke"

RUN_ID="$compile_id" \
BUILD_VARIANTS="${BUILD_VARIANTS:-cuda hip unisycl unisycl_iris cuda_hip_manual dpcpp_manual adaptivecpp_manual}" \
./compile_baselines.sh || true

python3 run_smoke_matrix.py \
  --compile-results "results/$compile_id/compile_results.csv" \
  --run-id "$smoke_id" \
  --variants "${SMOKE_VARIANTS:-cuda hip unisycl unisycl_iris cuda_hip_manual dpcpp_manual adaptivecpp_manual}" \
  --profiles "${SMOKE_PROFILES:-smoke}" \
  --timeout "${SMOKE_TIMEOUT:-300}" || true

python3 analyze_multibackend_equivalence.py \
  --runtime-results "results/$smoke_id/runtime_results.csv" \
  --out "results/$smoke_id/equivalence_ledger.csv"

python3 phase1_readiness_report.py \
  --compile-results "results/$compile_id/compile_results.csv" \
  --runtime-results "results/$smoke_id/runtime_results.csv" \
  --equivalence-ledger "results/$smoke_id/equivalence_ledger.csv" \
  --out "results/$smoke_id/phase1_readiness.csv" || true

printf 'Phase 1 artifacts:\n'
printf '  compile:   %s\n' "$ROOT_DIR/results/$compile_id/compile_results.csv"
printf '  runtime:   %s\n' "$ROOT_DIR/results/$smoke_id/runtime_results.csv"
printf '  ledger:    %s\n' "$ROOT_DIR/results/$smoke_id/equivalence_ledger.csv"
printf '  readiness: %s\n' "$ROOT_DIR/results/$smoke_id/phase1_readiness.csv"
