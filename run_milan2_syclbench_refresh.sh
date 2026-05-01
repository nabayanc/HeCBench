#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYCLBENCH_ROOT="${SYCLBENCH_ROOT:-/home/nabayanc/COMPARISON_PAPER/sycl-bench-comparison}"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/sycl-bench-refresh-results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_milan2_syclbench_refresh}"
RESULTS_DIR="${RESULTS_DIR:-$RESULTS_ROOT/$RUN_ID}"
BUILD_RESULTS_DIR="${BUILD_RESULTS_DIR:-$RESULTS_DIR/build}"
RUNTIME_RESULTS_DIR="${RUNTIME_RESULTS_DIR:-$RESULTS_DIR/runtime}"

BENCHMARK_FILTER="${BENCHMARK_FILTER:-}"
TIMEOUT_SECS="${TIMEOUT_SECS:-600}"
NUM_RUNS="${NUM_RUNS:-3}"
DEVICE_SELECTOR="${DEVICE_SELECTOR:-gpu}"
COMPILERS="${COMPILERS:-dpcpp unisycl adaptivecpp}"

mkdir -p "$BUILD_RESULTS_DIR" "$RUNTIME_RESULTS_DIR"

pushd "$SYCLBENCH_ROOT" >/dev/null

if [[ -n "$BENCHMARK_FILTER" ]]; then
  export BENCHMARK_FILTER
fi

RESULTS_DIR="$BUILD_RESULTS_DIR" \
  bash ./build_all_benchmarks.sh $COMPILERS

cp "${BUILD_RESULTS_DIR}/compile_results.csv" "${RUNTIME_RESULTS_DIR}/compile_results.csv"

RESULTS_DIR="$RUNTIME_RESULTS_DIR" \
  NUM_RUNS="$NUM_RUNS" \
  TIMEOUT_SECS="$TIMEOUT_SECS" \
  DEVICE_SELECTOR="$DEVICE_SELECTOR" \
  bash ./run_all_benchmarks.sh $COMPILERS

popd >/dev/null

printf 'build_results=%s\n' "$BUILD_RESULTS_DIR"
printf 'runtime_results=%s\n' "$RUNTIME_RESULTS_DIR"
