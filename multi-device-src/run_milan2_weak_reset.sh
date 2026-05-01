#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_weak_reset}"
RESULTS_DIR="${RESULTS_DIR:-$RESULTS_ROOT/$RUN_ID}"
COMPILE_DIR="${COMPILE_DIR:-$RESULTS_DIR/compile}"
RUNTIME_DIR="${RUNTIME_DIR:-$RESULTS_DIR/runtime}"
FINAL_CONFIG="${FINAL_CONFIG:-$ROOT_DIR/final_weak_problem_sizes.env}"

if [[ -f "$FINAL_CONFIG" ]]; then
  # Shared final-size definitions keep Milan2 weak-scaling and single-device refreshes aligned.
  # shellcheck disable=SC1090
  source "$FINAL_CONFIG"
fi

mkdir -p "$COMPILE_DIR" "$RUNTIME_DIR"

python3 "$ROOT_DIR/generate_weak_scaling_inputs.py" \
  --root "$ROOT_DIR" \
  --benchmarks "kmeans hotspot3D" \
  --hotspot-final-side "${HOTSPOT3D_FINAL_SIDE:-512}"

RESULTS_DIR="$COMPILE_DIR" \
SUMMARY_FILE="$COMPILE_DIR/compile_results.csv" \
BUILD_BENCHMARKS="${BUILD_BENCHMARKS:-${BENCHMARKS:-xsbench kmeans hotspot3D nbody cwt}}" \
"$ROOT_DIR/compile_weak_scaling.sh"

RESULTS_DIR="$RUNTIME_DIR" \
COMPILE_RESULTS_FILE="$COMPILE_DIR/compile_results.csv" \
RUN_PROFILES="${RUN_PROFILES:-final}" \
RUN_COMPILERS="${RUN_COMPILERS:-cuda dpcpp adaptivecpp unisycl unisycl_iris_taskgraph}" \
DEVICE_COUNTS="${DEVICE_COUNTS:-1 2 4 6}" \
TASKS_PER_DEV_VALUES="${TASKS_PER_DEV_VALUES:-1}" \
BENCHMARKS="${BENCHMARKS:-xsbench kmeans hotspot3D nbody cwt}" \
IRIS_POLICY_SET="${IRIS_POLICY_SET:-single}" \
IRIS_POLICIES="${IRIS_POLICIES:-ftf}" \
WARMUP_RUNS="${WARMUP_RUNS:-1}" \
MEASURED_RUNS="${MEASURED_RUNS:-3}" \
XSBENCH_FINAL_SIZE="${XSBENCH_FINAL_SIZE:-large}" \
XSBENCH_FINAL_LOOKUPS_PER_GPU="${XSBENCH_FINAL_LOOKUPS_PER_GPU:-1}" \
KMEANS_FINAL_MIN_K="${KMEANS_FINAL_MIN_K:-6}" \
KMEANS_FINAL_MAX_K="${KMEANS_FINAL_MAX_K:-10}" \
KMEANS_FINAL_LOOPS="${KMEANS_FINAL_LOOPS:-8}" \
HOTSPOT3D_FINAL_SIDE="${HOTSPOT3D_FINAL_SIDE:-512}" \
HOTSPOT3D_FINAL_LAYERS="${HOTSPOT3D_FINAL_LAYERS:-8}" \
HOTSPOT3D_FINAL_ITERS="${HOTSPOT3D_FINAL_ITERS:-10}" \
NBODY_FINAL_PARTICLES="${NBODY_FINAL_PARTICLES:-524288}" \
NBODY_FINAL_STEPS="${NBODY_FINAL_STEPS:-20}" \
CWT_FINAL_N="${CWT_FINAL_N:-12288}" \
CWT_FINAL_SWEEP="${CWT_FINAL_SWEEP:-1}" \
"$ROOT_DIR/run_weak_scaling.sh"

printf 'compile_results=%s\n' "$COMPILE_DIR/compile_results.csv"
printf 'runtime_results=%s\n' "$RUNTIME_DIR/runtime_results.csv"
