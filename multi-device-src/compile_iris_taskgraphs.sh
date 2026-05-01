#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_xsbench_usy_iris_fine}"
RESULTS_DIR="${RESULTS_DIR:-$RESULTS_ROOT/$RUN_ID}"
LOG_DIR="${LOG_DIR:-$RESULTS_DIR/compile_logs}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$RESULTS_DIR/artifacts}"
SUMMARY_FILE="${SUMMARY_FILE:-$RESULTS_DIR/compile_results.csv}"
SUMMARY_TXT="${SUMMARY_TXT:-$RESULTS_DIR/summary.txt}"

mkdir -p "$LOG_DIR" "$ARTIFACTS_DIR" "$RESULTS_ROOT"

source "$REPO_DIR/setup_backends.sh"
sanitize_host_include_env

NVCC_BIN="${NVCC_BIN:-$(command -v nvcc)}"
UNISYCL_BIN="${UNISYCL_BIN:-$UNISYCL_CXX}"

timestamp_now() {
  date +%s.%N
}

seconds_between() {
  awk -v start="$1" -v stop="$2" 'BEGIN { printf "%.6f", (stop - start) }'
}

run_clean_env() {
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u INCLUDE "$@"
}

printf 'benchmark,compiler,source_dir,status,build_time_s,binary_path,log_path,build_command\n' >"$SUMMARY_FILE"

source_dir="$ROOT_DIR/xsbench-usy-iris"
binary_name="xsbench-usy-iris"
artifact_dir="$ARTIFACTS_DIR/unisycl/xsbench-usy-iris"
artifact_path="$artifact_dir/$binary_name"
clean_log="$LOG_DIR/xsbench.unisycl_iris_fine.clean.log"
build_log="$LOG_DIR/xsbench.unisycl_iris_fine.build.log"
build_cmd="$(printf 'make UNISYCL=%q UNISYCL_INSTALL_ROOT=%q IRIS_INSTALL_ROOT=%q NVCC=%q' \
  "$UNISYCL_BIN" "$UNISYCL_INSTALL_ROOT" "$IRIS_INSTALL_ROOT" "$NVCC_BIN")"

(
  cd "$source_dir" || exit 1
  run_clean_env make clean
) >"$clean_log" 2>&1 || true

start_ts="$(timestamp_now)"
rc=0
(
  cd "$source_dir" || exit 1
  echo "[build] $build_cmd"
  eval "run_clean_env $build_cmd"
) >"$build_log" 2>&1 || rc=$?
stop_ts="$(timestamp_now)"
elapsed="$(seconds_between "$start_ts" "$stop_ts")"

if [[ "$rc" -eq 0 && -x "$source_dir/$binary_name" ]]; then
  mkdir -p "$artifact_dir"
  cp "$source_dir/$binary_name" "$artifact_path"
  printf 'xsbench,unisycl,%s,pass,%s,%s,%s,%s\n' \
    "$source_dir" "$elapsed" "$artifact_path" "$build_log" "$build_cmd" >>"$SUMMARY_FILE"
else
  printf 'xsbench,unisycl,%s,fail,%s,-,%s,%s\n' \
    "$source_dir" "$elapsed" "$build_log" "$build_cmd" >>"$SUMMARY_FILE"
fi

{
  printf 'XSBench UniSYCL+IRIS fine-task compile summary\n'
  printf 'results_dir=%s\n' "$RESULTS_DIR"
  printf 'benchmark=xsbench\n'
  printf 'compiler=unisycl\n'
  printf 'implementation_style=unisycl_iris_fine_tasks\n'
  printf 'status=%s\n' "$([[ "$rc" -eq 0 ]] && echo pass || echo fail)"
  printf 'build_time_s=%s\n' "$elapsed"
} >"$SUMMARY_TXT"

ln -sfn "$RESULTS_DIR" "$RESULTS_ROOT/latest_xsbench_usy_iris_fine"

exit "$rc"
