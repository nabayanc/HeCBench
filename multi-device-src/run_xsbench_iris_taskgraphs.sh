#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
if [[ -n "${RUN_ID:-}" && -z "${RESULTS_DIR:-}" ]]; then
  DEFAULT_RESULTS_DIR="$RESULTS_ROOT/$RUN_ID"
else
  DEFAULT_RESULTS_DIR="$RESULTS_ROOT/latest_xsbench_usy_iris_fine"
  if [[ -L "$DEFAULT_RESULTS_DIR" ]]; then
    DEFAULT_RESULTS_DIR="$(readlink -f "$DEFAULT_RESULTS_DIR")"
  fi
fi
RESULTS_DIR="${RESULTS_DIR:-$DEFAULT_RESULTS_DIR}"
LOG_DIR="${LOG_DIR:-$RESULTS_DIR/runtime_logs}"
SUMMARY_FILE="${SUMMARY_FILE:-$RESULTS_DIR/runtime_results.csv}"
SUMMARY_TXT="${SUMMARY_TXT:-$RESULTS_DIR/summary.txt}"
COMPILE_RESULTS_FILE="${COMPILE_RESULTS_FILE:-$RESULTS_DIR/compile_results.csv}"
RUN_TIMEOUT="${RUN_TIMEOUT:-600}"
RUN_PROFILES="${RUN_PROFILES:-small medium}"
DEVICE_COUNTS="${DEVICE_COUNTS:-1 2 4 6}"
TASKS_PER_DEV_VALUES="${TASKS_PER_DEV_VALUES:-1 2 4 8}"
IRIS_POLICIES="${IRIS_POLICIES:-gpu roundrobin ftf}"
WARMUP_RUNS="${WARMUP_RUNS:-0}"
MEASURED_RUNS="${MEASURED_RUNS:-1}"

mkdir -p "$LOG_DIR" "$RESULTS_DIR"
ABS_LOG_DIR="$(cd "$LOG_DIR" && pwd)"

source "$REPO_DIR/setup_backends.sh"
sanitize_host_include_env

join_ld_library_path() {
  local joined=""
  local dir
  for dir in \
    "${UNISYCL_INSTALL_ROOT:-}/lib" \
    "${IRIS_INSTALL_ROOT:-}/lib" \
    "${IRIS_INSTALL_ROOT:-}/lib64" \
    "${LLVM_INSTALL_ROOT:-}/lib/x86_64-unknown-linux-gnu" \
    "${LLVM_INSTALL_ROOT:-}/lib" \
    "${GCC_DIR:-}/lib64" \
    "${CUDA_PATH:-}/lib64" \
    "${CUDA_PATH:-}/targets/x86_64-linux/lib" \
    "${CUDA_PATH:-}/extras/CUPTI/lib64"
  do
    [[ -d "$dir" ]] || continue
    if [[ -n "$joined" ]]; then
      joined="${joined}:$dir"
    else
      joined="$dir"
    fi
  done
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    if [[ -n "$joined" ]]; then
      joined="${joined}:${LD_LIBRARY_PATH}"
    else
      joined="${LD_LIBRARY_PATH}"
    fi
  fi
  printf '%s' "$joined"
}

timestamp_now() {
  date +%s.%N
}

seconds_between() {
  awk -v start="$1" -v stop="$2" 'BEGIN { printf "%.6f", (stop - start) }'
}

csv_field() {
  local field="$1"
  awk -F, -v f="$field" \
    'NR>1 && $1=="xsbench" && $2=="unisycl" && $4=="pass" { print $f; exit }' "$COMPILE_RESULTS_FILE"
}

visible_devices_for() {
  local devices="$1"
  local visible=""
  local idx
  for ((idx = 0; idx < devices; ++idx)); do
    [[ -n "$visible" ]] && visible+="," 
    visible+="$idx"
  done
  printf '%s' "$visible"
}

args_for() {
  local profile="$1"
  case "$profile" in
    small) echo "-s small -m event -r 1" ;;
    medium) echo "-s large -m event -r 1" ;;
    *) return 1 ;;
  esac
}

problem_size_label() {
  local profile="$1"
  case "$profile" in
    small) echo "H-M small; event; repeats = 1" ;;
    medium) echo "H-M large; event; repeats = 1" ;;
    *) echo "-" ;;
  esac
}

range_min_max() {
  local total="$1"
  local tasks="$2"
  awk -v total="$total" -v tasks="$tasks" 'BEGIN {
    base = int(total / tasks);
    rem = total % tasks;
    min = base;
    max = base + (rem > 0 ? 1 : 0);
    printf "%d,%d", min, max;
  }'
}

parse_metric() {
  local log_file="$1"
  METRIC_NAME="runtime_no_verify"
  METRIC_UNITS="s"
  METRIC_VALUE="$(sed -n 's/.*Runtime (no verify):[[:space:]]*\([0-9.][0-9.]*\).*/\1/p' "$log_file" | tail -n1)"
  [[ -n "$METRIC_VALUE" ]]
}

validate_result() {
  local log_file="$1"
  CHECK_NAME="checksum"
  if grep -q 'Verification checksum: .* (Valid)' "$log_file"; then
    CHECK_VALUE="valid"
    return 0
  fi
  CHECK_VALUE="invalid"
  return 1
}

run_one() {
  local profile="$1"
  local devices="$2"
  local tasks_per_dev="$3"
  local policy="$4"
  local repeat_index="$5"
  local warmup="$6"
  local tasks_total=$((devices * tasks_per_dev))
  local work_total=17000000
  local minmax work_min work_max problem_size args label run_log start_ts stop_ts elapsed rc
  local env_prefix extra_env cmd status_text policy_value

  minmax="$(range_min_max "$work_total" "$tasks_total")"
  work_min="${minmax%,*}"
  work_max="${minmax#*,}"
  problem_size="$(problem_size_label "$profile")"
  args="$(args_for "$profile")" || return 1
  label="${warmup}xsbench.unisycl.iris.${policy}.${profile}.g${devices}.t${tasks_per_dev}.r${repeat_index}"
  run_log="$ABS_LOG_DIR/${label}.run.log"
  env_prefix="LD_LIBRARY_PATH=${RUNTIME_LD_LIBRARY_PATH} CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda"
  [[ "$policy" != "default" ]] && env_prefix="${env_prefix} UNISYCL_IRIS_POLICY=$policy"
  extra_env="CUDA_VISIBLE_DEVICES=$(visible_devices_for "$devices") XSBENCH_GPUS=$devices XSBENCH_USY_IRIS_DEVICES=$devices XSBENCH_USY_IRIS_TASKS_PER_DEV=$tasks_per_dev XSBENCH_USY_IRIS_TASKS=$tasks_total"
  policy_value="$policy"

  printf '== %s ==\n' "$label"
  start_ts="$(timestamp_now)"
  rc=0
  (
    cd "$SOURCE_DIR" || exit 1
    cmd="env $extra_env $env_prefix $ARTIFACT_PATH $args"
    echo "[run] $cmd"
    if [[ "$RUN_TIMEOUT" -gt 0 ]]; then
      eval "timeout $RUN_TIMEOUT $cmd" </dev/null
    else
      eval "$cmd" </dev/null
    fi
  ) >"$run_log" 2>&1 || rc=$?
  stop_ts="$(timestamp_now)"
  elapsed="$(seconds_between "$start_ts" "$stop_ts")"

  if [[ "$warmup" == "warmup." ]]; then
    return 0
  fi

  status_text="pass"
  if [[ "$rc" -eq 0 ]]; then
    if ! parse_metric "$run_log"; then
      status_text="fail_metric"
      rc=1
    elif ! validate_result "$run_log"; then
      status_text="fail_check"
      rc=1
    fi
  else
    status_text="fail"
    METRIC_NAME="-"
    METRIC_VALUE="-"
    METRIC_UNITS="-"
    CHECK_NAME="-"
    CHECK_VALUE="-"
  fi

  printf 'xsbench,unisycl,iris,%s,%s,%s,%s,unisycl_iris_fine_tasks,independent_lookup_microchunks,%s,%s,%s,%s,%s,%s,%s,%s,"%s",events,%s,%s,%s,%s,%s,%s,targeted,%s,%s\n' \
    "$profile" "$devices" "$tasks_per_dev" "$tasks_total" "$label" "$status_text" "$elapsed" \
    "${METRIC_NAME:--}" "${METRIC_VALUE:--}" "${METRIC_UNITS:--}" \
    "${CHECK_NAME:--}" "${CHECK_VALUE:--}" "$problem_size" "$work_total" "$work_min" "$work_max" \
    "$policy_value" "$run_log" "$ARTIFACT_PATH" "$repeat_index" "$WARMUP_RUNS" >>"$SUMMARY_FILE"

  [[ "$rc" -eq 0 ]]
}

if [[ ! -f "$COMPILE_RESULTS_FILE" ]]; then
  echo "Missing compile results: $COMPILE_RESULTS_FILE" >&2
  exit 1
fi

SOURCE_DIR="$(csv_field 3)"
ARTIFACT_PATH="$(csv_field 6)"
if [[ -z "$SOURCE_DIR" || -z "$ARTIFACT_PATH" || ! -x "$ARTIFACT_PATH" ]]; then
  echo "Missing xsbench-usy-iris artifact in $COMPILE_RESULTS_FILE" >&2
  exit 1
fi

RUNTIME_LD_LIBRARY_PATH="$(join_ld_library_path)"

printf 'benchmark,compiler,runtime,profile,devices,tasks_per_dev,tasks_total,implementation_style,task_graph_shape,label,status,wall_seconds,metric_name,metric_value,metric_units,check_name,check_value,problem_size,split_axis,work_items_total,work_items_per_task_min,work_items_per_task_max,iris_policy,log_path,binary_path,policy_set,repeat_index,warmup_count\n' >"$SUMMARY_FILE"

status=0
for profile in $RUN_PROFILES; do
  for devices in $DEVICE_COUNTS; do
    for tasks_per_dev in $TASKS_PER_DEV_VALUES; do
      for policy in $IRIS_POLICIES; do
        for warmup_index in $(seq 1 "$WARMUP_RUNS"); do
          run_one "$profile" "$devices" "$tasks_per_dev" "$policy" "$warmup_index" "warmup." || true
        done
        for repeat_index in $(seq 1 "$MEASURED_RUNS"); do
          if ! run_one "$profile" "$devices" "$tasks_per_dev" "$policy" "$repeat_index" ""; then
            status=1
          fi
        done
      done
    done
  done
done

{
  printf '\nXSBench UniSYCL+IRIS fine-task runtime summary\n'
  printf 'runtime_results=%s\n' "$SUMMARY_FILE"
  printf 'profiles=%s\n' "$RUN_PROFILES"
  printf 'devices=%s\n' "$DEVICE_COUNTS"
  printf 'tasks_per_dev_values=%s\n' "$TASKS_PER_DEV_VALUES"
  printf 'policies=%s\n' "$IRIS_POLICIES"
  printf 'warmup_runs=%s\n' "$WARMUP_RUNS"
  printf 'measured_runs=%s\n' "$MEASURED_RUNS"
} >>"$SUMMARY_TXT"

exit "$status"
