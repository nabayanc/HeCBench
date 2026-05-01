#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
RUN_PROFILE="${RUN_PROFILE:-medium}"
SUMMARY_FILE="${SUMMARY_FILE:-$LOG_DIR/iris-policies.${RUN_PROFILE}.tsv}"
RUN_TIMEOUT="${RUN_TIMEOUT:-0}"
DEVICE_COUNTS="${DEVICE_COUNTS:-2 4 6}"
TASKS_PER_DEV="${TASKS_PER_DEV:-2}"
IRIS_POLICIES="${IRIS_POLICIES:-default sdq ftf depend data random roundrobin}"
BENCHMARKS="${BENCHMARKS:-cwt-usy hotspot3D-usy}"

mkdir -p "$LOG_DIR"

source "$REPO_DIR/setup_backends.sh"

timestamp_now() {
  date +%s.%N
}

seconds_between() {
  awk -v start="$1" -v stop="$2" 'BEGIN { printf "%.6f", (stop - start) }'
}

args_for() {
  local name="$1"
  local gpus="$2"
  local tasks_per_dev="$3"
  local csv_file="$4"

  case "$name:$RUN_PROFILE" in
    cwt-usy:medium) echo "--mode unisycl --N 4096 --B 1 --gpus $gpus --sweep $tasks_per_dev --csv $csv_file" ;;
    hotspot3D-usy:medium) echo "512 8 5000 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out" ;;
    *) return 1 ;;
  esac
}

parse_metric() {
  local name="$1"
  local log_file="$2"
  case "$name" in
    cwt-usy)
      METRIC_NAME="total_wall"
      METRIC_UNITS="s"
      METRIC_VALUE="$(sed -n 's/.*total_wall_s=\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      ;;
    hotspot3D-usy)
      METRIC_NAME="device_offloading_time"
      METRIC_UNITS="s"
      METRIC_VALUE="$(sed -n 's/.*Device offloading time:[[:space:]]*\([0-9.][0-9.]*\)[[:space:]]*(s).*/\1/p' "$log_file" | tail -n1)"
      ;;
  esac
  [[ -n "${METRIC_VALUE:-}" ]]
}

validate_result() {
  local name="$1"
  local log_file="$2"
  case "$name" in
    cwt-usy)
      CHECK_NAME="rel_err"
      CHECK_VALUE="$(sed -n 's/.*rel_err=\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      grep -q 'finite(cwt)=1' "$log_file" && grep -q 'finite(out)=1' "$log_file"
      ;;
    hotspot3D-usy)
      CHECK_NAME="rmse"
      CHECK_VALUE="$(sed -n 's/.*Root-mean-square error:[[:space:]]*\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      [[ -n "${CHECK_VALUE:-}" ]] && awk -v v="$CHECK_VALUE" 'BEGIN { exit !((v + 0.0) < 1e-2) }'
      ;;
  esac
}

run_one() {
  local name="$1"
  local policy="$2"
  local gpus="$3"
  local csv_file="$LOG_DIR/${name}-${policy}-g${gpus}-t${TASKS_PER_DEV}.${RUN_PROFILE}.csv"
  local run_log="$LOG_DIR/${name}-${policy}-g${gpus}-t${TASKS_PER_DEV}.${RUN_PROFILE}.run.log"
  local time_file="$LOG_DIR/${name}-${policy}-g${gpus}-t${TASKS_PER_DEV}.${RUN_PROFILE}.run.time.txt"
  local dir="$ROOT_DIR/$name"
  local program="./${name}"
  local args start_ts stop_ts elapsed rc=0 env_prefix

  args="$(args_for "$name" "$gpus" "$TASKS_PER_DEV" "$csv_file")" || return 1
  env_prefix="CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda"
  if [[ "$policy" != "default" ]]; then
    env_prefix="$env_prefix UNISYCL_IRIS_POLICY=$policy"
  fi

  rm -f "$csv_file"
  start_ts="$(timestamp_now)"
  (
    cd "$dir" || exit 1
    if [[ "$name" == "cwt-usy" ]]; then
      cmd="env CWT_BACKEND=CUDA CWT_IMPL=UniSYCL $env_prefix $program $args"
    else
      cmd="env HOTSPOT3D_GPUS=$gpus HOTSPOT3D_TASKS_PER_DEV=$TASKS_PER_DEV $env_prefix $program $args"
    fi
    echo "[run] $cmd"
    if [[ "$RUN_TIMEOUT" -gt 0 ]]; then
      eval "timeout $RUN_TIMEOUT $cmd" </dev/null
    else
      eval "$cmd" </dev/null
    fi
  ) >"$run_log" 2>&1 || rc=$?
  stop_ts="$(timestamp_now)"
  elapsed="$(seconds_between "$start_ts" "$stop_ts")"
  printf '%s\n' "$elapsed" >"$time_file"

  status="PASS"
  if [[ "$rc" -eq 0 ]]; then
    if ! parse_metric "$name" "$run_log"; then
      status="FAIL_METRIC"
      rc=1
    elif ! validate_result "$name" "$run_log"; then
      status="FAIL_CHECK"
      rc=1
    fi
  else
    status="FAIL"
    METRIC_NAME="-"
    METRIC_VALUE="-"
    METRIC_UNITS="-"
    CHECK_NAME="-"
    CHECK_VALUE="-"
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$name" "$RUN_PROFILE" "$policy" "$gpus" "$TASKS_PER_DEV" "$status" "$elapsed" \
    "${METRIC_NAME:--}" "${METRIC_VALUE:--}" "${METRIC_UNITS:--}" "${CHECK_VALUE:--}" >>"$SUMMARY_FILE"
  [[ "$rc" -eq 0 ]]
}

printf 'benchmark\tprofile\tpolicy\tdevices\ttasks_per_dev\tstatus\twall_seconds\tmetric_name\tmetric_value\tmetric_units\tcheck_value\n' >"$SUMMARY_FILE"

status=0
for bench in $BENCHMARKS; do
  for policy in $IRIS_POLICIES; do
    for gpus in $DEVICE_COUNTS; do
      if run_one "$bench" "$policy" "$gpus"; then
        printf 'PASS %s (%s, g=%s)\n' "$bench" "$policy" "$gpus"
      else
        printf 'FAIL %s (%s, g=%s)\n' "$bench" "$policy" "$gpus"
        status=1
      fi
    done
  done
done

exit "$status"
