#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
DEFAULT_RESULTS_DIR="$RESULTS_ROOT/latest"
if [[ -L "$DEFAULT_RESULTS_DIR" ]]; then
  DEFAULT_RESULTS_DIR="$(readlink -f "$DEFAULT_RESULTS_DIR")"
fi
RESULTS_DIR="${RESULTS_DIR:-$DEFAULT_RESULTS_DIR}"
LOG_DIR="${LOG_DIR:-$RESULTS_DIR/runtime_logs}"
SUMMARY_FILE="${SUMMARY_FILE:-$RESULTS_DIR/runtime_results.csv}"
SUMMARY_TXT="${SUMMARY_TXT:-$RESULTS_DIR/summary.txt}"
COMPILE_RESULTS_FILE="${COMPILE_RESULTS_FILE:-$RESULTS_DIR/compile_results.csv}"
RUN_TIMEOUT="${RUN_TIMEOUT:-600}"
RUN_PROFILES="${RUN_PROFILES:-${RUN_PROFILE:-small medium}}"
RUN_COMPILERS="${RUN_COMPILERS:-cuda dpcpp adaptivecpp unisycl}"
RUN_BENCHMARKS="${RUN_BENCHMARKS:-xsbench kmeans hotspot3D nbody cwt}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
MEASURED_RUNS="${MEASURED_RUNS:-3}"
XSBENCH_FINAL_SIZE="${XSBENCH_FINAL_SIZE:-large}"
KMEANS_FINAL_MIN_K="${KMEANS_FINAL_MIN_K:-5}"
KMEANS_FINAL_MAX_K="${KMEANS_FINAL_MAX_K:-15}"
KMEANS_FINAL_LOOPS="${KMEANS_FINAL_LOOPS:-50}"
HOTSPOT3D_FINAL_SIDE="${HOTSPOT3D_FINAL_SIDE:-512}"
HOTSPOT3D_FINAL_LAYERS="${HOTSPOT3D_FINAL_LAYERS:-8}"
HOTSPOT3D_FINAL_ITERS="${HOTSPOT3D_FINAL_ITERS:-5000}"
NBODY_FINAL_PARTICLES="${NBODY_FINAL_PARTICLES:-65536}"
NBODY_FINAL_STEPS="${NBODY_FINAL_STEPS:-10}"
CWT_FINAL_N="${CWT_FINAL_N:-4096}"
CWT_FINAL_SWEEP="${CWT_FINAL_SWEEP:-1}"

mkdir -p "$LOG_DIR"

source "$REPO_DIR/setup_backends.sh"
sanitize_host_include_env

join_ld_library_path() {
  local joined=""
  local dir=""
  for dir in \
    "${DPCPP_ROOT:-}/lib" \
    "${ADAPTIVECPP_ROOT:-}/lib" \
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

RUNTIME_LD_LIBRARY_PATH="$(join_ld_library_path)"

timestamp_now() {
  date +%s.%N
}

seconds_between() {
  awk -v start="$1" -v stop="$2" 'BEGIN { printf "%.6f", (stop - start) }'
}

args_for() {
  local family="$1"
  local compiler="$2"
  local profile="$3"
  local csv_file="$4"

  case "$family:$profile" in
    xsbench:small)
      echo "-s small -m event -r 1"
      ;;
    xsbench:medium)
      echo "-s large -m event -r 1"
      ;;
    xsbench:final)
      echo "-s $XSBENCH_FINAL_SIZE -m event -r 1"
      ;;
    kmeans:small)
      echo "-r -n 5 -m 8 -l 2 -o -i ../data/kmeans/kdd_cup"
      ;;
    kmeans:medium)
      echo "-r -n 5 -m 15 -l 50 -o -i ../data/kmeans/kdd_cup"
      ;;
    kmeans:final)
      echo "-r -n $KMEANS_FINAL_MIN_K -m $KMEANS_FINAL_MAX_K -l $KMEANS_FINAL_LOOPS -o -i ../data/kmeans/kdd_cup"
      ;;
    hotspot3D:small)
      echo "128 8 10 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out"
      ;;
    hotspot3D:medium)
      echo "512 8 5000 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out"
      ;;
    hotspot3D:final)
      echo "$HOTSPOT3D_FINAL_SIDE $HOTSPOT3D_FINAL_LAYERS $HOTSPOT3D_FINAL_ITERS ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out"
      ;;
    nbody:small)
      echo "4096 2"
      ;;
    nbody:medium)
      echo "65536 10"
      ;;
    nbody:final)
      echo "$NBODY_FINAL_PARTICLES $NBODY_FINAL_STEPS"
      ;;
    cwt:small)
      if [[ "$compiler" == "unisycl" ]]; then
        echo "--mode unisycl --N 1024 --B 1 --gpus 1 --sweep 1 --csv $csv_file"
      else
        echo "--mode conventional --N 1024 --B 1 --gpus 1 --sweep 1 --csv $csv_file"
      fi
      ;;
    cwt:medium)
      if [[ "$compiler" == "unisycl" ]]; then
        echo "--mode unisycl --N 4096 --B 1 --gpus 1 --sweep 1 --csv $csv_file"
      else
        echo "--mode conventional --N 4096 --B 1 --gpus 1 --sweep 1 --csv $csv_file"
      fi
      ;;
    cwt:final)
      if [[ "$compiler" == "unisycl" ]]; then
        echo "--mode unisycl --N $CWT_FINAL_N --B 1 --gpus 1 --sweep $CWT_FINAL_SWEEP --csv $csv_file"
      else
        echo "--mode conventional --N $CWT_FINAL_N --B 1 --gpus 1 --sweep $CWT_FINAL_SWEEP --csv $csv_file"
      fi
      ;;
    *)
      return 1
      ;;
  esac
}

env_prefix_for() {
  local family="$1"
  local compiler="$2"
  local prefix="LD_LIBRARY_PATH=${RUNTIME_LD_LIBRARY_PATH}"

  if [[ "$compiler" == "unisycl" ]]; then
    prefix="${prefix} CHARM_SYCL_RTS=cuda"
  elif [[ "$compiler" == "adaptivecpp" ]]; then
    prefix="${prefix} ACPP_VISIBILITY_MASK=cuda HIPSYCL_VISIBILITY_MASK=cuda"
  elif [[ "$compiler" == "dpcpp" ]]; then
    prefix="${prefix} ONEAPI_DEVICE_SELECTOR=cuda:*"
  fi

  if [[ "$family" == "cwt" ]]; then
    case "$compiler" in
      cuda) prefix="${prefix:+$prefix }CWT_BACKEND=CUDA CWT_IMPL=CUDA" ;;
      dpcpp) prefix="${prefix:+$prefix }CWT_BACKEND=CUDA CWT_IMPL=DPCPP" ;;
      adaptivecpp) prefix="${prefix:+$prefix }CWT_BACKEND=CUDA CWT_IMPL=AdaptiveCpp" ;;
      unisycl) prefix="${prefix:+$prefix }CWT_BACKEND=CUDA CWT_IMPL=UniSYCL" ;;
    esac
  fi

  printf '%s' "$prefix"
}

parse_metric() {
  local family="$1"
  local log_file="$2"
  local value=""

  METRIC_NAME=""
  METRIC_UNITS=""

  case "$family" in
    xsbench)
      value="$(sed -n 's/.*Runtime (no verify):[[:space:]]*\([0-9.][0-9.]*\).*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="runtime_no_verify"
      METRIC_UNITS="s"
      ;;
    kmeans)
      value="$(sed -n 's/.*Kmeans core timing:[[:space:]]*\([0-9.][0-9.]*\)[[:space:]]*ms.*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="core_timing"
      METRIC_UNITS="s"
      if [[ -n "$value" ]]; then
        value="$(awk -v v="$value" 'BEGIN { printf "%.6f", v / 1000.0 }')"
      fi
      ;;
    hotspot3D)
      value="$(sed -n 's/.*Device offloading time:[[:space:]]*\([0-9.][0-9.]*\)[[:space:]]*(s).*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="device_offloading_time"
      METRIC_UNITS="s"
      ;;
    nbody)
      value="$(sed -n 's/.*# Total Time (s)[[:space:]]*:[[:space:]]*\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="total_time"
      METRIC_UNITS="s"
      ;;
    cwt)
      value="$(sed -n 's/.*total_wall_s=\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="total_wall"
      METRIC_UNITS="s"
      ;;
    *)
      return 1
      ;;
  esac

  if [[ -z "$value" ]]; then
    return 1
  fi

  METRIC_VALUE="$value"
  return 0
}

validate_result() {
  local family="$1"
  local log_file="$2"
  local value=""

  CHECK_NAME=""
  CHECK_VALUE=""

  case "$family" in
    xsbench)
      CHECK_NAME="checksum"
      if grep -q 'Verification checksum: .* (Valid)' "$log_file"; then
        CHECK_VALUE="valid"
        return 0
      fi
      CHECK_VALUE="invalid"
      return 1
      ;;
    kmeans)
      value="$(sed -n 's/.*Best number of clusters is[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$log_file" | tail -n1)"
      CHECK_NAME="best_k"
      CHECK_VALUE="${value:--}"
      [[ -n "$value" ]]
      ;;
    hotspot3D)
      value="$(sed -n 's/.*Root-mean-square error:[[:space:]]*\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      CHECK_NAME="rmse"
      CHECK_VALUE="${value:--}"
      [[ -n "$value" ]] && awk -v v="$value" 'BEGIN { exit !((v + 0.0) < 1e-2) }'
      ;;
    nbody)
      value="$(sed -n 's/.*# Total Energy[[:space:]]*:[[:space:]]*\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      CHECK_NAME="total_energy"
      CHECK_VALUE="${value:--}"
      [[ -n "$value" ]] && awk -v v="$value" 'BEGIN { exit !((v + 0.0) > 0.1) }'
      ;;
    cwt)
      value="$(sed -n 's/.*rel_err=\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      CHECK_NAME="rel_err"
      CHECK_VALUE="${value:--}"
      grep -q 'finite(cwt)=1' "$log_file" && grep -q 'finite(out)=1' "$log_file"
      ;;
    *)
      return 0
      ;;
  esac
}

run_one() {
  local benchmark="$1"
  local compiler="$2"
  local source_dir="$3"
  local binary_path="$4"
  local profile="$5"
  local repeat_index="$6"
  local warmup_prefix="$7"
  local run_log csv_file start_ts stop_ts elapsed rc status_text args env_prefix cmd

  run_log="$LOG_DIR/${warmup_prefix}${benchmark}.${compiler}.${profile}.r${repeat_index}.run.log"
  csv_file="$LOG_DIR/${warmup_prefix}${benchmark}.${compiler}.${profile}.r${repeat_index}.csv"
  args="$(args_for "$benchmark" "$compiler" "$profile" "$csv_file")" || return 1
  env_prefix="$(env_prefix_for "$benchmark" "$compiler")"

  rm -f "$csv_file"
  printf '== %s / %s / %s ==\n' "$benchmark" "$compiler" "$profile"

  start_ts="$(timestamp_now)"
  rc=0
  (
    cd "$source_dir" || exit 1
    if [[ -n "$env_prefix" ]]; then
      cmd="env $env_prefix $binary_path $args"
    else
      cmd="env $binary_path $args"
    fi
    echo "[run] $cmd"
    eval "timeout $RUN_TIMEOUT $cmd" </dev/null
  ) >"$run_log" 2>&1 || rc=$?

  stop_ts="$(timestamp_now)"
  elapsed="$(seconds_between "$start_ts" "$stop_ts")"

  [[ -n "$warmup_prefix" ]] && return 0

  status_text="pass"
  if [[ "$rc" -eq 0 ]]; then
    if ! parse_metric "$benchmark" "$run_log"; then
      status_text="fail_metric"
      rc=1
    elif ! validate_result "$benchmark" "$run_log"; then
      status_text="fail_check"
      rc=1
    fi
  elif [[ "$rc" -eq 124 ]]; then
    status_text="timeout"
    METRIC_NAME="-"
    METRIC_VALUE="-"
    METRIC_UNITS="-"
    CHECK_NAME="-"
    CHECK_VALUE="-"
  else
    status_text="fail"
    METRIC_NAME="-"
    METRIC_VALUE="-"
    METRIC_UNITS="-"
    CHECK_NAME="-"
    CHECK_VALUE="-"
  fi

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$benchmark" "$compiler" "$profile" "$status_text" "$elapsed" \
    "${METRIC_NAME:--}" "${METRIC_VALUE:--}" "${METRIC_UNITS:--}" \
    "${CHECK_NAME:--}" "${CHECK_VALUE:--}" "$args" "$binary_path" "$source_dir" "$run_log" \
    "$repeat_index" "$WARMUP_RUNS" "$MEASURED_RUNS" >>"$SUMMARY_FILE"

  [[ "$rc" -eq 0 ]]
}

should_run_compiler() {
  local compiler="$1"
  local selected=""
  for selected in $RUN_COMPILERS; do
    [[ "$selected" == "$compiler" ]] && return 0
  done
  return 1
}

should_run_benchmark() {
  local benchmark="$1"
  local selected=""
  for selected in $RUN_BENCHMARKS; do
    [[ "$selected" == "$benchmark" ]] && return 0
  done
  return 1
}

write_summary() {
  {
    printf 'Compile summary\n'
    for compiler in $RUN_COMPILERS; do
      pass_count="$(awk -F, -v c="$compiler" 'NR>1 && $2==c && $4=="pass" { n++ } END { print n+0 }' "$COMPILE_RESULTS_FILE")"
      fail_count="$(awk -F, -v c="$compiler" 'NR>1 && $2==c && $4!="pass" { n++ } END { print n+0 }' "$COMPILE_RESULTS_FILE")"
      avg_time="$(awk -F, -v c="$compiler" 'NR>1 && $2==c && $4=="pass" { s+=$5; n++ } END { if (n>0) printf "%.6f", s/n; else print "-" }' "$COMPILE_RESULTS_FILE")"
      printf '%s: pass=%s fail=%s avg_compile_s=%s\n' "$compiler" "$pass_count" "$fail_count" "$avg_time"
    done
    printf '\nRuntime summary\n'
    for profile in $RUN_PROFILES; do
      printf '%s averages:\n' "$profile"
      for compiler in $RUN_COMPILERS; do
        avg_time="$(awk -F, -v c="$compiler" -v p="$profile" 'NR>1 && $2==c && $3==p && $4=="pass" { s+=$5; n++ } END { if (n>0) printf "%.6f", s/n; else print "-" }' "$SUMMARY_FILE")"
        pass_count="$(awk -F, -v c="$compiler" -v p="$profile" 'NR>1 && $2==c && $3==p && $4=="pass" { n++ } END { print n+0 }' "$SUMMARY_FILE")"
        printf '  %s: pass=%s avg_wall_s=%s\n' "$compiler" "$pass_count" "$avg_time"
      done
    done
  } >"${SUMMARY_TXT}.tmp"
  mv "${SUMMARY_TXT}.tmp" "$SUMMARY_TXT"
}

if [[ ! -f "$COMPILE_RESULTS_FILE" ]]; then
  echo "Missing compile results: $COMPILE_RESULTS_FILE" >&2
  exit 1
fi

status=0

printf 'benchmark,compiler,size,status,external_wall_time_s,metric_name,metric_value,metric_units,check_name,check_value,args,binary_path,source_dir,log_path,repeat_index,warmup_count,measured_runs\n' >"$SUMMARY_FILE"

while IFS=, read -r benchmark compiler source_dir compile_status _build_time binary_path _log_path _build_command; do
  [[ "$benchmark" == "benchmark" ]] && continue
  [[ "$compile_status" != "pass" ]] && continue
  should_run_benchmark "$benchmark" || continue
  should_run_compiler "$compiler" || continue
  for profile in $RUN_PROFILES; do
    for warmup_index in $(seq 1 "$WARMUP_RUNS"); do
      run_one "$benchmark" "$compiler" "$source_dir" "$binary_path" "$profile" "$warmup_index" "warmup." || true
    done
    for repeat_index in $(seq 1 "$MEASURED_RUNS"); do
      if run_one "$benchmark" "$compiler" "$source_dir" "$binary_path" "$profile" "$repeat_index" ""; then
        :
      else
        status=1
      fi
    done
  done
done <"$COMPILE_RESULTS_FILE"

write_summary
exit "$status"
