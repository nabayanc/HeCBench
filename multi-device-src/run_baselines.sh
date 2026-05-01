#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
if [[ -n "${RUN_ID:-}" && -z "${RESULTS_DIR:-}" ]]; then
  DEFAULT_RESULTS_DIR="$RESULTS_ROOT/$RUN_ID"
else
  DEFAULT_RESULTS_DIR="$RESULTS_ROOT/latest"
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
RUN_PROFILES="${RUN_PROFILES:-${RUN_PROFILE:-small medium}}"
RUN_COMPILERS="${RUN_COMPILERS:-cuda dpcpp adaptivecpp unisycl unisycl_iris_taskgraph unisycl_iris_tiled}"
DEVICE_COUNTS="${DEVICE_COUNTS:-1 2 4 6}"
TASKS_PER_DEV_VALUES="${TASKS_PER_DEV_VALUES:-${TASKS_PER_DEV:-1}}"
BENCHMARKS="${BENCHMARKS:-xsbench kmeans hotspot3D nbody cwt}"
USY_RUNTIMES="${USY_RUNTIMES:-iris}"
IRIS_POLICY="${IRIS_POLICY:-default}"
IRIS_POLICY_SET="${IRIS_POLICY_SET:-targeted}"
IRIS_POLICIES="${IRIS_POLICIES:-}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
MEASURED_RUNS="${MEASURED_RUNS:-1}"

mkdir -p "$LOG_DIR" "$RESULTS_DIR"
ABS_LOG_DIR="$(cd "$LOG_DIR" && pwd)"

source "$REPO_DIR/setup_backends.sh"
sanitize_host_include_env

join_ld_library_path() {
  local joined=""
  local dir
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

csv_field() {
  local family="$1"
  local compiler="$2"
  local field="$3"
  awk -F, -v b="$family" -v c="$compiler" -v f="$field" \
    'NR>1 && $1==b && $2==c && $4=="pass" { print $f; exit }' "$COMPILE_RESULTS_FILE"
}

absolute_path_for() {
  local path="$1"
  [[ -z "$path" ]] && return 0
  case "$path" in
    /*) printf '%s' "$path" ;;
    *) printf '%s/%s' "$ROOT_DIR" "$path" ;;
  esac
}

should_run_compiler() {
  local compiler="$1"
  local selected
  for selected in $RUN_COMPILERS; do
    [[ "$selected" == "$compiler" ]] && return 0
  done
  return 1
}

should_run_benchmark() {
  local family="$1"
  local selected
  for selected in $BENCHMARKS; do
    [[ "$selected" == "$family" ]] && return 0
  done
  return 1
}

is_unisycl_compiler() {
  case "$1" in
    unisycl|unisycl_iris_taskgraph|unisycl_iris_tiled) return 0 ;;
    *) return 1 ;;
  esac
}

compiler_supported_for() {
  local family="$1"
  local compiler="$2"
  case "$compiler" in
    unisycl_iris_tiled) [[ "$family" == "nbody" ]] ;;
    cuda|dpcpp|adaptivecpp|unisycl|unisycl_iris_taskgraph) return 0 ;;
    *) return 1 ;;
  esac
}

args_for() {
  local family="$1"
  local compiler="$2"
  local profile="$3"
  local devices="$4"
  local tasks_per_dev="$5"
  local csv_file="$6"

  case "$family:$profile" in
    xsbench:small) echo "-s small -m event -r 1" ;;
    xsbench:medium) echo "-s large -m event -r 1" ;;
    kmeans:small) echo "-r -n 5 -m 8 -l 2 -o -i ../data/kmeans/kdd_cup" ;;
    kmeans:medium) echo "-r -n 5 -m 15 -l 50 -o -i ../data/kmeans/kdd_cup" ;;
    hotspot3D:small) echo "128 8 10 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out" ;;
    hotspot3D:medium) echo "512 8 5000 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out" ;;
    nbody:small) echo "4096 2" ;;
    nbody:medium) echo "65536 10" ;;
    cwt:small)
      if is_unisycl_compiler "$compiler"; then
        echo "--mode unisycl --N 1024 --B 1 --gpus $devices --sweep $tasks_per_dev --csv $csv_file"
      else
        echo "--mode conventional --N 1024 --B 1 --gpus $devices --sweep $tasks_per_dev --csv $csv_file"
      fi
      ;;
    cwt:medium)
      if is_unisycl_compiler "$compiler"; then
        echo "--mode unisycl --N 4096 --B 1 --gpus $devices --sweep $tasks_per_dev --csv $csv_file"
      else
        echo "--mode conventional --N 4096 --B 1 --gpus $devices --sweep $tasks_per_dev --csv $csv_file"
      fi
      ;;
    *) return 1 ;;
  esac
}

problem_size_label() {
  local family="$1"
  local profile="$2"
  case "$family:$profile" in
    xsbench:small) echo "H-M small; event; repeats = 1" ;;
    xsbench:medium) echo "H-M large; event; repeats = 1" ;;
    kmeans:small) echo "clusters in [5, 8]; loops = 2" ;;
    kmeans:medium) echo "clusters in [5, 15]; loops = 50" ;;
    hotspot3D:small) echo "128 x 128 x 8 grid; 10 iterations" ;;
    hotspot3D:medium) echo "512 x 512 x 8 grid; 5000 iterations" ;;
    nbody:small) echo "4096 particles; 2 steps" ;;
    nbody:medium) echo "65536 particles; 10 steps" ;;
    cwt:small) echo "length 1024; batch 1; one sweep" ;;
    cwt:medium) echo "length 4096; batch 1; one sweep" ;;
    *) echo "-" ;;
  esac
}

split_axis_for() {
  local family="$1"
  case "$family" in
    xsbench) echo "events" ;;
    kmeans) echo "points" ;;
    hotspot3D) echo "rows_with_halo" ;;
    nbody) echo "particles" ;;
    cwt) echo "scales" ;;
    *) echo "-" ;;
  esac
}

implementation_style_for() {
  local compiler="$1"
  local runtime="$2"
  case "$compiler:$runtime" in
    unisycl:cuda) echo "unisycl_cuda" ;;
    unisycl:iris) echo "unisycl_iris" ;;
    unisycl_iris_taskgraph:iris) echo "unisycl_iris_taskgraph" ;;
    unisycl_iris_tiled:iris) echo "unisycl_iris_tiled" ;;
    *) echo "manual" ;;
  esac
}

task_graph_shape_for() {
  local family="$1"
  local compiler="${2:-}"
  case "$family:$compiler" in
    nbody:unisycl_iris_tiled) echo "replicated_input_output_tiles" ;;
    xsbench:*) echo "independent_lookup_chunks" ;;
    kmeans:*) echo "point_assignment_shards_with_global_reduction" ;;
    hotspot3D:*) echo "row_slabs_with_halo_exchange" ;;
    nbody:*) echo "replicated_input_particle_shards" ;;
    cwt:*) echo "scale_range_chunks_with_forward_inverse_phases" ;;
    *) echo "-" ;;
  esac
}

work_items_total_for() {
  local family="$1"
  local profile="$2"
  case "$family:$profile" in
    hotspot3D:small) echo "128" ;;
    hotspot3D:medium) echo "512" ;;
    nbody:small) echo "4096" ;;
    nbody:medium) echo "65536" ;;
    cwt:small) echo "1024" ;;
    cwt:medium) echo "4096" ;;
    *) echo "-" ;;
  esac
}

range_min_max() {
  local total="$1"
  local tasks_total="$2"
  if [[ "$total" == "-" || "$tasks_total" -le 0 ]]; then
    printf '%s,%s' "-" "-"
    return 0
  fi
  awk -v total="$total" -v tasks="$tasks_total" 'BEGIN {
    base = int(total / tasks);
    rem = total % tasks;
    min = base;
    max = base + (rem > 0 ? 1 : 0);
    printf "%d,%d", min, max;
  }'
}

env_prefix_for() {
  local family="$1"
  local compiler="$2"
  local runtime="$3"
  local policy="$4"
  local prefix="LD_LIBRARY_PATH=${RUNTIME_LD_LIBRARY_PATH}"

  case "$compiler" in
    dpcpp)
      prefix="${prefix} ONEAPI_DEVICE_SELECTOR=cuda:*"
      ;;
    adaptivecpp)
      prefix="${prefix} ACPP_VISIBILITY_MASK=cuda HIPSYCL_VISIBILITY_MASK=cuda"
      ;;
    unisycl|unisycl_iris_taskgraph|unisycl_iris_tiled)
      if [[ "$runtime" == "cuda" ]]; then
        prefix="${prefix} CHARM_SYCL_RTS=cuda"
      else
        prefix="${prefix} CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda"
        if [[ "$policy" != "default" ]]; then
          prefix="${prefix} UNISYCL_IRIS_POLICY=$policy"
        fi
      fi
      ;;
  esac

  if [[ "$family" == "cwt" ]]; then
    case "$compiler" in
      cuda) prefix="${prefix} CWT_BACKEND=CUDA CWT_IMPL=CUDA" ;;
      dpcpp) prefix="${prefix} CWT_BACKEND=CUDA CWT_IMPL=DPCPP" ;;
      adaptivecpp) prefix="${prefix} CWT_BACKEND=CUDA CWT_IMPL=AdaptiveCpp" ;;
      unisycl|unisycl_iris_taskgraph|unisycl_iris_tiled) prefix="${prefix} CWT_BACKEND=CUDA CWT_IMPL=UniSYCL" ;;
    esac
  fi

  printf '%s' "$prefix"
}

policy_values_for() {
  local family="$1"
  local compiler="$2"
  local runtime="$3"

  if ! is_unisycl_compiler "$compiler" || [[ "$runtime" != "iris" ]]; then
    echo "default"
    return 0
  fi

  if [[ -n "$IRIS_POLICIES" ]]; then
    echo "$IRIS_POLICIES"
    return 0
  fi

  case "$IRIS_POLICY_SET" in
    targeted|final)
      if [[ "$compiler" == "unisycl_iris_taskgraph" || "$compiler" == "unisycl_iris_tiled" ]]; then
        echo "depend ftf sdq"
        return 0
      fi
      case "$family" in
        xsbench) echo "depend ftf sdq" ;;
        kmeans) echo "ftf depend sdq" ;;
        hotspot3D) echo "ftf depend sdq" ;;
        nbody) echo "ftf depend sdq" ;;
        cwt) echo "ftf depend sdq" ;;
        *) echo "$IRIS_POLICY" ;;
      esac
      ;;
    all)
      echo "gpu roundrobin ftf depend data random sdq"
      ;;
    default)
      echo "default"
      ;;
    single|*)
      echo "$IRIS_POLICY"
      ;;
  esac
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

  [[ -n "$value" ]] || return 1
  METRIC_VALUE="$value"
  return 0
}

hotspot3d_rmse_threshold() {
  local profile="$1"
  case "$profile" in
    small) printf '%s' "${HOTSPOT3D_RMSE_THRESHOLD_SMALL_STRONG:-0.15}" ;;
    medium) printf '%s' "${HOTSPOT3D_RMSE_THRESHOLD_MEDIUM:-0.05}" ;;
    *) printf '%s' "${HOTSPOT3D_RMSE_THRESHOLD:-0.05}" ;;
  esac
}

hotspot3d_expected_rmse() {
  local profile="$1" devices="$2"
  case "$profile:$devices" in
    final:1) printf '%s' "${HOTSPOT3D_FINAL_EXPECTED_RMSE_G1:-0.1891639}" ;;
    final:2) printf '%s' "${HOTSPOT3D_FINAL_EXPECTED_RMSE_G2:-0.2440728}" ;;
    final:4) printf '%s' "${HOTSPOT3D_FINAL_EXPECTED_RMSE_G4:-0.5560608}" ;;
    final:6) printf '%s' "${HOTSPOT3D_FINAL_EXPECTED_RMSE_G6:-0.9057087}" ;;
    *) return 1 ;;
  esac
}

hotspot3d_rmse_tolerance() {
  local profile="$1"
  case "$profile" in
    final) printf '%s' "${HOTSPOT3D_FINAL_RMSE_TOLERANCE:-0.000001}" ;;
    *) printf '%s' "${HOTSPOT3D_RMSE_TOLERANCE:-0.000001}" ;;
  esac
}

validate_result() {
  local family="$1"
  local profile="$2"
  local log_file="$3"
  local devices="${4:-1}"
  local value="" threshold=""
  local expected="" tolerance=""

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
      if expected="$(hotspot3d_expected_rmse "$profile" "$devices" 2>/dev/null)"; then
        tolerance="$(hotspot3d_rmse_tolerance "$profile")"
        [[ -n "$value" ]] && awk -v v="$value" -v e="$expected" -v tol="$tolerance" 'BEGIN { d=v-e; if (d<0) d=-d; exit !(d <= tol) }'
      else
        threshold="$(hotspot3d_rmse_threshold "$profile")"
        [[ -n "$value" ]] && awk -v v="$value" -v t="$threshold" 'BEGIN { exit !((v + 0.0) < (t + 0.0)) }'
      fi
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

benchmark_env_for() {
  local family="$1"
  local compiler="$2"
  local devices="$3"
  local tasks_per_dev="$4"
  local extra_env="CUDA_VISIBLE_DEVICES=$(visible_devices_for "$devices")"

  case "$family" in
    xsbench)
      extra_env="$extra_env XSBENCH_GPUS=$devices"
      if [[ "$compiler" == "unisycl_iris_taskgraph" ]]; then
        extra_env="$extra_env XSBENCH_USY_IRIS_DEVICES=$devices XSBENCH_USY_IRIS_TASKS_PER_DEV=$tasks_per_dev XSBENCH_USY_IRIS_TASKS=$((devices * tasks_per_dev))"
      elif [[ "$compiler" == "unisycl" ]]; then
        extra_env="$extra_env XSBENCH_USY_TASKS=$((devices * tasks_per_dev))"
      fi
      ;;
    kmeans)
      extra_env="$extra_env KMEANS_GPUS=$devices KMEANS_TASKS_PER_DEV=$tasks_per_dev"
      ;;
    hotspot3D)
      extra_env="$extra_env HOTSPOT3D_GPUS=$devices HOTSPOT3D_TASKS_PER_DEV=$tasks_per_dev"
      ;;
    nbody)
      extra_env="$extra_env NBODY_GPUS=$devices NBODY_TASKS_PER_DEV=$tasks_per_dev"
      [[ "$compiler" == "unisycl_iris_tiled" ]] && extra_env="$extra_env NBODY_TILE_MULTIPLIER=${NBODY_TILE_MULTIPLIER:-4}"
      ;;
  esac

  printf '%s' "$extra_env"
}

run_one() {
  local family="$1"
  local compiler="$2"
  local runtime="$3"
  local profile="$4"
  local devices="$5"
  local tasks_per_dev="$6"
  local policy="$7"
  local repeat_index="$8"
  local source_dir artifact_path label run_log csv_file start_ts stop_ts elapsed rc status_text
  local args env_prefix extra_env cmd split_axis problem_size work_total tasks_total minmax work_min work_max policy_value
  local implementation_style task_graph_shape

  implementation_style="$(implementation_style_for "$compiler" "$runtime")"
  task_graph_shape="$(task_graph_shape_for "$family" "$compiler")"
  source_dir="$(csv_field "$family" "$compiler" 3)"
  artifact_path="$(csv_field "$family" "$compiler" 6)"
  artifact_path="$(absolute_path_for "$artifact_path")"
  if [[ -z "$source_dir" || -z "$artifact_path" || ! -x "$artifact_path" ]]; then
    split_axis="$(split_axis_for "$family")"
    problem_size="$(problem_size_label "$family" "$profile")"
    work_total="$(work_items_total_for "$family" "$profile")"
    tasks_total=$((devices * tasks_per_dev))
    minmax="$(range_min_max "$work_total" "$tasks_total")"
    work_min="${minmax%,*}"
    work_max="${minmax#*,}"
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,compile_missing,0.000000,-,-,-,-,-,"%s",%s,%s,%s,%s,-,-,-,%s,%s,%s\n' \
      "$family" "$compiler" "$runtime" "$profile" "$devices" "$tasks_per_dev" "$tasks_total" \
      "$implementation_style" "$task_graph_shape" \
      "${family}.${compiler}.${runtime}.${profile}.g${devices}.t${tasks_per_dev}" "$problem_size" \
      "$split_axis" "$work_total" "$work_min" "$work_max" "$IRIS_POLICY_SET" "$repeat_index" "$WARMUP_RUNS" >>"$SUMMARY_FILE"
    return 1
  fi

  label="${family}.${compiler}.${runtime}.${policy}.${profile}.g${devices}.t${tasks_per_dev}.r${repeat_index}"
  run_log="$ABS_LOG_DIR/${label}.run.log"
  csv_file="$ABS_LOG_DIR/${label}.csv"
  args="$(args_for "$family" "$compiler" "$profile" "$devices" "$tasks_per_dev" "$csv_file")" || return 1
  env_prefix="$(env_prefix_for "$family" "$compiler" "$runtime" "$policy")"
  extra_env="$(benchmark_env_for "$family" "$compiler" "$devices" "$tasks_per_dev")"
  split_axis="$(split_axis_for "$family")"
  problem_size="$(problem_size_label "$family" "$profile")"
  work_total="$(work_items_total_for "$family" "$profile")"
  tasks_total=$((devices * tasks_per_dev))
  minmax="$(range_min_max "$work_total" "$tasks_total")"
  work_min="${minmax%,*}"
  work_max="${minmax#*,}"
  policy_value="-"
  is_unisycl_compiler "$compiler" && [[ "$runtime" == "iris" ]] && policy_value="$policy"

  printf '== %s ==\n' "$label"

  rm -f "$csv_file"
  start_ts="$(timestamp_now)"
  rc=0
  (
    cd "$source_dir" || exit 1
    cmd="env $extra_env $env_prefix $artifact_path $args"
    echo "[run] $cmd"
    if [[ "$RUN_TIMEOUT" -gt 0 ]]; then
      eval "timeout $RUN_TIMEOUT $cmd" </dev/null
    else
      eval "$cmd" </dev/null
    fi
  ) >"$run_log" 2>&1 || rc=$?
  stop_ts="$(timestamp_now)"
  elapsed="$(seconds_between "$start_ts" "$stop_ts")"

  status_text="pass"
  if [[ "$rc" -eq 0 ]]; then
    if ! parse_metric "$family" "$run_log"; then
      status_text="fail_metric"
      rc=1
    elif ! validate_result "$family" "$profile" "$run_log" "$devices"; then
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

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"%s",%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$family" "$compiler" "$runtime" "$profile" "$devices" "$tasks_per_dev" "$tasks_total" \
    "$implementation_style" "$task_graph_shape" "$label" "$status_text" "$elapsed" \
    "${METRIC_NAME:--}" "${METRIC_VALUE:--}" "${METRIC_UNITS:--}" \
    "${CHECK_NAME:--}" "${CHECK_VALUE:--}" "$problem_size" "$split_axis" "$work_total" "$work_min" "$work_max" \
    "$policy_value" "$run_log" "$artifact_path" "$IRIS_POLICY_SET" "$repeat_index" "$WARMUP_RUNS" >>"$SUMMARY_FILE"

  [[ "$rc" -eq 0 ]]
}

warmup_one() {
  local family="$1"
  local compiler="$2"
  local runtime="$3"
  local profile="$4"
  local devices="$5"
  local tasks_per_dev="$6"
  local policy="$7"
  local warmup_index="$8"
  local source_dir artifact_path label run_log csv_file args env_prefix extra_env cmd rc=0

  source_dir="$(csv_field "$family" "$compiler" 3)"
  artifact_path="$(csv_field "$family" "$compiler" 6)"
  artifact_path="$(absolute_path_for "$artifact_path")"
  [[ -n "$source_dir" && -n "$artifact_path" && -x "$artifact_path" ]] || return 0

  label="warmup.${family}.${compiler}.${runtime}.${policy}.${profile}.g${devices}.t${tasks_per_dev}.w${warmup_index}"
  run_log="$ABS_LOG_DIR/${label}.run.log"
  csv_file="$ABS_LOG_DIR/${label}.csv"
  args="$(args_for "$family" "$compiler" "$profile" "$devices" "$tasks_per_dev" "$csv_file")" || return 0
  env_prefix="$(env_prefix_for "$family" "$compiler" "$runtime" "$policy")"
  extra_env="$(benchmark_env_for "$family" "$compiler" "$devices" "$tasks_per_dev")"

  printf '== %s ==\n' "$label"
  rm -f "$csv_file"
  (
    cd "$source_dir" || exit 1
    cmd="env $extra_env $env_prefix $artifact_path $args"
    echo "[warmup] $cmd"
    if [[ "$RUN_TIMEOUT" -gt 0 ]]; then
      eval "timeout $RUN_TIMEOUT $cmd" </dev/null
    else
      eval "$cmd" </dev/null
    fi
  ) >"$run_log" 2>&1 || rc=$?

  return "$rc"
}

write_summary_pointer() {
  {
    printf '\nMulti-device runtime summary\n'
    printf 'runtime_results=%s\n' "$SUMMARY_FILE"
    printf 'profiles=%s\n' "$RUN_PROFILES"
    printf 'compilers=%s\n' "$RUN_COMPILERS"
    printf 'devices=%s\n' "$DEVICE_COUNTS"
    printf 'tasks_per_dev_values=%s\n' "$TASKS_PER_DEV_VALUES"
    printf 'warmup_runs=%s\n' "$WARMUP_RUNS"
    printf 'measured_runs=%s\n' "$MEASURED_RUNS"
    printf 'iris_policy_set=%s\n' "$IRIS_POLICY_SET"
  } >"$SUMMARY_TXT"
}

status=0

if [[ ! -f "$COMPILE_RESULTS_FILE" ]]; then
  echo "Missing compile results: $COMPILE_RESULTS_FILE" >&2
  exit 1
fi

printf 'benchmark,compiler,runtime,profile,devices,tasks_per_dev,tasks_total,implementation_style,task_graph_shape,label,status,wall_seconds,metric_name,metric_value,metric_units,check_name,check_value,problem_size,split_axis,work_items_total,work_items_per_task_min,work_items_per_task_max,iris_policy,log_path,binary_path,policy_set,repeat_index,warmup_count\n' >"$SUMMARY_FILE"

for family in xsbench kmeans hotspot3D nbody cwt; do
  should_run_benchmark "$family" || continue
  for compiler in cuda dpcpp adaptivecpp unisycl unisycl_iris_taskgraph unisycl_iris_tiled; do
    should_run_compiler "$compiler" || continue
    compiler_supported_for "$family" "$compiler" || continue
    runtimes="default"
    is_unisycl_compiler "$compiler" && runtimes="$USY_RUNTIMES"
    for runtime in $runtimes; do
      policies="$(policy_values_for "$family" "$compiler" "$runtime")"
      for profile in $RUN_PROFILES; do
        for devices in $DEVICE_COUNTS; do
          for tasks_per_dev in $TASKS_PER_DEV_VALUES; do
            for policy in $policies; do
              for warmup_index in $(seq 1 "$WARMUP_RUNS"); do
                warmup_one "$family" "$compiler" "$runtime" "$profile" "$devices" "$tasks_per_dev" "$policy" "$warmup_index" || true
              done
              for repeat_index in $(seq 1 "$MEASURED_RUNS"); do
                if ! run_one "$family" "$compiler" "$runtime" "$profile" "$devices" "$tasks_per_dev" "$policy" "$repeat_index"; then
                  status=1
                fi
              done
            done
          done
        done
      done
    done
  done
done

write_summary_pointer

if [[ -x "$ROOT_DIR/analyze_multi_device_results.py" ]]; then
  "$ROOT_DIR/analyze_multi_device_results.py" "$RESULTS_DIR" || status=1
elif [[ -f "$ROOT_DIR/analyze_multi_device_results.py" ]]; then
  python3 "$ROOT_DIR/analyze_multi_device_results.py" "$RESULTS_DIR" || status=1
fi

exit "$status"
