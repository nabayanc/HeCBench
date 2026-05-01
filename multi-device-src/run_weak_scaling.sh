#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
if [[ -n "${RUN_ID:-}" && -z "${RESULTS_DIR:-}" ]]; then
  DEFAULT_RESULTS_DIR="$RESULTS_ROOT/$RUN_ID"
else
  DEFAULT_RESULTS_DIR="$RESULTS_ROOT/latest_weak_scaling"
  if [[ -L "$DEFAULT_RESULTS_DIR" ]]; then
    DEFAULT_RESULTS_DIR="$(readlink -f "$DEFAULT_RESULTS_DIR")"
  fi
fi
RESULTS_DIR="${RESULTS_DIR:-$DEFAULT_RESULTS_DIR}"
LOG_DIR="${LOG_DIR:-$RESULTS_DIR/runtime_logs}"
SUMMARY_FILE="${SUMMARY_FILE:-$RESULTS_DIR/runtime_results.csv}"
SUMMARY_TXT="${SUMMARY_TXT:-$RESULTS_DIR/summary.txt}"
COMPILE_RESULTS_FILE="${COMPILE_RESULTS_FILE:-$RESULTS_DIR/compile_results.csv}"
RUN_TIMEOUT="${RUN_TIMEOUT:-900}"
RUN_PROFILES="${RUN_PROFILES:-small medium}"
RUN_COMPILERS="${RUN_COMPILERS:-cuda dpcpp adaptivecpp unisycl unisycl_iris_taskgraph unisycl_iris_tiled}"
DEVICE_COUNTS="${DEVICE_COUNTS:-1 2 4 6}"
TASKS_PER_DEV_VALUES="${TASKS_PER_DEV_VALUES:-1 2 4 8}"
BENCHMARKS="${BENCHMARKS:-xsbench kmeans hotspot3D nbody cwt}"
IRIS_POLICIES="${IRIS_POLICIES:-}"
IRIS_POLICY_SET="${IRIS_POLICY_SET:-targeted}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
MEASURED_RUNS="${MEASURED_RUNS:-3}"
XSBENCH_FINAL_SIZE="${XSBENCH_FINAL_SIZE:-large}"
XSBENCH_FINAL_LOOKUPS_PER_GPU="${XSBENCH_FINAL_LOOKUPS_PER_GPU:-17000000}"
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
    if [[ -n "$joined" ]]; then joined="${joined}:$dir"; else joined="$dir"; fi
  done
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    if [[ -n "$joined" ]]; then joined="${joined}:${LD_LIBRARY_PATH}"; else joined="${LD_LIBRARY_PATH}"; fi
  fi
  printf '%s' "$joined"
}

RUNTIME_LD_LIBRARY_PATH="$(join_ld_library_path)"

timestamp_now() { date +%s.%N; }
seconds_between() { awk -v start="$1" -v stop="$2" 'BEGIN { printf "%.6f", (stop - start) }'; }

csv_field() {
  local family="$1" compiler="$2" field="$3"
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

contains_word() {
  local needle="$1" word
  shift
  for word in "$@"; do [[ "$word" == "$needle" ]] && return 0; done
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

iris_policy_values_for() {
  local family="$1" compiler="$2"
  if ! is_unisycl_compiler "$compiler"; then
    echo "default"
    return 0
  fi
  if [[ -n "$IRIS_POLICIES" ]]; then
    echo "$IRIS_POLICIES"
    return 0
  fi

  case "$IRIS_POLICY_SET" in
    all)
      echo "gpu roundrobin ftf depend data random sdq"
      ;;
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
        *) echo "ftf depend sdq" ;;
      esac
      ;;
    legacy)
      echo "gpu roundrobin ftf"
      ;;
    single)
      echo "${IRIS_POLICY:-gpu}"
      ;;
    *)
      echo "Unknown IRIS_POLICY_SET='$IRIS_POLICY_SET' (expected all, targeted, legacy, or single)" >&2
      return 1
      ;;
  esac
}

ensure_inputs_for() {
  local family="$1"
  case "$family" in
    kmeans|hotspot3D)
      python3 "$ROOT_DIR/generate_weak_scaling_inputs.py" --root "$ROOT_DIR" --benchmarks "$family"
      ;;
  esac
}

visible_devices_for() {
  local devices="$1" visible="" idx
  for ((idx = 0; idx < devices; ++idx)); do
    [[ -n "$visible" ]] && visible+=","
    visible+="$idx"
  done
  printf '%s' "$visible"
}

xsbench_lookups() {
  awk -v d="$1" 'BEGIN { printf "%d", 17000000 * d }'
}

xsbench_final_lookups() {
  awk -v d="$1" -v base="$XSBENCH_FINAL_LOOKUPS_PER_GPU" 'BEGIN { printf "%d", base * d }'
}

hotspot_side() {
  local profile="$1" devices="$2"
  case "$profile:$devices" in
    small:1) echo 128 ;; small:2) echo 181 ;; small:4) echo 256 ;; small:6) echo 314 ;;
    medium:1) echo 512 ;; medium:2) echo 724 ;; medium:4) echo 1024 ;; medium:6) echo 1254 ;;
    final:1) echo "$HOTSPOT3D_FINAL_SIDE" ;;
    final:2|final:4|final:6)
      awk -v base="$HOTSPOT3D_FINAL_SIDE" -v dev="$devices" 'BEGIN { printf "%d", int(base * sqrt(dev) + 0.5) }'
      ;;
    *) return 1 ;;
  esac
}

nbody_particles() {
  local profile="$1" devices="$2"
  case "$profile:$devices" in
    small:1) echo 4096 ;; small:2) echo 5888 ;; small:4) echo 8192 ;; small:6) echo 9984 ;;
    medium:1) echo 65536 ;; medium:2) echo 92672 ;; medium:4) echo 131072 ;; medium:6) echo 160512 ;;
    final:1) echo "$NBODY_FINAL_PARTICLES" ;;
    final:2|final:4|final:6)
      awk -v base="$NBODY_FINAL_PARTICLES" -v dev="$devices" 'BEGIN { printf "%d", int(base * sqrt(dev) + 0.5) }'
      ;;
    *) return 1 ;;
  esac
}

cwt_n_for() {
  case "$1" in
    small) echo 1024 ;;
    medium) echo 4096 ;;
    final) echo "$CWT_FINAL_N" ;;
    *) return 1 ;;
  esac
}

weak_scale_factor_for() {
  local family="$1" profile="$2" devices="$3"
  case "$family" in
    xsbench|kmeans|cwt) echo "$devices" ;;
    hotspot3D)
      local side base
      side="$(hotspot_side "$profile" "$devices")"
      if [[ "$profile" == "small" ]]; then
        base=128
      elif [[ "$profile" == "medium" ]]; then
        base=512
      else
        base="$HOTSPOT3D_FINAL_SIDE"
      fi
      awk -v s="$side" -v b="$base" 'BEGIN { printf "%.6f", (s*s)/(b*b) }'
      ;;
    nbody)
      local n base
      n="$(nbody_particles "$profile" "$devices")"
      if [[ "$profile" == "small" ]]; then
        base=4096
      elif [[ "$profile" == "medium" ]]; then
        base=65536
      else
        base="$NBODY_FINAL_PARTICLES"
      fi
      awk -v n="$n" -v b="$base" 'BEGIN { printf "%.6f", (n*n)/(b*b) }'
      ;;
    *) echo "$devices" ;;
  esac
}

work_items_total_for() {
  local family="$1" profile="$2" devices="$3" tasks_per_dev="${4:-1}"
  case "$family" in
    xsbench)
      if [[ "$profile" == "final" ]]; then
        xsbench_final_lookups "$devices"
      else
        xsbench_lookups "$devices"
      fi
      ;;
    kmeans) awk -v d="$devices" 'BEGIN { printf "%d", 494020 * d }' ;;
    hotspot3D)
      local side
      side="$(hotspot_side "$profile" "$devices")"
      awk -v s="$side" 'BEGIN { printf "%d", s * s * 8 }'
      ;;
    nbody)
      local n steps
      n="$(nbody_particles "$profile" "$devices")"
      [[ "$profile" == "small" ]] && steps=2 || steps=10
      awk -v n="$n" -v steps="$steps" 'BEGIN { printf "%.0f", n * n * steps }'
      ;;
    cwt)
      local n sweep
      n="$(cwt_n_for "$profile")"
      sweep="$tasks_per_dev"
      [[ "$profile" == "final" ]] && sweep="$CWT_FINAL_SWEEP"
      awk -v n="$n" -v d="$devices" -v sweep="$sweep" 'BEGIN { printf "%.0f", n * n * d * sweep }'
      ;;
    *) echo "-" ;;
  esac
}

args_for() {
  local family="$1" compiler="$2" profile="$3" devices="$4" tasks_per_dev="$5" csv_file="$6"
  case "$family:$profile" in
    xsbench:small) echo "-s small -m event -l $(xsbench_lookups "$devices") -r 1" ;;
    xsbench:medium) echo "-s large -m event -l $(xsbench_lookups "$devices") -r 1" ;;
    xsbench:final) echo "-s $XSBENCH_FINAL_SIZE -m event -l $(xsbench_final_lookups "$devices") -r 1" ;;
    kmeans:small) echo "-r -n 5 -m 8 -l 2 -o -i data/weak_scaling/kmeans/kdd_cup_x${devices}" ;;
    kmeans:medium) echo "-r -n 5 -m 15 -l 50 -o -i data/weak_scaling/kmeans/kdd_cup_x${devices}" ;;
    kmeans:final) echo "-r -n $KMEANS_FINAL_MIN_K -m $KMEANS_FINAL_MAX_K -l $KMEANS_FINAL_LOOPS -o -i data/weak_scaling/kmeans/kdd_cup_x${devices}" ;;
    hotspot3D:small|hotspot3D:medium)
      local side
      side="$(hotspot_side "$profile" "$devices")"
      echo "$side 8 $([[ "$profile" == "small" ]] && echo 10 || echo 5000) data/weak_scaling/hotspot3D/${profile}_g${devices}/power data/weak_scaling/hotspot3D/${profile}_g${devices}/temp output.out"
      ;;
    hotspot3D:final)
      local side
      side="$(hotspot_side "$profile" "$devices")"
      echo "$side $HOTSPOT3D_FINAL_LAYERS $HOTSPOT3D_FINAL_ITERS data/weak_scaling/hotspot3D/final_g${devices}/power data/weak_scaling/hotspot3D/final_g${devices}/temp output.out"
      ;;
    nbody:small) echo "$(nbody_particles "$profile" "$devices") 2" ;;
    nbody:medium) echo "$(nbody_particles "$profile" "$devices") 10" ;;
    nbody:final) echo "$(nbody_particles "$profile" "$devices") $NBODY_FINAL_STEPS" ;;
    cwt:small|cwt:medium)
      local n mode
      n="$(cwt_n_for "$profile")"
      is_unisycl_compiler "$compiler" && mode=unisycl || mode=conventional
      echo "--mode $mode --N $n --B $devices --gpus $devices --sweep $tasks_per_dev --csv $csv_file"
      ;;
    cwt:final)
      local n mode
      n="$(cwt_n_for "$profile")"
      is_unisycl_compiler "$compiler" && mode=unisycl || mode=conventional
      echo "--mode $mode --N $n --B $devices --gpus $devices --sweep $CWT_FINAL_SWEEP --csv $csv_file"
      ;;
    *) return 1 ;;
  esac
}

problem_size_label() {
  local family="$1" profile="$2" devices="$3"
  case "$family:$profile" in
    xsbench:small) echo "H-M small; event lookups=$(xsbench_lookups "$devices")" ;;
    xsbench:medium) echo "H-M large; event lookups=$(xsbench_lookups "$devices")" ;;
    xsbench:final) echo "H-M ${XSBENCH_FINAL_SIZE}; event lookups=$(xsbench_final_lookups "$devices")" ;;
    kmeans:small) echo "kdd_cup x${devices}; clusters in [5, 8]; loops=2" ;;
    kmeans:medium) echo "kdd_cup x${devices}; clusters in [5, 15]; loops=50" ;;
    kmeans:final) echo "kdd_cup x${devices}; clusters in [$KMEANS_FINAL_MIN_K, $KMEANS_FINAL_MAX_K]; loops=$KMEANS_FINAL_LOOPS" ;;
    hotspot3D:small|hotspot3D:medium) echo "$(hotspot_side "$profile" "$devices") x $(hotspot_side "$profile" "$devices") x 8 grid" ;;
    hotspot3D:final) echo "$(hotspot_side "$profile" "$devices") x $(hotspot_side "$profile" "$devices") x $HOTSPOT3D_FINAL_LAYERS grid; $HOTSPOT3D_FINAL_ITERS iterations" ;;
    nbody:small) echo "$(nbody_particles "$profile" "$devices") particles; 2 steps" ;;
    nbody:medium) echo "$(nbody_particles "$profile" "$devices") particles; 10 steps" ;;
    nbody:final) echo "$(nbody_particles "$profile" "$devices") particles; $NBODY_FINAL_STEPS steps" ;;
    cwt:small|cwt:medium) echo "N=$(cwt_n_for "$profile"); B=$devices" ;;
    cwt:final) echo "N=$(cwt_n_for "$profile"); B=$devices; sweep=$CWT_FINAL_SWEEP" ;;
    *) echo "-" ;;
  esac
}

split_axis_for() {
  case "$1" in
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
  case "$compiler" in
    unisycl) echo "unisycl_iris_coarse" ;;
    unisycl_iris_taskgraph) echo "unisycl_iris_taskgraph" ;;
    unisycl_iris_tiled) echo "unisycl_iris_tiled" ;;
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

env_prefix_for() {
  local family="$1" compiler="$2" policy="$3" prefix="LD_LIBRARY_PATH=${RUNTIME_LD_LIBRARY_PATH}"
  case "$compiler" in
    dpcpp) prefix="${prefix} ONEAPI_DEVICE_SELECTOR=cuda:*" ;;
    adaptivecpp) prefix="${prefix} ACPP_VISIBILITY_MASK=cuda HIPSYCL_VISIBILITY_MASK=cuda" ;;
    unisycl|unisycl_iris_taskgraph|unisycl_iris_tiled)
      prefix="${prefix} CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda"
      [[ "$policy" != "default" ]] && prefix="${prefix} UNISYCL_IRIS_POLICY=$policy"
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

extra_env_for() {
  local family="$1" compiler="$2" devices="$3" tasks_per_dev="$4"
  local extra="CUDA_VISIBLE_DEVICES=$(visible_devices_for "$devices")"
  case "$family" in
    xsbench)
      extra="$extra XSBENCH_GPUS=$devices"
      if [[ "$compiler" == "unisycl_iris_taskgraph" ]]; then
        extra="$extra XSBENCH_USY_IRIS_DEVICES=$devices XSBENCH_USY_IRIS_TASKS_PER_DEV=$tasks_per_dev XSBENCH_USY_IRIS_TASKS=$((devices * tasks_per_dev))"
      elif [[ "$compiler" == "unisycl" ]]; then
        extra="$extra XSBENCH_USY_TASKS=$((devices * tasks_per_dev))"
      else
        extra="$extra XSBENCH_TASKS_PER_DEV=$tasks_per_dev"
      fi
      ;;
    kmeans) extra="$extra KMEANS_GPUS=$devices KMEANS_TASKS_PER_DEV=$tasks_per_dev" ;;
    hotspot3D) extra="$extra HOTSPOT3D_GPUS=$devices HOTSPOT3D_TASKS_PER_DEV=$tasks_per_dev" ;;
    nbody)
      extra="$extra NBODY_GPUS=$devices NBODY_TASKS_PER_DEV=$tasks_per_dev"
      [[ "$compiler" == "unisycl_iris_tiled" ]] && extra="$extra NBODY_TILE_MULTIPLIER=${NBODY_TILE_MULTIPLIER:-4}"
      ;;
  esac
  printf '%s' "$extra"
}

parse_metric() {
  local family="$1" log_file="$2" value=""
  METRIC_NAME=""
  METRIC_UNITS=""
  case "$family" in
    xsbench)
      value="$(sed -n 's/.*Runtime (no verify):[[:space:]]*\([0-9.][0-9.]*\).*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="runtime_no_verify"; METRIC_UNITS="s" ;;
    kmeans)
      value="$(sed -n 's/.*Kmeans core timing:[[:space:]]*\([0-9.][0-9.]*\)[[:space:]]*ms.*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="core_timing"; METRIC_UNITS="s"
      [[ -n "$value" ]] && value="$(awk -v v="$value" 'BEGIN { printf "%.6f", v / 1000.0 }')" ;;
    hotspot3D)
      value="$(sed -n 's/.*Device offloading time:[[:space:]]*\([0-9.][0-9.]*\)[[:space:]]*(s).*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="device_offloading_time"; METRIC_UNITS="s" ;;
    nbody)
      value="$(sed -n 's/.*# Total Time (s)[[:space:]]*:[[:space:]]*\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="total_time"; METRIC_UNITS="s" ;;
    cwt)
      value="$(sed -n 's/.*total_wall_s=\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      METRIC_NAME="total_wall"; METRIC_UNITS="s" ;;
    *) return 1 ;;
  esac
  [[ -n "$value" ]] || return 1
  METRIC_VALUE="$value"
}

hotspot3d_rmse_threshold() {
  local profile="$1"
  case "$profile" in
    small) printf '%s' "${HOTSPOT3D_RMSE_THRESHOLD_SMALL_WEAK:-0.20}" ;;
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
  local family="$1" profile="$2" log_file="$3" devices="${4:-1}" value="" expected="" threshold="" tolerance=""
  CHECK_NAME=""; CHECK_VALUE=""
  case "$family" in
    xsbench)
      CHECK_NAME="checksum"
      grep -q 'Verification checksum: .* (Valid)' "$log_file" && CHECK_VALUE="valid" && return 0
      CHECK_VALUE="invalid"; return 1 ;;
    kmeans)
      value="$(sed -n 's/.*Best number of clusters is[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$log_file" | tail -n1)"
      CHECK_NAME="best_k"; CHECK_VALUE="${value:--}"
      case "$profile" in
        small) expected="${KMEANS_EXPECTED_SMALL_BEST_K:-8}" ;;
        medium) expected="${KMEANS_EXPECTED_MEDIUM_BEST_K:-15}" ;;
        *) expected="" ;;
      esac
      [[ -n "$value" ]] || return 1
      [[ -z "$expected" || "$value" == "$expected" ]] ;;
    hotspot3D)
      value="$(sed -n 's/.*Root-mean-square error:[[:space:]]*\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      CHECK_NAME="rmse"; CHECK_VALUE="${value:--}"
      if expected="$(hotspot3d_expected_rmse "$profile" "$devices" 2>/dev/null)"; then
        tolerance="$(hotspot3d_rmse_tolerance "$profile")"
        [[ -n "$value" ]] && awk -v v="$value" -v e="$expected" -v tol="$tolerance" 'BEGIN { d=v-e; if (d<0) d=-d; exit !(d <= tol) }'
      else
        threshold="$(hotspot3d_rmse_threshold "$profile")"
        [[ -n "$value" ]] && awk -v v="$value" -v t="$threshold" 'BEGIN { exit !((v + 0.0) < (t + 0.0)) }'
      fi ;;
    nbody)
      value="$(sed -n 's/.*# Total Energy[[:space:]]*:[[:space:]]*\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      CHECK_NAME="total_energy"; CHECK_VALUE="${value:--}"
      [[ -n "$value" ]] && awk -v v="$value" 'BEGIN { exit !((v + 0.0) > 0.1) }' ;;
    cwt)
      value="$(sed -n 's/.*rel_err=\([0-9.eE+-][0-9.eE+-]*\).*/\1/p' "$log_file" | tail -n1)"
      CHECK_NAME="rel_err"; CHECK_VALUE="${value:--}"
      grep -q 'finite(cwt)=1' "$log_file" && grep -q 'finite(out)=1' "$log_file" ;;
    *) return 0 ;;
  esac
}

run_one() {
  local family="$1" compiler="$2" profile="$3" devices="$4" tasks_per_dev="$5" policy="$6" repeat_index="$7" warmup_prefix="$8"
  local source_dir artifact_path runtime label run_log csv_file args env_prefix extra_env cmd rc start_ts stop_ts elapsed
  local status_text weak_scale work_total work_per_gpu problem_size split_axis implementation_style task_graph_shape policy_value

  runtime="default"
  is_unisycl_compiler "$compiler" && runtime="iris"
  source_dir="$(csv_field "$family" "$compiler" 3)"
  artifact_path="$(csv_field "$family" "$compiler" 6)"
  artifact_path="$(absolute_path_for "$artifact_path")"
  [[ -n "$source_dir" && -n "$artifact_path" && -x "$artifact_path" ]] || return 1

  label="${warmup_prefix}${family}.${compiler}.${runtime}.${policy}.${profile}.weak.g${devices}.t${tasks_per_dev}.r${repeat_index}"
  run_log="$ABS_LOG_DIR/${label}.run.log"
  csv_file="$ABS_LOG_DIR/${label}.csv"
  args="$(args_for "$family" "$compiler" "$profile" "$devices" "$tasks_per_dev" "$csv_file")" || return 1
  env_prefix="$(env_prefix_for "$family" "$compiler" "$policy")"
  extra_env="$(extra_env_for "$family" "$compiler" "$devices" "$tasks_per_dev")"
  weak_scale="$(weak_scale_factor_for "$family" "$profile" "$devices")"
  work_total="$(work_items_total_for "$family" "$profile" "$devices" "$tasks_per_dev")"
  work_per_gpu="$(awk -v w="$work_total" -v d="$devices" 'BEGIN { if (w == "-") print "-"; else printf "%.6f", w / d }')"
  problem_size="$(problem_size_label "$family" "$profile" "$devices")"
  split_axis="$(split_axis_for "$family")"
  implementation_style="$(implementation_style_for "$compiler")"
  task_graph_shape="$(task_graph_shape_for "$family" "$compiler")"
  policy_value="-"
  is_unisycl_compiler "$compiler" && policy_value="$policy"

  printf '== %s ==\n' "$label"
  rm -f "$csv_file"
  start_ts="$(timestamp_now)"
  rc=0
  (
    cd "$ROOT_DIR" || exit 1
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

  [[ -n "$warmup_prefix" ]] && return 0

  status_text="pass"
  if [[ "$rc" -eq 0 ]]; then
    if ! parse_metric "$family" "$run_log"; then
      status_text="fail_metric"; rc=1
    elif ! validate_result "$family" "$profile" "$run_log" "$devices"; then
      status_text="fail_check"; rc=1
    fi
  else
    status_text="fail"; METRIC_NAME="-"; METRIC_VALUE="-"; METRIC_UNITS="-"; CHECK_NAME="-"; CHECK_VALUE="-"
  fi

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"%s",%s,%s,%s,%s,%s,%s,%s,"%s",%s,%s,%s,%s,%s,%s,%s\n' \
    "$family" "$compiler" "$runtime" "$profile" "$devices" "$tasks_per_dev" "$((devices * tasks_per_dev))" \
    "$implementation_style" "$task_graph_shape" "$policy_value" "$label" "$status_text" "$elapsed" \
    "$METRIC_NAME" "$METRIC_VALUE" "$METRIC_UNITS" "$CHECK_NAME" "$CHECK_VALUE" "weak" "$weak_scale" \
    "$work_total" "$work_per_gpu" "$problem_size" "$split_axis" "$run_log" "$artifact_path" "$repeat_index" "$WARMUP_RUNS" "$MEASURED_RUNS" >>"$SUMMARY_FILE"

  [[ "$rc" -eq 0 ]]
}

if [[ ! -f "$COMPILE_RESULTS_FILE" ]]; then
  echo "Missing compile results: $COMPILE_RESULTS_FILE" >&2
  exit 1
fi

printf 'benchmark,compiler,runtime,profile,devices,tasks_per_dev,tasks_total,implementation_style,task_graph_shape,iris_policy,label,status,wall_seconds,metric_name,metric_value,metric_units,check_name,check_value,scaling_mode,weak_scale_factor,work_items_total,work_items_per_gpu_nominal,problem_size,split_axis,log_path,binary_path,repeat_index,warmup_count,measured_runs\n' >"$SUMMARY_FILE"

status=0
read -r -a compiler_list <<<"$RUN_COMPILERS"
read -r -a benchmark_list <<<"$BENCHMARKS"

for family in xsbench kmeans hotspot3D nbody cwt; do
  contains_word "$family" "${benchmark_list[@]}" || continue
  ensure_inputs_for "$family"
  for compiler in cuda dpcpp adaptivecpp unisycl unisycl_iris_taskgraph unisycl_iris_tiled; do
    contains_word "$compiler" "${compiler_list[@]}" || continue
    compiler_supported_for "$family" "$compiler" || continue
    policies="$(iris_policy_values_for "$family" "$compiler")" || exit 1
    for profile in $RUN_PROFILES; do
      for devices in $DEVICE_COUNTS; do
        for tasks_per_dev in $TASKS_PER_DEV_VALUES; do
          for policy in $policies; do
            for warmup_index in $(seq 1 "$WARMUP_RUNS"); do
              run_one "$family" "$compiler" "$profile" "$devices" "$tasks_per_dev" "$policy" "$warmup_index" "warmup." || true
            done
            for repeat_index in $(seq 1 "$MEASURED_RUNS"); do
              run_one "$family" "$compiler" "$profile" "$devices" "$tasks_per_dev" "$policy" "$repeat_index" "" || status=1
            done
          done
        done
      done
    done
  done
done

{
  printf '\nMulti-device weak-scaling runtime summary\n'
  printf 'runtime_results=%s\n' "$SUMMARY_FILE"
  printf 'profiles=%s\n' "$RUN_PROFILES"
  printf 'compilers=%s\n' "$RUN_COMPILERS"
  printf 'benchmarks=%s\n' "$BENCHMARKS"
  printf 'devices=%s\n' "$DEVICE_COUNTS"
  printf 'tasks_per_dev_values=%s\n' "$TASKS_PER_DEV_VALUES"
  printf 'iris_policy_set=%s\n' "$IRIS_POLICY_SET"
  printf 'iris_policies_override=%s\n' "${IRIS_POLICIES:-<none>}"
  printf 'warmup_runs=%s\n' "$WARMUP_RUNS"
  printf 'measured_runs=%s\n' "$MEASURED_RUNS"
} >>"$SUMMARY_TXT"

python3 "$ROOT_DIR/analyze_weak_scaling_results.py" "$RESULTS_DIR" || status=1
exit "$status"
