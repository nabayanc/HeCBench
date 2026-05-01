#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
RUN_ID="${RUN_ID:-20260426_milan2_unisycl_smokes}"
RESULTS_DIR="${RESULTS_DIR:-$RESULTS_ROOT/$RUN_ID}"
COMPILE_LOG_DIR="$RESULTS_DIR/compile_logs"
RUNTIME_LOG_DIR="$RESULTS_DIR/runtime_logs"
COMPILE_RESULTS_CSV="$RESULTS_DIR/compile_results.csv"
RUNTIME_RESULTS_CSV="$RESULTS_DIR/runtime_results.csv"
SUMMARY_TXT="$RESULTS_DIR/summary.txt"
COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-900}"
RUN_TIMEOUT="${RUN_TIMEOUT:-900}"
UNISYCL_BIN="${UNISYCL_BIN:-/home/nabayanc/COMPARISON_PAPER/SOURCES/sycl-implementations/sources/milan2/unisycl-src/build/src/cscc/cscc}"

mkdir -p "$COMPILE_LOG_DIR" "$RUNTIME_LOG_DIR"

source "$REPO_DIR/setup_backends.sh"
sanitize_host_include_env

now_s() {
  date +%s.%N
}

elapsed_s() {
  awk -v start="$1" -v stop="$2" 'BEGIN { printf "%.6f", (stop - start) }'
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

compile_one() {
  local bench="$1"
  local src_dir="$2"
  local target="$3"
  local log_file="$COMPILE_LOG_DIR/${bench}.compile.log"
  local start stop elapsed rc binary_path

  start="$(now_s)"
  rc=0
  (
    cd "$src_dir"
    timeout "$COMPILE_TIMEOUT" make -j1 clean "$target" UNISYCL="$UNISYCL_BIN"
  ) >"$log_file" 2>&1 || rc=$?
  stop="$(now_s)"
  elapsed="$(elapsed_s "$start" "$stop")"
  binary_path="$src_dir/$target"

  printf '%s,%s,%s,%s,%s,%s,"%s"\n' \
    "$bench" "$src_dir" "$target" \
    "$( [[ "$rc" -eq 0 && -x "$binary_path" ]] && printf pass || printf fail )" \
    "$elapsed" "$binary_path" "$log_file" >>"$COMPILE_RESULTS_CSV"

  [[ "$rc" -eq 0 && -x "$binary_path" ]]
}

run_case() {
  local bench="$1"
  local mode="$2"
  local src_dir="$3"
  local target="$4"
  local devices="$5"
  local tasks_per_dev="$6"
  local policy="$7"
  local args_key="$8"
  local args_val="$9"
  shift 9
  local extra_make_args=("$@")
  local label="${bench}.${mode}.g${devices}.t${tasks_per_dev}.${policy}"
  local log_file="$RUNTIME_LOG_DIR/${label}.run.log"
  local start stop elapsed rc visible policy_env

  visible="$(visible_devices_for "$devices")"
  policy_env="CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda UNISYCL_IRIS_POLICY=${policy}"
  start="$(now_s)"
  rc=0
  (
    cd "$src_dir"
    env CUDA_VISIBLE_DEVICES="$visible" timeout "$RUN_TIMEOUT" make -j1 run \
      UNISYCL="$UNISYCL_BIN" \
      GPUS="$devices" \
      TASKS_PER_DEV="$tasks_per_dev" \
      USY_RUN_ENV="$policy_env" \
      "${args_key}=${args_val}" \
      "${extra_make_args[@]}"
  ) >"$log_file" 2>&1 || rc=$?
  stop="$(now_s)"
  elapsed="$(elapsed_s "$start" "$stop")"

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,"%s"\n' \
    "$bench" "$mode" "$devices" "$tasks_per_dev" "$policy" \
    "$args_key" "$args_val" \
    "$( [[ "$rc" -eq 0 ]] && printf pass || printf fail )" \
    "$elapsed" "$log_file" >>"$RUNTIME_RESULTS_CSV"

  [[ "$rc" -eq 0 ]]
}

printf 'benchmark,source_dir,target,status,wall_seconds,binary_path,log_path\n' >"$COMPILE_RESULTS_CSV"
printf 'benchmark,mode,devices,tasks_per_dev,iris_policy,args_key,args_value,status,wall_seconds,log_path\n' >"$RUNTIME_RESULTS_CSV"

status=0

compile_one xsbench "$ROOT_DIR/xsbench-usy-iris" xsbench-usy-iris || status=1
compile_one kmeans "$ROOT_DIR/kmeans-usy-iris" kmeans-usy-iris || status=1
compile_one hotspot3D "$ROOT_DIR/hotspot3D-usy-iris" hotspot3D-usy-iris || status=1
compile_one cwt "$ROOT_DIR/cwt-usy" cwt-usy || status=1
compile_one nbody "$ROOT_DIR/nbody-usy-iris" nbody-usy-iris || status=1

run_case xsbench weak_small_2g_t2 "$ROOT_DIR/xsbench-usy-iris" xsbench-usy-iris 2 2 ftf XSBENCH_ARGS "-s small -m event -r 1" || status=1
run_case xsbench weak_small_4g_t4 "$ROOT_DIR/xsbench-usy-iris" xsbench-usy-iris 4 4 ftf XSBENCH_ARGS "-s small -m event -r 1" || status=1
run_case xsbench strong_small_4g_t2 "$ROOT_DIR/xsbench-usy-iris" xsbench-usy-iris 4 2 ftf XSBENCH_ARGS "-s small -m event -r 1" || status=1

run_case kmeans weak_small_2g_t2 "$ROOT_DIR/kmeans-usy-iris" kmeans-usy-iris 2 2 ftf KMEANS_ARGS "-r -n 5 -m 8 -l 2 -o -i ../data/kmeans/kdd_cup" || status=1
run_case kmeans weak_small_2g_t4 "$ROOT_DIR/kmeans-usy-iris" kmeans-usy-iris 2 4 ftf KMEANS_ARGS "-r -n 5 -m 8 -l 2 -o -i ../data/kmeans/kdd_cup" || status=1
run_case kmeans strong_small_2g_t2 "$ROOT_DIR/kmeans-usy-iris" kmeans-usy-iris 2 2 ftf KMEANS_ARGS "-r -n 5 -m 8 -l 2 -o -i ../data/kmeans/kdd_cup" || status=1
run_case kmeans weak_medium_2g_t2 "$ROOT_DIR/kmeans-usy-iris" kmeans-usy-iris 2 2 ftf KMEANS_ARGS "-r -n 5 -m 15 -l 50 -o -i ../data/kmeans/kdd_cup" || status=1

run_case hotspot3D weak_small_2g_t2 "$ROOT_DIR/hotspot3D-usy-iris" hotspot3D-usy-iris 2 2 ftf HOTSPOT3D_ARGS "128 8 10 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out" || status=1
run_case hotspot3D weak_small_4g_t4 "$ROOT_DIR/hotspot3D-usy-iris" hotspot3D-usy-iris 4 4 ftf HOTSPOT3D_ARGS "128 8 10 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out" || status=1
run_case hotspot3D strong_small_2g_t2 "$ROOT_DIR/hotspot3D-usy-iris" hotspot3D-usy-iris 2 2 ftf HOTSPOT3D_ARGS "128 8 10 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out" || status=1
run_case hotspot3D strong_small_4g_t2 "$ROOT_DIR/hotspot3D-usy-iris" hotspot3D-usy-iris 4 2 ftf HOTSPOT3D_ARGS "128 8 10 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out" || status=1

run_case cwt guard_small_2g_ftf "$ROOT_DIR/cwt-usy" cwt-usy 2 1 ftf N 1024 B=1 SWEEP=1 CSV=/tmp/cwt_usy_milan2_smoke.csv || status=1
run_case nbody guard_medium_4g_depend "$ROOT_DIR/nbody-usy-iris" nbody-usy-iris 4 1 depend NBODY_ARGS "65536 10" || status=1

{
  printf 'Milan2 UniSYCL smoke run: %s\n' "$RUN_ID"
  printf 'UNISYCL_BIN=%s\n' "$UNISYCL_BIN"
  printf 'compile_results=%s\n' "$COMPILE_RESULTS_CSV"
  printf 'runtime_results=%s\n' "$RUNTIME_RESULTS_CSV"
  printf 'status=%s\n' "$status"
} >"$SUMMARY_TXT"

exit "$status"
