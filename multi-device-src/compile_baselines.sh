#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RESULTS_DIR="${RESULTS_DIR:-$RESULTS_ROOT/$RUN_ID}"
LOG_DIR="${LOG_DIR:-$RESULTS_DIR/compile_logs}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$RESULTS_DIR/artifacts}"
SUMMARY_FILE="${SUMMARY_FILE:-$RESULTS_DIR/compile_results.csv}"
SUMMARY_TXT="${SUMMARY_TXT:-$RESULTS_DIR/summary.txt}"
BUILD_COMPILERS="${BUILD_COMPILERS:-cuda dpcpp adaptivecpp unisycl unisycl_iris_taskgraph unisycl_iris_tiled}"
BUILD_BENCHMARKS="${BUILD_BENCHMARKS:-xsbench kmeans hotspot3D nbody cwt}"

mkdir -p "$LOG_DIR" "$ARTIFACTS_DIR" "$RESULTS_ROOT"

source "$REPO_DIR/setup_backends.sh"
sanitize_host_include_env

NVCC_BIN="${NVCC_BIN:-$(command -v nvcc)}"
DPCPP_BIN="${DPCPP_BIN:-$DPCPP_CXX}"
ADAPTIVECPP_BIN="${ADAPTIVECPP_BIN:-$ADAPTIVECPP_CXX}"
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

should_build_compiler() {
  local compiler="$1"
  local selected
  for selected in $BUILD_COMPILERS; do
    [[ "$selected" == "$compiler" ]] && return 0
  done
  return 1
}

should_build_benchmark() {
  local family="$1"
  local selected
  for selected in $BUILD_BENCHMARKS; do
    [[ "$selected" == "$family" ]] && return 0
  done
  return 1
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

source_dir_for() {
  local family="$1"
  local compiler="$2"
  case "$family:$compiler" in
    *:cuda) echo "$ROOT_DIR/${family}-cuda" ;;
    *:dpcpp|*:adaptivecpp) echo "$ROOT_DIR/${family}-sycl" ;;
    *:unisycl) echo "$ROOT_DIR/${family}-usy" ;;
    *:unisycl_iris_taskgraph) echo "$ROOT_DIR/${family}-usy-iris" ;;
    nbody:unisycl_iris_tiled) echo "$ROOT_DIR/nbody-usy-iris-tiles" ;;
    *) return 1 ;;
  esac
}

binary_name_for() {
  local family="$1"
  local compiler="$2"
  case "$family:$compiler" in
    xsbench:cuda) echo "xsbench" ;;
    xsbench:dpcpp|xsbench:adaptivecpp) echo "main" ;;
    xsbench:unisycl) echo "xsbench-usy" ;;
    xsbench:unisycl_iris_taskgraph) echo "xsbench-usy-iris" ;;
    kmeans:cuda) echo "kmeans-cuda" ;;
    kmeans:dpcpp|kmeans:adaptivecpp) echo "kmeans-sycl" ;;
    kmeans:unisycl) echo "kmeans-usy" ;;
    kmeans:unisycl_iris_taskgraph) echo "kmeans-usy-iris" ;;
    hotspot3D:cuda) echo "hotspot3D-cuda" ;;
    hotspot3D:dpcpp|hotspot3D:adaptivecpp) echo "hotspot3D-sycl" ;;
    hotspot3D:unisycl) echo "hotspot3D-usy" ;;
    hotspot3D:unisycl_iris_taskgraph) echo "hotspot3D-usy-iris" ;;
    nbody:cuda) echo "nbody-cuda" ;;
    nbody:dpcpp|nbody:adaptivecpp) echo "nbody-sycl" ;;
    nbody:unisycl) echo "nbody-usy" ;;
    nbody:unisycl_iris_taskgraph) echo "nbody-usy-iris" ;;
    nbody:unisycl_iris_tiled) echo "nbody-usy-iris-tiles" ;;
    cwt:cuda) echo "cwt-cuda" ;;
    cwt:dpcpp|cwt:adaptivecpp) echo "cwt-sycl" ;;
    cwt:unisycl) echo "cwt-usy" ;;
    cwt:unisycl_iris_taskgraph) echo "cwt-usy-iris" ;;
    *) return 1 ;;
  esac
}

build_command_for() {
  local compiler="$1"
  case "$compiler" in
    cuda)
      printf 'make NVCC=%q CC=%q CUDA_ARCH=%q ARCH=%q' \
        "$NVCC_BIN" "$NVCC_BIN" "$CUDA_DEV_TARGET" "$CUDA_DEV_TARGET"
      ;;
    dpcpp)
      printf 'make SYCLCXX=%q VENDOR=DPCPP CUDA=yes CUDA_ARCH=%q GCC_TOOLCHAIN=%q' \
        "$DPCPP_BIN" "$CUDA_DEV_TARGET" "$GCC_TOOLCHAIN"
      ;;
    adaptivecpp)
      printf 'make SYCLCXX=%q VENDOR=AdaptiveCpp CUDA=yes CUDA_ARCH=%q GCC_TOOLCHAIN=%q' \
        "$ADAPTIVECPP_BIN" "$CUDA_DEV_TARGET" "$GCC_TOOLCHAIN"
      ;;
    unisycl|unisycl_iris_taskgraph|unisycl_iris_tiled)
      printf 'make UNISYCL=%q UNISYCL_INSTALL_ROOT=%q IRIS_INSTALL_ROOT=%q' \
        "$UNISYCL_BIN" "$UNISYCL_INSTALL_ROOT" "$IRIS_INSTALL_ROOT"
      ;;
    *)
      return 1
      ;;
  esac
}

copy_artifact() {
  local family="$1"
  local compiler="$2"
  local source_dir="$3"
  local binary_name="$4"
  local artifact_dir="$ARTIFACTS_DIR/$compiler/$family"
  local artifact_path="$artifact_dir/${family}-${compiler}"

  mkdir -p "$artifact_dir"
  cp "$source_dir/$binary_name" "$artifact_path"
  printf '%s' "$artifact_path"
}

build_one() {
  local family="$1"
  local compiler="$2"
  local source_dir binary_name clean_log build_log start_ts stop_ts elapsed rc artifact_path build_cmd

  source_dir="$(source_dir_for "$family" "$compiler")" || return 1
  binary_name="$(binary_name_for "$family" "$compiler")" || return 1
  clean_log="$LOG_DIR/${family}.${compiler}.clean.log"
  build_log="$LOG_DIR/${family}.${compiler}.build.log"

  printf '== %s / %s ==\n' "$family" "$compiler"

  (
    cd "$source_dir" || exit 1
    run_clean_env make clean
  ) >"$clean_log" 2>&1 || true

  build_cmd="$(build_command_for "$compiler")" || return 1
  start_ts="$(timestamp_now)"
  rc=0
  (
    cd "$source_dir" || exit 1
    echo "[build] $build_cmd"
    eval "run_clean_env $build_cmd"
  ) >"$build_log" 2>&1 || rc=$?
  stop_ts="$(timestamp_now)"
  elapsed="$(seconds_between "$start_ts" "$stop_ts")"

  artifact_path=""
  if [[ "$rc" -eq 0 && -x "$source_dir/$binary_name" ]]; then
    artifact_path="$(copy_artifact "$family" "$compiler" "$source_dir" "$binary_name")"
    printf '%s,%s,%s,pass,%s,%s,%s,%s\n' \
      "$family" "$compiler" "$source_dir" "$elapsed" "$artifact_path" "$build_log" "$build_cmd" >>"$SUMMARY_FILE"
    return 0
  fi

  printf '%s,%s,%s,fail,%s,%s,%s,%s\n' \
    "$family" "$compiler" "$source_dir" "$elapsed" "${artifact_path:--}" "$build_log" "$build_cmd" >>"$SUMMARY_FILE"
  return 1
}

write_summary() {
  {
    printf 'Multi-device compile summary\n'
    printf 'results_dir=%s\n' "$RESULTS_DIR"
    printf 'benchmarks=%s\n' "$BUILD_BENCHMARKS"
    printf 'compilers=%s\n' "$BUILD_COMPILERS"
    for compiler in $BUILD_COMPILERS; do
      pass_count="$(awk -F, -v c="$compiler" 'NR>1 && $2==c && $4=="pass" { n++ } END { print n+0 }' "$SUMMARY_FILE")"
      fail_count="$(awk -F, -v c="$compiler" 'NR>1 && $2==c && $4!="pass" { n++ } END { print n+0 }' "$SUMMARY_FILE")"
      avg_time="$(awk -F, -v c="$compiler" 'NR>1 && $2==c && $4=="pass" { s+=$5; n++ } END { if (n>0) printf "%.6f", s/n; else print "-" }' "$SUMMARY_FILE")"
      printf '%s: pass=%s fail=%s avg_compile_s=%s\n' "$compiler" "$pass_count" "$fail_count" "$avg_time"
    done
  } >"$SUMMARY_TXT"
}

status=0

printf 'benchmark,compiler,source_dir,status,build_time_s,binary_path,log_path,build_command\n' >"$SUMMARY_FILE"

for family in xsbench kmeans hotspot3D nbody cwt; do
  should_build_benchmark "$family" || continue
  for compiler in cuda dpcpp adaptivecpp unisycl unisycl_iris_taskgraph unisycl_iris_tiled; do
    if ! should_build_compiler "$compiler"; then
      continue
    fi
    compiler_supported_for "$family" "$compiler" || continue
    if ! build_one "$family" "$compiler"; then
      status=1
    fi
  done
done

write_summary
ln -sfn "$RESULTS_DIR" "$RESULTS_ROOT/latest"

exit "$status"
