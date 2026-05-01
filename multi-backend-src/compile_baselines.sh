#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RESULTS_DIR="${RESULTS_DIR:-$RESULTS_ROOT/$RUN_ID}"
LOG_DIR="${LOG_DIR:-$RESULTS_DIR/compile_logs}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$RESULTS_DIR/artifacts}"
SUMMARY_FILE="${SUMMARY_FILE:-$RESULTS_DIR/compile_results.csv}"
SUMMARY_TXT="${SUMMARY_TXT:-$RESULTS_DIR/summary.txt}"
MATRIX_FILE="${MATRIX_FILE:-$ROOT_DIR/compile_matrix.csv}"
BUILD_BENCHMARKS="${BUILD_BENCHMARKS:-xsbench kmeans hotspot3D nbody cwt}"
BUILD_VARIANTS="${BUILD_VARIANTS:-cuda hip dpcpp adaptivecpp unisycl unisycl_iris cuda_hip_manual dpcpp_manual adaptivecpp_manual}"

mkdir -p "$RESULTS_ROOT" "$LOG_DIR" "$ARTIFACTS_DIR"

source "$ROOT_DIR/setup_backends_zenith.sh"
sanitize_host_include_env

timestamp_now() {
  date +%s.%N
}

seconds_between() {
  awk -v start="$1" -v stop="$2" 'BEGIN { printf "%.6f", (stop - start) }'
}

run_clean_env() {
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u INCLUDE "$@"
}

selected() {
  local needle="$1"
  local item
  for item in $2; do
    [[ "$item" == "$needle" ]] && return 0
  done
  return 1
}

build_command_for() {
  local variant="$1"
  local unisycl_driver
  case "$variant" in
    cuda)
      printf 'make NVCC=%q CUDA_ARCH=%q ARCH=%q' "${NVCC_BIN:-nvcc}" "$CUDA_DEV_TARGET" "$CUDA_DEV_TARGET"
      ;;
    hip)
      printf 'make CC=%q EXTRA_CFLAGS=%q' "${HIPCC_BIN:-hipcc}" "--offload-arch=${HIP_DEV_TARGET}"
      ;;
    dpcpp)
      printf 'make SYCLCXX=%q VENDOR=DPCPP CUDA=yes CUDA_ARCH=%q GCC_TOOLCHAIN=%q' \
        "$DPCPP_CXX" "$CUDA_DEV_TARGET" "${GCC_TOOLCHAIN:-}"
      ;;
    adaptivecpp)
      printf 'make SYCLCXX=%q VENDOR=AdaptiveCpp CUDA=yes CUDA_ARCH=%q GCC_TOOLCHAIN=%q' \
        "$ADAPTIVECPP_CXX" "$CUDA_DEV_TARGET" "${GCC_TOOLCHAIN:-}"
      ;;
    unisycl|unisycl_iris)
      unisycl_driver="$UNISYCL_CXX"
      if [[ -n "${NVCC_BIN:-}" ]]; then
        unisycl_driver+=" --nvcc=${NVCC_BIN} --cudacxx=${NVCC_BIN}"
      fi
      if [[ -n "${CUDA_DEV_TARGET:-}" ]]; then
        unisycl_driver+=" -arch ${CUDA_DEV_TARGET}"
      fi
      printf 'make UNISYCL=%q NVCC=%q CUDA_ARCH=%q UNISYCL_INSTALL_ROOT=%q IRIS_INSTALL_ROOT=%q' \
        "$unisycl_driver" "${NVCC_BIN:-nvcc}" "$CUDA_DEV_TARGET" "$UNISYCL_INSTALL_ROOT" "$IRIS_INSTALL_ROOT"
      ;;
    cuda_hip_manual|dpcpp_manual|adaptivecpp_manual)
      printf 'make NVCC=%q HIPCC=%q CXX=%q CUDA_ARCH=%q HIP_ARCH=%q CUDA_HOME=%q ROCM_PATH=%q' \
        "${NVCC_BIN:-nvcc}" "${HIPCC_BIN:-hipcc}" "${CXX:-g++}" "$CUDA_DEV_TARGET" "$HIP_DEV_TARGET" "${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}" "${ROCM_PATH:-/opt/rocm}"
      ;;
    *)
      return 1
      ;;
  esac
}

sycl_binary_name_for() {
  case "$1" in
    xsbench) printf 'main' ;;
    kmeans) printf 'kmeans-sycl' ;;
    hotspot3D) printf 'hotspot3D-sycl' ;;
    nbody) printf 'nbody-sycl' ;;
    cwt) printf 'cwt-sycl' ;;
    *) return 1 ;;
  esac
}

build_adaptivecpp_backend_artifact() {
  local benchmark="$1"
  local backend="$2"
  local source_dir="$ROOT_DIR/${benchmark}-sycl"
  local binary_name target_dir artifact_path log_path build_cmd rc

  binary_name="$(sycl_binary_name_for "$benchmark")" || return 1
  target_dir="$ARTIFACTS_DIR/adaptivecpp_${backend}/$benchmark"
  artifact_path="$target_dir/${benchmark}-adaptivecpp_${backend}"
  log_path="$LOG_DIR/${benchmark}.adaptivecpp_${backend}.build.log"
  mkdir -p "$target_dir"

  if [[ "$backend" == "cuda" ]]; then
    build_cmd="$(printf 'make SYCLCXX=%q VENDOR=AdaptiveCpp CUDA=yes HIP=no CUDA_ARCH=%q GCC_TOOLCHAIN=%q' \
      "$ADAPTIVECPP_CXX" "$CUDA_DEV_TARGET" "${GCC_TOOLCHAIN:-}")"
  elif [[ "$backend" == "hip" ]]; then
    build_cmd="$(printf 'make SYCLCXX=%q VENDOR=AdaptiveCpp CUDA=no HIP=yes HIP_ARCH=%q GCC_TOOLCHAIN=%q' \
      "$ADAPTIVECPP_CXX" "$HIP_DEV_TARGET" "${GCC_TOOLCHAIN:-}")"
  else
    return 1
  fi

  (
    cd "$source_dir" || exit 1
    run_clean_env make clean
    echo "[build] $build_cmd"
    eval "run_clean_env $build_cmd"
  ) >"$log_path" 2>&1
  rc=$?
  if [[ "$rc" -eq 0 && -x "$source_dir/$binary_name" ]]; then
    cp "$source_dir/$binary_name" "$artifact_path"
    printf '%s\n' "$artifact_path"
    return 0
  fi
  return 1
}

build_dpcpp_backend_artifact() {
  local benchmark="$1"
  local backend="$2"
  local source_dir="$ROOT_DIR/${benchmark}-sycl"
  local binary_name target_dir artifact_path log_path build_cmd rc extra_cflags

  binary_name="$(sycl_binary_name_for "$benchmark")" || return 1
  target_dir="$ARTIFACTS_DIR/dpcpp_${backend}/$benchmark"
  artifact_path="$target_dir/${benchmark}-dpcpp_${backend}"
  log_path="$LOG_DIR/${benchmark}.dpcpp_${backend}.build.log"
  mkdir -p "$target_dir"

  if [[ "$backend" == "cuda" ]]; then
    build_cmd="$(printf 'make SYCLCXX=%q VENDOR=DPCPP CUDA=yes HIP=no CUDA_ARCH=%q GCC_TOOLCHAIN=%q' \
      "$DPCPP_CXX" "$CUDA_DEV_TARGET" "${GCC_TOOLCHAIN:-}")"
  elif [[ "$backend" == "hip" ]]; then
    dpcpp_libspirv="${DPCPP_LIBSPIRV_PATH:-$DPCPP_ROOT/lib/clang/23/lib/amdgcn-amd-amdhsa/remangled-l64-signed_char.libspirv.bc}"
    extra_cflags="${DPCPP_HIP_EXTRA_CFLAGS:--fgpu-rdc -fsycl-libspirv-path=$dpcpp_libspirv}"
    build_cmd="$(printf 'make SYCLCXX=%q VENDOR=DPCPP CUDA=no HIP=yes HIP_ARCH=%q GCC_TOOLCHAIN=%q EXTRA_CFLAGS=%q' \
      "$DPCPP_CXX" "$HIP_DEV_TARGET" "${GCC_TOOLCHAIN:-}" "$extra_cflags")"
  else
    return 1
  fi

  (
    cd "$source_dir" || exit 1
    run_clean_env make clean
    echo "[build] $build_cmd"
    eval "run_clean_env $build_cmd"
  ) >"$log_path" 2>&1
  rc=$?
  if [[ "$rc" -eq 0 && -x "$source_dir/$binary_name" ]]; then
    cp "$source_dir/$binary_name" "$artifact_path"
    printf '%s\n' "$artifact_path"
    return 0
  fi
  return 1
}

make_manual_launcher() {
  local benchmark="$1"
  local variant="$2"
  local source_dir="$3"
  local binary_name="$4"
  local runtime_class="$5"
  local device_class="$6"
  local notes="$7"
  local target_dir artifact_path cuda_artifact hip_artifact dpcpp_artifact acpp_artifact build_log

  target_dir="$ARTIFACTS_DIR/$variant/$benchmark"
  artifact_path="$target_dir/${benchmark}-${variant}"
  build_log="$LOG_DIR/${benchmark}.${variant}.build.log"
  mkdir -p "$target_dir"

  if [[ "$variant" == "cuda_hip_manual" ]]; then
    cuda_artifact="$ARTIFACTS_DIR/cuda/$benchmark/${benchmark}-cuda"
    hip_artifact="$ARTIFACTS_DIR/hip/$benchmark/${benchmark}-hip"
    if [[ ! -x "$cuda_artifact" || ! -x "$hip_artifact" ]]; then
      printf 'missing prerequisite artifacts: cuda=%s hip=%s\n' "$cuda_artifact" "$hip_artifact" >"$build_log"
      printf '%s,%s,%s,%s,%s,fail,%s,%s,%s,%s,%s,%s\n' \
        "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" \
        "0.000000" "-" "$build_log" "manual launcher synthesis" "$notes" >>"$SUMMARY_FILE"
      return 1
    fi
    cat >"$artifact_path" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec "$ROOT_DIR/manual_mixed_launcher.py" --benchmark "$benchmark" --cuda-exe "$cuda_artifact" --hip-exe "$hip_artifact" --cuda-cwd "$ROOT_DIR/${benchmark}-cuda" --hip-cwd "$ROOT_DIR/${benchmark}-hip" -- "\$@"
EOF
    chmod +x "$artifact_path"
    printf 'manual CUDA+HIP launcher synthesized\ncuda=%s\nhip=%s\n' "$cuda_artifact" "$hip_artifact" >"$build_log"
    printf '%s,%s,%s,%s,%s,pass,%s,%s,%s,%s,%s,%s\n' \
      "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" \
      "0.000000" "$artifact_path" "$build_log" "manual launcher synthesis" "$notes" >>"$SUMMARY_FILE"
    return 0
  fi

  if [[ "$variant" == "dpcpp_manual" ]]; then
    local dpcpp_cuda_artifact dpcpp_hip_artifact dpcpp_rc
    dpcpp_cuda_artifact="$(build_dpcpp_backend_artifact "$benchmark" cuda)" || dpcpp_rc=$?
    dpcpp_hip_artifact="$(build_dpcpp_backend_artifact "$benchmark" hip)" || dpcpp_rc=$?
    if [[ -x "${dpcpp_cuda_artifact:-}" && -x "${dpcpp_hip_artifact:-}" ]]; then
      cat >"$artifact_path" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec "$ROOT_DIR/manual_mixed_launcher.py" --benchmark "$benchmark" --cuda-exe "$dpcpp_cuda_artifact" --hip-exe "$dpcpp_hip_artifact" --cuda-cwd "$ROOT_DIR/${benchmark}-sycl" --hip-cwd "$ROOT_DIR/${benchmark}-sycl" --cuda-env ONEAPI_DEVICE_SELECTOR=cuda:* --hip-env ONEAPI_DEVICE_SELECTOR=hip:* -- "\$@"
EOF
      chmod +x "$artifact_path"
      printf 'manual DPC++ CUDA+HIP launcher synthesized\ncuda=%s\nhip=%s\n' "$dpcpp_cuda_artifact" "$dpcpp_hip_artifact" >"$build_log"
      printf '%s,%s,%s,%s,%s,pass,%s,%s,%s,%s,%s,%s\n' \
        "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" \
        "0.000000" "$artifact_path" "$build_log" "manual launcher synthesis" "$notes" >>"$SUMMARY_FILE"
      return 0
    fi
    printf 'failed to build DPC++ CUDA/HIP prerequisite artifacts; see %s.dpcpp_cuda.build.log and %s.dpcpp_hip.build.log\n' "$benchmark" "$benchmark" >"$build_log"
    printf '%s,%s,%s,%s,%s,fail,%s,%s,%s,%s,%s,%s\n' \
      "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" \
      "0.000000" "-" "$build_log" "manual prerequisite build" "$notes" >>"$SUMMARY_FILE"
    return 1
  fi

  if [[ "$variant" == "adaptivecpp_manual" ]]; then
    local acpp_cuda_artifact acpp_hip_artifact acpp_rc
    acpp_cuda_artifact="$(build_adaptivecpp_backend_artifact "$benchmark" cuda)" || acpp_rc=$?
    acpp_hip_artifact="$(build_adaptivecpp_backend_artifact "$benchmark" hip)" || acpp_rc=$?
    if [[ -x "${acpp_cuda_artifact:-}" && -x "${acpp_hip_artifact:-}" ]]; then
      cat >"$artifact_path" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH="$ADAPTIVECPP_ROOT/lib:$ADAPTIVECPP_ROOT/lib/hipSYCL:/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/12.9/lib64:/opt/rocm-7.2.2/lib:\${LD_LIBRARY_PATH:-}"
exec "$ROOT_DIR/manual_mixed_launcher.py" --benchmark "$benchmark" --cuda-exe "$acpp_cuda_artifact" --hip-exe "$acpp_hip_artifact" --cuda-cwd "$ROOT_DIR/${benchmark}-sycl" --hip-cwd "$ROOT_DIR/${benchmark}-sycl" --cuda-env ACPP_VISIBILITY_MASK=omp\\;cuda --hip-env ACPP_VISIBILITY_MASK=omp\\;hip -- "\$@"
EOF
      chmod +x "$artifact_path"
      printf 'manual AdaptiveCpp CUDA+HIP launcher synthesized\ncuda=%s\nhip=%s\n' "$acpp_cuda_artifact" "$acpp_hip_artifact" >"$build_log"
      printf '%s,%s,%s,%s,%s,pass,%s,%s,%s,%s,%s,%s\n' \
        "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" \
        "0.000000" "$artifact_path" "$build_log" "manual launcher synthesis" "$notes" >>"$SUMMARY_FILE"
      return 0
    fi
    printf 'failed to build AdaptiveCpp CUDA/HIP prerequisite artifacts; see %s.adaptivecpp_cuda.build.log and %s.adaptivecpp_hip.build.log\n' "$benchmark" "$benchmark" >"$build_log"
    printf '%s,%s,%s,%s,%s,fail,%s,%s,%s,%s,%s,%s\n' \
      "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" \
      "0.000000" "-" "$build_log" "manual capability gate" "$notes" >>"$SUMMARY_FILE"
    return 1
  fi

  return 1
}

copy_artifact() {
  local benchmark="$1"
  local variant="$2"
  local source_dir="$3"
  local binary_name="$4"
  local target_dir="$ARTIFACTS_DIR/$variant/$benchmark"
  local artifact_path="$target_dir/${benchmark}-${variant}"

  mkdir -p "$target_dir"
  cp "$source_dir/$binary_name" "$artifact_path"
  printf '%s' "$artifact_path"
}

build_one() {
  local benchmark="$1"
  local variant="$2"
  local source_dir="$3"
  local binary_name="$4"
  local runtime_class="$5"
  local device_class="$6"
  local notes="$7"
  local clean_log build_log build_cmd start_ts stop_ts elapsed rc artifact_path

  clean_log="$LOG_DIR/${benchmark}.${variant}.clean.log"
  build_log="$LOG_DIR/${benchmark}.${variant}.build.log"
  build_cmd="$(build_command_for "$variant")" || return 1

  printf '== %s / %s ==\n' "$benchmark" "$variant"

  if [[ "$variant" == "cuda_hip_manual" && -f "$source_dir/Makefile" ]]; then
    :
  elif [[ "$variant" == "cuda_hip_manual" || "$variant" == "dpcpp_manual" || "$variant" == "adaptivecpp_manual" ]]; then
    make_manual_launcher "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" "$notes"
    return $?
  fi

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

  artifact_path="-"
  if [[ "$rc" -eq 0 && -x "$source_dir/$binary_name" ]]; then
    artifact_path="$(copy_artifact "$benchmark" "$variant" "$source_dir" "$binary_name")"
    printf '%s,%s,%s,%s,%s,pass,%s,%s,%s,%s,%s,%s\n' \
      "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" \
      "$elapsed" "$artifact_path" "$build_log" "$build_cmd" "$notes" >>"$SUMMARY_FILE"
    return 0
  fi

  printf '%s,%s,%s,%s,%s,fail,%s,%s,%s,%s,%s,%s\n' \
    "$benchmark" "$variant" "$source_dir" "$binary_name" "$runtime_class" "$device_class" \
    "$elapsed" "$artifact_path" "$build_log" "$build_cmd" "$notes" >>"$SUMMARY_FILE"
  return 1
}

write_summary() {
  {
    printf 'Compile summary\n'
    while IFS= read -r variant; do
      [[ -n "$variant" ]] || continue
      pass_count="$(awk -F, -v v="$variant" 'NR>1 && $2==v && $6=="pass" { n++ } END { print n+0 }' "$SUMMARY_FILE")"
      fail_count="$(awk -F, -v v="$variant" 'NR>1 && $2==v && $6!="pass" { n++ } END { print n+0 }' "$SUMMARY_FILE")"
      avg_time="$(awk -F, -v v="$variant" 'NR>1 && $2==v && $6=="pass" { s+=$8; n++ } END { if (n>0) printf "%.6f", s/n; else print "-" }' "$SUMMARY_FILE")"
      printf '%s: pass=%s fail=%s avg_compile_s=%s\n' "$variant" "$pass_count" "$fail_count" "$avg_time"
    done < <(tail -n +2 "$MATRIX_FILE" | cut -d, -f2 | awk '!seen[$0]++')
  } >"$SUMMARY_TXT"
}

status=0
printf 'benchmark,variant,source_dir,binary_name,runtime_class,status,device_class,build_time_s,artifact_path,log_path,build_command,notes\n' >"$SUMMARY_FILE"

while IFS=, read -r benchmark variant enabled source_dir binary_name runtime_class device_class notes; do
  [[ "$benchmark" == "benchmark" ]] && continue
  [[ "$enabled" == "yes" ]] || continue
  selected "$benchmark" "$BUILD_BENCHMARKS" || continue
  selected "$variant" "$BUILD_VARIANTS" || continue
  if ! build_one "$benchmark" "$variant" "$ROOT_DIR/$source_dir" "$binary_name" "$runtime_class" "$device_class" "$notes"; then
    status=1
  fi
done <"$MATRIX_FILE"

write_summary
ln -sfn "$RESULTS_DIR" "$RESULTS_ROOT/latest"
exit "$status"
