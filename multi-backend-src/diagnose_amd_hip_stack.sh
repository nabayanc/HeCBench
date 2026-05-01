#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_zenith_hip_diag}"
RESULTS_DIR="${RESULTS_DIR:-$RESULTS_ROOT/$RUN_ID}"
LOG_DIR="$RESULTS_DIR/logs"
WORK_DIR="$RESULTS_DIR/work"
SUMMARY_CSV="$RESULTS_DIR/diagnostics.csv"
SUMMARY_TXT="$RESULTS_DIR/summary.txt"

mkdir -p "$RESULTS_ROOT" "$RESULTS_DIR" "$LOG_DIR" "$WORK_DIR"

source "$ROOT_DIR/setup_backends_zenith.sh"
sanitize_host_include_env

overall_status=0

write_row() {
  local step="$1"
  local status="$2"
  local log_path="$3"
  local command="$4"
  local notes="$5"
  printf '%s,%s,%s,%s,%s\n' \
    "$step" "$status" "$log_path" "$command" "$notes" >>"$SUMMARY_CSV"
}

run_step() {
  local step="$1"
  local notes="$2"
  shift 2

  local stdout_log="$LOG_DIR/${step}.stdout.log"
  local stderr_log="$LOG_DIR/${step}.stderr.log"
  local cmd_text
  printf -v cmd_text '%q ' "$@"

  if "$@" >"$stdout_log" 2>"$stderr_log"; then
    write_row "$step" "pass" "$stdout_log;$stderr_log" "$cmd_text" "$notes"
  else
    write_row "$step" "fail" "$stdout_log;$stderr_log" "$cmd_text" "$notes"
    overall_status=1
  fi
}

skip_step() {
  local step="$1"
  local notes="$2"
  write_row "$step" "skipped" "-" "-" "$notes"
}

finalize() {
  {
    printf 'AMD HIP diagnostics summary\n'
    awk -F, 'NR>1 { printf "%s: %s\n", $1, $2 }' "$SUMMARY_CSV"
  } >"$SUMMARY_TXT"

  ln -sfn "$RESULTS_DIR" "$RESULTS_ROOT/latest-hip-diag"
}

trap finalize EXIT

printf 'step,status,log_path,command,notes\n' >"$SUMMARY_CSV"

cat >"$WORK_DIR/native_hip_probe.cpp" <<'EOF'
#include <hip/hip_runtime.h>

#include <iostream>

__global__ void write_value(int *out) { out[0] = 7; }

int main() {
  int count = 0;
  hipError_t err = hipGetDeviceCount(&count);
  if (err != hipSuccess) {
    std::cerr << "hipGetDeviceCount failed: " << hipGetErrorName(err) << " - "
              << hipGetErrorString(err) << "\n";
    return 2;
  }

  std::cout << "device_count=" << count << "\n";
  if (count <= 0) {
    std::cerr << "No HIP devices visible\n";
    return 3;
  }

  for (int i = 0; i < count; ++i) {
    hipDeviceProp_t prop{};
    err = hipGetDeviceProperties(&prop, i);
    if (err != hipSuccess) {
      std::cerr << "hipGetDeviceProperties(" << i
                << ") failed: " << hipGetErrorName(err) << " - "
                << hipGetErrorString(err) << "\n";
      return 4;
    }
    std::cout << "device[" << i << "] name=" << prop.name
              << " arch=" << prop.gcnArchName << "\n";
  }

  err = hipSetDevice(0);
  if (err != hipSuccess) {
    std::cerr << "hipSetDevice failed: " << hipGetErrorName(err) << " - "
              << hipGetErrorString(err) << "\n";
    return 5;
  }

  int *dev = nullptr;
  err = hipMalloc(&dev, sizeof(int));
  if (err != hipSuccess) {
    std::cerr << "hipMalloc failed: " << hipGetErrorName(err) << " - "
              << hipGetErrorString(err) << "\n";
    return 6;
  }

  hipLaunchKernelGGL(write_value, dim3(1), dim3(1), 0, 0, dev);
  err = hipDeviceSynchronize();
  if (err != hipSuccess) {
    std::cerr << "hipDeviceSynchronize failed: " << hipGetErrorName(err) << " - "
              << hipGetErrorString(err) << "\n";
    hipFree(dev);
    return 7;
  }

  int host = 0;
  err = hipMemcpy(&host, dev, sizeof(int), hipMemcpyDeviceToHost);
  hipFree(dev);
  if (err != hipSuccess) {
    std::cerr << "hipMemcpy failed: " << hipGetErrorName(err) << " - "
              << hipGetErrorString(err) << "\n";
    return 8;
  }

  std::cout << "kernel_value=" << host << "\n";
  return host == 7 ? 0 : 9;
}
EOF

cat >"$WORK_DIR/unisycl_hip_probe.cpp" <<'EOF'
#include <CL/sycl.hpp>

#include <iostream>

namespace sycl = cl::sycl;

int main() {
  sycl::buffer<int, 1> out_buf{sycl::range<1>(1)};
  sycl::queue q;

  q.submit([&](sycl::handler &cgh) {
    auto out = out_buf.get_access<sycl::access::mode::discard_write>(cgh);
    cgh.single_task<class UnisyclHipProbe>([=]() { out[0] = 7; });
  });

  q.wait_and_throw();

  auto out = out_buf.get_access<sycl::access::mode::read>();
  std::cout << "kernel_value=" << out[0] << "\n";
  return out[0] == 7 ? 0 : 3;
}
EOF

if command -v rocminfo >/dev/null 2>&1; then
  run_step rocminfo "ROCm device discovery" rocminfo
else
  skip_step rocminfo "rocminfo not found on PATH"
fi

if command -v hipconfig >/dev/null 2>&1; then
  run_step hipconfig "HIP toolchain configuration" hipconfig --full
else
  skip_step hipconfig "hipconfig not found on PATH"
fi

run_step kfd_access "Check /dev/kfd access for ROCm runtime use" bash -c \
  'ls -l /dev/kfd 2>/dev/null || true; id -nG; [[ -r /dev/kfd && -w /dev/kfd ]]'

run_step env_dump "Zenith HIP environment" bash -c \
  'printf "ROCM_PATH=%s\nHIPCC_BIN=%s\nHIP_VISIBLE_DEVICES=%s\nROCR_VISIBLE_DEVICES=%s\nLD_LIBRARY_PATH=%s\nPATH=%s\n" \
    "${ROCM_PATH:-}" "${HIPCC_BIN:-}" "${HIP_VISIBLE_DEVICES:-}" "${ROCR_VISIBLE_DEVICES:-}" "${LD_LIBRARY_PATH:-}" "${PATH:-}"'

run_step native_hip_compile "Compile native HIP probe for gfx1030" \
  "$HIPCC_BIN" "--offload-arch=${HIP_DEV_TARGET}" -O2 "$WORK_DIR/native_hip_probe.cpp" -o "$WORK_DIR/native_hip_probe"

run_step native_hip_ldd "Inspect native HIP probe linkage" \
  ldd "$WORK_DIR/native_hip_probe"

run_step native_hip_run "Run native HIP probe on visible AMD device 0" \
  env HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 "$WORK_DIR/native_hip_probe"

run_step unisycl_hip_compile "Compile UniSYCL HIP probe with Zenith toolchain settings" \
  "$UNISYCL_CXX" "--nvcc=${NVCC_BIN}" "--cudacxx=${NVCC_BIN}" -arch "${CUDA_DEV_TARGET}" \
  -I"$IRIS_INSTALL_ROOT/include" -L"$IRIS_INSTALL_ROOT/lib" -L"$IRIS_INSTALL_ROOT/lib64" \
  -I"$UNISYCL_INSTALL_ROOT/include" -L"$UNISYCL_INSTALL_ROOT/lib" \
  "$WORK_DIR/unisycl_hip_probe.cpp" -o "$WORK_DIR/unisycl_hip_probe"

run_step unisycl_hip_ldd "Inspect UniSYCL HIP probe linkage" \
  ldd "$WORK_DIR/unisycl_hip_probe"

run_step unisycl_hip_run "Run UniSYCL HIP probe on visible AMD device 0" \
  env CHARM_SYCL_RTS=hip HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 "$WORK_DIR/unisycl_hip_probe"
exit "$overall_status"
