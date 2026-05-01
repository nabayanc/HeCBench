#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-$(hostname -s)}"
HOST_SHORT="${HOST%%.*}"
if [[ "$HOST_SHORT" != "zenith" ]]; then
  echo "setup_backends_zenith.sh is intended for zenith, got '$HOST'" >&2
  exit 1
fi

TOP_LEVEL="${TOP_LEVEL:-$HOME}"
COMPARISON_PAPER_ROOT="${COMPARISON_PAPER_ROOT:-$TOP_LEVEL/COMPARISON_PAPER}"
ZENITH_SOURCES_DIR="${ZENITH_SOURCES_DIR:-$COMPARISON_PAPER_ROOT/SOURCES/zenith}"
ZENITH_IMPL_ROOT="${ZENITH_IMPL_ROOT:-$ZENITH_SOURCES_DIR/sycl-implementations}"

export BACKENDS="cuda,hip,openmp"
export CUDA_DEV_TARGET="${CUDA_DEV_TARGET:-sm_86}"
export HIP_DEV_TARGET="${HIP_DEV_TARGET:-gfx1030}"

export DPCPP_ROOT="${DPCPP_ROOT:-$ZENITH_IMPL_ROOT/dpcpp}"
export ADAPTIVECPP_ROOT="${ADAPTIVECPP_ROOT:-$ZENITH_IMPL_ROOT/adaptivecpp}"
export UNISYCL_INSTALL_ROOT="${UNISYCL_INSTALL_ROOT:-$ZENITH_IMPL_ROOT/unisycl}"
export IRIS_INSTALL_ROOT="${IRIS_INSTALL_ROOT:-$ZENITH_IMPL_ROOT/iris}"
export LLVM_INSTALL_ROOT="${LLVM_INSTALL_ROOT:-$ZENITH_IMPL_ROOT/llvm-19.1.0}"

export DPCPP_CXX="${DPCPP_CXX:-$DPCPP_ROOT/bin/clang++}"
export ADAPTIVECPP_CXX="${ADAPTIVECPP_CXX:-$ADAPTIVECPP_ROOT/bin/acpp}"
export UNISYCL_CXX="${UNISYCL_CXX:-$UNISYCL_INSTALL_ROOT/bin/cscc}"
export UNISYCL_COMPAT_PREFIX="${UNISYCL_COMPAT_PREFIX:-/tmp/unisycl-iris-bridge-debug-install-auto}"
export NVCC_BIN="${NVCC_BIN:-$(command -v nvcc || true)}"
export HIPCC_BIN="${HIPCC_BIN:-$(command -v hipcc || true)}"

if [[ -z "${CUDA_PATH:-}" && -x "${NVCC_BIN:-}" ]]; then
  _nvcc_real="$(readlink -f "$NVCC_BIN" 2>/dev/null || printf '%s' "$NVCC_BIN")"
  _cuda_bin_dir="$(dirname "$_nvcc_real")"
  _cuda_root_dir="$(dirname "$_cuda_bin_dir")"
  if [[ -d "$_cuda_root_dir" ]]; then
    export CUDA_PATH="$_cuda_root_dir"
  fi
  unset _nvcc_real _cuda_bin_dir _cuda_root_dir
fi

if [[ -z "${CUDA_PATH:-}" ]]; then
  if [[ -x /usr/local/cuda-13.2/bin/nvcc ]]; then
    export CUDA_PATH=/usr/local/cuda-13.2
    export NVCC_BIN=/usr/local/cuda-13.2/bin/nvcc
  elif [[ -x /usr/local/cuda-13.1/bin/nvcc ]]; then
    export CUDA_PATH=/usr/local/cuda-13.1
    export NVCC_BIN=/usr/local/cuda-13.1/bin/nvcc
  fi
fi

if [[ -n "${CUDA_PATH:-}" ]]; then
  export CUDA_HOME="$CUDA_PATH"
  export CUDAToolkit_ROOT="$CUDA_PATH"
  export CUDA_TOOLKIT_ROOT_PATH="${CUDA_TOOLKIT_ROOT_PATH:-$CUDA_PATH}"
fi

export ACPP_CUDA_PATH="${ACPP_CUDA_PATH:-/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/12.9}"

if [[ -z "${ROCM_PATH:-}" && -x "${HIPCC_BIN:-}" ]]; then
  _hipcc_real="$(readlink -f "$HIPCC_BIN" 2>/dev/null || printf '%s' "$HIPCC_BIN")"
  _hip_bin_dir="$(dirname "$_hipcc_real")"
  _rocm_root_dir="$(dirname "$_hip_bin_dir")"
  if [[ -d "$_rocm_root_dir" ]]; then
    export ROCM_PATH="$_rocm_root_dir"
  fi
  unset _hipcc_real _hip_bin_dir _rocm_root_dir
fi

if [[ -n "${ROCM_PATH:-}" ]]; then
  export ACPP_ROCM_PATH="${ACPP_ROCM_PATH:-$ROCM_PATH}"
fi

append_path() {
  local dir="$1"
  if [[ -d "$dir" ]]; then
    case ":${PATH:-}:" in
      *":$dir:"*) ;;
      *) export PATH="$dir${PATH:+:$PATH}" ;;
    esac
  fi
}

append_ld_library_path() {
  local dir="$1"
  if [[ -d "$dir" ]]; then
    case ":${LD_LIBRARY_PATH:-}:" in
      *":$dir:"*) ;;
      *) export LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
  fi
}

append_path "$DPCPP_ROOT/bin"
append_path "$ADAPTIVECPP_ROOT/bin"
append_path "$UNISYCL_INSTALL_ROOT/bin"
append_path "$LLVM_INSTALL_ROOT/bin"
append_path "${CUDA_PATH:-}/bin"
append_path "${ROCM_PATH:-}/bin"

append_ld_library_path "$DPCPP_ROOT/lib"
append_ld_library_path "$ADAPTIVECPP_ROOT/lib"
append_ld_library_path "$ADAPTIVECPP_ROOT/lib/hipSYCL"
append_ld_library_path "$UNISYCL_INSTALL_ROOT/lib"
append_ld_library_path "$IRIS_INSTALL_ROOT/lib"
append_ld_library_path "$IRIS_INSTALL_ROOT/lib64"
append_ld_library_path "$LLVM_INSTALL_ROOT/lib"
append_ld_library_path "$LLVM_INSTALL_ROOT/lib/x86_64-unknown-linux-gnu"
append_ld_library_path "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/compilers/lib"
append_ld_library_path "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/REDIST/compilers/lib"
append_ld_library_path "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/12.9/lib64"
append_ld_library_path "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/13.1/lib64"
append_ld_library_path "${CUDA_PATH:-}/lib64"
append_ld_library_path "${CUDA_PATH:-}/targets/x86_64-linux/lib"
append_ld_library_path "${ROCM_PATH:-}/lib"
append_ld_library_path "${ROCM_PATH:-}/lib64"

sanitize_host_include_env() {
  unset CPATH
  unset C_INCLUDE_PATH
  unset CPLUS_INCLUDE_PATH
  unset INCLUDE
}

ensure_unisycl_compat_prefix() {
  if [[ ! -d "$UNISYCL_INSTALL_ROOT/lib" ]]; then
    return
  fi

  if [[ -L "$UNISYCL_COMPAT_PREFIX" || ! -e "$UNISYCL_COMPAT_PREFIX" ]]; then
    ln -sfn "$UNISYCL_INSTALL_ROOT" "$UNISYCL_COMPAT_PREFIX"
  fi
}

ensure_unisycl_compat_prefix
