#!/bin/bash
export HOST=$(hostname -s)
export TOP_LEVEL="${TOP_LEVEL:-$HOME}"
export COMPARISON_PAPER_ROOT="${COMPARISON_PAPER_ROOT:-$TOP_LEVEL/COMPARISON_PAPER}"
export SOURCES_DIR="${SOURCES_DIR:-$COMPARISON_PAPER_ROOT/SOURCES}"
export IMPL_BASE="${IMPL_BASE:-$SOURCES_DIR/sycl-implementations}"
export IMPL_DIR="${IMPL_DIR:-$IMPL_BASE/$HOST}"

echo "Setting up backends for $HOST"
if [ "$HOST" = "milan2" ] ; then
  export BACKENDS="cuda,openmp"
  export CUDA_DEV_TARGET=sm_70
  export CUDA=yes
  module load gcc/13.2.0
  if module avail nvhpc/25.5 >/dev/null 2>&1; then
    module load nvhpc/25.5
  elif module avail nvhpc/24.1 >/dev/null 2>&1; then
    module load nvhpc/24.1
  fi
  export GCC_DIR=/auto/software/swtree/ubuntu22.04/x86_64/gcc/13.2.0
  if [ -n "${NVHPC_CUDA_HOME:-}" ]; then
    export CUDA_PATH="$NVHPC_CUDA_HOME"
  elif [ -z "${CUDA_PATH:-}" ]; then
    if command -v nvcc >/dev/null 2>&1; then
      _nvcc_bin="$(command -v nvcc)"
      _nvhpc_compilers_root="$(dirname "$(dirname "$_nvcc_bin")")"
      _nvhpc_root="$(dirname "$_nvhpc_compilers_root")"
      if [ -d "$_nvhpc_root/cuda" ]; then
        _detected_cuda="$(find "$_nvhpc_root/cuda" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
        if [ -n "$_detected_cuda" ]; then
          export CUDA_PATH="$_detected_cuda"
        fi
      fi
      unset _nvcc_bin _nvhpc_compilers_root _nvhpc_root _detected_cuda
    elif [ -n "${NVHPC_HOME:-}" ]; then
      export CUDA_PATH="$NVHPC_HOME/cuda"
    fi
  fi
  if [ -n "${CUDA_PATH:-}" ] && [ ! -e "$CUDA_PATH/extras/CUPTI/lib64/libcupti.so" ]; then
    while IFS= read -r _cuda_dir; do
      if [ -e "$_cuda_dir/extras/CUPTI/lib64/libcupti.so" ]; then
        export CUDA_PATH="$_cuda_dir"
        break
      fi
    done < <(find "$CUDA_PATH" -maxdepth 1 -mindepth 1 -type d -name '[0-9]*' | sort)
    unset _cuda_dir
  fi
  if [ -n "${CUDA_PATH:-}" ] && command -v readlink >/dev/null 2>&1; then
    _cuda_real="$(readlink -f "$CUDA_PATH" 2>/dev/null || true)"
    if [ -n "$_cuda_real" ] && [ -d "$_cuda_real" ]; then
      export CUDA_PATH="$_cuda_real"
    fi
    unset _cuda_real
  fi
  if [ -n "${CUDA_PATH:-}" ]; then
    export CUDA_HOME="$CUDA_PATH"
    export CUDAToolkit_ROOT="$CUDA_PATH"
  fi
elif [ "$HOST" = "faraday" ] ; then
  export BACKENDS="openmp,hip"
  export HIP_DEV_TARGET=gfx942
  # module load oneapi/tbb oneapi/compiler-rt/ oneapi/umf oneapi/compiler/latest
elif [ "$HOST" = "milan0" ] ; then
  export BACKENDS="cuda,openmp"
  export CUDA_DEV_TARGET=sm_80
 elif [ "$HOST" = "hudson" ] ; then
  export BACKENDS="cuda,openmp"
  export CUDA_DEV_TARGET=sm_90
  export CUDA_PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/2024/cuda/12.6
  export NCORES=64
elif [ "$HOST" = "equinox" ] ; then
  export BACKENDS="cuda,openmp"
  export CUDA_DEV_TARGET=sm_70
elif [ "$HOST" = "leconte" ] ; then
  export BACKENDS="cuda,openmp"
  export CUDA_DEV_TARGET=sm_70
elif [ "$HOST" = "oswald00" ] ; then
  export BACKENDS="cuda,openmp"
  export CUDA_DEV_TARGET=sm_60
elif [ "$HOST" = "explorer" ] ; then
  export BACKENDS="hip,openmp"
  export HIP_DEV_TARGET=gfx906
elif [ "$HOST" = "radeon" ] ; then
  export BACKENDS="hip,openmp"
  export HIP_DEV_TARGET=gfx906
elif [ "$HOST" = "clark" ] ; then
  export BACKENDS="openmp"
elif [ "$HOST" = "pharaoh" ] ; then
  export BACKENDS="openmp"
elif [ "$HOST" = "zenith" ] ; then
  export BACKENDS="cuda,hip,openmp"
  export CUDA_LIB_PATH=$CUDA_PATH/targets/x86_64-linux/lib/stubs
  export CUDA_DEV_TARGET=sm_86
  export HIP_DEV_TARGET=gfx1030
else
   echo "Unknown system ($HOST)." && exit 1
fi

export DPCPP_ROOT="${DPCPP_ROOT:-$IMPL_DIR/.dpcpp}"
if [ ! -d "$DPCPP_ROOT" ] && [ -d "$IMPL_DIR/dpc++-cuda" ]; then
  export DPCPP_ROOT="$IMPL_DIR/dpc++-cuda"
fi
export ADAPTIVECPP_ROOT="${ADAPTIVECPP_ROOT:-$IMPL_DIR/adaptivecpp}"
export UNISYCL_INSTALL_ROOT="${UNISYCL_INSTALL_ROOT:-$IMPL_DIR/unisycl}"
export IRIS_INSTALL_ROOT="${IRIS_INSTALL_ROOT:-$IMPL_DIR/iris}"
if [[ -z "${LLVM_INSTALL_ROOT:-}" ]]; then
  if [[ -d "$IMPL_DIR/llvm-19.1.0" ]]; then
    export LLVM_INSTALL_ROOT="$IMPL_DIR/llvm-19.1.0"
  elif [[ -d "$IMPL_DIR/llvm-19.0.1" ]]; then
    export LLVM_INSTALL_ROOT="$IMPL_DIR/llvm-19.0.1"
  else
    latest_llvm="$(find "$IMPL_DIR" -maxdepth 1 -mindepth 1 -type d -name 'llvm-19*' | sort | tail -n 1)"
    export LLVM_INSTALL_ROOT="$latest_llvm"
    unset latest_llvm
  fi
fi
export DPCPP_CXX="${DPCPP_CXX:-$DPCPP_ROOT/bin/clang++}"
export ADAPTIVECPP_CXX="${ADAPTIVECPP_CXX:-$ADAPTIVECPP_ROOT/bin/acpp}"
export UNISYCL_CXX="${UNISYCL_CXX:-$UNISYCL_INSTALL_ROOT/bin/cscc}"

if [[ $BACKENDS == *"cuda"* ]]; then
  if [ -z "${CUDA_PATH:-}" ] && command -v nvcc >/dev/null 2>&1; then
    _nvcc_path="$(readlink -f "$(command -v nvcc)" 2>/dev/null || command -v nvcc)"
    _cuda_bin_dir="$(dirname "$_nvcc_path")"
    _cuda_root_dir="$(dirname "$_cuda_bin_dir")"
    if [ -d "$_cuda_root_dir" ]; then
      export CUDA_PATH="$_cuda_root_dir"
      export CUDA_HOME="$CUDA_PATH"
      export CUDAToolkit_ROOT="$CUDA_PATH"
    fi
    unset _nvcc_path _cuda_bin_dir _cuda_root_dir
  fi

  if [ -n "${CUDA_PATH:-}" ]; then
    export CUDA_LIB_PATH="${CUDA_LIB_PATH:=${CUDA_PATH}/targets/x86_64-linux/lib/stubs}"
    export CUDA_TOOLKIT_ROOT_PATH="${CUDA_TOOLKIT_ROOT_PATH:-$CUDA_PATH}"
    export NVCXX="${NVCXX:-$(dirname "$(dirname "$(command -v nvcc 2>/dev/null || echo ${CUDA_PATH}/bin/nvcc)")")/bin/nvc++}"
    export NVMATHLIBS="${NVMATHLIBS:-$(dirname "${CUDA_PATH}")/math_libs}"
    export CUDA_HOME="$CUDA_PATH"
    export CUDAToolkit_ROOT="$CUDA_PATH"
    export CUDA_TOOLKIT_ROOT_DIR="$CUDA_PATH"
  fi
fi

if [[ -x "${GCC_DIR}/bin/gcc" && -x "${GCC_DIR}/bin/g++" ]]; then
  export CC="${GCC_DIR}/bin/gcc"
  export CXX="${GCC_DIR}/bin/g++"
else
  export CC=`which gcc`
  export CXX=`which g++`
fi
export GCC_TOOLCHAIN="${GCC_TOOLCHAIN:-$GCC_DIR}"
export DPCPP_INSTALL_ROOT="$DPCPP_ROOT"

append_ld_library_path() {
  local dir="$1"
  if [ -d "$dir" ]; then
    case ":${LD_LIBRARY_PATH:-}:" in
      *":$dir:"*) ;;
      *)
        if [ -n "${LD_LIBRARY_PATH:-}" ]; then
          export LD_LIBRARY_PATH="$dir:$LD_LIBRARY_PATH"
        else
          export LD_LIBRARY_PATH="$dir"
        fi
        ;;
    esac
  fi
}

append_ld_library_path "$DPCPP_ROOT/lib"
append_ld_library_path "$ADAPTIVECPP_ROOT/lib"
append_ld_library_path "$LLVM_INSTALL_ROOT/lib/x86_64-unknown-linux-gnu"
append_ld_library_path "$LLVM_INSTALL_ROOT/lib"
append_ld_library_path "$IRIS_INSTALL_ROOT/lib"
append_ld_library_path "$IRIS_INSTALL_ROOT/lib64"
append_ld_library_path "$UNISYCL_INSTALL_ROOT/lib"
if [ -n "${CUDA_PATH:-}" ]; then
  append_ld_library_path "$CUDA_PATH/lib64"
  append_ld_library_path "$CUDA_PATH/targets/x86_64-linux/lib"
  append_ld_library_path "$CUDA_PATH/extras/CUPTI/lib64"
fi

sanitize_host_include_env() {
  unset CPATH
  unset C_INCLUDE_PATH
  unset CPLUS_INCLUDE_PATH
  unset INCLUDE
}
