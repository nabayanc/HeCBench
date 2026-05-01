#!/usr/bin/env bash
set -euo pipefail

TOP_LEVEL="${TOP_LEVEL:-$HOME}"
COMPARISON_PAPER_ROOT="${COMPARISON_PAPER_ROOT:-$TOP_LEVEL/COMPARISON_PAPER}"
ZENITH_SOURCES_DIR="${ZENITH_SOURCES_DIR:-$COMPARISON_PAPER_ROOT/SOURCES/zenith}"
ZENITH_IMPL_ROOT="${ZENITH_IMPL_ROOT:-$ZENITH_SOURCES_DIR/sycl-implementations}"

mkdir -p \
  "$ZENITH_IMPL_ROOT/dpcpp" \
  "$ZENITH_IMPL_ROOT/adaptivecpp" \
  "$ZENITH_IMPL_ROOT/unisycl" \
  "$ZENITH_IMPL_ROOT/iris" \
  "$ZENITH_IMPL_ROOT/llvm-19.1.0"

printf 'zenith_sources_dir=%s\n' "$ZENITH_SOURCES_DIR"
printf 'zenith_impl_root=%s\n' "$ZENITH_IMPL_ROOT"
