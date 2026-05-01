#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT_DIR/results}"
RUN_STAMP="${RUN_STAMP:-20260420_multidevice}"

COMPILE_INPUT="${COMPILE_INPUT:-$RESULTS_ROOT/20260420_multidevice_compile_targeted/compile_results.csv}"
STRONG_INPUT="${STRONG_INPUT:-$RESULTS_ROOT/20260418_multidevice_paper_strong_final/runtime_results.csv}"
WEAK_INPUT="${WEAK_INPUT:-$RESULTS_ROOT/20260418_multidevice_paper_weak_final/runtime_results.csv}"

COMPILE_VALIDATION_DIR="${COMPILE_VALIDATION_DIR:-$RESULTS_ROOT/${RUN_STAMP}_compile_validation}"
COMPILE_RECOVERY_DIR="${COMPILE_RECOVERY_DIR:-$RESULTS_ROOT/${RUN_STAMP}_compile_recovery}"
FINAL_COMPILE_DIR="${FINAL_COMPILE_DIR:-$RESULTS_ROOT/${RUN_STAMP}_compile_final}"
STRONG_FINAL_DIR="${STRONG_FINAL_DIR:-$RESULTS_ROOT/${RUN_STAMP}_strong_final_reuse_recovery}"
WEAK_FINAL_DIR="${WEAK_FINAL_DIR:-$RESULTS_ROOT/${RUN_STAMP}_weak_final_reuse_recovery}"
STRONG_RECOVERY_DIR="${STRONG_RECOVERY_DIR:-$RESULTS_ROOT/${RUN_STAMP}_strong_runtime_recovery}"
WEAK_RECOVERY_DIR="${WEAK_RECOVERY_DIR:-$RESULTS_ROOT/${RUN_STAMP}_weak_runtime_recovery}"

RUN_COMPILE_RECOVERY="${RUN_COMPILE_RECOVERY:-1}"
RUN_RUNTIME_RECOVERY="${RUN_RUNTIME_RECOVERY:-0}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
MEASURED_RUNS="${MEASURED_RUNS:-1}"
RUN_TIMEOUT="${RUN_TIMEOUT:-}"

cd "$ROOT_DIR" || exit 1

echo "== validate compile artifacts =="
python3 "$ROOT_DIR/validate_compile_artifacts.py" "$COMPILE_INPUT" --outdir "$COMPILE_VALIDATION_DIR" || true

recompile_manifest="$COMPILE_VALIDATION_DIR/recompile_manifest.csv"
recompile_count="$(awk -F, 'NR>1 { n++ } END { print n+0 }' "$recompile_manifest")"
if [[ "$recompile_count" -gt 0 && "$RUN_COMPILE_RECOVERY" -eq 1 ]]; then
  echo "== targeted compile recovery ($recompile_count pairs) =="
  python3 "$ROOT_DIR/run_compile_manifest.py" "$recompile_manifest" --output-dir "$COMPILE_RECOVERY_DIR"
fi

recovery_compile_csv="$COMPILE_RECOVERY_DIR/compile_results.csv"
if [[ ! -f "$recovery_compile_csv" ]]; then
  recovery_compile_csv=""
fi

mkdir -p "$FINAL_COMPILE_DIR"
python3 "$ROOT_DIR/merge_compile_results.py" \
  --base "$COMPILE_VALIDATION_DIR/validated_compile_results.csv" \
  ${recovery_compile_csv:+--recovery "$recovery_compile_csv"} \
  --output "$FINAL_COMPILE_DIR/compile_results.csv"

echo "== validate final compile manifest =="
python3 "$ROOT_DIR/validate_compile_artifacts.py" \
  "$FINAL_COMPILE_DIR/compile_results.csv" \
  --outdir "$FINAL_COMPILE_DIR/validation" || true
FINAL_COMPILE_VALIDATION="$FINAL_COMPILE_DIR/validation/binary_validation.csv"

echo "== merge trusted strong runtime rows =="
python3 "$ROOT_DIR/merge_runtime_results.py" \
  --mode strong \
  --output-dir "$STRONG_FINAL_DIR" \
  --compile-validation "$FINAL_COMPILE_VALIDATION" \
  --runtime-csv "$STRONG_INPUT" \
  --allowed-iris-policies depend sdq ftf || true

echo "== merge trusted weak runtime rows =="
python3 "$ROOT_DIR/merge_runtime_results.py" \
  --mode weak \
  --output-dir "$WEAK_FINAL_DIR" \
  --compile-validation "$FINAL_COMPILE_VALIDATION" \
  --runtime-csv "$WEAK_INPUT" \
  --allowed-iris-policies depend sdq ftf || true

strong_missing="$STRONG_FINAL_DIR/missing_or_failed_rows.csv"
weak_missing="$WEAK_FINAL_DIR/missing_or_failed_rows.csv"

echo "== plan strong runtime recovery =="
python3 "$ROOT_DIR/run_runtime_manifest.py" "$strong_missing" \
  --compile-results "$FINAL_COMPILE_DIR/compile_results.csv" \
  --output-dir "$STRONG_RECOVERY_DIR" \
  --warmups "$WARMUP_RUNS" \
  --measured "$MEASURED_RUNS" \
  ${RUN_TIMEOUT:+--timeout "$RUN_TIMEOUT"} \
  --dry-run

echo "== plan weak runtime recovery =="
python3 "$ROOT_DIR/run_runtime_manifest.py" "$weak_missing" \
  --compile-results "$FINAL_COMPILE_DIR/compile_results.csv" \
  --output-dir "$WEAK_RECOVERY_DIR" \
  --warmups "$WARMUP_RUNS" \
  --measured "$MEASURED_RUNS" \
  ${RUN_TIMEOUT:+--timeout "$RUN_TIMEOUT"} \
  --dry-run

if [[ "$RUN_RUNTIME_RECOVERY" -eq 1 ]]; then
  echo "== run strong runtime recovery =="
  python3 "$ROOT_DIR/run_runtime_manifest.py" "$strong_missing" \
    --compile-results "$FINAL_COMPILE_DIR/compile_results.csv" \
    --output-dir "$STRONG_RECOVERY_DIR" \
    --warmups "$WARMUP_RUNS" \
    --measured "$MEASURED_RUNS" \
    ${RUN_TIMEOUT:+--timeout "$RUN_TIMEOUT"}

  echo "== run weak runtime recovery =="
  python3 "$ROOT_DIR/run_runtime_manifest.py" "$weak_missing" \
    --compile-results "$FINAL_COMPILE_DIR/compile_results.csv" \
    --output-dir "$WEAK_RECOVERY_DIR" \
    --warmups "$WARMUP_RUNS" \
    --measured "$MEASURED_RUNS" \
    ${RUN_TIMEOUT:+--timeout "$RUN_TIMEOUT"}

  echo "== remerge strong with recovery rows =="
  python3 "$ROOT_DIR/merge_runtime_results.py" \
    --mode strong \
    --output-dir "$STRONG_FINAL_DIR" \
    --compile-validation "$FINAL_COMPILE_VALIDATION" \
    --runtime-csv "$STRONG_INPUT" \
    --runtime-csv "$STRONG_RECOVERY_DIR/runtime_results.csv" \
    --allowed-iris-policies depend sdq ftf || true

  echo "== remerge weak with recovery rows =="
  python3 "$ROOT_DIR/merge_runtime_results.py" \
    --mode weak \
    --output-dir "$WEAK_FINAL_DIR" \
    --compile-validation "$FINAL_COMPILE_VALIDATION" \
    --runtime-csv "$WEAK_INPUT" \
    --runtime-csv "$WEAK_RECOVERY_DIR/runtime_results.csv" \
    --allowed-iris-policies depend sdq ftf || true
fi

echo "strong_final=$STRONG_FINAL_DIR"
echo "weak_final=$WEAK_FINAL_DIR"
echo "final_compile=$FINAL_COMPILE_DIR/compile_results.csv"
