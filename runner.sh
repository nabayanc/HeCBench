#!/bin/bash

# This script automates the process of validating and running SYCL benchmarks
# based on the successful compilations from a UniSYCL build log.

# Stop the script if any command fails
set -o pipefail

# --- Configuration: Define directory and file paths ---
HECBENCH_DIR=$(pwd)
USY_SRC_DIR="${HECBENCH_DIR}/usy-src"
SYCL_SRC_DIR="${HECBENCH_DIR}/src"
INPUT_LOG_PATH="${USY_SRC_DIR}/build_log.txt"
OUTPUT_LOG_PATH="${SYCL_SRC_DIR}/results.txt"

# --- Main Script Logic ---

echo "--- SYCL Benchmark Validation and Runner (Bash Version) ---"

# Check if the script is being run from the correct 'HeCBench' directory
if [[ ! -d "src" || ! -d "usy-src" ]]; then
    echo "FATAL: This script must be run from the root of the 'HeCBench' directory."
    exit 1
fi

# Verify that the input log file from the UniSYCL build exists
if [[ ! -f "$INPUT_LOG_PATH" ]]; then
    echo "FATAL: Input log file not found at '$INPUT_LOG_PATH'"
    echo "Please ensure you have run the UniSYCL build first."
    exit 1
fi

# Step 1: Parse the UniSYCL log file to find all successfully compiled benchmarks.
# We use awk to find the lines marking a new build, and then print the directory
# name (the last field on the line) if we later see a success marker for that build.
echo "1. Parsing UniSYCL log file: ${INPUT_LOG_PATH}"
SUCCESSFUL_USY_BENCHMARKS=$(awk '
    /^>>> Entering directory and building:/ { current_dir=gensub("/", "", "g", $NF) }
    />>> SUCCESS:/ { print current_dir }
' "$INPUT_LOG_PATH")

# Exit gracefully if no successful benchmarks were found
if [[ -z "$SUCCESSFUL_USY_BENCHMARKS" ]]; then
    echo "No successfully compiled UniSYCL benchmarks found in the log. Exiting."
    exit 0
fi

# Count the number of successful benchmarks for the log header
NUM_SUCCESSFUL=$(echo "$SUCCESSFUL_USY_BENCHMARKS" | grep -c .)
echo "   Found ${NUM_SUCCESSFUL} successful benchmarks to validate."

# Prepare the output log file, overwriting any previous content.
{
    echo "--- SYCL Benchmark Validation and Run Log ---"
    echo "Based on ${NUM_SUCCESSFUL} successful UniSYCL compilations."
    echo ""
} > "$OUTPUT_LOG_PATH"

echo -e "\n2. Compiling and running SYCL versions... Log will be saved to '${OUTPUT_LOG_PATH}'"

# Step 2 & 3: Iterate through each successful benchmark, compile, and run it.
for usy_name in $SUCCESSFUL_USY_BENCHMARKS; do
    # Transform the benchmark name from UniSYCL version to SYCL version
    sycl_name=$(echo "$usy_name" | sed 's/-usy/-sycl/')
    benchmark_dir="${SYCL_SRC_DIR}/${sycl_name}"

    echo -e "\nProcessing: ${sycl_name}"
    
    # Write a header for this benchmark to the main log file
    {
        echo "=================================================="
        echo ">>> Processing benchmark: ${sycl_name}"
        echo "=================================================="
        echo ""
    } >> "$OUTPUT_LOG_PATH"

    # Check if the corresponding SYCL directory exists before proceeding
    if [[ ! -d "$benchmark_dir" ]]; then
        echo "   - WARNING: Directory not found: ${benchmark_dir}. Skipping."
        echo -e "WARNING: Directory not found. Skipping.\n" >> "$OUTPUT_LOG_PATH"
        continue
    fi
    
    # Temporarily change into the benchmark's directory
    pushd "$benchmark_dir" > /dev/null

    # --- CLEAN STEP ---
    CLEAN_CMD="make clean"
    echo "   - Cleaning previous build..."
    echo ">>> Clean command: ${CLEAN_CMD}" >> "$OUTPUT_LOG_PATH"
    echo "" >> "$OUTPUT_LOG_PATH"
    # Execute the clean command, appending its output to the log
    $CLEAN_CMD &>> "$OUTPUT_LOG_PATH"

    # --- COMPILE STEP ---
    COMPILE_CMD="make CC=icpx HIP=yes HIP_ARCH=gfx942"
    echo "   - Compiling with: ${COMPILE_CMD}"
    echo ">>> Compile command: ${COMPILE_CMD}" >> "$OUTPUT_LOG_PATH"
    echo "" >> "$OUTPUT_LOG_PATH"
    
    # Execute the compile command, appending both stdout and stderr to the log
    $COMPILE_CMD &>> "$OUTPUT_LOG_PATH"
    COMPILE_EXIT_CODE=$?
    
    if [[ $COMPILE_EXIT_CODE -ne 0 ]]; then
        echo "   - COMPILE FAILED. See log for details."
        echo -e "\n>>> RESULT: COMPILE FAILED (Exit Code: ${COMPILE_EXIT_CODE})\n" >> "$OUTPUT_LOG_PATH"
        popd > /dev/null # Return to the original directory
        continue
    else
        echo "   - Compile successful."
        echo -e "\n>>> RESULT: COMPILE SUCCESS\n" >> "$OUTPUT_LOG_PATH"
    fi

    # --- RUN STEP ---
    RUN_CMD="make run"
    echo "   - Running with: ${RUN_CMD}"
    echo ">>> Run command: ${RUN_CMD}" >> "$OUTPUT_LOG_PATH"
    echo "" >> "$OUTPUT_LOG_PATH"
    
    # Execute the run command, appending both stdout and stderr to the log
    $RUN_CMD &>> "$OUTPUT_LOG_PATH"
    RUN_EXIT_CODE=$?

    if [[ $RUN_EXIT_CODE -ne 0 ]]; then
        echo "   - RUN FAILED. See log for details."
        echo -e "\n>>> RESULT: RUN FAILED (Exit Code: ${RUN_EXIT_CODE})\n" >> "$OUTPUT_LOG_PATH"
    else
        echo "   - Run successful."
        echo -e "\n>>> RESULT: RUN SUCCESS\n" >> "$OUTPUT_LOG_PATH"
    fi
    
    # Return to the original directory
    popd > /dev/null
done

echo -e "\n--- Script finished. ---"

