#!/bin/zsh

# Script to build all UniSYCL benchmarks and log output
# Streams output to file in real-time

UNISYCL_DIR="/home/nabayanc/BENCHMARKS/HeCBench/usy-src"
OUTPUT_FILE="$UNISYCL_DIR/unisycl_build_results.txt"

# Check if directory exists
if [[ ! -d "$UNISYCL_DIR" ]]; then
    echo "Error: Directory $UNISYCL_DIR does not exist"
    exit 1
fi

# Initialize output file (use absolute path)
echo "UniSYCL Benchmark Build Results" > "$OUTPUT_FILE"
echo "Generated on: $(date)" >> "$OUTPUT_FILE"
echo "Build directory: $UNISYCL_DIR" >> "$OUTPUT_FILE"
echo "=========================================" >> "$OUTPUT_FILE"
echo "" >> "$OUTPUT_FILE"

# Collect all -usy directories and sort them alphabetically
echo "Collecting UniSYCL benchmark directories..."
usy_dirs=()
for dir in "$UNISYCL_DIR"/*-usy(/); do
    if [[ -d "$dir" && -f "$dir/Makefile" ]]; then
        usy_dirs+=("$dir")
    fi
done

# Sort directories alphabetically
usy_dirs=(${(o)usy_dirs})

echo "Found ${#usy_dirs[@]} UniSYCL benchmark directories"
echo "Building all benchmarks and logging to: $OUTPUT_FILE"
echo

# Counters and tracking
total_benchmarks=0
successful_builds=0
failed_builds=0
current_letter=""
successful_list=()
failed_list=()

# Process each directory
for benchmark_dir in "${usy_dirs[@]}"; do
    # Extract benchmark name
    benchmark_name="${benchmark_dir:t}"
    first_letter="${benchmark_name[1]:u}"  # First letter, uppercase
    
    # Check if we're starting a new alphabetical section
    if [[ "$first_letter" != "$current_letter" ]]; then
        current_letter="$first_letter"
        echo "" >> "$OUTPUT_FILE"
        echo "==================== SECTION: $current_letter ====================" >> "$OUTPUT_FILE"
        echo "" >> "$OUTPUT_FILE"
    fi
    
    echo "Building: $benchmark_name"
    echo "========================================="
    total_benchmarks=$((total_benchmarks + 1))
    
    # Add build header to output file
    echo "--- BUILD: $benchmark_name ---" >> "$OUTPUT_FILE"
    echo "Directory: $benchmark_dir" >> "$OUTPUT_FILE"
    echo "Started: $(date)" >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"
    echo "Build output:" >> "$OUTPUT_FILE"
    
    # Change to benchmark directory
    cd "$benchmark_dir"
    
    # Extract expected executable name
    expected_executable="${benchmark_name}"
    
    # Remove existing executable if it exists (to ensure clean test)
    [[ -f "$expected_executable" ]] && rm -f "$expected_executable"
    
    # Run make and stream output to both terminal and file
    # Use absolute path for output file to avoid issues with changing directories
    make 2>&1 | while IFS= read -r line; do
        echo "$line"  # Show on terminal
        echo "$line" >> "$OUTPUT_FILE"  # Write to file
    done
    
    # Check if executable was created (this is the real success test)
    if [[ -f "$expected_executable" ]]; then
        echo "" >> "$OUTPUT_FILE"
        echo "BUILD STATUS: SUCCESS (executable $expected_executable created)" >> "$OUTPUT_FILE"
        echo "✓ SUCCESS: $benchmark_name (executable created)"
        echo "========================================="
        successful_builds=$((successful_builds + 1))
        successful_list+=("$benchmark_name")
    else
        echo "" >> "$OUTPUT_FILE"
        echo "BUILD STATUS: FAILED (executable $expected_executable not found)" >> "$OUTPUT_FILE"
        echo "✗ FAILED: $benchmark_name (no executable created)"
        echo "========================================="
        failed_builds=$((failed_builds + 1))
        failed_list+=("$benchmark_name")
    fi
    
    # Add completion info to file
    echo "Completed: $(date)" >> "$OUTPUT_FILE"
    echo "--- END: $benchmark_name ---" >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"
    
    # Also run make clean to avoid conflicts
    make clean > /dev/null 2>&1
done

# Add summary to output file
echo "" >> "$OUTPUT_FILE"
echo "=========================================" >> "$OUTPUT_FILE"
echo "BUILD SUMMARY" >> "$OUTPUT_FILE"
echo "=========================================" >> "$OUTPUT_FILE"
echo "Total benchmarks: $total_benchmarks" >> "$OUTPUT_FILE"
echo "Successful builds: $successful_builds" >> "$OUTPUT_FILE"
echo "Failed builds: $failed_builds" >> "$OUTPUT_FILE"
echo "Success rate: $(( successful_builds * 100 / total_benchmarks ))%" >> "$OUTPUT_FILE"
echo "" >> "$OUTPUT_FILE"

# Add list of successful builds
if [[ $successful_builds -gt 0 ]]; then
    echo "SUCCESSFUL BUILDS:" >> "$OUTPUT_FILE"
    echo "==================" >> "$OUTPUT_FILE"
    for build in "${successful_list[@]}"; do
        echo "✓ $build" >> "$OUTPUT_FILE"
    done
    echo "" >> "$OUTPUT_FILE"
fi

# Add list of failed builds
if [[ $failed_builds -gt 0 ]]; then
    echo "FAILED BUILDS:" >> "$OUTPUT_FILE"
    echo "==============" >> "$OUTPUT_FILE"
    for build in "${failed_list[@]}"; do
        echo "✗ $build" >> "$OUTPUT_FILE"
    done
    echo "" >> "$OUTPUT_FILE"
fi

echo "Completed: $(date)" >> "$OUTPUT_FILE"

# Print summary to console
echo
echo "========================================="
echo "BUILD SUMMARY"
echo "========================================="
echo "Total benchmarks: $total_benchmarks"
echo "Successful builds: $successful_builds"
echo "Failed builds: $failed_builds"
echo "Success rate: $(( successful_builds * 100 / total_benchmarks ))%"
echo
echo "Complete build log saved to: $OUTPUT_FILE"

# Show successful builds on console
if [[ $successful_builds -gt 0 ]]; then
    echo
    echo "SUCCESSFUL BUILDS:"
    for build in "${successful_list[@]}"; do
        echo "✓ $build"
    done
fi

# Show failed builds on console
if [[ $failed_builds -gt 0 ]]; then
    echo
    echo "FAILED BUILDS:"
    for build in "${failed_list[@]}"; do
        echo "✗ $build"
    done
fi

echo
echo "Output file location: $OUTPUT_FILE"