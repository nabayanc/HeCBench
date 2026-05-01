#!/bin/bash

# --- Configuration ---
# Set the source directory where the subdirectories are currently located.
# Example: SOURCE_DIR="/path/to/your/source_folder"
SOURCE_DIR="$HOME/BENCHMARKS/HeCBench/src"

# Set the destination directory where you want to move the subdirectories.
# This directory will be created if it doesn't exist.
# Example: DEST_DIR="/path/to/your/destination_folder"
DEST_DIR="$HOME/BENCHMARKS/HeCBench/comparsion"

# List the specific subdirectories you want to move.
# Add each subdirectory name in quotes, separated by a space.
SUBDIRS_TO_MOVE=(
    "include"
    "babelstream-sycl"
    "triad-sycl"
    "blas-gemm-sycl"
    "heat2d-sycl"
    "softmax-sycl"
    "backprop-sycl"
    "attention-sycl"
    "bfs-sycl"
    "nw-sycl"
    "lulesh-sycl"
)
# --- End of Configuration ---


# --- Script Logic ---
# Do not edit below this line unless you know what you are doing.

# 1. Check if the source directory exists
if [ ! -d "$SOURCE_DIR" ]; then
    echo "Error: Source directory '$SOURCE_DIR' not found."
    exit 1
fi

# 2. Create the destination directory if it doesn't exist
mkdir -p "$DEST_DIR"
echo "Ensuring destination directory '$DEST_DIR' exists."

# 3. Loop through the array of subdirectories to move
echo "Starting to move directories..."
for subdir in "${SUBDIRS_TO_MOVE[@]}"; do
    FULL_SOURCE_PATH="$SOURCE_DIR/$subdir"

    # Check if the specific subdirectory exists before trying to move it
    if [ -d "$FULL_SOURCE_PATH" ]; then
        # Use the 'mv' command with the '-v' (verbose) flag to show progress
        echo " -> Moving '$FULL_SOURCE_PATH' to '$DEST_DIR/'"
        mv -v "$FULL_SOURCE_PATH" "$DEST_DIR/"
    else
        echo " -> Warning: Subdirectory '$subdir' not found in '$SOURCE_DIR'. Skipping."
    fi
done

echo "Script finished."
