#!/bin/zsh

# Script to convert SYCL benchmarks to UniSYCL benchmarks
# For zsh compatibility

# Set directories
SYCL_DIR="/home/nabayanc/BENCHMARKS/HeCBench/src"
UNISYCL_DIR="/home/nabayanc/BENCHMARKS/HeCBench/usy-src"

# Create the output directory if it doesn't exist
mkdir -p "$UNISYCL_DIR"

# Function to extract source files from Makefile
extract_source_files() {
    local makefile="$1"
    
    if [[ ! -f "$makefile" ]]; then
        echo "Warning: Makefile not found in $makefile"
        return 1
    fi
    
    # Look for lines starting with "source" and handle multi-line definitions with backslashes
    awk '
    /^[[:space:]]*source[[:space:]]*=/ {
        # Remove "source = " from the beginning
        gsub(/^[[:space:]]*source[[:space:]]*=[[:space:]]*/, "")
        line = $0
        
        # Check if line ends with backslash (continuation)
        while (line ~ /\\[[:space:]]*$/) {
            # Remove the backslash and any trailing whitespace
            gsub(/\\[[:space:]]*$/, "", line)
            sources = sources " " line
            
            # Read next line
            if ((getline) > 0) {
                gsub(/^[[:space:]]*/, "") # Remove leading whitespace
                line = $0
            } else {
                break
            }
        }
        # Add the final line (without backslash)
        sources = sources " " line
        
        # Clean up extra spaces and print
        gsub(/[[:space:]]+/, " ", sources)
        gsub(/^[[:space:]]*|[[:space:]]*$/, "", sources)
        print sources
        exit
    }' "$makefile"
}

# Function to prompt user for confirmation
prompt_user() {
    local message="$1"
    echo "$message"
    echo -n "Press Enter to proceed, 's' to skip, 'q' to quit: "
    read user_input
    case "$user_input" in
        "q"|"Q")
            echo "Exiting."
            exit 0
            ;;
        "s"|"S")
            return 1  # Skip
            ;;
        *)
            return 0  # Proceed
            ;;
    esac
}

# Function to create makefile_defs.mk
create_makefile_defs() {
    local target_dir="$1"
    
    cat > "$target_dir/makefile_defs.mk" << 'EOF'
IRIS_INSTALL_ROOT ?= $(HOME)/.iris
IRIS=$(IRIS_INSTALL_ROOT)
UNISYCL_INSTALL_ROOT ?= $(HOME)/.charm-sycl
UNISYCL=$(UNISYCL_INSTALL_ROOT)/bin/cscc
UNISYCL_LDFLAGS ?= -L$(UNISYCL)/lib
CXXFLAGS=-I$(IRIS)/include/ -O3
FFLAGS=-g -I$(IRIS)/include/iris
LDFLAGS=-L$(IRIS)/lib
EOF
}

# Function to create UniSYCL Makefile
create_unisycl_makefile() {
    local target_dir="$1"
    local program_name="$2"
    local source_files="$3"
    
    cat > "$target_dir/Makefile" << EOF
# Include your original definitions
include ./makefile_defs.mk

# 1. Define program name and list all source files
program = $program_name
source = $source_files
obj = \$(source:.cpp=.o)

# 2. Main target: links object files to create the final executable.
# This rule now depends on the object files, not the .cpp files.
\$(program): \$(obj)
	\$(UNISYCL) \\
	\$(CXXFLAGS) \\
	-o \$@ \$^ \\
	-L\$(UNISYCL_INSTALL_ROOT)/lib \\
	\$(LDFLAGS) \\
	\$(UNISYCL_LDFLAGS)

# 3. Pattern rule: compiles a single .cpp file into a .o file.
# The '-c' flag tells the compiler to compile only and not link.
%.o: %.cpp
	\$(UNISYCL) \\
	\$(CXXFLAGS) \\
	-I\$(UNISYCL_INSTALL_ROOT)/include \\
	-O3 -c \$< -o \$@

# 4. Clean target: now removes the program AND all generated object files.
clean:
	rm -rf \$(program) \$(obj)
EOF
}

# Main processing
echo "Starting SYCL to UniSYCL conversion..."
echo "Source directory: $SYCL_DIR"
echo "Target directory: $UNISYCL_DIR"
echo

# Counter for statistics
total_found=0
total_processed=0
total_errors=0
total_skipped=0
total_source_only=0
total_user_skipped=0

# Collect all SYCL directories and sort them alphabetically
echo "Collecting SYCL benchmark directories..."
sycl_dirs=()
for dir in "$SYCL_DIR"/*-sycl(/); do
    if [[ -d "$dir" ]]; then
        sycl_dirs+=("$dir")
    fi
done

# Sort directories alphabetically
sycl_dirs=(${(o)sycl_dirs})

echo "Found ${#sycl_dirs[@]} directories. Processing alphabetically..."
echo

# Process each directory with user interaction
for sycl_benchmark_dir in "${sycl_dirs[@]}"; do
    total_found=$((total_found + 1))
    
    # Extract the directory name
    dir_name="${sycl_benchmark_dir:t}"
    
    # Extract benchmark name by removing -sycl suffix
    if [[ "$dir_name" == *-sycl ]]; then
        benchmark_name="${dir_name%-sycl}"
    else
        echo "Warning: Directory $dir_name doesn't end with -sycl, skipping..."
        continue
    fi
    
    echo "=== $dir_name -> ${benchmark_name}-usy ==="
    
    # Check if target directory already exists
    target_dir="$UNISYCL_DIR/${benchmark_name}-usy"
    if [[ -d "$target_dir" ]]; then
        # Check if it has source files (.cpp files)
        cpp_count=$(find "$target_dir" -maxdepth 1 -name "*.cpp" | wc -l)
        
        if [[ $cpp_count -gt 0 ]]; then
            # Directory exists and has source files - this is a hand-fixed directory
            echo "DETECTED: Hand-fixed directory ($cpp_count .cpp files)"
            echo "ACTION: Skip to preserve manual work"
            
            if prompt_user "Skip this directory?"; then
                echo "Skipping."
                total_skipped=$((total_skipped + 1))
                continue
            else
                echo "Will overwrite existing files."
                copy_only_sources=false
            fi
        else
            # Directory exists but no source files - created by broken script
            echo "DETECTED: Missing source files (broken script directory)"
            echo "ACTION: Add source files, preserve Makefiles"
            
            if prompt_user "Add missing source files?"; then
                echo "Adding source files."
                copy_only_sources=true
            else
                echo "Skipped by user."
                total_user_skipped=$((total_user_skipped + 1))
                continue
            fi
        fi
    else
        # Directory doesn't exist - full processing
        echo "DETECTED: New directory"
        echo "ACTION: Create complete benchmark"
        
        if prompt_user "Create new benchmark?"; then
            echo "Creating new benchmark."
            copy_only_sources=false
            mkdir -p "$target_dir"
        else
            echo "Skipped by user."
            total_user_skipped=$((total_user_skipped + 1))
            continue
        fi
    fi
    
    # Copy all source files from SYCL directory to UniSYCL directory
    echo "Copying files..."
    
    # Copy all common source file types using zsh globbing
    file_types_copied=0
    
    # Set null_glob option to handle cases where no files match
    setopt null_glob
    
    # Copy source files
    for ext in cpp hpp h cu c cc cxx; do
        files=("$sycl_benchmark_dir"/*.$ext)
        if [[ ${#files[@]} -gt 0 && -f "${files[1]}" ]]; then
            cp "$sycl_benchmark_dir"/*.$ext "$target_dir/" 2>/dev/null
            copied_count=${#files[@]}
            echo "  Copied $copied_count .$ext files"
            file_types_copied=$((file_types_copied + copied_count))
        fi
    done
    
    # Copy data and documentation files
    for ext in txt dat bin json xml md; do
        files=("$sycl_benchmark_dir"/*.$ext)
        if [[ ${#files[@]} -gt 0 && -f "${files[1]}" ]]; then
            cp "$sycl_benchmark_dir"/*.$ext "$target_dir/" 2>/dev/null
            copied_count=${#files[@]}
            echo "  Copied $copied_count .$ext files"
            file_types_copied=$((file_types_copied + copied_count))
        fi
    done
    
    # Copy README files
    readme_files=("$sycl_benchmark_dir"/README*)
    if [[ ${#readme_files[@]} -gt 0 && -f "${readme_files[1]}" ]]; then
        cp "$sycl_benchmark_dir"/README* "$target_dir/" 2>/dev/null
        copied_count=${#readme_files[@]}
        echo "  Copied $copied_count README files"
        file_types_copied=$((file_types_copied + copied_count))
    fi
    
    # Restore default globbing behavior
    unsetopt null_glob
    
    if [[ $file_types_copied -eq 0 ]]; then
        echo "  Warning: No files found to copy"
    fi
    
    # Only create/update Makefiles if this is not a source-only update
    if [[ "$copy_only_sources" == "false" ]]; then
        # Look for Makefile in the source directory
        makefile_path="$sycl_benchmark_dir/Makefile"
        if [[ ! -f "$makefile_path" ]]; then
            # Try alternative names
            if [[ -f "$sycl_benchmark_dir/makefile" ]]; then
                makefile_path="$sycl_benchmark_dir/makefile"
            elif [[ -f "$sycl_benchmark_dir/GNUmakefile" ]]; then
                makefile_path="$sycl_benchmark_dir/GNUmakefile"
            else
                echo "  Error: No Makefile found in $sycl_benchmark_dir"
                total_errors=$((total_errors + 1))
                continue
            fi
        fi
        
        # Extract source files from the original Makefile
        source_files=$(extract_source_files "$makefile_path")
        
        if [[ -z "$source_files" ]]; then
            echo "  Warning: Could not extract source files from $makefile_path"
            echo "  Using default: main.cpp"
            source_files="main.cpp"
            total_errors=$((total_errors + 1))
        else
            echo "  Found source files: $source_files"
        fi
        
        # Create the program name (benchmark-usy)
        program_name="${benchmark_name}-usy"
        
        # Create makefile_defs.mk
        create_makefile_defs "$target_dir"
        
        # Create the UniSYCL Makefile
        create_unisycl_makefile "$target_dir" "$program_name" "$source_files"
        
        echo "Created: $target_dir"
        echo "- $file_types_copied files copied"
        echo "- Makefile: $program_name with sources: $source_files"
        echo "- makefile_defs.mk"
        
        total_processed=$((total_processed + 1))
        
    else
        # This was a source-only update (broken script recovery)
        echo "Updated: $target_dir"
        echo "- $file_types_copied files copied (Makefiles preserved)"
        
        total_source_only=$((total_source_only + 1))
    fi
    
    echo

done

# Print summary
echo 
echo "Summary:"
echo "Found: $total_found"
echo "New: $total_processed"
echo "Recovery: $total_source_only"
echo "Skipped (hand-fixed): $total_skipped"
echo "Skipped (user): $total_user_skipped"
echo "Errors: $total_errors"

if [[ $total_processed -gt 0 ]] || [[ $total_source_only -gt 0 ]]; then
    echo
    echo "Build with: cd $UNISYCL_DIR/<name>-usy && make"
fi