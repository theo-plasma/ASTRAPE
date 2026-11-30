#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT="dry-air"

## Parse the input args
while [[ $# -gt 0 ]]; do
    case "$1" in
        --experiment)
            EXPERIMENT="$2"
            shift 2
            ;;
        --experiment=*)
            EXPERIMENT="${1#*=}"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--experiment EXPERIMENT]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

## Some housekeeping
ROOT=$PWD
BUILD_DIR="$ROOT/build"
SCRIPTS_DIR="$ROOT/scripts"
CONFIG_DIR="$ROOT/configs"
EXP_DIR=$ROOT/latest_experiment 

CONFIG_FILE="$CONFIG_DIR/${EXPERIMENT}.toml"
GENERATED_DIR="$BUILD_DIR/generated"

## Dummy check
if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Could not find config file: $CONFIG_FILE" >&2
    echo "Available experiments:" >&2
    find "$CONFIG_DIR" -maxdepth 1 -name "*.toml" -printf "  %f\n" >&2
    exit 1
fi

## We want to recompile everytime for safety
mkdir -p "$BUILD_DIR"
rm -rf "$BUILD_DIR"/*
mkdir -p "$GENERATED_DIR"
mkdir -p $EXP_DIR

## Which machine. Read [slurm].system from the toml (default: lumi)
SYSTEM=$(sed -n 's/^[[:space:]]*system[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$CONFIG_FILE" | head -n1)
SYSTEM="${SYSTEM:-lumi}"

echo "Selected experiment: $EXPERIMENT"
echo "Using config: $CONFIG_FILE"
echo "Target system: $SYSTEM"

case "$SYSTEM" in
    lumi)
        module load cray-python/3.11
        export MPICH_GPU_SUPPORT_ENABLED=1
        export MPICH_OFI_NIC_POLICY=NUMA
        module load LUMI partition/G rocm buildtools
        CMAKE_ARGS=(-DSYSTEM=lumi -DCMAKE_CXX_COMPILER=amdclang++)
        ;;
    borg)
        CMAKE_ARGS=(-DSYSTEM=borg
                    -DCMAKE_C_COMPILER=gcc-12 -DCMAKE_CXX_COMPILER=g++-12
                    -DCMAKE_CUDA_COMPILER="$(which nvcc)" -DCMAKE_CUDA_HOST_COMPILER=g++-12
                    -DCMAKE_CUDA_ARCHITECTURES=86)
        ;;
    *)
        echo "Unknown system '$SYSTEM' in $CONFIG_FILE (expected lumi or borg)" >&2
        exit 1
        ;;
esac

## Call python to set up the initconditions
echo "Generating the experiment..."
python3 "$SCRIPTS_DIR/generate_experiment.py" \
    --experiment "$EXPERIMENT" \
    --config "$CONFIG_FILE" \
    --init-output "$GENERATED_DIR/InitConditions.generated.hpp" \
    --atmosphere-output "$GENERATED_DIR/atmosphere.ini" \
    --args-output "$GENERATED_DIR/experiment_args.sh" \
    --script-output "$BUILD_DIR/script.sh"

echo "I finished setting up the experiment! Information lives in " $EXP_DIR

## Move the created files around
chmod +x "$GENERATED_DIR/experiment_args.sh"


echo "Compiling..."
## Compile the code
cd "$BUILD_DIR"

cmake .. "${CMAKE_ARGS[@]}" > compilation.log
cmake --build . -j8 >> compilation.log
echo "Compiled astrapé!"

## Put the scripts where they need to be
cp "$SCRIPTS_DIR/gpu-affinity.sh" "$BUILD_DIR/"
chmod +x "$BUILD_DIR/gpu-affinity.sh"
cp "$CONFIG_FILE" "$BUILD_DIR/experiment.toml"

echo "Removing old data..." 
rm -rf $ROOT/output/binary/density/*
rm -rf $ROOT/output/binary/field/*
rm -rf $ROOT/output/binary/particle/*

# In case these don't exist already
mkdir -p $ROOT/output/binary/density
mkdir -p $ROOT/output/binary/field
mkdir -p $ROOT/output/binary/particle

echo "Sending off experiment..."

## Submit the job
sbatch "$BUILD_DIR/script.sh"

## Just for tidiness
cd $ROOT

## Copy the experiment into the latest folder
cp $GENERATED_DIR/InitConditions.generated.hpp $EXP_DIR/
cp $GENERATED_DIR/atmosphere.ini $EXP_DIR/
cp $GENERATED_DIR/experiment_args.sh $EXP_DIR/

echo "I submitted the job! Check its status with squeue --me. Thanks for now!"