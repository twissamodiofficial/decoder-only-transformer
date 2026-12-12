#!/bin/bash
#SBATCH --job-name=gpt_clone_benchmark_sweep
#SBATCH --output=output_%x_%j.out
#SBATCH --error=error_%x_%j.err
#SBATCH --partition=MGPU-TC2           # REQUIRED - specify partition
#SBATCH --qos=normal                   # REQUIRED - specify QoS
#SBATCH --nodes=1                      # REQUIRED
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00

# Submit from the repo root: sbatch scripts/slurm/infer_sweep.sh

# Load modules
module load anaconda/25.5.1

# Activate environment
eval "$(conda shell.bash hook)"
conda activate gpt-clone

# Context x batch sweep with the trained checkpoints. Each config is its own process,
# so an out-of-memory failure only skips that config. All results go to one W&B run at the end.
PROMPT_LENS=${PROMPT_LENS:-"128 512 1024 2048 4096"}
BATCH_SIZES=${BATCH_SIZES:-"1 8 32 64 128 256"}
NUM_TRIALS=${NUM_TRIALS:-24}  # multiple of 4! = 24 model orderings
OUT_DIR=benchmark_results/sweep_${SLURM_JOB_ID:-local}

for prompt_len in $PROMPT_LENS; do
    for batch_size in $BATCH_SIZES; do
        echo "=== prompt_len=$prompt_len batch_size=$batch_size ==="
        python -u -m modules.inference.benchmark_inference \
            --prompt-len "$prompt_len" --batch-size "$batch_size" --num-trials "$NUM_TRIALS" \
            --output-json "$OUT_DIR/prompt${prompt_len}_batch${batch_size}.json" \
            || echo "FAILED: prompt_len=$prompt_len batch_size=$batch_size"
    done
done

python -u -m modules.inference.log_sweep "$OUT_DIR" || echo "W&B upload failed; results are in $OUT_DIR"
echo "Job completed for benchmark sweep"
