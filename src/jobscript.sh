#!/bin/bash
#SBATCH --job-name=expanded_rsa
#SBATCH --account=kempner_grads
#SBATCH --partition=kempner_h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=1
#SBATCH --time=0-00:15
#SBATCH --mem=40G
#SBATCH --output=./logs/expanded-rsa-%A_%a.out
#SBATCH --error=./logs/expanded-rsa-%A_%a.err
#SBATCH --mail-type=END
#SBATCH --mail-user=soniamurthy@g.harvard.edu
#SBATCH --array=0-7  # 8 model paths total

# Define model arrays
MODEL_PATHS=(
    "rosieyzh/llama3.1-8b-hh-hf-sft"
    "rosieyzh/qwen2.5-7b-hh-hf-sft"
    "rosieyzh/qwen2.5-7b-hh-hf-dpo"
    "rosieyzh/llama3.1-8b-uf-sft"
    "rosieyzh/qwen2.5-7b-uf-sft"
    "rosieyzh/llama3.1-8b-uf-dpo"
    "rosieyzh/qwen2.5-7b-uf-dpo"
    "rosieyzh/llama3.1-8b-hh-hf-dpo"
)

# Map paths to model names (based on whether it's llama or qwen)
MODEL_NAMES=(
    "llama-instruct"  # llama3.1-8b-hh-hf-sft
    "qwen-instruct"   # qwen2.5-7b-hh-hf-sft
    "qwen-instruct"   # qwen2.5-7b-hh-hf-dpo
    "llama-instruct"  # llama3.1-8b-uf-sft
    "qwen-instruct"   # qwen2.5-7b-uf-sft
    "llama-instruct"  # llama3.1-8b-uf-dpo
    "qwen-instruct"   # qwen2.5-7b-uf-dpo
    "llama-instruct"  # llama3.1-8b-hh-hf-dpo
)

# Get current model based on array task ID
MODEL_PATH=${MODEL_PATHS[$SLURM_ARRAY_TASK_ID]}
MODEL_NAME=${MODEL_NAMES[$SLURM_ARRAY_TASK_ID]}

echo "======================================"
echo "Running Configuration:"
echo "  Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "  Model Name: $MODEL_NAME"
echo "  Model Path: $MODEL_PATH"
echo "======================================"

# Source API keys
source ../export_keys_mats.sh

# Run the experiment
uv run python run-expanded-experiments.py \
    --model_type="hf" \
    --model_name="$MODEL_NAME" \
    --model_path="$MODEL_PATH" \
    --batch_size=56 \
    --utterances_file="../llm-output/generated_utterances/utterances-openai-reasoner-low.csv"