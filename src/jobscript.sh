#!/bin/bash
#SBATCH --job-name=literal_semantics_5stars
#SBATCH --account=kempner_grads
#SBATCH --partition=kempner_requeue
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=1
#SBATCH --time=0-00:10
#SBATCH --mem=40G
#SBATCH --output=./logs/literal_semantics-5stars-%A_%a.out
#SBATCH --error=./logs/literal_semantics-5stars-%A_%a.err
#SBATCH --mail-type=END
#SBATCH --mail-user=soniamurthy@g.harvard.edu
#SBATCH --array=0-2  # Array indices for jobs

# Load modules
module load python/3.10.9-fasrc01 
module load Anaconda2/2019.10-fasrc01

# Activate conda environment (optional)
conda activate jennlms
conda deactivate
conda activate jennlms

NAMES=("qwen-instruct" "llama-instruct" "gemma-instruct")
PATHS=("Qwen/Qwen2.5-7B-Instruct" "meta-llama/Meta-Llama-3.1-8B-Instruct" "google/gemma-2-9b-it")

python run-experiments.py\
  --task="literal_semantics"\
  --model_type="hf"\
  --model_name="${NAMES[$SLURM_ARRAY_TASK_ID]}"\
  --model_path="${PATHS[$SLURM_ARRAY_TASK_ID]}"\
  --batch_size=128\
  --vignette_scale="5stars"