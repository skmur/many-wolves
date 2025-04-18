#!/bin/bash
#SBATCH --job-name=literal_semantics_5stars_third
#SBATCH --account=kempner_grads
#SBATCH --partition=kempner
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=1
#SBATCH --time=0-00:10
#SBATCH --mem=40G
#SBATCH --output=./logs/literal_semantics-5stars-third-%A_%a.out
#SBATCH --error=./logs/literal_semantics-5stars-third-%A_%a.err
#SBATCH --mail-type=END
#SBATCH --mail-user=soniamurthy@g.harvard.edu
#SBATCH --array=0-5  # Array indices for jobs

# Load modules
module load python/3.10.9-fasrc01 
module load Anaconda2/2019.10-fasrc01

# Activate conda environment (optional)
conda activate jennlms
conda deactivate
conda activate jennlms

NAMES=("olmo-sft" "olmo-dpo" "olmo-rlvr" "tulu-sft" "tulu-dpo" "tulu-rlvr")
PATHS=("allenai/OLMo-2-1124-7B-SFT" "allenai/OLMo-2-1124-7B-DPO" "allenai/OLMo-2-1124-7B-Instruct" "allenai/Llama-3.1-Tulu-3-8B-SFT" "allenai/Llama-3.1-Tulu-3-8B-DPO" "allenai/Llama-3.1-Tulu-3-8B")

python run-experiments.py\
  --task="literal_semantics"\
  --model_name="${NAMES[$SLURM_ARRAY_TASK_ID]}"\
  --model_path="${PATHS[$SLURM_ARRAY_TASK_ID]}"\
  --framing="third"\
  --batch_size=32\
  --vignette_scale="5stars"