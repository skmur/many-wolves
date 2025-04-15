#!/bin/bash
#SBATCH --job-name=politeness_tulu_literalsemantics
#SBATCH --account=kempner_grads
#SBATCH --partition=kempner
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=1
#SBATCH --time=0-00:10
#SBATCH --mem=40G
#SBATCH --output=./logs/tulu-literalsemantics-%A_%a.out
#SBATCH --error=./logs/tulu-literalsemantics-%A_%a.err
#SBATCH --mail-type=END
#SBATCH --mail-user=soniamurthy@g.harvard.edu
#SBATCH --array=0-1  # Array indices for jobs

# Load modules
module load python/3.10.9-fasrc01 
module load Anaconda2/2019.10-fasrc01

# Activate conda environment (optional)
conda activate jennlms
conda deactivate
conda activate jennlms

NAMES=("tulu-sft" "tulu-dpo")
PATHS=("allenai/Llama-3.1-Tulu-3-8B-SFT" "allenai/Llama-3.1-Tulu-3-8B-DPO")

python run-experiments.py\
  --task="politeness"\
  --task_version="mc"\
  --model_name="${NAMES[$SLURM_ARRAY_TASK_ID]}"\
  --model_path="${PATHS[$SLURM_ARRAY_TASK_ID]}"\
  --hf_token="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"\
  --framing="third"\
  --batch_size=32\
  --literal_semantics=True