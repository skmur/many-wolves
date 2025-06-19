#!/bin/bash
#SBATCH --job-name="test_dpo"
#SBATCH --account=<TODO>
#SBATCH --output <TODO>
#SBATCH --error <TODO>
#SBATCH --export=ALL
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=96                     # CPUs per task (96 in H100 nodes)
#SBATCH --mem=0                                # All memory on each node
#SBATCH --exclusive                            # Use entire node resources
#SBATCH --time=1-00:00:00


# Custom environment
source ~/.bashrc
conda deactivate
conda activate # <TODO>

deepspeed --module openrlhf.cli.train_dpo \
    --max_len 4096 \
    --dataset Rexhaif/hh-rlhf-chat-template \
    --prompt_key conversation \
    --chosen_key chosen \
    --rejected_key rejected \
    --micro_train_batch_size 1 \
    --lr_warmup_ratio 0.05 \
    --save_steps 250 \
    --logging_steps 20 \
    --eval_steps 100 \
    --zero_stage 3 \
    --train_split train \
    --eval_split test \
    --max_ckpt_num 15 \
    --no_chat_template False \
    --learning_rate 5e-7 \
    --beta 0.1 \
    --max_epochs 1 \
    --train_batch_size 64 \
    --pretrain meta-llama/Llama-3.1-8B-Instruct \
    --save_path ./ckpts/Llama-3.1-8B-Instruct_dpo \
    --apply_chat_template \
    --bf16 \
    --flash_attn \
    --gradient_checkpointing \
    --save_hf_ckpt \

