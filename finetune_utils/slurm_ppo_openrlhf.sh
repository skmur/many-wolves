#!/bin/bash
#SBATCH --job-name="test_ppo"
#SBATCH --account=<TODO>
#SBATCH --output <TODO>
#SBATCH --error <TODO>
#SBATCH --export=ALL
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=96                     # CPUs per task (96 in H100 nodes)
#SBATCH --mem=0                                # All memory on each node
#SBATCH --exclusive                            # Use entire node resources
#SBATCH --time=0-10:00:00


# Custom environment
source ~/.bashrc
conda deactivate
conda activate # <TODO>

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1


if [[ -z $SLURM_GPUS_ON_NODE ]]; then
    RAY_NUM_GPUS=0
else
    RAY_NUM_GPUS=$SLURM_GPUS_ON_NODE
fi

# choose available port on the head node
head_port=`comm -23 <(seq 15000 20000 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
nodes=`scontrol show hostnames $SLURM_JOB_NODELIST`
nodes_array=( $nodes )
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
echo "Head node: $head_node"
echo "Head node ip: $head_node_ip"
echo "Head port: $head_port"
export RAY_HEAD_ADDR="$head_node_ip:$head_port"
echo "Head address: $RAY_HEAD_ADDR"

echo "Starting Ray head on $head_node"
srun -N 1 -n 1 -w "$head_node" ray start --head --node-ip-address="$head_node_ip" --temp-dir /tmp/$USER/$SLURM_JOB_ID/ray \
    --port=$head_port --num-cpus $SLURM_CPUS_PER_TASK --num-gpus $RAY_NUM_GPUS --min-worker-port 20001 --max-worker-port 30000 --block &

# wait for head node to start
sleep 20

# start ray on the rest of the nodes
worker_num=$((SLURM_NNODES - 1))
for (( i = 1; i <= worker_num; i++ )); do
    node=${nodes_array[$i]}
    echo "Starting Ray worker on $node"
    srun -N 1 -n 1 -w "$node" ray start --address="$RAY_HEAD_ADDR" \
        --num-cpus $SLURM_CPUS_PER_TASK --num-gpus $RAY_NUM_GPUS --min-worker-port 20001 --max-worker-port 30000 --block &
    sleep 10
done

export RAY_ADDRESS="$RAY_HEAD_ADDR"

srun --overlap -N 1 -n 1 -w "$head_node" ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json='{"working_dir": "./openrlhf_work_dir"}' \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --ref_num_nodes 1 \
  --ref_num_gpus_per_node 2 \
  --critic_num_nodes 1 \
  --critic_num_gpus_per_node 2 \
  --actor_num_nodes 1 \
  --actor_num_gpus_per_node 2 \
  --remote_rm_url http://localhost:5000/get_reward \
  --prompt_data Rexhaif/hh-rlhf-chat-template \
  --input_key conversation \
  --vllm_num_engines 2 \
  --vllm_tensor_parallel_size 2 \
  --micro_train_batch_size 4 \
  --micro_rollout_batch_size 8 \
  --advantage_estimator gae \
  --kl_estimator k1 \
  --max_samples 5000000 \
  --max_epochs 1 \
  --prompt_max_len 1024 \
  --generate_max_len 2048 \
  --zero_stage 3 \
  --actor_learning_rate 5e-7 \
  --train_batch_size 64 \
  --temperature 0.7 \
  --num_episodes 1 \
  --colocate_actor_ref \
  --disable_ds_ckpt \
  --apply_chat_template \
  --eval_steps -1 \
  --init_kl_coef 1.0e-3 \
  --rollout_batch_size 256 \
  --n_samples_per_prompt 1 \
  --pretrain  meta-llama/Llama-3.1-8B-Instruct \
  --save_path ./ckpts/Llama-3.1-8B-Instruct_ppo \
  --save_steps 50 \
  --bf16 \
  --normalize_reward \
  --packing_samples \
  --adam_offload \
  --flash_attn \
  --gradient_checkpointing \