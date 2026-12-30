#!/bin/bash
#SBATCH --job-name=uf100-1229
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=0
#SBATCH --output=/home/linrf/UAV-Flow/services/slurm/pair100-1229/logs/%A_%a.out
#SBATCH --error=/home/linrf/UAV-Flow/services/slurm/pair100-1229/logs/%A_%a.err
set -euo pipefail
cd /home/linrf/UAV-Flow
root=$PWD
data=/data1/data/linrf/datasets/UAV-Flow-Eval/pair100-1229
models=(pretrain tgrpo)
model=${models[$SLURM_ARRAY_TASK_ID]}
out=$data/$model-$SLURM_ARRAY_JOB_ID
export PYTHON_BIN=$root/flowVLA/.venv/bin/python
: "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU allocation}"
source flowVLA/.env
source UAV-Flow-Eval/.env
export CHECKPOINT_PATH=$RUN_DIR/flowvla_${model}_mixdata_dis_head.pth
export HTTP_PORT=$((17640 + SLURM_ARRAY_TASK_ID))
ue_port=$((9640 + SLURM_ARRAY_TASK_ID))
# Vulkan enumeration can differ from Slurm's CUDA device numbering.
uuid=$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.get_device_properties(0).uuid)')
adapter=$(vulkaninfo --summary | awk -v id="${uuid#GPU-}" '/^GPU[0-9]+:/{gpu=substr($1,4,length($1)-4)} /deviceUUID/ && $3==id {print gpu}')
[[ $adapter =~ ^[0-9]+$ ]]
echo "model=$model uuid=$uuid adapter=$adapter checkpoint=$CHECKPOINT_PATH output=$out"
log=$root/services/slurm/pair100-1229/logs/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.server.log
bash flowVLA/scripts/run_scripts/start_qwen3vl_discrete_server.sh >"$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
until grep -q 'Running on http\|Running on all addresses\|Press CTRL+C' "$log"; do
    kill -0 "$pid" || { tail -30 "$log"; exit 1; }
    sleep 3
done
UAV-Flow-Eval/.venv/bin/uav-flow evaluate --task-dir "$data/tasks" --model-name "$model" \
    --server-url "http://127.0.0.1:$HTTP_PORT" --model-port "$HTTP_PORT" \
    --ue-port "$ue_port" --graphics-adapter "$adapter" --output "$out"
