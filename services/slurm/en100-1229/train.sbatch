#!/bin/bash
#SBATCH --job-name=uf-en100-1229
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=0
#SBATCH --output=/home/linrf/UAV-Flow/services/slurm/en100-1229/logs/%j.out
#SBATCH --error=/home/linrf/UAV-Flow/services/slurm/en100-1229/logs/%j.err
set -euo pipefail
cd /home/linrf/UAV-Flow
root=$PWD
data=/data1/data/linrf/datasets/UAV-Flow-Eval/pair100-1229
model=tgrpo-en100
out=$data/$model-$SLURM_JOB_ID
export PYTHON_BIN=$root/flowVLA/.venv/bin/python
: "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU allocation}"
source flowVLA/.env
source UAV-Flow-Eval/.env
export UAV_FLOW_ASYNC_FIVE=1
export HTTP_PORT=17649
ue_port=9649
# Vulkan enumeration can differ from Slurm's CUDA device numbering.
uuid=$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.get_device_properties(0).uuid)')
adapter=$(vulkaninfo --summary | awk -v id="${uuid#GPU-}" '/^GPU[0-9]+:/{gpu=substr($1,4,length($1)-4)} /deviceUUID/ && $3==id {print gpu}')
[[ $adapter =~ ^[0-9]+$ ]]
echo "model=$model uuid=$uuid adapter=$adapter checkpoint=$CHECKPOINT_PATH output=$out"
log=$root/services/slurm/en100-1229/logs/${SLURM_JOB_ID}.server.log
bash flowVLA/scripts/run_scripts/start_qwen3vl_discrete_server.sh >"$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
until grep -q 'Running on http\|Running on all addresses\|Press CTRL+C' "$log"; do
    kill -0 "$pid" || { tail -30 "$log"; exit 1; }
    sleep 3
done
UAV-Flow-Eval/.venv/bin/uav-flow evaluate --prefetch-step 3 --task-dir "$data/english100" --model-name "$model" \
    --server-url "http://127.0.0.1:$HTTP_PORT" --model-port "$HTTP_PORT" \
    --ue-port "$ue_port" --graphics-adapter "$adapter" --output "$out"
