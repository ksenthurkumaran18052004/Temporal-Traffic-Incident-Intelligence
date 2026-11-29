#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=vlm_retry
#SBATCH --array=2,5,8
#SBATCH --output=logs/vlm_retry_%A_%a.out
# The failed third of the work (shard 2 of 3) is shards 2, 5 and 8 of 9, so it
# can run on three GPUs. Each retries, keeping the replies it already has.

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME=/projects/b1229/quw4570/hf_cache
export TOKENIZERS_PARALLELISM=false
VLM=/projects/b1229/quw4570/vlm-env

echo "node=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,uuid,driver_version,memory.used,ecc.errors.uncorrected.volatile.total --format=csv
for attempt in 1 2 3; do
  ATTN=""
  if [ $attempt -ge 2 ]; then ATTN="--attn eager"; fi
  if [ $attempt -eq 3 ]; then export CUDA_LAUNCH_BLOCKING=1; fi
  echo "== attempt $attempt $ATTN"
  $VLM/bin/python -u src/vlm_point.py --shard $SLURM_ARRAY_TASK_ID --num-shards 9 $ATTN && exit 0
  sleep 20
done
echo "VLM_GAVE_UP shard $SLURM_ARRAY_TASK_ID"
exit 1
