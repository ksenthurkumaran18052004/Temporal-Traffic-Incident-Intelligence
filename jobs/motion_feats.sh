#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --job-name=motion_feats
#SBATCH --array=0-3
#SBATCH --output=logs/motion_feats_%A_%a.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME=/projects/b1229/quw4570/hf_cache
export TOKENIZERS_PARALLELISM=false
PY=$HOME/.conda/envs/traffic-env/bin/python
VLM=/projects/b1229/quw4570/vlm-env

$PY -u src/motion_feats.py --shard $SLURM_ARRAY_TASK_ID --num-shards 4 --workers 7
