#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --job-name=loc_train
#SBATCH --array=0-9
#SBATCH --output=logs/loc_train_%A_%a.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME=/projects/b1229/quw4570/hf_cache
export TOKENIZERS_PARALLELISM=false
PY=$HOME/.conda/envs/traffic-env/bin/python
VLM=/projects/b1229/quw4570/vlm-env

VARIANTS=(syn realonly)
VARIANT=${VARIANTS[$((SLURM_ARRAY_TASK_ID / 5))]}
FOLD=$((SLURM_ARRAY_TASK_ID % 5))
test -f loc_cache/COMPLETE || { echo "frame cache is not complete"; exit 1; }
$PY -u src/loc_train.py --variant $VARIANT --fold $FOLD --workers 7
