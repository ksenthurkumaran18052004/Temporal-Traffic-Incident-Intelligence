#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --job-name=cached2
#SBATCH --array=0-5
#SBATCH --output=logs/cached2_%A_%a.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH

mkdir -p logs runs
SETS=("dinov2l" "siglip2so400m" "clipl14" "dinov2+siglip2" "dinov2l+siglip2so400m" "dinov2l+siglip2so400m+clipl14")
SET=${SETS[$SLURM_ARRAY_TASK_ID]}
OUT=runs/cached2_${SET//+/_}

~/.conda/envs/traffic-env/bin/python -u src/cached_experiments.py \
  --features-dir features --backbones "$SET" --deployable-only --out "$OUT"
