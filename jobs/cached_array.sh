#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=cached
#SBATCH --array=0-2
#SBATCH --output=logs/cached_%A_%a.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH

mkdir -p logs runs
BACKBONES=(resnet18 dinov2 siglip2)
BB=${BACKBONES[$SLURM_ARRAY_TASK_ID]}
~/.conda/envs/traffic-env/bin/python -u src/cached_experiments.py \
  --features-dir features --backbones $BB --out runs/cached_$BB
