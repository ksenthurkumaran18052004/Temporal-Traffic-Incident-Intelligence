#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --job-name=extract
#SBATCH --output=logs/extract_%j.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH
export HF_HOME=/projects/b1229/quw4570/hf_cache
export TOKENIZERS_PARALLELISM=false

mkdir -p logs features
~/.conda/envs/traffic-env/bin/python -u src/extract_features.py \
  --out-dir features --num-frames 64 --num-workers 16
