#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --job-name=extvid
#SBATCH --output=logs/extvid_%j.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH
export HF_HOME=/projects/b1229/quw4570/hf_cache
export TOKENIZERS_PARALLELISM=false

mkdir -p logs
~/.conda/envs/traffic-env/bin/python -u src/extract_video_windows.py \
  --feat-dir features --models videomae xclip --num-workers 32
