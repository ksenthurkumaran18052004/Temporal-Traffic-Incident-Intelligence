#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=loc2
#SBATCH --output=logs/loc2_%j.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME=/projects/b1229/quw4570/hf_cache
export TOKENIZERS_PARALLELISM=false
PY=$HOME/.conda/envs/traffic-env/bin/python
VLM=/projects/b1229/quw4570/vlm-env

rm -rf time_export time_export.tar.gz
$PY -u src/loc2.py --workers 7 && cp runs/time/time_pred.npz time_export/ && tar -czf time_export.tar.gz time_export && ls -lh time_export.tar.gz
