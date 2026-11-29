#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=loc_eval
#SBATCH --output=logs/loc_eval_%j.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME=/projects/b1229/quw4570/hf_cache
export TOKENIZERS_PARALLELISM=false
PY=$HOME/.conda/envs/traffic-env/bin/python
VLM=/projects/b1229/quw4570/vlm-env

rm -rf loc_export loc_export.tar.gz
$PY -u src/loc_eval.py && tar -czf loc_export.tar.gz loc_export && ls -lh loc_export.tar.gz
