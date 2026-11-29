#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --job-name=baseline
#SBATCH --output=logs/baseline_%j.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH

mkdir -p logs runs
~/.conda/envs/traffic-env/bin/python -u src/train.py --model baseline --epochs 40 --patience 7 --batch-size 16 --num-workers 16
