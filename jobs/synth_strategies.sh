#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=synth
#SBATCH --output=logs/synth_%j.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH

mkdir -p logs runs
~/.conda/envs/traffic-env/bin/python -u src/synth_strategies.py \
  --features-dir features --out runs/synth_strategies
