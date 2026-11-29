#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=demo
#SBATCH --output=logs/demo_%j.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH

mkdir -p logs
rm -f demo_bundle.tar.gz
~/.conda/envs/traffic-env/bin/python -u src/export_demo.py --out demo_bundle \
  && tar -czf demo_bundle.tar.gz demo_bundle \
  && ls -lh demo_bundle.tar.gz \
  && echo EXPORT_COMPLETE
