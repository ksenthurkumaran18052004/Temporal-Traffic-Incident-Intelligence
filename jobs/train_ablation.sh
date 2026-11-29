#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=ablation
#SBATCH --array=0-19
#SBATCH --output=logs/ablation_%A_%a.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH

mkdir -p logs runs

MODELS=(baseline gru_only attn_only temporal)
FOLDS=(0 1 2 3 4)

MODEL_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
FOLD_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
MODEL=${MODELS[$MODEL_IDX]}
FOLD=${FOLDS[$FOLD_IDX]}

echo "Array task $SLURM_ARRAY_TASK_ID -> model=$MODEL fold=$FOLD"

~/.conda/envs/traffic-env/bin/python -u src/train.py \
  --model "$MODEL" --fold-idx "$FOLD" --n-folds 5 \
  --epochs 40 --patience 7 --batch-size 16 --num-workers 8 \
  --run-name "${MODEL}_fold${FOLD}"
