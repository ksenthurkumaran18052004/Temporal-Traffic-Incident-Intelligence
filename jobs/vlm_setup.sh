#!/bin/bash
#SBATCH --account=b1229
#SBATCH --partition=b1229
#SBATCH --qos=buyin
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=vlm_setup
#SBATCH --output=logs/vlm_setup_%j.out

cd /projects/b1229/quw4570/traffic-incident-intel
module purge
module load anaconda3/2022.05
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME=/projects/b1229/quw4570/hf_cache
export TOKENIZERS_PARALLELISM=false
PY=$HOME/.conda/envs/traffic-env/bin/python
VLM=/projects/b1229/quw4570/vlm-env

# separate environment so the training environment is left unchanged
set -e
test -x $VLM/bin/python || $PY -m venv --system-site-packages $VLM
$VLM/bin/python -m pip install --no-cache-dir "transformers>=4.57,<5" accelerate pillow
$VLM/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
$VLM/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-8B-Instruct')"
echo VLM_SETUP_COMPLETE
