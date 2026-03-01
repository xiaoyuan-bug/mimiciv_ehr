#!/bin/bash
#SBATCH --job-name=tabnet_us_saudi_us2
#SBATCH --time=16:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-user=xiaoyuan.xie@kaust.edu.sa
#SBATCH --mail-type=ALL
#SBATCH --output=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/tabnet_us_saudi_us2_%j.out
#SBATCH --error=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/tabnet_us_saudi_us2_%j.err

# Define source parameter - CHANGE THIS LINE ONLY to modify source and job name
SOURCE_ARG="us,saudi,us2"


echo "Source parameter: $SOURCE_ARG"
# Initialize conda properly for the script
eval "$(/ibex/user/xiex/mambaforge/bin/conda shell.bash hook)"

# Activate conda environment
conda activate amr2

echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python -c "import sys; print(f'Python version: {sys.version}')"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
echo "Starting TabNet-only pipeline with source: $SOURCE_ARG"
echo ""

# Run the pipeline with source parameter
python /ibex/project/c2205/xiaoyuan/mimiciv/train/grid_search_tabnet_only.py --source "$SOURCE_ARG"

echo ""
echo "Pipeline completed at $(date)"
