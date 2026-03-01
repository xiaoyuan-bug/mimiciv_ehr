#!/bin/bash
#SBATCH --job-name=grid_lrxgboost
#SBATCH --time=6:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-user=xiaoyuan.xie@kaust.edu.sa
#SBATCH --mail-type=ALL
#SBATCH --output=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/grid_lrxgboost_%j.out
#SBATCH --error=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/grid_lrxgboost_%j.err

# Define source parameter - CHANGE THIS LINE ONLY to modify source and job name
# Format: comma-separated sources (e.g., "us,saudi,us2" or "us" or "all")
SOURCE_ARG="us,saudi,us2"

echo "======================================================================"
echo "Grid Search with 5-Fold CV"
echo "======================================================================"
echo "Source parameter: $SOURCE_ARG"
echo "Job ID: $SLURM_JOB_ID"
echo ""

# Initialize conda properly for the script
eval "$(/ibex/user/xiex/mambaforge/bin/conda shell.bash hook)"

# Activate conda environment
conda activate amr2

echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python -c "import sys; print(f'Python version: {sys.version}')"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
echo ""
echo "Starting grid search with source: $SOURCE_ARG"
echo "======================================================================"
echo ""

# Run the pipeline with source parameter
python /ibex/project/c2205/xiaoyuan/mimiciv/train/grid_search_cv_exclude_tabnet.py --source "$SOURCE_ARG"

EXITCODE=$?

echo ""
echo "======================================================================"
echo "Pipeline completed at $(date)"
echo "Exit code: $EXITCODE"
echo "======================================================================"

exit $EXITCODE