#!/bin/bash
#SBATCH --job-name=train_sep
#SBATCH --time=6:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --mail-user=xiaoyuan.xie@kaust.edu.sa
#SBATCH --mail-type=ALL
#SBATCH --output=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/train_sep_cv_%j.out
#SBATCH --error=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/train_sep_cv_%j.err

# Define parameters - CHANGE THESE LINES as needed
DATASET="${1:-saudi,us,us2}"  # Default: saudi,us,us2. Options: us, us2, saudi, or comma-separated combos
ATB="${2:-resistance_nitrofurantoin}"  # Default: resistance_nitrofurantoin, Options: resistance_nitrofurantoin, resistance_ciprofloxacin
BEST_PARAMS_SOURCE="${3:-us_saudi_us2}"  # Default: us_saudi_us2

echo "======================================================================"
echo "Train Separate Dataset with Best Parameters (5-Fold CV)"
echo "======================================================================"
echo "Dataset: $DATASET"
echo "Antibiotic: $ATB"
echo "Best params source: $BEST_PARAMS_SOURCE"
echo "Job ID: $SLURM_JOB_ID"
echo ""

# Initialize conda
eval "$(/ibex/user/xiex/mambaforge/bin/conda shell.bash hook)"
conda activate amr2

echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python -c "import sys; print(f'Python version: {sys.version}')"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
echo ""
echo "Starting training..."
echo "======================================================================"
echo ""

# Run training
python /ibex/project/c2205/xiaoyuan/mimiciv/train/train_separate_datasets_cv.py \
    --dataset "$DATASET" \
    --atb "$ATB" \
    --best_params_source "$BEST_PARAMS_SOURCE"

EXITCODE=$?


echo ""
echo "======================================================================"
echo "Training completed at $(date)"
echo "Exit code: $EXITCODE"
echo "===========================================
==========================="

exit $EXITCODE
