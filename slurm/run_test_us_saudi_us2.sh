#!/bin/bash
#SBATCH --job-name=test_us_saudi_us2
#SBATCH --time=5:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --mail-user=xiaoyuan.xie@kaust.edu.sa
#SBATCH --mail-type=ALL
#SBATCH --output=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/test_us_saudi_us2_%j.out
#SBATCH --error=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/test_us_saudi_us2_%j.err

# Define parameters - CHANGE THESE LINES as needed
TEST_DATASETS="${1:-saudi,us,us2}"  # Options: 'us', 'us2', 'saudi', 'us,us2', 'us,saudi', 'us2,saudi', 'us,us2,saudi'
ATB="${2:-resistance_ciprofloxacin}"  # Options: resistance_nitrofurantoin, resistance_ciprofloxacin

echo "======================================================================"
echo "Test us_saudi_us2 Models"
echo "======================================================================"
echo "Test on datasets: $TEST_DATASETS"
echo "Antibiotic: $ATB"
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
echo "Starting test evaluation..."
echo "======================================================================"
echo ""

python /ibex/project/c2205/xiaoyuan/mimiciv/train/test_models_us_saudi_us2.py \
    --datasets "$TEST_DATASETS" \
    --atb "$ATB"

EXITCODE=$?

echo ""
echo "======================================================================"
echo "Test evaluation completed at $(date)"
echo "Exit code: $EXITCODE"
echo "======================================================================"

exit $EXITCODE
