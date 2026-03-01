#!/bin/bash
#SBATCH --job-name=train_all
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-user=xiaoyuan.xie@kaust.edu.sa
#SBATCH --mail-type=ALL
#SBATCH --output=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/train_all_%j.out
#SBATCH --error=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/train_all_%j.err

# Arguments
DATASETS="${1:-us,us2}"
ATB="${2:-resistance_ciprofloxacin}" # resistance_ciprofloxacin resistance_nitrofurantoin
BEST_PARAMS_SOURCE="${3:-us_saudi_us2}"

echo "======================================================================"
echo "Train Combined Datasets (train_all.py)"
echo "======================================================================"
echo "Datasets: $DATASETS"
echo "Antibiotic: $ATB"
echo "Best params source: $BEST_PARAMS_SOURCE"
echo "Job ID: $SLURM_JOB_ID"
DATASET_SLUG=$(echo "$DATASETS" | tr -d ' ' | tr ',' '_')
if [[ "$ATB" == *"nitrofurantoin"* ]]; then
    ATB_SHORT="nit"
else
    ATB_SHORT="cip"
fi
OUTPUT_ROOT="/ibex/project/c2205/xiaoyuan/mimiciv/train/train_separate_datasets/${DATASET_SLUG}_${ATB_SHORT}"
echo "Expected output dir: $OUTPUT_ROOT"
echo ""

# Conda env
eval "$(/ibex/user/xiex/mambaforge/bin/conda shell.bash hook)"
conda activate amr2

echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python -c "import sys; print(f'Python version: {sys.version}')"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"}')"
echo ""
echo "Starting training..."
echo "======================================================================"
echo ""

python /ibex/project/c2205/xiaoyuan/mimiciv/train/train_all.py \
    --dataset "$DATASETS" \
    --atb "$ATB" \
    --best_params_source "$BEST_PARAMS_SOURCE"
EXITCODE=$?

echo ""
echo "======================================================================"
echo "Training completed at $(date)"
echo "Exit code: $EXITCODE"
echo "======================================================================"

exit $EXITCODE
