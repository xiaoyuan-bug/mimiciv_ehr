#!/bin/bash
#SBATCH --job-name=train_test
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --mail-user=xiaoyuan.xie@kaust.edu.sa
#SBATCH --mail-type=ALL
#SBATCH --output=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/train_test_%j.out
#SBATCH --error=/ibex/project/c2205/xiaoyuan/mimiciv/train/logs/train_test_%j.err

# Define parameters - CHANGE THESE LINES as needed
# TEST_DATASETS accepts comma-separated values ("us,saudi") or underscore slugs ("us_saudi").
TEST_DATASETS="${1:-us2}"  # Examples: 'us', 'us2', 'saudi_us2', 'us,saudi,us2'
ATB="${2:-resistance_ciprofloxacin}"  # Options: resistance_nitrofurantoin, resistance_ciprofloxacin, or 'all'

ALL_ATBS=("resistance_nitrofurantoin" "resistance_ciprofloxacin")
SELECTED_ATBS=()

if [[ "$ATB" == "all" ]]; then
    SELECTED_ATBS=("${ALL_ATBS[@]}")
else
    SELECTED_ATBS=("$ATB")
fi
DEFAULT_TRAIN_ROOT="/ibex/project/c2205/xiaoyuan/mimiciv/train/train_separate_datasets"
TRAIN_ROOT_DIR="${3:-$DEFAULT_TRAIN_ROOT}"
TRAIN_ROOT_DIR="${TRAIN_ROOT_DIR%/}"

if [[ ! -d "$TRAIN_ROOT_DIR" ]]; then
    echo "ERROR: Training root directory not found: $TRAIN_ROOT_DIR" >&2
    exit 1
fi

echo "======================================================================"
echo "Test Separate Dataset Models"
echo "======================================================================"
echo "Test on datasets: $TEST_DATASETS"
echo "Antibiotics: ${SELECTED_ATBS[*]}"
echo "Models trained on: ALL combos under $TRAIN_ROOT_DIR (filtered by *_<atb_short>)"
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

# Run test evaluation across all combos for each antibiotic
for CURRENT_ATB in "${SELECTED_ATBS[@]}"; do
    ATB_SHORT="nit"
    if [[ "$CURRENT_ATB" == *"ciprofloxacin"* ]]; then
        ATB_SHORT="cip"
    fi

    echo ""
    echo "======================================================================"
    echo "Evaluating antibiotic: $CURRENT_ATB"
    echo "Scanning $TRAIN_ROOT_DIR for *_${ATB_SHORT} directories..."

    mapfile -t TRAIN_COMBO_DIRS < <(find "$TRAIN_ROOT_DIR" -maxdepth 1 -mindepth 1 -type d -name "*_${ATB_SHORT}" | sort)

    if [[ ${#TRAIN_COMBO_DIRS[@]} -eq 0 ]]; then
        echo "WARNING: No *_${ATB_SHORT} directories found under $TRAIN_ROOT_DIR" >&2
        continue
    fi

    for combo_dir in "${TRAIN_COMBO_DIRS[@]}"; do
        echo "------------------------------------------------------------------"
        echo "Evaluating models in: $combo_dir"
        python /ibex/project/c2205/xiaoyuan/mimiciv/train/test_separate_datasets_models.py \
            --datasets "$TEST_DATASETS" \
            --atb "$CURRENT_ATB" \
            --trained_on "$combo_dir"
        echo "------------------------------------------------------------------"
        echo ""
    done
done

EXITCODE=$?

echo ""
echo "======================================================================"
echo "Test evaluation completed at $(date)"
echo "Exit code: $EXITCODE"
echo "======================================================================"

exit $EXITCODE
