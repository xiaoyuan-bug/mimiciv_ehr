#!/bin/bash

#SBATCH --job-name=evaluate_cv
#SBATCH --output=evaluate_cv_%j.log
#SBATCH --error=evaluate_cv_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xiaoyuan.xiao@kaust.edu.sa

# Set working directory
cd /ibex/project/c2205/xiaoyuan/mimiciv/train

# Load modules
module load conda

# Activate environment
source activate pytorch_tabnet

# Print job info
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Start time: $(date)"
echo "=========================================="

# Run the evaluation CV script
python evaluate_best_params_cv.py

# Print end time
echo "=========================================="
echo "End time: $(date)"
echo "=========================================="
