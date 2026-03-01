#!/bin/bash
#SBATCH --job-name=note_embedding_gpu
#SBATCH --output=note_emb_%j.out
#SBATCH --error=note_emb_%j.err
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --partition=batch
#SBATCH --mem=32G
#SBATCH --time=10:00:00

## mailing 
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xiaoyuan.xie@kaust.edu.sa

# 使用GPU加速
module load cuda/11.2
source activate amr2
cd /ibex/project/c2205/xiaoyuan/mimiciv
python note_embedding.py


# Print start time and environment info
echo "Job started at: $(date)"
echo "Working directory: $(pwd)"
echo "Python path: $(which python)"
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "CUDA version: $(nvcc --version)"
echo "Available GPUs: $(nvidia-smi -L)"

# Run the note embedding script
echo "Starting note embedding process..."
python note_embedding_comments.py

# Print completion time
echo "Job completed at: $(date)"