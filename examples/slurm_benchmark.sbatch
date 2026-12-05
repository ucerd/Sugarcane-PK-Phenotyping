#!/bin/bash
#SBATCH --job-name=sugarcane-pk
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=sugarcane-%j.log
set -euo pipefail
# Adapt partition, module loading and venv path to your cluster.
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
bash run_pipeline.sh "outputs/paper-${SLURM_JOB_ID}" --device cuda --protocol validation
