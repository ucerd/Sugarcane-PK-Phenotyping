#!/bin/bash
#SBATCH --job-name=sugarcane-matlab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=sugarcane-matlab-%j.log
set -euo pipefail
# Adapt MATLAB module/license to CAID HPC.
export SUGARCANE_OUT="outputs/matlab-${SLURM_JOB_ID}"
export SUGARCANE_PROTOCOL="${SUGARCANE_PROTOCOL:-validation}"
matlab -batch "addpath('matlab'); run_paper(string(getenv('SUGARCANE_PK_ROOT')),string(getenv('SUGARCANE_OUT')),string(getenv('SUGARCANE_PROTOCOL')),Device='gpu',StrictPaper=true)"
