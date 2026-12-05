#!/bin/bash
# request one GPU to train the models or evaluate a saved run
# submit from the repository root to use config.json for both steps

#SBATCH --job-name=netflow-models
#SBATCH --output=output/netflow-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

exec "${PROJECT3_PYTHON:-python}" -m models.experiments