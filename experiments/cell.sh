#!/bin/sh
#SBATCH --job-name=claimB_cell
#SBATCH --partition=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
# NOTE: --job-name/--output/--error are overridden by submit_all.sh per cell,
# so the ones here are just defaults.

cd "$SLURM_SUBMIT_DIR"

nvidia-smi
echo "Running in: $(pwd)"
echo "Host: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-none}"

/home/gressmax/anaconda3/tmp/envs/hutch/bin/python -u run_perturb_cell.py "$@"

echo "Cell finished with exit code $?"