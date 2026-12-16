#!/bin/bash -l
# Environment check + full test suite on a GPU node (no Python on login nodes).
#SBATCH --job-name=gg2-check
#SBATCH --account=<account>
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/slurm_outputs/%x-%j.out
#SBATCH --error=/path/to/slurm_outputs/%x-%j.err
set -e
module load Mamba/23.11.0-0
conda activate /path/to/envs/gg2
set -u
cd /path/to/gait_recognition/gait-recognition
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
command -v python
python -c 'import torch, torch.serialization as s; print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpu", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", "| restricted loader", hasattr(s, "get_unsafe_globals_in_checkpoint"))'
python -m pytest -q tests
