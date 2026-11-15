#!/bin/bash -l
# Run checks on a compute node before submitting the training jobs.
#SBATCH --job-name=gg2-aug200-check
#SBATCH --account=lt200384
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.out
#SBATCH --error=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.err

set -e
module load Mamba/23.11.0-0
conda activate /project/lt200384-ff_bio/art/envs/gg2
set -u
set -o pipefail
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m pytest -q tests/gaitgraph2
for config in configs/gaitgraph2/dev/gg2_dev200_aug_official.yaml configs/gaitgraph2/dev/gg2_dev200_aug_spatial10.yaml \
              configs/gaitgraph2/final/gg2_final200_aug_official_full.yaml configs/gaitgraph2/final/gg2_final200_aug_spatial10_full.yaml \
              configs/gaitgraph2/final/gg2_final200_aug_official_selected.yaml configs/gaitgraph2/final/gg2_final200_aug_spatial10_selected.yaml; do
    python scripts/gaitgraph2/gg2_run.py --config "$config" --print-config
done
