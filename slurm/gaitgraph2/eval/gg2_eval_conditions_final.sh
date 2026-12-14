#!/bin/bash -l
# NM/BG/CL evaluation of the finished final runs. Submit from the repository root after those runs complete.
#SBATCH --job-name=gg2-eval-conditions
#SBATCH --account=lt200384
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.out
#SBATCH --error=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.err

set -e
module load Mamba/23.11.0-0
conda activate /project/lt200384-ff_bio/art/envs/gg2
set -u
set -o pipefail
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
git rev-parse HEAD
run() {
    echo "=== $*"
    python scripts/gaitgraph2/gg2_eval_conditions.py "$@"
}
run --config configs/gaitgraph2/final/gg2_final200_baseline_allcond_full.yaml --checkpoints selected initial pretrained
run --config configs/gaitgraph2/final/gg2_final200_aug_official_allcond_full.yaml --checkpoints selected initial
run --config configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_full.yaml --checkpoints selected initial
run --config configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_seed1_full.yaml --checkpoints selected
run --config configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_seed2_full.yaml --checkpoints selected
run --config configs/gaitgraph2/final/gg2_final_official_casia_b_reference.yaml --checkpoints official
echo "Finished: $(date -Is)"
