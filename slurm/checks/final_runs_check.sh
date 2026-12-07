#!/bin/bash -l
# Full test suite and configuration checks on a compute node before the final runs.
#SBATCH --job-name=final-runs-check
#SBATCH --account=lt200384
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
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
git status --short
test -d external/GaitGraph/src
python -m pytest -q tests
for config in configs/gaitgraph2/dev/gg2_dev200_baseline_allcond.yaml \
              configs/gaitgraph2/dev/gg2_dev200_aug_official_allcond.yaml \
              configs/gaitgraph2/final/gg2_final200_baseline_allcond_full.yaml \
              configs/gaitgraph2/final/gg2_final200_aug_official_allcond_full.yaml \
              configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_full.yaml \
              configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_seed1_full.yaml \
              configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_seed2_full.yaml \
              configs/gaitgraph2/final/gg2_final_official_casia_b_reference.yaml; do
    python scripts/gaitgraph2/gg2_run.py --config "$config" --print-config > /dev/null
    echo "ok $config"
done
for config in configs/gaitgraph1/dev/*.yaml configs/gaitgraph1/final/*.yaml; do
    python -c 'import sys, yaml; from gaitrec.gaitgraph1.config import load_config; load_config(sys.argv[1], environ={}, split=yaml.safe_load(open(sys.argv[1]))["split"], output_dir="/tmp/check"); print("ok", sys.argv[1])' "$config"
done
python scripts/gaitgraph2/gg2_eval_conditions.py --help > /dev/null
python scripts/benchmark_models.py --help > /dev/null
echo "Checks passed: $(date -Is)"
