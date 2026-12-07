#!/bin/bash -l
# Size, compute and inference speed of both approaches on one A100. Submit after the GaitGraph-1 final run.
#SBATCH --job-name=benchmark-models
#SBATCH --account=lt200384
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.out
#SBATCH --error=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.err

set -e
module load Mamba/23.11.0-0
conda activate /project/lt200384-ff_bio/art/envs/gg2
set -u
set -o pipefail
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
DATA_ROOT=/project/lt200384-ff_bio/datasets/CASIA-B_HRNet
OUT=/project/lt200384-ff_bio/art/gait_recognition/benchmark
GG1_CKPT=/project/lt200384-ff_bio/art/gait_recognition/gg1/runs/gg1_final_300_100_b32/gaitgraph_final.pth
GG2_CKPT=/project/lt200384-ff_bio/art/gait_recognition/gg2/finetune_runs/nmbgcl_adabn200_v4_aug_spatial10_full_final_oumvlp_T60_last_blocks2/alphapose/last.pt
git rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python scripts/benchmark_models.py --approach gaitgraph1 --checkpoint "$GG1_CKPT" \
    --gg1-config configs/gaitgraph1/final/gg1_final_300_100_b32.yaml --gaitgraph-repo external/GaitGraph \
    --data-root "$DATA_ROOT" --device cuda --output "$OUT/gaitgraph1.json"
python scripts/benchmark_models.py --approach gaitgraph2 --checkpoint "$GG2_CKPT" \
    --assets-dir external/gaitgraph2_v0.1 --data-root "$DATA_ROOT" --device cuda --output "$OUT/gaitgraph2.json"
python scripts/benchmark_models.py --approach gaitgraph2 --checkpoint "$GG2_CKPT" --no-tta \
    --assets-dir external/gaitgraph2_v0.1 --data-root "$DATA_ROOT" --device cuda --output "$OUT/gaitgraph2_no_tta.json"
echo "Finished: $(date -Is)"
