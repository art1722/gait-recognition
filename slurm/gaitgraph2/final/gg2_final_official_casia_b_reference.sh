#!/bin/bash -l
# Submit from the repository root: sbatch slurm/gaitgraph2/final/gg2_final_official_casia_b_reference.sh
#SBATCH --job-name=gg2-official-casia-ref
#SBATCH --account=lt200384
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.out
#SBATCH --error=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.err

set -euo pipefail
if (( $# != 0 )); then
    echo 'This named job accepts no experiment overrides. Use its committed YAML.' >&2
    exit 2
fi
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
exec /bin/bash -l slurm/gaitgraph2/run_gg2_snapshot.sh configs/gaitgraph2/final/gg2_final_official_casia_b_reference.yaml slurm/gaitgraph2/final/gg2_final_official_casia_b_reference.sh
