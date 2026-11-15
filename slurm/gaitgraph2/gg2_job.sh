#!/bin/bash -l
# GaitGraph2 V4 job for LANTA. All arguments after the script name go to scripts/gaitgraph2/gg2_run.py.
# Resources, module, venv and provenance follow the working V2 job
# train-final-300-100-batch16-full.sh (1 A100, 4 CPUs, 32 GB, 24 h).
#
#   cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
#   sbatch -J gg2-smoke  slurm/gaitgraph2/gg2_job.sh --config configs/gaitgraph2/gg2_lanta.yaml --set run_name=smoke_v4 epochs=2 steps_per_epoch=2 eval_every_epochs=1
#   sbatch -J gg2-parity slurm/gaitgraph2/gg2_job.sh --config configs/gaitgraph2/gg2_lanta.yaml --stage frozen --run-name parity_v4
#   sbatch -J gg2-dev    slurm/gaitgraph2/gg2_job.sh --config configs/gaitgraph2/gg2_lanta.yaml
#
# -J sets the job name; %x in the log names below expands to it.
#SBATCH --job-name=gg2
#SBATCH --account=lt200384
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.out
#SBATCH --error=/project/lt200384-ff_bio/art/slurm_outputs/%x-%j.err

set -e
module load Mamba/23.11.0-0
conda activate /project/lt200384-ff_bio/art/envs/gg2
set -u
set -o pipefail
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

# Provenance next to the Slurm logs (V2 convention). Run folders live under project_dir.
PROVENANCE="/project/lt200384-ff_bio/art/slurm_outputs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.provenance.txt"
{
  echo "Job: $SLURM_JOB_ID ($SLURM_JOB_NAME)"
  echo "Node: $(hostname)"
  echo "Started: $(date -Is)"
  echo "Args: $*"
  git rev-parse HEAD
  git rev-parse --abbrev-ref HEAD
  git status --short
  git diff HEAD -- gaitrec scripts configs slurm
  sha256sum gaitrec/gaitgraph2/*.py scripts/gaitgraph2/gg2_run.py configs/gaitgraph2/gg2_lanta.yaml
} > "$PROVENANCE"

python -c 'import torch; print("PyTorch:",torch.__version__); assert torch.cuda.is_available(); print("GPU:",torch.cuda.get_device_name(0)); assert hasattr(torch.serialization,"get_unsafe_globals_in_checkpoint"), "GaitGraph2 needs PyTorch>=2.6"'
python scripts/gaitgraph2/gg2_run.py "$@"
echo "Finished: $(date -Is)"
