#!/bin/bash -l
# Internal runner for one GaitGraph-1 configuration. Submit the named wrappers instead.
set -e
if (( $# != 2 )); then
    echo 'Usage: run_gg1_snapshot.sh CONFIG_YAML JOB_SCRIPT' >&2
    exit 2
fi
module load Mamba/23.11.0-0
conda activate /project/lt200384-ff_bio/art/envs/gg2
set -u
set -o pipefail

REPO_DIR=/project/lt200384-ff_bio/art/gait_recognition/gait-recognition
LOG_DIR=/project/lt200384-ff_bio/art/slurm_outputs
RUNS_DIR=/project/lt200384-ff_bio/art/gait_recognition/gg1/runs
DATA_ROOT=/project/lt200384-ff_bio/datasets/CASIA-B_HRNet
cd "$REPO_DIR"
: "${SLURM_JOB_ID:?Submit the named job with sbatch.}"
: "${SLURM_JOB_NAME:?Missing Slurm job name.}"
CONFIG_PATH=$1
JOB_SCRIPT=$2
SPLIT=$(sed -n 's/^split: *//p' "$CONFIG_PATH")
if [[ "$SPLIT" != dev && "$SPLIT" != final ]]; then
    echo "Config must set split: dev or final ($CONFIG_PATH)" >&2
    exit 2
fi
RUN_DIR="$RUNS_DIR/$(basename "$CONFIG_PATH" .yaml)"
if [[ -e "$RUN_DIR" ]]; then
    echo "Run folder already exists: $RUN_DIR. Move it away to rerun this configuration." >&2
    exit 75
fi
mkdir -p "$RUNS_DIR"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
unset GAITGRAPH_SPLIT GAITGRAPH_EXPERIMENT GAITGRAPH_REPO GAITGRAPH_OUTPUT_DIR GAITGRAPH_SELECTED_CHECKPOINT
unset GAITGRAPH_RUN_UNTIL_EPOCH GAITGRAPH_LOSS_EVAL_BATCHES GAITGRAPH_EVAL_ONLY_CHECKPOINT GAITGRAPH_DATA_ROOT

REPRO_DIR="$LOG_DIR/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.repro"
mkdir "$REPRO_DIR"
cp "$CONFIG_PATH" "$REPRO_DIR/config.yaml"
cp "$JOB_SCRIPT" "$REPRO_DIR/job.sh"
cp slurm/gaitgraph1/run_gg1_snapshot.sh "$REPRO_DIR/runner.sh"
if ! git diff --quiet HEAD -- gaitrec scripts configs slurm; then
    echo "Tracked code differs from the commit. Commit or restore it before training." >&2
    git status --short >&2
    exit 2
fi
SNAPSHOT="$REPRO_DIR/source"
mkdir "$SNAPSHOT"
cp -R gaitrec scripts "$SNAPSHOT/"
{
    echo "Job: $SLURM_JOB_ID ($SLURM_JOB_NAME)"
    echo "Node: $(hostname)"
    echo "Started: $(date -Is)"
    echo "Source config: $CONFIG_PATH"
    echo "Split: $SPLIT"
    echo "Run folder: $RUN_DIR"
    echo "Python: $(command -v python)"
    git rev-parse HEAD
    git rev-parse --abbrev-ref HEAD
    git status --short
    git -C external/GaitGraph rev-parse HEAD
    git -C external/GaitGraph status --short
} > "$REPRO_DIR/provenance.txt"
git diff HEAD -- gaitrec scripts configs slurm tests > "$REPRO_DIR/worktree.patch"
find "$SNAPSHOT" -type f -name '*.py' -exec sha256sum {} + > "$REPRO_DIR/source_sha256sums.txt"
python -m pip freeze > "$REPRO_DIR/pip-freeze.txt"
python -c 'import gaitrec; print("gaitrec:", gaitrec.__file__)' | tee -a "$REPRO_DIR/provenance.txt"
python -c 'import torch; print("PyTorch:",torch.__version__); assert torch.cuda.is_available(), "GPU required"; print("GPU:",torch.cuda.get_device_name(0)); print("FP32, AMP disabled")'
echo "Reproducibility records: $REPRO_DIR"
python scripts/gaitgraph1/train.py \
    --config "$REPRO_DIR/config.yaml" \
    --split "$SPLIT" \
    --device cuda --no-amp \
    --data-root "$DATA_ROOT" \
    --gaitgraph-repo external/GaitGraph \
    --output-dir "$RUN_DIR"
echo "Finished: $(date -Is)"
