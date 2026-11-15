#!/bin/bash -l
# Internal runner. Optional third argument selects a final epoch from dev JSON.
set -e
if (( $# != 2 && $# != 3 )); then
    echo 'Usage: run_gg2_snapshot.sh CONFIG_YAML JOB_SCRIPT [DEV_CONFIG_YAML]' >&2
    exit 2
fi
module load Mamba/23.11.0-0
conda activate /project/lt200384-ff_bio/art/envs/gg2
set -u
set -o pipefail

REPO_DIR=/project/lt200384-ff_bio/art/gait_recognition/gait-recognition
LOG_DIR=/project/lt200384-ff_bio/art/slurm_outputs
cd "$REPO_DIR"
: "${SLURM_JOB_ID:?Submit the named job with sbatch.}"
: "${SLURM_JOB_NAME:?Missing Slurm job name.}"
CONFIG_PATH=$1
JOB_SCRIPT=$2
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

REPRO_DIR="$LOG_DIR/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.repro"
mkdir "$REPRO_DIR"
cp "$CONFIG_PATH" "$REPRO_DIR/config.yaml"
cp "$JOB_SCRIPT" "$REPRO_DIR/job.sh"
cp slurm/gaitgraph2/run_gg2_snapshot.sh "$REPRO_DIR/runner.sh"

# Execute a code snapshot rather than the live working tree. Later augmentation
# edits cannot change Python modules already selected for this running job.
SNAPSHOT="$REPRO_DIR/source"
mkdir "$SNAPSHOT"
cp -R gaitrec scripts "$SNAPSHOT/"
if [[ ! -f "$SNAPSHOT/gaitrec/__init__.py" ]]; then
    touch "$SNAPSHOT/gaitrec/__init__.py"
fi
{
    echo "Job: $SLURM_JOB_ID ($SLURM_JOB_NAME)"
    echo "Node: $(hostname)"
    echo "Started: $(date -Is)"
    echo "Repository: $REPO_DIR"
    echo "Source config: $CONFIG_PATH"
    echo "Python: $(command -v python)"
    git rev-parse HEAD
    git rev-parse --abbrev-ref HEAD
    git status --short
} > "$REPRO_DIR/provenance.txt"
git diff HEAD -- gaitrec scripts configs slurm tests > "$REPRO_DIR/worktree.patch"
find "$SNAPSHOT" -type f -name '*.py' -exec sha256sum {} + > "$REPRO_DIR/source_sha256sums.txt"
sha256sum "$REPRO_DIR/config.yaml" "$REPRO_DIR/job.sh" "$REPRO_DIR/runner.sh" > "$REPRO_DIR/launch_sha256sums.txt"
python -m pip freeze > "$REPRO_DIR/pip-freeze.txt"
conda list --explicit > "$REPRO_DIR/conda-explicit.txt"
if (( $# == 3 )); then
    cp "$3" "$REPRO_DIR/dev_config.yaml"
    cp "$REPRO_DIR/config.yaml" "$REPRO_DIR/final_template.yaml"
    python "$SNAPSHOT/scripts/gaitgraph2/gg2_resolve_dev_epoch.py" \
        --dev-config "$REPRO_DIR/dev_config.yaml" \
        --final-config "$REPRO_DIR/final_template.yaml" \
        --output "$REPRO_DIR/config.yaml" > "$REPRO_DIR/epoch_selection.log"
    cat "$REPRO_DIR/epoch_selection.log"
    sha256sum "$REPRO_DIR/config.yaml" "$REPRO_DIR/dev_config.yaml" \
        "$REPRO_DIR/final_template.yaml" >> "$REPRO_DIR/launch_sha256sums.txt"
fi
python "$SNAPSHOT/scripts/gaitgraph2/gg2_run.py" --config "$REPRO_DIR/config.yaml" --print-config \
    > "$REPRO_DIR/resolved_config.json"

RUN_DIR=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_root"])' "$REPRO_DIR/resolved_config.json")
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.slurm-run.lock"
if ! flock -n 9; then
    echo "Another job is writing this run directory: $RUN_DIR" >&2
    exit 75
fi
python -c 'import torch; print("PyTorch:",torch.__version__); assert torch.cuda.is_available(), "GPU required"; print("GPU:",torch.cuda.get_device_name(0)); assert hasattr(torch.serialization,"get_unsafe_globals_in_checkpoint"), "PyTorch >= 2.6 required"'
echo "Reproducibility records: $REPRO_DIR"
echo "Run folder: $RUN_DIR"
python "$SNAPSHOT/scripts/gaitgraph2/gg2_run.py" --config "$REPRO_DIR/config.yaml"
echo "Finished: $(date -Is)"
