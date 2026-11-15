#!/bin/bash
# Frontend-safe submission only: no Python, training, or data processing here.
set -euo pipefail
if (( $# != 0 )); then
    echo 'Usage: bash slurm/gaitgraph2/submit_gg2_aug_sweep.sh' >&2
    exit 2
fi
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
LOG_DIR=/project/lt200384-ff_bio/art/slurm_outputs
REPORT="$LOG_DIR/gg2-aug-sweep-submitted-$(date +%Y%m%d-%H%M%S)-$$.tsv"
printf 'experiment\tjob_id\tdependency\n' > "$REPORT"
submit() {
    local label=$1 script=$2 dependency=${3:-} job
    if [[ -n "$dependency" ]]; then
        job=$(sbatch --parsable --dependency="afterok:$dependency" "$script") || return $?
    else
        job=$(sbatch --parsable "$script") || return $?
    fi
    if [[ ! "$job" =~ ^[0-9]+$ ]]; then
        echo "Unexpected sbatch job ID: $job" >&2
        return 1
    fi
    printf '%s\t%s\t%s\n' "$label" "$job" "$dependency" >> "$REPORT"
    printf '%s\n' "$job"
}
echo "Submission record: $REPORT"
CHECK_JOB=$(submit checks slurm/gaitgraph2/checks/gg2_aug_sweep_check.sh)
SMOKE_JOB=$(submit smoke slurm/gaitgraph2/smoke/gg2_aug_sweep_smoke.sh "$CHECK_JOB")
for variant in aug_joint10 aug_point10 aug_spatial30 aug_spatial100 aug_spatial10_nomove aug_spatial10_seed1 baseline_seed1; do
    submit "$variant-dev200" "slurm/gaitgraph2/dev/gg2_dev200_${variant}.sh" "$SMOKE_JOB" > /dev/null
done
cat "$REPORT"
