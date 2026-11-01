#!/bin/bash
# Frontend-safe submission only: no Python, training, or data processing here.
set -euo pipefail
if (( $# != 0 )); then
    echo 'Usage: bash slurm/submit_gg2_aug_sweep.sh' >&2
    exit 2
fi
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
LOG_DIR=/project/lt200384-ff_bio/art/slurm_outputs
REPORT="$LOG_DIR/gg2-aug-joint-submitted-$(date +%Y%m%d-%H%M%S)-$$.tsv"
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
CHECK_JOB=$(submit checks slurm/gg2_aug_joint_check.sh)
SMOKE_JOB=$(submit smoke slurm/gg2_aug_joint_smoke.sh "$CHECK_JOB")
for variant in aug_joint3 aug_joint5 aug_joint20 aug_joint30 aug_spatial10_seed2; do
    submit "$variant-dev200" "slurm/gg2_dev200_${variant}.sh" "$SMOKE_JOB" > /dev/null
done
for variant in aug_joint5 aug_joint10 aug_joint20 aug_spatial10_seed1 aug_spatial10_seed2; do
    submit "$variant-final200-full" "slurm/gg2_final200_${variant}_full.sh" "$SMOKE_JOB" > /dev/null
done
cat "$REPORT"
