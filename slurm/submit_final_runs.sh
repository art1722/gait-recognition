#!/bin/bash
# Frontend-safe submission only: no Python, training, or data processing here. Run once.
set -euo pipefail
if (( $# != 0 )); then
    echo 'Usage: bash slurm/submit_final_runs.sh' >&2
    exit 2
fi
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
LOG_DIR=/project/lt200384-ff_bio/art/slurm_outputs
REPORT="$LOG_DIR/final-runs-submitted-$(date +%Y%m%d-%H%M%S)-$$.tsv"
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
CHECK=$(submit checks slurm/checks/final_runs_check.sh)

for stem in gg1_dev_300_100_b128 gg1_dev_300_100_b32; do
    submit "$stem" "slurm/gaitgraph1/dev/$stem.sh" "$CHECK" > /dev/null
done
GG1_FINAL_B32=""
for stem in gg1_final_300_100_b128 gg1_final_300_100_b32 gg1_final_300_100_b32_seed1 gg1_final_300_100_b32_seed2; do
    job=$(submit "$stem" "slurm/gaitgraph1/final/$stem.sh" "$CHECK")
    if [[ "$stem" == gg1_final_300_100_b32 ]]; then
        GG1_FINAL_B32=$job
    fi
done

for stem in gg2_dev200_baseline_allcond gg2_dev200_aug_official_allcond; do
    submit "$stem" "slurm/gaitgraph2/dev/$stem.sh" "$CHECK" > /dev/null
done
GG2_FINALS=()
for stem in gg2_final200_baseline_allcond_full gg2_final200_aug_official_allcond_full \
            gg2_final200_aug_spatial10_allcond_seed1_full gg2_final200_aug_spatial10_allcond_seed2_full \
            gg2_final_official_casia_b_reference; do
    GG2_FINALS+=("$(submit "$stem" "slurm/gaitgraph2/final/$stem.sh" "$CHECK")")
done

submit gg2_eval_conditions_final slurm/gaitgraph2/eval/gg2_eval_conditions_final.sh "$(IFS=:; echo "${GG2_FINALS[*]}")" > /dev/null
submit benchmark_models slurm/benchmark/benchmark_models.sh "$GG1_FINAL_B32" > /dev/null
cat "$REPORT"
