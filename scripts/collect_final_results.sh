#!/bin/bash
# Collect the report-relevant results of the final runs into one small archive (no weights, no embedding caches).
# Bash only: safe on the LANTA frontend or transfer node.  Usage: bash scripts/collect_final_results.sh
set -euo pipefail

BASE=/project/lt200384-ff_bio/art/gait_recognition
GG2_RUNS=$BASE/gg2/finetune_runs
GG1_RUNS=$BASE/gg1/runs
BENCHMARK=$BASE/benchmark
LOGS=/project/lt200384-ff_bio/art/slurm_outputs
STAMP=$(date +%Y%m%d_%H%M%S)
NAME=final_results_$STAMP
OUT_ROOT=$BASE/collected
STAGE=$OUT_ROOT/$NAME
MAX_SIZE=25M

GG2_PATTERNS=(
    "nmbgcl_adabn200_v4_*"
    "official_casia_b_reference*"
    "nm_adabn200_v4_dev_*"
    "nm_adabn200_v4_full_final_*"
    "nm_adabn200_v4_aug_official_dev_*"
    "nm_adabn200_v4_aug_official_full_final_*"
    "nm_adabn200_v4_aug_spatial10_dev_*"
    "nm_adabn200_v4_aug_spatial10_full_final_*"
    "nm_adabn200_v4_aug_spatial10_seed*_full_final_*"
)
JOB_IDS=(
    6474197 6474865 6475082 6475083 6475085 6475086
    6541402 6541404
    6769137 6769144 6769145 6769146 6769147 6769148 6769149 6769150 6769151
    6769359 6769360 6769361 6769362 6769363 6769364 6769365
)

mkdir -p "$STAGE"
copy_tree() {
    local source=$1 target=$2
    (
        cd "$source"
        find . \( -name source -o -name '*_batches' -o -name embeddings -o -name __pycache__ -o -name 'cache*' \) -prune -o \
            -type f \( -name '*.csv' -o -name '*.json' -o -name '*.png' -o -name '*.txt' -o -name '*.yaml' -o -name '*.md' \
            -o -name '*.patch' -o -name '*.out' -o -name '*.err' \) -size -"$MAX_SIZE" -print0 |
            while IFS= read -r -d '' file; do
                mkdir -p "$target/$(dirname "$file")"
                cp -p "$file" "$target/$file"
            done
    )
}

echo "Collecting into $STAGE"
for pattern in "${GG2_PATTERNS[@]}"; do
    for run in "$GG2_RUNS"/$pattern; do
        [[ -d "$run" ]] || continue
        echo "  gaitgraph2: $(basename "$run")"
        copy_tree "$run" "$STAGE/gaitgraph2/$(basename "$run")"
    done
done
for run in "$GG1_RUNS"/gg1_*; do
    [[ -d "$run" ]] || continue
    echo "  gaitgraph1: $(basename "$run")"
    copy_tree "$run" "$STAGE/gaitgraph1/$(basename "$run")"
done
if [[ -d "$BENCHMARK" ]]; then
    mkdir -p "$STAGE/benchmark"
    cp -p "$BENCHMARK"/*.json "$STAGE/benchmark/" 2>/dev/null || true
fi
mkdir -p "$STAGE/slurm_logs"
for id in "${JOB_IDS[@]}"; do
    for file in "$LOGS"/*-"$id".out "$LOGS"/*-"$id".err "$LOGS"/*-"$id".provenance.txt; do
        [[ -f "$file" ]] && cp -p "$file" "$STAGE/slurm_logs/"
    done
    for repro in "$LOGS"/*-"$id".repro; do
        [[ -d "$repro" ]] && copy_tree "$repro" "$STAGE/slurm_logs/$(basename "$repro")"
    done
done
cp -p "$LOGS"/final-runs-submitted-*.tsv "$STAGE/slurm_logs/" 2>/dev/null || true

{
    echo "Collected: $(date -Is)"
    echo "Repository commit: $(git -C "$BASE/gait-recognition" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo
    echo "== GaitGraph2 summaries (summary.csv) =="
    for summary in "$STAGE"/gaitgraph2/*/summary.csv; do
        [[ -f "$summary" ]] || continue
        echo "-- $(basename "$(dirname "$summary")")"
        cat "$summary"
    done
    echo
    echo "== GaitGraph2 NM/BG/CL (conditions_summary.csv) =="
    for summary in "$STAGE"/gaitgraph2/*/conditions/conditions_summary.csv; do
        [[ -f "$summary" ]] || continue
        echo "-- $(basename "$(dirname "$(dirname "$summary")")")"
        cat "$summary"
    done
    echo
    echo "== GaitGraph-1 final Rank-1 (*_rank1_results.csv) and last epoch in training_history.csv =="
    for run in "$STAGE"/gaitgraph1/*; do
        [[ -d "$run" ]] || continue
        echo "-- $(basename "$run")"
        history=$(find "$run" -name training_history.csv | head -n 1)
        if [[ -n "$history" ]]; then
            echo "rows: $(($(wc -l < "$history") - 1)); last row: $(tail -n 1 "$history" | cut -c1-160)"
        else
            echo "training_history.csv: MISSING"
        fi
        find "$run" -name '*_rank1_results.csv' -exec cat {} \;
    done
    echo
    echo "== Benchmark =="
    for json in "$STAGE"/benchmark/*.json; do
        [[ -f "$json" ]] || continue
        echo "-- $(basename "$json")"
        grep -E '"(network|parameters|gflops_per_clip|latency_ms_batch1_median|throughput_clips_per_s|peak_gpu_memory_mb_batch1|test_time_augmentation|gpu)"' "$json"
    done
    echo
    echo "== Slurm errors (non-empty .err files) =="
    for err in "$STAGE"/slurm_logs/*.err; do
        [[ -s "$err" ]] && echo "$(basename "$err"): $(wc -l < "$err") lines; last: $(tail -n 1 "$err" | cut -c1-160)"
    done
    true
} > "$STAGE/SUMMARY.txt"

(cd "$STAGE" && find . -type f ! -name MANIFEST.txt -exec ls -l {} \; | awk '{print $5"\t"$9}' | sort -k2 > MANIFEST.txt)
tar -C "$OUT_ROOT" -czf "$OUT_ROOT/$NAME.tar.gz" "$NAME"
echo
echo "Files: $(wc -l < "$STAGE/MANIFEST.txt")"
echo "Archive: $OUT_ROOT/$NAME.tar.gz ($(du -h "$OUT_ROOT/$NAME.tar.gz" | cut -f1))"
echo "Summary: $STAGE/SUMMARY.txt"
