# Six augmentation experiments: 200-epoch schedules

Install this additive patch after GG2_Final_Runs_and_Augmentation_20261026.
It adds six named YAML configurations, six job wrappers, a dev-epoch resolver,
a check job, a submission helper and tests. It updates the shared runner to
accept an optional matching dev YAML. Existing two-argument launchers retain
their behavior. No model, sampler, optimizer or dataset implementation changes.

## Six training jobs

| Recipe | Dev | Final: dev-selected epoch | Final: full budget |
| --- | --- | --- | --- |
| Official | 200 epochs | Stop at matching dev best epoch | Stop at 200 |
| Spatial noise x10 | 200 epochs | Stop at matching dev best epoch | Stop at 200 |

All six retain a 200-epoch cosine learning-rate horizon. The selected-final
stopping epoch is populated after dev completion, without loading dev weights.
If dev chooses epoch 55, the final config becomes epochs=200 and
final_selected_epoch=55. It does not become a 55-epoch cosine schedule.

Dev trains on IDs 001-059 and selects using IDs 060-074. Final trains afresh
on IDs 001-074 and evaluates IDs 075-124. Every run starts with original
OUMVLP AlphaPose weights and training-only AdaBN, then tunes the last two
main-stream blocks plus fcn. Dev and final use their usual 244 and 306 updates
per epoch, respectively. All other settings match the existing baselines.

The official recipe uses uniform joint xy noise +/-0.1, point xy/confidence
noise +/-0.05 and global translation +/-3 pixels in x and +/-1 in y.
The scaled recipe changes only joint xy to +/-1 and point xy to +/-0.5;
confidence noise and translation retain the official bounds.

The selected-final YAML files are templates. Submit their named wrappers,
which resolve the stopping epoch, rather than passing the templates directly
to the generic runner. The exact resolved YAML and source dev JSON records
are retained under the job's .repro folder beside the Slurm logs.

## Install and submit

Apply the patch locally with git apply --check and git apply --index. Review
git diff --cached --stat, commit, push v4-gaitgraph2, then pull on LANTA with
git pull --ff-only origin v4-gaitgraph2.

On the LANTA frontend, from the repository root:

```bash
bash slurm/gaitgraph2/submit_gg2_aug200_six.sh
squeue -u "$USER"
```

The submission helper uses sbatch only. Python runs on allocated compute nodes.
It submits two preliminary jobs (checks and the existing official smoke), then
six training jobs. The existing smoke config can reuse its completed result.
The compute check runs all GG2 tests and validates the six configs. The
selected-final configs are validated as templates; their epochs are resolved
only after their respective dev runs finish successfully.

Dependencies:

- Check succeeds, then smoke succeeds.
- Both dev and both full-final jobs depend on smoke and can run independently.
- Official selected-final depends on successful official dev completion.
- Scaled selected-final depends on successful scaled dev completion.

Six jobs are submitted, but only four training jobs are initially eligible.
The other two wait for dev, without reserving GPUs. Slurm decides when GPUs
are available. Each training job requests one A100, four CPUs, 32 GB and 24 h.
No extra baseline job is submitted; your existing final/baseline jobs continue.
Run the helper once: repeated submission would queue duplicate jobs.

The helper saves all job IDs and dependencies to:
/project/lt200384-ff_bio/art/slurm_outputs/gg2-aug200-submitted-TIMESTAMP-PID.tsv.
If submission fails partway through, that record identifies the jobs already
submitted; the helper stops immediately. If a prerequisite fails, its dependent
jobs remain pending and do not execute. Inspect the check/smoke logs first.

## Selection and interpretation

The resolver verifies matching dev/final recipes, the exact saved training
configuration, completion of all 200 dev epochs, and consistency between the
Rank-1 history, status, summary and selected-checkpoint metadata. Only dev JSON
is read for selection; no test results or dev model weights are loaded.
The maximum dev Rank-1 wins, with the earliest epoch winning exact ties.
If the best result is epoch 0 (AdaBN only), the selected-final job stops with
an explicit error because current V4 requires a final training target >=1.
It does not silently substitute another epoch. Dev and full-final jobs still
produce their own results.

Choose the augmentation recipe using dev results. Report the predeclared
full-budget and dev-selected final results, and keep final scores out of
augmentation/epoch selection. If dev selects epoch 200, its two final budgets
coincide; both requested jobs still run independently.

Output run names (all under project_dir/finetune_runs):

- nm_adabn200_v4_aug_official_dev_oumvlp_T60_last_blocks2
- nm_adabn200_v4_aug_official_full_final_oumvlp_T60_last_blocks2
- nm_adabn200_v4_aug_official_selected_final_oumvlp_T60_last_blocks2
- nm_adabn200_v4_aug_spatial10_dev_oumvlp_T60_last_blocks2
- nm_adabn200_v4_aug_spatial10_full_final_oumvlp_T60_last_blocks2
- nm_adabn200_v4_aug_spatial10_selected_final_oumvlp_T60_last_blocks2

Every experiment has an independent workspace and no shared persistent cache.
Snapshots and run-folder locks remain active. Resume is supported with the
same settings and names. Existing 60-epoch experiments are not overwritten.

## Local validation

42 tests passed and 3 official-weight-dependent tests skipped. Actual release
augmentation classes were available for augmentation parity checks. Selection
tests cover matching recipes, preserved cosine horizon, ties, incomplete dev
runs, altered recipes, inconsistent metadata, and epoch 0 rejection. Shell
syntax and all configs pass. A mocked sbatch test verifies all eight job
submissions, recipe-specific dependencies, job recording, and failure handling.
The patch is checked against the previously delivered package. Full GPU runs
have not been executed or submitted from this review environment.
