# GaitGraph2 final runs and step 3 augmentation

Prepared 26 October 2026 from the uploaded V4 source used by LANTA commit
029884f19c3b9fdc09f2d88c83de911b7b526011. This package contains changes only,
not a replacement repository or downloaded official model assets.

## What the development results mean

The 200-epoch dev schedule reached its best evaluated NM Rank-1 of 73.030303%
at epoch 55. It finished at 71.333333%. The 60-epoch schedule reached 71.848485%
at epoch 55 and finished at 71.303030%. This run did not benefit in Rank-1 from
continuing beyond epoch 55. Changing the horizon also changes the earlier
learning-rate trajectory, so the 1.18-point best-score difference does not
isolate a benefit of extra epochs. Only seed 0 is available.

## The two requested final experiments

| Run | YAML | Job | Cosine horizon | Stop and evaluate |
| --- | --- | --- | --- | --- |
| Full-budget comparison | configs/gaitgraph2/final/gg2_final200_full.yaml | slurm/gaitgraph2/final/gg2_final200_full.sh | 200 | Epoch 200 |
| Dev-selected primary result | configs/gaitgraph2/final/gg2_final200_ep055.yaml | slurm/gaitgraph2/final/gg2_final200_ep055.sh | 200 | Epoch 55 |

Both train afresh from the original OUMVLP AlphaPose weights, adapt BN using
training clips only, and fine-tune main-stream blocks 4-5 plus fcn. Both use
train IDs 001-074 (4,884 NM clips) and evaluate test IDs 075-124 (3,297 available
NM clips, with the same three known gallery omissions). Automatic final steps
per epoch are 306. Neither loads development-trained weights or chooses a
checkpoint using test Rank-1. Additional spatial augmentation is disabled.

The second run has `epochs: 200` and `final_selected_epoch: 55`. Do not change
`epochs` to 55: that would change the cosine schedule. This run saves
`final_epoch055.pt` and stops. Its status can correctly report
`training_complete: false` because the 200-epoch horizon was deliberately
truncated, while `selected_evaluation_complete: true` confirms evaluation.
The full run reports `training_complete: true` and evaluates `last.pt` at 200.

Treat epoch 55 as the dev-selected primary result, and epoch 200 as the
predeclared full-budget comparison. Report both final outcomes regardless of
which is higher. These are two separate final runs, not an attempt to resume
the 200-epoch development run on test identities.

## Install on the existing repository

Extract this ZIP on Windows and upload its `gaitrec`, `configs`, `slurm`,
`tests`, and `docs` contents into the existing repository, preserving relative
paths. The transfer node is suitable for the upload. This updates only three
existing Python files (config.py, train.py, pipeline.py) and adds the listed
files. Existing generic Slurm launchers and existing YAML files are preserved.
See MANIFEST.json for the expected baseline and package hashes.

Alternative: upload only `gg2_final_and_augmentation.patch` to the repository
and apply it on the frontend using the following commands. Choose either
the raw-file copy or patch route, not both.

```bash
cd /project/lt200384-ff_bio/art/gait_recognition/gait-recognition
git apply --check gg2_final_and_augmentation.patch
git apply gg2_final_and_augmentation.patch
```

Commit the installed files before new submissions. These commands deliberately
do not stage unrelated LANTA-only files:

```bash
git add gaitrec/gaitgraph2/config.py gaitrec/gaitgraph2/train.py gaitrec/gaitgraph2/pipeline.py gaitrec/gaitgraph2/augmentations.py
git add configs/gaitgraph2/final/gg2_final200_full.yaml configs/gaitgraph2/final/gg2_final200_ep055.yaml configs/gaitgraph2/archive/gg2_dev60_aug_official.yaml configs/gaitgraph2/archive/gg2_dev60_aug_spatial10.yaml configs/gaitgraph2/smoke/gg2_aug_smoke.yaml
git add slurm/gaitgraph2/run_gg2_snapshot.sh slurm/gaitgraph2/final/gg2_final200_full.sh slurm/gaitgraph2/final/gg2_final200_ep055.sh slurm/gaitgraph2/archive/gg2_dev60_aug_official.sh slurm/gaitgraph2/archive/gg2_dev60_aug_spatial10.sh slurm/gaitgraph2/smoke/gg2_aug_smoke.sh slurm/gaitgraph2/checks/gg2_step3_check.sh
git add tests/gaitgraph2/test_gg2_augmentation.py tests/gaitgraph2/test_gg2_final_budget.py docs/experiments/gg2_final_and_augmentation.md
git diff --cached --stat
git commit -m "experiment: add final GG2 budgets and configurable spatial augmentation"
git push origin v4-gaitgraph2
```

No Python is required on the frontend. The supplied Slurm scripts activate
the existing `envs/gg2` environment. No new LANTA dependency is needed.

## Submit checks and the two final jobs

Run from the repository root on the frontend:

```bash
CHECK_JOB=$(sbatch --parsable slurm/gaitgraph2/checks/gg2_step3_check.sh)
sbatch --dependency=afterok:"$CHECK_JOB" slurm/gaitgraph2/final/gg2_final200_full.sh
sbatch --dependency=afterok:"$CHECK_JOB" slurm/gaitgraph2/final/gg2_final200_ep055.sh
```

`--parsable` captures the check job ID. `afterok` permits training to start only
if that check job exits successfully. The final jobs have separate run names
and can run independently. The check executes the GG2 tests and prints the
resolved experiment configurations on an allocated node. Tests requiring
official weights will use the already-staged release assets.

The Slurm log names use `gg2-final200-full-JOBID` and
`gg2-final200-ep055-JOBID`. Both jobs request one A100, four CPUs, 32 GB and
24 hours, matching the existing working resource settings.

## Step 3 is implemented

The research is complete. The new code calls the three spatial operations
after the existing reversal/crop/joint swap, before release MultiInput features.
Training-only changes leave deterministic AdaBN and evaluation preparation
unchanged. New input tensors keep the same (60,18,3,5) shape.

| Run | Joint x/y half-width | Point x/y half-width | Point confidence half-width | Translation half-width |
| --- | --- | --- | --- | --- |
| Existing 60-epoch baseline | 0 | 0 | 0 | 0, 0 |
| Official augmentation bundle | 0.1 px | 0.05 px | 0.05 | x=3 px, y=1 px |
| Spatial-noise x10 candidate | 1 px | 0.5 px | 0.05 | x=3 px, y=1 px |

Noise is uniform, not Gaussian. Joint offsets are constant across frames.
Point noise is independent per frame/joint/channel and clips confidence to
[0,1]. Translation is shared across all frames and joints in a clip. The
scaled candidate increases only spatial joint/point noise, not confidence
noise or translation. It is a declared candidate, not a proven best setting.

When position and confidence point-noise bounds match, the implementation
calls the exact official PointNoise class. When they differ, the small local
SeparatedPointNoise class uses independent uniform noise with separate bounds.
The operation order remains joint noise, point noise, translation.

Defaults are all zero. Disabled mode bypasses transforms entirely, preserving
original confidence values and RNG consumption. In particular, PointNoise(0)
would still clip confidence, so it is never called to represent disabled mode.
The old training fingerprint is byte-identical when disabled. Enabled settings
add a versioned `spatial_augmentation` entry, so checkpoints from different
augmentation recipes cannot be silently mixed.

## Run the augmentation smoke and full experiments

After the same check job, submit a small real-data smoke run:

```bash
SMOKE_JOB=$(sbatch --parsable --dependency=afterok:"$CHECK_JOB" slurm/gaitgraph2/smoke/gg2_aug_smoke.sh)
sbatch --dependency=afterok:"$SMOKE_JOB" slurm/gaitgraph2/archive/gg2_dev60_aug_official.sh
sbatch --dependency=afterok:"$SMOKE_JOB" slurm/gaitgraph2/archive/gg2_dev60_aug_spatial10.sh
```

The smoke uses all real dev clips for auditing, AdaBN and evaluation but trains
for only two epochs with two updates/epoch. It is execution evidence, not a
benchmark. A0 is the already-completed 60-epoch baseline, so no baseline
retraining is needed for this first seed-0 comparison.

The two full augmentation jobs use train IDs 001-059, validation 060-074,
60 epochs, 244 steps/epoch, seed 0, original OUMVLP initialization plus AdaBN,
the last two blocks plus fcn, and the same batch, optimizer and evaluation
settings as A0. They do not continue the old trained checkpoints. Test IDs
075-124 are not involved. The first comparison measures the official bundle;
the second changes its spatial noise strength. It does not isolate which of
the three individual operations is responsible for a gain.

Compare best dev NM Rank-1, selected epoch, final score, fixed diagnostic losses,
per-view/identity errors and runtime. Repeat the baseline and a promising
variant with another seed before a strong claim. A later 200-horizon check of
the winning recipe is separate from this 60-epoch screen. All-condition
training and the from-scratch recipe remain original steps 4 and 5.

## Output folders

All are under `/project/lt200384-ff_bio/art/gait_recognition/gg2/finetune_runs/`:

- `nm_adabn200_v4_full_final_oumvlp_T60_last_blocks2`
- `nm_adabn200_v4_ep055_final_oumvlp_T60_last_blocks2`
- `nm_adabn60_v4_aug_official_dev_oumvlp_T60_last_blocks2`
- `nm_adabn60_v4_aug_spatial10_dev_oumvlp_T60_last_blocks2`
- `smoke_v4_aug_official_dev_oumvlp_T60_last_blocks2`

Keep each run's summary, training history, selection metadata, coverage,
predictions, figures, checkpoints and associated Slurm logs.

## Code snapshots and concurrent jobs

At each job's start, the shared runner copies `gaitrec/`, `scripts/`, its YAML
and launch scripts into a job-specific `.repro` directory next to the logs.
It executes the copied source and copied YAML, records Git state, source hashes,
pip and conda inventories, and resolved configuration. Edits to the live
repository after snapshot creation do not affect that running job. A queued
job snapshots the working tree when it starts, not when it is submitted.

Each new experiment uses `persistent_cache: false` and a separate workspace.
This preserves scientific settings and training fingerprints while avoiding
concurrent writes to shared prepared/embedding cache files. All jobs still
read the original dataset in place. The runner holds a nonblocking file lock
on each run folder to prevent two jobs writing the same experiment at once.

Resume uses the same run name and settings. Completed runs reuse their saved
checkpoint. For an intentional fresh replicate, create a new config/run name.

## Validation performed locally

- 32 CPU checks passed on PyTorch 2.14.1+cpu, including the new tests and
  existing config, fingerprint and core tests.
- Three existing official-checkpoint tests skipped because release weights
  were not staged in this review environment. The actual v0.1 augmentation,
  graph and feature classes were available and used for augmentation checks.
- Official augmentation bundle matches the release bit-for-bit under a fixed
  seed, including final RNG state.
- Disabled sampler matches the previous sampler's output and RNG state for
  60-, 61- and 100-frame inputs, without changing the cached pose tensors.
- The two saved real dev training configurations retain their exact original
  fingerprints with augmentation off.
- Scaled x/y noise preserves confidence-noise bounds. Feature packing after
  noise matches recomputation from the perturbed joint stream.
- The actual training loop was tested with a small CPU model for full-budget,
  predeclared-stop and resume behavior. The scheduler keeps its full horizon,
  and final training rejects test tensors and never calls the evaluator.
- YAML loading, shell syntax, copied-code/config execution and training-error
  propagation passed. No full GPU augmentation or final run was executed here.

## Official sources

- https://github.com/tteepe/GaitGraph2/blob/v0.1/GaitGraph/transforms/augmentation.py
- https://github.com/tteepe/GaitGraph2/blob/v0.1/GaitGraph/gaitgraph_casia_b.py
- Source archive SHA-256: `5be1550d835b10047c4f1a8ed56b0a26c0a2dae60e6cfcd7110bb2d109376224`.

The official source and model archives remain external assets, not bundled here.
