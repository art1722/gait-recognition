# gait-recognition

Skeleton-based gait recognition on CASIA-B HRNet keypoints (NECTEC IPU/AINRG).

## Code versions

| Version | Where | What |
|---|---|---|
| V2 (tag `v2-gaitgraph1`) | `gaitrec/` | GaitGraph-1 (ResGCN-N39-R8) trained from scratch on CASIA-B; LANTA package |
| V3 | Colab notebook (not in repo) | GaitGraph2 OUMVLP transfer, matched 60 frames, AdaBN |
| **V4** | `gaitrec/gg2/` | V3 ported to this package: one codebase for LANTA (Slurm) and Colab |

## V4: GaitGraph2 transfer (`gaitrec.gg2`)

One-time setup on LANTA (login node, needs internet):

```bash
mkdir -p /project/lt200384-ff_bio/art/gait_recognition/gg2
python scripts/fetch_gg2_assets.py --assets-dir external/gaitgraph2_v0.1   # verifies SHA-256
```

Run a stage (`configs/gg2_lanta.yaml` holds paths; experiment defaults = V3 `nm_adabn60_v1`):

```bash
sbatch -J gg2-parity slurm/gg2_job.sh --config configs/gg2_lanta.yaml --stage frozen --run-name parity_v4
sbatch -J gg2-dev    slurm/gg2_job.sh --config configs/gg2_lanta.yaml
sbatch -J gg2-final  slurm/gg2_job.sh --config configs/gg2_lanta.yaml --mode final --set run_official_casia_b=true
```

Colab fallback: open `notebooks/gg2_colab.ipynb` (mounts Drive, clones this repo, calls the same pipeline).

- Requires PyTorch >= 2.6 (restricted checkpoint loader).
- GaitGraph2 source and weights are downloaded into `external/` (git-ignored); the v0.1 archive ships no LICENSE file, so they are not committed.
- Run folders, cache keys and training fingerprints match V3, so V3 Drive run folders can be copied and resumed.


## V4 augmentation sweep (dev, 200 epochs)

All runs copy `configs/gg2_dev200_aug_spatial10.yaml` (A2) and change only the listed fields.

| Config | Joint ± px | Point ± px | Conf ± | Move [x, y] | Seed |
|---|---:|---:|---:|---|---:|
| `gg2_dev200_aug_joint10` | 1.0 | 0.05 | 0.05 | [3, 1] | 0 |
| `gg2_dev200_aug_point10` | 0.1 | 0.5 | 0.05 | [3, 1] | 0 |
| `gg2_dev200_aug_spatial30` | 3.0 | 1.5 | 0.05 | [3, 1] | 0 |
| `gg2_dev200_aug_spatial100` | 10.0 | 5.0 | 0.05 | [3, 1] | 0 |
| `gg2_dev200_aug_spatial10_nomove` | 1.0 | 0.5 | 0.05 | [0, 0] | 0 |
| `gg2_dev200_aug_spatial10_seed1` | 1.0 | 0.5 | 0.05 | [3, 1] | 1 |
| `gg2_dev200_baseline_seed1` | 0 | 0 | 0 | [0, 0] | 1 |

Submit from the LANTA frontend (checks → smoke → seven dev jobs):

```bash
bash slurm/submit_gg2_aug_sweep.sh
```

Selection rule, fixed before the runs: recipes are compared by dev NM Rank-1 at epoch 200. A full-200 final run is made only for a recipe that exceeds A2 by at least 2 percentage points on dev.

## V4 joint-noise sweep, seed repeat and full-200 finals

All runs copy A2 (`gg2_dev200_aug_spatial10.yaml` / `gg2_final200_aug_spatial10_full.yaml`) and change only the listed fields.

| Config | Mode | Joint ± px | Point ± px | Conf ± | Move [x, y] | Seed |
|---|---|---:|---:|---:|---|---:|
| `gg2_dev200_aug_joint3` | dev | 0.3 | 0.05 | 0.05 | [3, 1] | 0 |
| `gg2_dev200_aug_joint5` | dev | 0.5 | 0.05 | 0.05 | [3, 1] | 0 |
| `gg2_dev200_aug_joint20` | dev | 2.0 | 0.05 | 0.05 | [3, 1] | 0 |
| `gg2_dev200_aug_joint30` | dev | 3.0 | 0.05 | 0.05 | [3, 1] | 0 |
| `gg2_dev200_aug_spatial10_seed2` | dev | 1.0 | 0.5 | 0.05 | [3, 1] | 2 |
| `gg2_final200_aug_joint5_full` | final | 0.5 | 0.05 | 0.05 | [3, 1] | 0 |
| `gg2_final200_aug_joint10_full` | final | 1.0 | 0.05 | 0.05 | [3, 1] | 0 |
| `gg2_final200_aug_joint20_full` | final | 2.0 | 0.05 | 0.05 | [3, 1] | 0 |
| `gg2_final200_aug_spatial10_seed1_full` | final | 1.0 | 0.5 | 0.05 | [3, 1] | 1 |
| `gg2_final200_aug_spatial10_seed2_full` | final | 1.0 | 0.5 | 0.05 | [3, 1] | 2 |

Submit from the LANTA frontend (checks → smoke → five dev jobs and five final jobs):

```bash
bash slurm/submit_gg2_aug_joint.sh
```

Selection rule, fixed before the runs: the main recipe is chosen by dev NM Rank-1 at epoch 200 and replaces A2 only if it exceeds A2 by at least 2 percentage points on dev. Final runs are made in parallel for time reasons; every final result is reported, and test results never change which recipe is the main result.
