# GaitGraph2 augmentation sweeps

## V4 augmentation sweep (dev, 200 epochs)

All runs copy `configs/gaitgraph2/dev/gg2_dev200_aug_spatial10.yaml` (A2) and change only the listed fields.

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
bash slurm/gaitgraph2/submit_gg2_aug_sweep.sh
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
bash slurm/gaitgraph2/submit_gg2_aug_joint.sh
```

Selection rule, fixed before the runs: the main recipe is chosen by dev NM Rank-1 at epoch 200 and replaces A2 only if it exceeds A2 by at least 2 percentage points on dev. Final runs are made in parallel for time reasons; every final result is reported, and test results never change which recipe is the main result.
