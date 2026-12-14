# gait-recognition

Skeleton-based gait recognition on **CASIA-B HRNet** keypoints (NECTEC IPU/AINRG).
The repository compares two pose-based approaches under one evaluation protocol.

| Approach | Package | Model | Training |
|---|---|---|---|
| **GaitGraph-1** | `gaitrec.gaitgraph1` | ResGCN-N39-R8, 17 COCO joints | From scratch on CASIA-B |
| **GaitGraph2 transfer** | `gaitrec.gaitgraph2` | ResGCN-N51-R4, OUMVLP AlphaPose checkpoint (17 → 18 joints) | AdaBN on training clips, then partial fine-tuning of the last two blocks + head |

Both approaches map a skeleton sequence of shape `(T, 17, 3)` (x, y, confidence) to an embedding.
Identification is nearest-neighbour retrieval against a gallery.

## Evaluation protocol

- **Data:** CASIA-B HRNet poses, 124 subjects, 11 views (000°–180°).
- **Gallery / probe:** NM-01–04 gallery, NM-05–06 probes; same-view pairs excluded.
- **Metric:** cross-view Rank-1, averaged over views.
- **Splits:**

| Mode | Train IDs | Evaluation IDs |
|---|---|---|
| `dev` | 001–059 | 060–074 |
| `final` | 001–074 | 075–124 |

Recipes are selected on `dev`; `final` results are reported once per predeclared recipe.

## Results: GaitGraph2 transfer, final NM Rank-1

| Recipe | NM Rank-1 (%) |
|---|---:|
| Frozen OUMVLP checkpoint + AdaBN | 42.66 |
| A0: fine-tuned, 200 epochs, baseline augmentation | 61.19 |
| A1: A0 + official-repo spatial augmentation | 63.47 |
| A2: A0 + spatial augmentation, joint/point noise ×10 | **70.29** |

Seed 0, epoch-200 checkpoint, IDs 075–124. Augmentation recipes: `docs/experiments/`.

## Repository layout

```
gaitrec/
  gaitgraph1/        GaitGraph-1: data, transforms, model, training, evaluation, inference
  gaitgraph2/        GaitGraph2 transfer: assets, features, AdaBN, training, evaluation, plots
  api/               FastAPI service serving both approaches
apps/
  api_demo/          Streamlit client for the API
configs/
  api/               API settings (data root, checkpoints)
  gaitgraph1/        GaitGraph-1 presets
  gaitgraph2/        platform presets (gg2_lanta.yaml, gg2_colab.yaml)
    dev/  final/     committed experiment configs (one YAML per run)
    smoke/           short plumbing runs
    archive/         superseded 60-epoch augmentation presets
slurm/
  gaitgraph2/        job runner, submit helpers; dev/ final/ smoke/ checks/ archive/ wrappers
scripts/
  gaitgraph1/        train.py, evaluate.py, synthetic smoke data
  gaitgraph2/        gg2_run.py, asset fetch, dev-epoch resolver, synthetic smoke data
tests/
  gaitgraph1/  gaitgraph2/
notebooks/           Colab runner for GaitGraph2
analysis/            result analysis scripts
docs/                experiment notes and paper notes
legacy/              earlier single-file GaitGraph-1 scripts
external/            official GaitGraph / GaitGraph2 sources and weights (not committed)
```

Each Slurm wrapper in `slurm/gaitgraph2/<group>/` runs the YAML with the same name in `configs/gaitgraph2/<group>/`.

## Setup

Local development uses **Python 3.13** (`.python-version`); the package supports 3.10–3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-api.txt
python -m pip install -e .
```

On Linux/macOS: `python3.13 -m venv .venv` and `source .venv/bin/activate`.

| File | Contents |
|---|---|
| `requirements.txt` | Training, evaluation and tests |
| `requirements-api.txt` | API and Streamlit demo |
| `requirements-evaluation.txt` | Official-repository evaluation scripts |

- GaitGraph2 needs **PyTorch ≥ 2.6** (restricted checkpoint loading).
- Python 3.14 is not supported yet: FastAPI/pydantic fail to import on some 3.14 builds.
- Official sources and weights live in `external/` and are not committed.
  - GaitGraph-1: clone the official repository to `external/GaitGraph`, or pass `--gaitgraph-repo`.
  - GaitGraph2: `python scripts/gaitgraph2/fetch_gg2_assets.py --assets-dir external/gaitgraph2_v0.1` downloads v0.1 and verifies SHA-256 hashes.

## Running

**GaitGraph-1**

```bash
python scripts/gaitgraph1/train.py --config configs/gaitgraph1/gaitgraph_300_100.yaml --split dev --output-dir <new_run_dir> --data-root <CASIA-B_HRNet>
python scripts/gaitgraph1/evaluate.py --checkpoint <run_dir>/gaitgraph_best_val_rank1.pth --split final --output-dir <new_eval_dir> --data-root <CASIA-B_HRNet>
```

**GaitGraph2 transfer**

```bash
python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/dev/gg2_dev200_aug_spatial10.yaml --print-config
python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/dev/gg2_dev200_aug_spatial10.yaml
```

On LANTA, submit the matching wrapper from the repository root:

```bash
sbatch slurm/gaitgraph2/dev/gg2_dev200_aug_spatial10.sh
sbatch slurm/gaitgraph2/final/gg2_final200_aug_spatial10_full.sh
```

On Colab, open `notebooks/gg2_colab.ipynb`; it calls the same pipeline.

**API and demo** (details: `docs/api.md`)

```bash
python -m pip install -r requirements-api.txt
python -m gaitrec.api --config configs/api/local.yaml
python -m streamlit run apps/api_demo/app.py --theme.base light --client.toolbarMode viewer
```

In Docker (API on port 8000, demo on port 8501; details: `docs/api.md`, Running in Docker):

```bash
docker compose up --build
```

**Tests**

```bash
python -m pytest -q tests
```

Tests that need the official GaitGraph2 assets are skipped when `external/gaitgraph2_v0.1` is absent.

## Code versions

| Tag / branch | Contents |
|---|---|
| `v2-gaitgraph1` | GaitGraph-1 package (now `gaitrec/gaitgraph1/`) |
| V3 | GaitGraph2 Colab notebook (not in this repository) |
| V4 | GaitGraph2 package (now `gaitrec/gaitgraph2/`); run folders and training fingerprints match V3 |
