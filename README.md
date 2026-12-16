# gait-recognition

Skeleton-based gait recognition on **CASIA-B** HRNet poses, with a registry API for identifying people by their walk.
The repository trains and evaluates two graph-convolutional approaches under one protocol and serves both through FastAPI and a Streamlit demo.

| Approach | Package | Network | Input | Training |
|---|---|---|---|---|
| **GaitGraph** | `gaitrec.gaitgraph1` | ResGCN-N39-R8 | 17 COCO joints, joint stream | All parameters from random initialisation on CASIA-B |
| **GaitGraph2** | `gaitrec.gaitgraph2` | ResGCN-N51-R4 | 17 → 18 joints (neck added), joint, velocity and bone streams | Official OUMVLP-Pose (AlphaPose) checkpoint, AdaBN on CASIA-B training clips, then fine-tuning of the last two blocks and the embedding head |

Both approaches map a skeleton sequence of shape `(T, 17, 3)` (x, y, confidence) to an embedding.
A person is identified by the nearest gallery embedding (Euclidean distance).

## Results

Cross-view Rank-1 (%) on the final split (subjects 075–124), mean ± sample SD over seeds 0, 1 and 2.

| Model | Checkpoint | NM (%) | BG (%) | CL (%) |
|---|---|---:|---:|---:|
| GaitGraph, batch size 32 | `gaitgraph_final.pth`, epoch 400 | **89.12 ± 0.95** | **75.78 ± 1.73** | **66.71 ± 1.81** |
| GaitGraph2, A2 augmentation | `alphapose/last.pt`, epoch 200 | 67.18 ± 0.08 | 52.32 ± 0.12 | 41.46 ± 0.22 |

| | GaitGraph | GaitGraph2 |
|---|---:|---:|
| Parameters | 319,530 | 765,278 (269,728 fine-tuned) |
| Embedding size after test-time augmentation | 128 | 384 |

## Evaluation protocol

- **Data:** CASIA-B HRNet poses, 124 subjects, 11 views (0°–180° in 18° steps), conditions NM, BG and CL.
- **Gallery:** NM-01 to NM-04. **Probes:** NM-05/06, BG-01/02, CL-01/02.
- **Metric:** cross-view Rank-1. Same-view pairs are excluded; scores are averaged over gallery views, then over probe views.
- **Splits** (subject-disjoint):

| Mode | Training subjects | Evaluation subjects | Use |
|---|---|---|---|
| `dev` | 001–059 | 060–074 (validation) | Choosing settings |
| `final` | 001–074 | 075–124 (test) | Reported results, large-sample training (LT) protocol |

## Setup

Python **3.10–3.13** (3.13 recommended; FastAPI/pydantic fail to import on some 3.14 builds). GaitGraph2 needs **PyTorch ≥ 2.6**.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-api.txt
python -m pip install -e .
```

On Linux or macOS, create the environment with `python3.13 -m venv .venv` and activate it with `source .venv/bin/activate`.

| File | Needed for |
|---|---|
| `requirements.txt` | Training, evaluation and tests |
| `requirements-api.txt` | API and Streamlit demo |
| `requirements-evaluation.txt` | Running the official repositories' evaluation scripts |

### Data and external assets

None of these are committed.

| Item | Location | How to get it |
|---|---|---|
| CASIA-B HRNet poses | `--data-root`, e.g. `../data/CASIA-B_HRNet` | Layout `<subject>/<condition>-<sequence>/<view>/<view>.pkl`, e.g. `076/nm-06/090/090.pkl`; each file holds a `(T, 17, 3)` array |
| Official GaitGraph code | `external/GaitGraph` | Clone the [official repository](https://github.com/tteepe/GaitGraph), or pass `--gaitgraph-repo` |
| Official GaitGraph2 v0.1 code and weights | `external/gaitgraph2_v0.1` | `python scripts/gaitgraph2/fetch_gg2_assets.py --assets-dir external/gaitgraph2_v0.1` (downloads and verifies SHA-256 hashes) |
| Trained checkpoints for the API | `checkpoints/gaitgraph1/model.pth`, `checkpoints/gaitgraph2/model.pt` | Unzip `gait-api-checkpoints-v1.zip` from the [`api-checkpoints-v1` release](https://github.com/art1722/gait-recognition/releases/tag/api-checkpoints-v1) in the repository root, or copy from a training run; see `docs/api.md` |

## Training and evaluation

Every run writes to a new output folder; reusing a folder is refused.

**GaitGraph**

```bash
python scripts/gaitgraph1/train.py --config configs/gaitgraph1/final/gg1_final_300_100_b32.yaml --split final --output-dir <new_run_dir> --data-root <CASIA-B_HRNet>
python scripts/gaitgraph1/evaluate.py --checkpoint <run_dir>/gaitgraph_final.pth --split final --output-dir <new_eval_dir> --data-root <CASIA-B_HRNet>
```

**GaitGraph2**

```bash
python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_full.yaml --print-config
python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_full.yaml
python scripts/gaitgraph2/gg2_eval_conditions.py --config configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_full.yaml --checkpoints selected
```

Seeds 1 and 2 use the `_seed1` and `_seed2` configs in the same folders.

**Speed and memory benchmark**

```bash
python scripts/benchmark_models.py --approach gaitgraph1 --checkpoint <run_dir>/gaitgraph_final.pth --data-root <CASIA-B_HRNet> --output <benchmark.json>
python scripts/benchmark_models.py --approach gaitgraph2 --checkpoint <run_dir>/alphapose/last.pt --data-root <CASIA-B_HRNet> --output <benchmark.json>
```

**On a Slurm cluster (LANTA)**, submit the wrapper with the same name as the config, from the repository root. The wrappers and configs use two placeholders: `<account>` for the Slurm account and `/path/to/` for the project folder, which holds `gait_recognition/gait-recognition` (this repository), `gait_recognition/gg1` and `gait_recognition/gg2` (run outputs), `envs/gg2` (conda environment), `datasets/CASIA-B_HRNet` and `slurm_outputs`. Set your own values and replace both before submitting:

```bash
ACCOUNT=your_slurm_account
BASE=/your/project/folder
grep -rlE "<account>|/path/to/" slurm scripts configs | xargs sed -i -e "s#<account>#$ACCOUNT#g" -e "s#/path/to/#$BASE/#g"
```

Then submit:

```bash
sbatch slurm/gaitgraph1/final/gg1_final_300_100_b32.sh
sbatch slurm/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_full.sh
```

`notebooks/gg2_colab.ipynb` runs the GaitGraph2 pipeline on Colab.

## Registry API and demo

The API registers people from one or more skeleton clips and identifies a query clip against everyone registered, with either model.
Endpoints, configuration and error codes: [`docs/api.md`](docs/api.md).

| Method and path | Purpose |
|---|---|
| `GET /api/v1/health` | Model and registry status |
| `GET /api/v1/files`, `/api/v1/files/{path}` | Browse skeleton files under the data root |
| `POST /api/v1/registry/persons` | Register a person (both models embed the clips) |
| `GET /api/v1/registry/persons` | List registered people |
| `GET /api/v1/registry/persons/{id}/clips/{clip_id}` | Inspect a registered clip |
| `DELETE /api/v1/registry/persons/{id}` | Remove a person |
| `POST /api/v1/query` | Identify a clip with one model |

**Locally** (API on port 8000, Swagger UI at `/docs`; demo on port 8501):

```bash
python -m gaitrec.api --config configs/api/local.yaml
python -m streamlit run apps/api_demo/app.py --theme.base light --client.toolbarMode viewer
```

**In Docker** (same ports, bound to 127.0.0.1; set `GAIT_DATA_DIR` if the data is not at `../data/CASIA-B_HRNet`; for other computers on the network, see `docs/api.md`):

```bash
docker compose up --build
```

**Registry scenario check** against a running API (registers subjects 075–084 with one clip each, then queries their other clips):

```bash
python scripts/registry_scenario.py --api-url http://127.0.0.1:8000
```

## Tests

```bash
python -m pytest -q tests
```

Tests that need the official GaitGraph2 assets are skipped when `external/gaitgraph2_v0.1` is absent.

## Repository layout

```
gaitrec/
  gaitgraph1/      data, transforms, model, training, evaluation, inference
  gaitgraph2/      official assets, features, AdaBN, training, evaluation, plots
  api/             FastAPI service, registry and model workers
apps/api_demo/     Streamlit client for the API
configs/
  gaitgraph1/      dev/ and final/ run configs
  gaitgraph2/      dev/ and final/ run configs, platform presets
  api/             local.yaml, docker.yaml
scripts/           training, evaluation, asset download, benchmark, registry scenario
slurm/             LANTA job wrappers matching the configs
tests/             gaitgraph1/, gaitgraph2/, api/
notebooks/         Colab runner for GaitGraph2
docs/              API reference, experiment notes, paper notes
```

## References

- T. Teepe, A. Khan, J. Gilg, F. Herzog, S. Hörmann and G. Rigoll, "GaitGraph: Graph Convolutional Network for Skeleton-Based Gait Recognition," *ICIP*, 2021, pp. 2314–2318. [Code](https://github.com/tteepe/GaitGraph)
- T. Teepe, J. Gilg, F. Herzog, S. Hörmann and G. Rigoll, "Towards a Deeper Understanding of Skeleton-based Gait Recognition," *CVPR Workshops*, 2022, pp. 1569–1577. [Code](https://github.com/tteepe/GaitGraph2)

The official code and pretrained weights are downloaded into `external/` and remain under their authors' licences.

## Ownership

Developed under a research contract with NECTEC (IPU/AINRG). NECTEC holds the copyright to this code. Contact the author before reusing it.
