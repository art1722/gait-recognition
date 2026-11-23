# Gait recognition API

A FastAPI service that serves both approaches behind one interface, plus a Streamlit client for demonstrations.

## What the API does

Each approach maps a skeleton sequence `(T, 17, 3)` (HRNet COCO-17 x, y, confidence) to an embedding.
Identification is nearest-neighbour search over a gallery of enrolled sequences, using Euclidean distance as in evaluation.

| Model id | Approach | Embedding | Preparation |
|---|---|---|---|
| `gaitgraph1` | GaitGraph-1, ResGCN-N39-R8 | 128-D, mean of forward and time-reversed passes | Reflection pad, centre 60-frame crop, joint stream |
| `gaitgraph2` | GaitGraph2 transfer, ResGCN-N51-R4 | 384-D, three TTA passes concatenated, L2-normalised | COCO-17 → OUMVLP-18, NormalizeEmpty, mirror pad, centre crop, joint/velocity/bone streams |

Each backend calls the same functions as its evaluation code (`gaitrec.gaitgraph1.inference.embed_batch`, `gaitrec.gaitgraph2.features.prepare_clip` / `embed_batch`), so an API embedding equals the evaluation embedding for the same clip and checkpoint.

## Design

```
Streamlit client ──HTTP──▶ FastAPI app (gaitrec.api.app)
                              │  dataset index, gallery cache, Rank-1
                              ├──pipe──▶ worker process: GaitGraph-1 model
                              └──pipe──▶ worker process: GaitGraph2 model
```

- **One process per model.** Both official repositories define a top-level `models` package, and both loaders refuse a foreign one. Each model therefore runs in its own worker process; the app talks to it through a pipe.
- **Gallery.** On startup the app embeds every NM clip of the configured split (`final`: IDs 075–124) with each model and caches the result in `cache_dir`. The cache key covers the checkpoint hash, the clip list and the preparation settings.
- **Shared scoring.** `/models/{model_id}/evaluation` scores both models with the same NM cross-view Rank-1 function (`gaitrec.gaitgraph2.evaluate.rank1_nm`): NM-01–04 gallery, NM-05–06 probes, same-view pairs excluded, mean over probe views.
- **Inputs.** Dataset clips are addressed by id (`075/nm-05/090`) and read from `data_root` on the server. Uploaded skeletons are JSON arrays; the API never unpickles uploaded data.
- **Enrolment.** `POST /models/{model_id}/enrollments` adds a labelled sequence to that model's in-memory gallery. Enrolments are not saved and are cleared on restart.

## Endpoints

Resources are nouns; the HTTP method gives the action. All paths start with `/api/v1`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status |
| GET | `/models` | Models, checkpoints, embedding size and gallery status |
| GET | `/models/{model_id}` | One model |
| GET | `/clips` | Clip ids in the split; filter by `role` (`gallery`/`probe`), `subject`, `view` |
| GET | `/clips/{subject}/{sequence}/{view}` | One clip with its raw skeleton, for plotting |
| POST | `/models/{model_id}/embeddings` | Embedding of a dataset clip or an uploaded skeleton |
| POST | `/models/{model_id}/identifications` | Top-k gallery matches for a dataset clip or an uploaded skeleton |
| GET | `/models/{model_id}/evaluation` | NM cross-view Rank-1 (overall and per probe view) on the split |
| GET | `/models/{model_id}/enrollments` | Enrolled walkers in the in-memory gallery |
| POST | `/models/{model_id}/enrollments` | Enrol a labelled skeleton (201, `Location` header) |
| GET | `/models/{model_id}/enrollments/{enrollment_id}` | One enrolment |
| DELETE | `/models/{model_id}/enrollments/{enrollment_id}` | Remove an enrolment (204) |

Status codes: 404 unknown model, clip or enrolment; 409 model still loading or embedding the split; 422 invalid input.

Interactive documentation: `http://127.0.0.1:8000/docs` (Swagger UI).

Identification options: `top_k`, `exclude_same_view` (default true for dataset probes, matching the cross-view protocol), `gallery_view` (search one gallery view only, as in the per-view protocol).

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/models/gaitgraph2/identifications \
  -H "Content-Type: application/json" -d '{"clip_id": "075/nm-05/090", "top_k": 5}'
```

## Running locally

1. In the Python 3.13 virtual environment (README, Setup), install the API extras: `python -m pip install -r requirements-api.txt`. Activate the environment in every terminal before starting the API or the client.
2. Copy the trained checkpoints from LANTA into `checkpoints/` (git-ignored):
   - GaitGraph2: the file named in `<run_dir>/alphapose/results/selected_checkpoint.json` → `checkpoints/gaitgraph2/model.pt`
   - GaitGraph-1: the selected final checkpoint (`gaitgraph_*.pth`) → `checkpoints/gaitgraph1/model.pth`
3. Stage the official sources: `external/GaitGraph` (GaitGraph-1) and `external/gaitgraph2_v0.1/source_v0.1.zip` (GaitGraph2; weights are not needed for fine-tuned checkpoints).
4. Edit `configs/api/local.yaml` (`data_root`, checkpoint paths, GaitGraph-1 config and split).
5. Start the API: `python -m gaitrec.api --config configs/api/local.yaml`
6. Start the client: `python -m streamlit run apps/api_demo/app.py`

The first start embeds the split once per model (CPU: a few minutes); later starts reuse the cache.

## Running in Docker

One image (`Dockerfile`, Python 3.13, CPU-only PyTorch) runs both the API and the Streamlit client; `docker-compose.yml` starts them together.

| Container | Host port | Command |
|---|---|---|
| `api` | `127.0.0.1:8000` | `python -m gaitrec.api --config configs/api/docker.yaml --host 0.0.0.0` |
| `demo` | `127.0.0.1:8501` | Streamlit, calling the API at `http://api:8000` |

The image holds code and dependencies only. Data, checkpoints and official sources are mounted from the host:

| Host folder | Container path | Mode |
|---|---|---|
| `GAIT_DATA_DIR` (default `../data/CASIA-B_HRNet`, the same folder as `configs/api/local.yaml`) | `/data/CASIA-B_HRNet` | read-only |
| `checkpoints/` | `/app/checkpoints` | read-only |
| `external/` | `/app/external` | read-write: GaitGraph2 extracts `source_v0.1.zip` here on first use |
| `results/api_cache/` | `/app/results/api_cache` | read-write: split embeddings |

`configs/api/docker.yaml` is `configs/api/local.yaml` with the container data path and `device: cpu`.

Steps (Docker Desktop on Windows, or Docker Engine with the Compose plugin):

1. Prepare `checkpoints/` and `external/` as in Running locally, steps 2–3.
2. If the dataset is elsewhere, create `.env` next to `docker-compose.yml` with `GAIT_DATA_DIR=<path to CASIA-B_HRNet>`.
3. From the repository root: `docker compose up --build`
4. Open the demo at `http://127.0.0.1:8501` and Swagger UI at `http://127.0.0.1:8000/docs`.
5. Stop with `Ctrl+C`, or `docker compose down`.

- The ports are published on `127.0.0.1` only, because the API has no authentication.
- Before the API answers, it indexes and hashes every split clip. Through a Windows bind mount this can take several minutes, so the health check allows a 15-minute start period and the demo starts once the API answers.
- `GAIT_API_PORT` and `GAIT_DEMO_PORT` in `.env` change the host ports.
- The split cache is shared with local runs: a CPU cache written by `configs/api/local.yaml` is reused by the container, and vice versa.
- In the demo sidebar, the Swagger UI link points to `http://api:8000`, which only resolves inside Docker; use `http://127.0.0.1:8000/docs` from the host.
- Other datasets: mount them in `docker-compose.yml` and point a settings file at the container path. The current API indexes the CASIA-B NM layout only.

## Limits

- CASIA-B NM evaluation only; BG/CL probes are not served.
- The in-memory gallery is per process and not persisted.
- No authentication: run on `127.0.0.1` or a trusted network only.
- CPU and GPU embeddings can differ slightly in floating point; Rank-1 from the API can differ from the GPU-reported value by a small amount.
- An uploaded copy of a dataset clip is embedded alone rather than in a batch, so its embedding can differ from the cached one in the last digits.
