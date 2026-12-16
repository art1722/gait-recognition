# Gait recognition API

A FastAPI service that registers people from skeleton sequences and identifies new walkers among them, with either approach.

## What the API does

1. **Register** a person with one or more skeleton sequences.
2. **Query** with a new sequence. The API returns the registered people ranked by distance.

Each approach maps a skeleton sequence `(T, 17, 3)` (HRNet COCO-17 x, y, confidence) to an embedding:

| Model id | Approach | Embedding | Preparation |
|---|---|---|---|
| `gaitgraph1` | GaitGraph-1, ResGCN-N39-R8 | 128-D, mean of forward and time-reversed passes | Reflection pad, centre 60-frame crop, joint stream |
| `gaitgraph2` | GaitGraph2 transfer, ResGCN-N51-R4 | 384-D, three TTA passes concatenated, L2-normalised | COCO-17 → OUMVLP-18, NormalizeEmpty, mirror pad, centre crop, joint/velocity/bone streams |

Each backend calls the same functions as its evaluation code (`gaitrec.gaitgraph1.inference.embed_batch`, `gaitrec.gaitgraph2.features.prepare_clip` / `embed_batch`).

A person's distance is the Euclidean distance from the query embedding to that person's **closest** registered clip.
The predicted person is the one with the smallest distance. Distances compare people within one model only; they are not probabilities.

## Design

```
Client ──HTTP──▶ FastAPI app (gaitrec.api.app)
                    │  skeleton files from data_root, person registry, queries
                    ├──pipe──▶ worker process: GaitGraph-1 model
                    └──pipe──▶ worker process: GaitGraph2 model
```

- **One process per model.** Both official repositories define a top-level `models` package, so each model runs in its own worker process.
- **One registry for both models.** Registering stores the skeletons and embeds them with every model, so either model can answer a query. Registration needs every model to be ready; if any embedding fails, nothing is saved.
- **Saved on disk** in `registry_dir`:

  | Path | Content |
  |---|---|
  | `index.json` | People, the source of each clip and its frame count |
  | `skeletons/<person_id>/*.npy` | The registered skeletons |
  | `embeddings/<model>_<settings hash>.npz` | Embeddings per model; the hash covers the checkpoint, the GaitGraph-1 config, sequence length, TTA, normalisation, precision and preprocessing version |

  `index.json` is written last and is the record of who is registered. A registration or deletion that fails while writing leaves the registry as it was.
  A new `registry_dir` starts with an empty `index.json`. If stored skeletons or embeddings exist without `index.json`, or `index.json` cannot be read or is not valid (a person without clips or registration time, a clip without its source or frame count, or a clip whose skeleton file is missing), the API refuses to start and changes no files; restore `index.json`, or move the folder away to start a new registry. Restoring an older `index.json` removes the people registered after it at the next start.
  Deleting a person removes their skeletons and their embeddings from every file in `embeddings/`, including files of earlier model settings. Files that `index.json` does not reference, such as those left by a failed or interrupted registration, are removed after the failure or at the next start.
  On restart the registry is reloaded. If any of those settings changes, the stored skeletons are embedded again.
  Run one API process per `registry_dir`. To keep an experiment apart from everyday registrations, start the API with a settings file that points `registry_dir` to another folder.
- **Inputs.** A file path relative to `data_root` (`.pkl` HRNet arrays, `.npy` or `.json`), or a JSON array in the request.
  - Paths that leave `data_root`, including through symbolic links, are rejected, and files above `max_file_mb` are refused.
  - `.pkl` files are unpickled, so only place trusted files in `data_root`. Requests cannot upload files; uploaded skeletons are JSON arrays.
  - `registry_dir` must be outside `data_root`.

## Endpoints

All paths start with `/api/v1`. Interactive documentation: `http://127.0.0.1:8000/docs` (Swagger UI).

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | `status` (`ready` when every model is ready, otherwise `starting` or `error`), each model's details, registry size |
| GET | `/files?prefix=&offset=&limit=&refresh=` | Skeleton files under `data_root`, sorted, one page at a time (`limit` up to 5,000); `refresh=true` scans the folder again |
| GET | `/files/{path}` | One file's skeleton `(T, 17, 3)` |
| POST | `/registry/persons` | Register a person (201) |
| GET | `/registry/persons` | Registered people and their clips (`clip_id`, source, frames) |
| GET | `/registry/persons/{person_id}/clips/{clip_id}` | One registered clip's stored skeleton |
| DELETE | `/registry/persons/{person_id}` | Remove a person (204) |
| POST | `/query` | Rank registered people for one sequence; each match names its closest registered clip (`closest_clip` source and `clip_id`) |

Status codes: 404 unknown model, file or person; 409 model not ready, empty registry or person already registered; 422 invalid input; 500 a model returned embeddings of the wrong count, size or with non-finite values (nothing is saved).
`/health` always answers 200 while the process runs; read its `status` field for readiness. Long registrations do not delay it.

**Register** (`person_id`: 1–64 letters, digits, `-` or `_`; 1–50 clips; give `files` or `skeletons`, not both):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/registry/persons \
  -H "Content-Type: application/json" \
  -d '{"person_id": "075", "files": ["075/nm-01/090/090.pkl"]}'
```

**Query** (`model`: `gaitgraph1` or `gaitgraph2`; give `file` or `skeleton`; `top_k` 1–50):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"model": "gaitgraph2", "file": "075/nm-05/180/180.pkl", "top_k": 3}'
```

Response:

```json
{
  "model": "gaitgraph2",
  "probe": {"source": "075/nm-05/180/180.pkl", "frames": 72},
  "predicted_person": "075",
  "matches": [
    {"rank": 1, "person_id": "075", "distance": 0.41, "closest_clip": "075/nm-01/090/090.pkl", "clip_id": "3f9c1a0b7d2e"}
  ],
  "registered_persons": 10,
  "registered_clips": 10
}
```

The values above show the format only.

## Streamlit client

`apps/api_demo/app.py` is a browser client for the API. It runs next to the API and only calls its endpoints.

```bash
python -m streamlit run apps/api_demo/app.py --theme.base light --client.toolbarMode viewer
```

Open `http://127.0.0.1:8501`. `GAIT_API_URL` sets the API address (default `http://127.0.0.1:8000`).

| Area | What it shows |
|---|---|
| Sidebar | API status, each model's status, embedding size, precision, device, checkpoint epoch and hash; registry size; Swagger link; skeleton player settings (black background, left/right limb colours, loop, follow the walker) |
| Registry tab | Register a person from files in `data_root` or uploaded `.npy`/`.json` skeletons; register a group of CASIA-B subjects with one clip each; list, inspect and delete registered people |
| Query tab | Pick a skeleton and the models, then compare the ranked people side by side, with the closest registered clip of each model |

- Files in the CASIA-B layout (`075/nm-01/090/090.pkl`) are picked by subject, sequence and view; other folders are searched by name. A subject is typed in a number box or picked from the list beside it, and defaults to 075, the first test subject.
- Group registration defaults to subjects 075–084 (`nm-01`, view 090); the last subject moves with the first. It lists each person as ready, already registered, registered with a different clip (skipped) or missing, before registering.
- For CASIA-B files, the true subject is read from the path. A match is marked correct or incorrect only when that subject was registered when the query ran. A query that is itself a registered clip is flagged as a self-match.
- The person ID follows the chosen subject until it is typed over. Deleting needs a new confirmation for each person.
- Every uploaded file is registered under the one person ID, and the files are listed before registering. After a successful registration the upload box and the person ID are cleared; after a failed one they are kept for a retry.
- Distances rank people within one model; they are not comparable between models.
- Skeletons play at 25 fps, with left and right limbs in different colours or, with that setting off, in one colour. Zoom with the mouse wheel or the −/+ buttons, drag to move, and Reset to fit. With "Follow the walker", the view stays centred on the person.
- In a drop-down, typed text only filters the options: press Enter or click an option to choose it.

## Settings

`configs/api/local.yaml` (paths relative to the repository root):

| Key | Meaning |
|---|---|
| `data_root` | Folder of skeleton files that can be registered or queried by path |
| `registry_dir` | Where the registry is saved (default `registry/`, git-ignored) |
| `device` | `auto`, `cpu` or `cuda` |
| `torch_threads`, `max_frames`, `max_file_mb` | CPU threads per worker; longest accepted sequence (default 2,000 frames); largest file read from `data_root` (default 64 MB) |
| `models` | One entry per model: checkpoint, and the GaitGraph-1 config or the GaitGraph2 assets folder |

## Running locally

1. In the Python 3.13 virtual environment (README, Setup), install the API extras: `python -m pip install -r requirements-api.txt`.
2. Put the trained checkpoints in `checkpoints/` (git-ignored). The reported models are in the `api-checkpoints-v1` release: unzip `gait-api-checkpoints-v1.zip` in the repository root. Their SHA-256 hashes start with `6a7e1f88` (GaitGraph-1) and `052b3a9b` (GaitGraph2). To use another run instead:
   - GaitGraph2: the file named in `<run_dir>/alphapose/results/selected_checkpoint.json` → `checkpoints/gaitgraph2/model.pt`
   - GaitGraph-1: `<run_dir>/gaitgraph_final.pth` of the batch-32 final run → `checkpoints/gaitgraph1/model.pth`
3. Stage the official sources: `external/GaitGraph` (GaitGraph-1) and `external/gaitgraph2_v0.1/source_v0.1.zip` (GaitGraph2).
4. Edit `data_root` in `configs/api/local.yaml` if the skeleton folder is elsewhere.
5. Start the API: `python -m gaitrec.api --config configs/api/local.yaml`
   - If port 8000 is taken (for example by Splunk Web, whose default port is 8000), add `--port 8010` and start the client with `GAIT_API_URL=http://127.0.0.1:8010`.
6. Check `GET /api/v1/health`: `status` should be `ready`.

## Running in Docker

One image (`Dockerfile`, Python 3.13, CPU-only PyTorch) runs both the API and the Streamlit client; `docker-compose.yml` starts them together.

| Container | Host address | Command |
|---|---|---|
| `api` | `http://127.0.0.1:8000` | `python -m gaitrec.api --config configs/api/docker.yaml --host 0.0.0.0` |
| `demo` | `http://127.0.0.1:8501` | Streamlit, calling the API at `http://api:8000`; starts once the API is ready |

The image holds code and dependencies only. Data, checkpoints, official sources and the registry are mounted from the host:

| Host folder | Container path | Mode |
|---|---|---|
| `GAIT_DATA_DIR` (default `../data/CASIA-B_HRNet`) | `/data/CASIA-B_HRNet` | read-only |
| `checkpoints/` | `/app/checkpoints` | read-only |
| `external/` | `/app/external` | read-write: GaitGraph2 extracts `source_v0.1.zip` here on first use |
| `registry/` | `/app/registry` | read-write: the saved registry |

`configs/api/docker.yaml` is `configs/api/local.yaml` with the container data path and `device: cpu`.

1. Prepare `checkpoints/` and `external/` as in Running locally, steps 2–3.
2. To use another folder of skeletons, create `.env` next to `docker-compose.yml` with `GAIT_DATA_DIR=<folder>`.
3. From the repository root: `docker compose up --build`
4. Open the client at `http://127.0.0.1:8501` and Swagger UI at `http://127.0.0.1:8000/docs`.
5. Stop with `Ctrl+C`, or `docker compose down`. The registry stays in `registry/`.

- The container is marked healthy only when `/health` reports `"status": "ready"`.
- Ports are published on `127.0.0.1` only, because the API has no authentication. See Use from another computer to change this.
- `GAIT_API_PORT` and `GAIT_DEMO_PORT` in `.env` change the host ports; the client's Swagger link follows `GAIT_API_PORT`.
- A registry written by a local run is reused by the container, and the reverse. Do not run both against the same `registry/` at the same time.

## Use from another computer

By default only the computer running the API can open the API and the client. To let other computers on the same network use them:

| Run | Change |
|---|---|
| Locally | Start the API with `--host 0.0.0.0` (only needed for Swagger UI from other computers) and Streamlit with `--server.address 0.0.0.0`. Before starting Streamlit, set `GAIT_API_PUBLIC_URL=http://<this computer's IP>:8000` so its Swagger link works for visitors |
| Docker | In `.env`: `GAIT_BIND_ADDRESS=0.0.0.0` and `GAIT_API_PUBLIC_URL=http://<this computer's IP>:8000`, then `docker compose up -d` |

- Other computers then open `http://<this computer's IP>:8501`.
- On Windows, allow the ports through the firewall once, in an administrator PowerShell: `New-NetFirewallRule -DisplayName "Gait demo" -Direction Inbound -Protocol TCP -LocalPort 8000,8501 -Action Allow`.
- The API has no authentication: anyone who can reach it can register, inspect and delete people. Use it on a trusted network only, and switch back to the default when finished.

## Registry scenario

`scripts/registry_scenario.py` checks a running API end to end over HTTP, locally or in Docker. It registers CASIA-B subjects 075–084 with one clip each (`nm-01`, view 090), queries every ready model with their `nm-05` and `nm-06` clips from all 11 views (220 queries per model), and reports rank-1 accuracy overall, for the registered view, across views, per sequence and per view, with a confusion matrix and HTTP latency.

```powershell
python scripts/registry_scenario.py --api-url http://127.0.0.1:8000
```

- The registry may be empty or already hold some of these people with the same clip; missing people are registered. Anyone else stops the run before any change.
- Output goes to `results/registry_scenario/<UTC time>/` (git-ignored): `summary.md`, `summary.json`, `queries.csv` (one row per query) and `confusion_<model>.csv`.
- `--subjects`, `--gallery-sequence`, `--gallery-view`, `--probe-sequences` (for example `bg-01 bg-02 cl-01 cl-02`), `--views` and `--models` change the scenario.
- With one registered clip per person, the accuracy is not comparable to the CASIA-B cross-view protocol, which uses four gallery sequences per view.

## Limits

- Input is skeleton sequences only; the API does not run a pose estimator on video.
- Closed-set: every query returns the nearest registered person, even if the walker was never registered.
- No authentication: run on `127.0.0.1` or a trusted network only.
- `max_file_mb` limits files read from `data_root`. Request bodies are not limited; JSON skeletons are checked against `max_frames` after they are received.
- `data_root` is scanned once when the API starts and kept in memory. Files added later appear after `refresh=true` or the client's Refresh button.
- CPU and GPU embeddings can differ slightly in floating point.
- On CPU the workers flush denormal floats to zero, which roughly halves GaitGraph-1's embedding time without changing its embeddings.
