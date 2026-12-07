"""Dataset index, per-model gallery embeddings, identification and Rank-1 for the API."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from gaitrec.gaitgraph2.constants import GALLERY_SEQUENCES, NM_VIEWS
from gaitrec.gaitgraph2.data import discover_nm, load_skeleton, subject_splits
from gaitrec.gaitgraph2.utils import sha256_file

from .settings import ModelSpec, Settings

CLIP_ID = re.compile(r"^(\d{3})/(nm-0[1-6])/(\d{3})$")
CACHE_FORMAT = 1


class NotReadyError(RuntimeError):
    pass


def clip_id(record: dict) -> str:
    return f"{record['subject']}/{record['sequence']}/{record['view']}"


def validate_skeleton(values: Any, max_frames: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 3 or array.shape[1] != 17 or array.shape[2] < 3:
        raise ValueError(f"Expected a skeleton shaped (T, 17, 3), got {array.shape}")
    if not 1 <= len(array) <= max_frames:
        raise ValueError(f"Expected 1 to {max_frames} frames, got {len(array)}")
    array = np.ascontiguousarray(array[:, :, :3])
    if not np.isfinite(array).all():
        raise ValueError("Skeleton contains NaN or Inf")
    return array


@dataclass
class ModelState:
    spec: ModelSpec
    status: str = "starting"
    error: str | None = None
    info: dict = field(default_factory=dict)
    worker: Any = None
    embeddings: np.ndarray | None = None
    embedded: int = 0
    cache_file: str | None = None
    evaluation: dict | None = None
    enrolled: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class GaitService:
    def __init__(self, settings: Settings, worker_factory: Callable | None = None):
        if worker_factory is None:
            from .worker import ModelWorker

            worker_factory = ModelWorker
        self.settings = settings
        self.worker_factory = worker_factory
        _, subjects = subject_splits(settings.split)
        self.records, coverage = discover_nm(
            settings.data_root, subjects, settings.known_missing_clips, return_coverage=True
        )
        self.missing_clips = list(coverage["missing_clips"])
        self.index = {clip_id(r): i for i, r in enumerate(self.records)}
        self.gallery = np.array([i for i, r in enumerate(self.records) if r["sequence"] in GALLERY_SEQUENCES])
        digest = hashlib.sha256()
        for record in self.records:
            digest.update(f"{record['relative']}:{sha256_file(record['path'])}\n".encode())
        self.data_sha256 = digest.hexdigest()
        self.states = {model_id: ModelState(spec) for model_id, spec in settings.models.items()}
        self._threads: list[threading.Thread] = []

    def start(self, wait: bool = False) -> None:
        for state in self.states.values():
            thread = threading.Thread(target=self._prepare, args=(state,), daemon=True)
            thread.start()
            self._threads.append(thread)
        if wait:
            for thread in self._threads:
                thread.join()

    def close(self) -> None:
        for state in self.states.values():
            if state.worker is not None:
                state.worker.close()

    def _cache_key(self, state: ModelState) -> str:
        spec = state.spec
        settings = {
            key: value
            for key, value in spec.worker_args().items()
            if key not in {"checkpoint", "config", "gaitgraph_repo", "assets_dir", "batch_size", "model_id"}
        }
        payload = {
            "format": CACHE_FORMAT,
            "model": settings,
            "info": state.info,
            "config_sha256": sha256_file(spec.config) if spec.config else None,
            "data_sha256": self.data_sha256,
            "clips": list(self.index),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def _prepare(self, state: ModelState) -> None:
        try:
            state.status = "loading model"
            state.worker = self.worker_factory(state.spec, self.settings.device, self.settings.torch_threads)
            state.info = state.worker.wait_ready()
            key = self._cache_key(state)
            path = self.settings.cache_dir / f"{state.spec.model_id}_{self.settings.split}_{key[:16]}.npz"
            state.cache_file = str(path)
            embeddings = self._read_cache(path, key)
            if embeddings is None:
                embeddings = self._embed_split(state)
                self._write_cache(path, key, embeddings)
            state.embeddings = embeddings
            state.embedded = len(embeddings)
            state.status = "ready"
        except Exception as exc:
            state.status = "error"
            state.error = f"{type(exc).__name__}: {exc}"

    def _embed_split(self, state: ModelState) -> np.ndarray:
        state.status = "embedding split"
        batch = state.spec.batch_size
        parts = []
        for start in range(0, len(self.records), batch):
            clips = [load_skeleton(r["path"]) for r in self.records[start : start + batch]]
            parts.append(state.worker.embed(clips))
            state.embedded = min(start + batch, len(self.records))
        embeddings = np.concatenate(parts).astype(np.float32)
        if len(embeddings) != len(self.records) or not np.isfinite(embeddings).all():
            raise ValueError("Invalid split embeddings")
        return embeddings

    def _read_cache(self, path: Path, key: str) -> np.ndarray | None:
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["key"]) != key or list(cached["clips"]) != list(self.index):
                return None
            return cached["embeddings"].astype(np.float32)

    def _write_cache(self, path: Path, key: str, embeddings: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".partial.npz")
        np.savez(temporary, key=np.array(key), clips=np.array(list(self.index)), embeddings=embeddings)
        temporary.replace(path)

    def state(self, model_id: str) -> ModelState:
        if model_id not in self.states:
            raise KeyError(f"Unknown model: {model_id}")
        return self.states[model_id]

    def ready(self, model_id: str) -> ModelState:
        state = self.state(model_id)
        if state.status != "ready":
            raise NotReadyError(f"{model_id} is not ready ({state.status})")
        return state

    def models(self) -> list[dict]:
        return [self.model(model_id) for model_id in self.states]

    def model(self, model_id: str) -> dict:
        s = self.state(model_id)
        return {
            "id": model_id,
            "approach": s.spec.approach,
            "status": s.status,
            "error": s.error,
            "embedded_clips": s.embedded,
            "split_clips": len(self.records),
            "info": s.info,
            "enrollments": len(s.enrolled),
        }

    def clips(self, role: str | None = None, subject: str | None = None, view: str | None = None) -> list[dict]:
        rows = []
        for record in self.records:
            is_gallery = record["sequence"] in GALLERY_SEQUENCES
            if role and role != ("gallery" if is_gallery else "probe"):
                continue
            if (subject and record["subject"] != subject) or (view and record["view"] != view):
                continue
            rows.append(
                {
                    "clip_id": clip_id(record),
                    "subject": record["subject"],
                    "sequence": record["sequence"],
                    "view": record["view"],
                    "role": "gallery" if is_gallery else "probe",
                }
            )
        return rows

    def record(self, identifier: str) -> dict:
        if not CLIP_ID.match(identifier or "") or identifier not in self.index:
            raise KeyError(f"Unknown clip in the {self.settings.split} split: {identifier}")
        return self.records[self.index[identifier]]

    def skeleton(self, identifier: str) -> np.ndarray:
        return load_skeleton(self.record(identifier)["path"])

    def embed(self, model_id: str, identifier: str | None = None, skeleton: Any = None) -> np.ndarray:
        if (identifier is None) == (skeleton is None):
            raise ValueError("Give exactly one of clip_id or skeleton")
        if identifier is not None:
            state = self.ready(model_id)
            return state.embeddings[self.index[clip_id(self.record(identifier))]]
        state = self.state(model_id)
        if state.worker is None or not state.info:
            raise NotReadyError(f"{model_id} is not loaded ({state.status})")
        return state.worker.embed([validate_skeleton(skeleton, self.settings.max_frames)])[0]

    @staticmethod
    def _enrollment(model_id: str, enrollment_id: str, entry: dict) -> dict:
        return {
            "id": enrollment_id,
            "model": model_id,
            "label": entry["label"],
            "frames": entry["frames"],
            "created_at": entry["created_at"],
        }

    def enroll(self, model_id: str, label: str, skeleton: Any) -> dict:
        state = self.ready(model_id)
        vector = self.embed(model_id, skeleton=skeleton)
        enrollment_id = uuid.uuid4().hex[:12]
        entry = {
            "label": label,
            "vector": vector,
            "frames": int(np.asarray(skeleton).shape[0]),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with state.lock:
            state.enrolled[enrollment_id] = entry
        return self._enrollment(model_id, enrollment_id, entry)

    def enrollments(self, model_id: str) -> list[dict]:
        state = self.state(model_id)
        with state.lock:
            items = list(state.enrolled.items())
        return [self._enrollment(model_id, key, entry) for key, entry in items]

    def enrollment(self, model_id: str, enrollment_id: str) -> dict:
        state = self.state(model_id)
        with state.lock:
            if enrollment_id not in state.enrolled:
                raise KeyError(f"Unknown enrollment: {enrollment_id}")
            return self._enrollment(model_id, enrollment_id, state.enrolled[enrollment_id])

    def delete_enrollment(self, model_id: str, enrollment_id: str) -> None:
        state = self.state(model_id)
        with state.lock:
            if state.enrolled.pop(enrollment_id, None) is None:
                raise KeyError(f"Unknown enrollment: {enrollment_id}")

    def identify(
        self,
        model_id: str,
        identifier: str | None = None,
        skeleton: Any = None,
        top_k: int = 5,
        exclude_same_view: bool | None = None,
        gallery_view: str | None = None,
    ) -> dict:
        state = self.ready(model_id)
        if gallery_view is not None and gallery_view not in NM_VIEWS:
            raise ValueError(f"gallery_view must be one of {NM_VIEWS}")
        probe = self.record(identifier) if identifier is not None else None
        vector = self.embed(model_id, identifier, skeleton)
        if exclude_same_view is None:
            exclude_same_view = probe is not None
        if exclude_same_view and probe is None:
            raise ValueError("exclude_same_view needs a dataset probe with a known view")
        candidates = [
            i
            for i in self.gallery
            if (gallery_view is None or self.records[i]["view"] == gallery_view)
            and not (exclude_same_view and self.records[i]["view"] == probe["view"])
            and not (probe is not None and self.records[i] is probe)
        ]
        entries = [
            {
                "subject": self.records[i]["subject"],
                "clip_id": clip_id(self.records[i]),
                "view": self.records[i]["view"],
                "enrollment_id": None,
            }
            for i in candidates
        ]
        vectors = [state.embeddings[candidates]] if candidates else []
        with state.lock:
            enrolled = list(state.enrolled.items()) if gallery_view is None else []
        entries += [{"subject": e["label"], "clip_id": None, "view": None, "enrollment_id": key} for key, e in enrolled]
        vectors += [np.stack([e["vector"] for _, e in enrolled])] if enrolled else []
        if not entries:
            raise ValueError("The gallery is empty for these filters")
        matrix = np.concatenate(vectors).astype(np.float64)
        distances = np.linalg.norm(matrix - vector.astype(np.float64), axis=1)
        order = np.argsort(distances, kind="stable")[:top_k]
        matches = [{"rank": rank + 1, **entries[i], "distance": float(distances[i])} for rank, i in enumerate(order)]
        result = {
            "model": model_id,
            "split": self.settings.split,
            "predicted_subject": matches[0]["subject"],
            "matches": matches,
            "gallery_size": len(entries),
            "filters": {"exclude_same_view": exclude_same_view, "gallery_view": gallery_view},
        }
        if probe is not None:
            result["probe"] = {
                "clip_id": identifier,
                "subject": probe["subject"],
                "view": probe["view"],
                "sequence": probe["sequence"],
            }
            result["correct"] = matches[0]["subject"] == probe["subject"]
        else:
            result["probe"] = {"source": "upload", "frames": int(np.asarray(skeleton).shape[0])}
        return result

    def evaluate(self, model_id: str) -> dict:
        from gaitrec.gaitgraph2.evaluate import rank1_nm

        state = self.ready(model_id)
        if state.evaluation is None:
            result = rank1_nm(state.embeddings, self.records)
            state.evaluation = {
                "model": model_id,
                "split": self.settings.split,
                "protocol": "NM-01..04 gallery, NM-05..06 probes, same-view pairs excluded, mean over probe views",
                "nm_rank1_percent": result["mean"],
                "by_probe_view": {view: float(v) for view, v in zip(NM_VIEWS, result["by_probe"])},
                "gallery_clips": int(len(self.gallery)),
                "probe_clips": int(len(self.records) - len(self.gallery)),
                "identities": len({r["subject"] for r in self.records}),
                "missing_clips": self.missing_clips,
            }
        return state.evaluation
