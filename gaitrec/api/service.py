"""Model workers, skeleton files from data_root, the person registry and registry queries."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from gaitrec.gaitgraph2.data import load_skeleton
from gaitrec.gaitgraph2.utils import sha256_file

from .registry import PERSON_ID, Registry
from .settings import ModelSpec, Settings

SKELETON_SUFFIXES = (".pkl", ".npy", ".json")


class NotReadyError(RuntimeError):
    pass


class EmptyRegistryError(RuntimeError):
    pass


class ModelOutputError(RuntimeError):
    pass


def validate_skeleton(values: Any, max_frames: int) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a numeric skeleton shaped (T, 17, 3): {exc}") from exc
    if array.ndim != 3 or array.shape[1] != 17 or array.shape[2] < 3:
        raise ValueError(f"Expected a skeleton shaped (T, 17, 3), got {array.shape}")
    if not 1 <= len(array) <= max_frames:
        raise ValueError(f"Expected 1 to {max_frames} frames, got {len(array)}")
    array = np.ascontiguousarray(array[:, :, :3])
    if not np.isfinite(array).all():
        raise ValueError("Skeleton contains NaN or Inf")
    return array


def embedding_key(spec: ModelSpec, info: dict) -> str:
    settings = {k: v for k, v in info.items() if k != "device"}
    settings["config_sha256"] = sha256_file(spec.config) if spec.config else None
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
    return f"{spec.model_id}_{digest[:16]}"


@dataclass
class ModelState:
    spec: ModelSpec
    status: str = "starting"
    error: str | None = None
    info: dict = field(default_factory=dict)
    worker: Any = None
    key: str | None = None


class GaitService:
    def __init__(self, settings: Settings, worker_factory: Callable | None = None):
        if worker_factory is None:
            from .worker import ModelWorker

            worker_factory = ModelWorker
        if not settings.data_root.is_dir():
            raise ValueError(f"data_root is not a folder: {settings.data_root}")
        if settings.registry_dir.resolve().is_relative_to(settings.data_root.resolve()):
            raise ValueError("registry_dir must be outside data_root")
        self.settings = settings
        self.worker_factory = worker_factory
        self.registry = Registry(settings.registry_dir)
        self.states = {model_id: ModelState(spec) for model_id, spec in settings.models.items()}
        self._threads: list[threading.Thread] = []
        self._listing: list[str] | None = None
        self._listing_lock = threading.Lock()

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

    def _prepare(self, state: ModelState) -> None:
        try:
            state.status = "loading model"
            state.worker = self.worker_factory(state.spec, self.settings.device, self.settings.torch_threads)
            state.info = state.worker.wait_ready()
            state.key = embedding_key(state.spec, state.info)
            state.status = "embedding registry"
            with self.registry.lock:
                stored = self.registry.vectors(state.key)
                missing = [k for k in self.registry.clip_keys() if k not in stored]
            batch = state.spec.batch_size
            for start in range(0, len(missing), batch):
                with self.registry.lock:
                    current = set(self.registry.clip_keys())
                    keys = [k for k in missing[start : start + batch] if k in current]
                    skeletons = [self.registry.skeleton(k) for k in keys]
                if keys:
                    self.registry.store_vectors(state.key, dict(zip(keys, self._embed(state, skeletons))))
            state.status = "ready"
        except Exception as exc:
            state.status = "error"
            state.error = f"{type(exc).__name__}: {exc}"

    def _embed(self, state: ModelState, skeletons: list[np.ndarray]) -> np.ndarray:
        vectors = np.asarray(state.worker.embed(skeletons), dtype=np.float32)
        dim = state.info.get("embedding_dim")
        if (
            vectors.ndim != 2
            or len(vectors) != len(skeletons)
            or (dim is not None and vectors.shape[1] != dim)
            or not np.isfinite(vectors).all()
        ):
            raise ModelOutputError(
                f"{state.spec.model_id} returned embeddings shaped {vectors.shape} for {len(skeletons)} clips"
            )
        return vectors

    def state(self, model_id: str) -> ModelState:
        if model_id not in self.states:
            raise KeyError(f"Unknown model: {model_id}")
        return self.states[model_id]

    def ready(self, model_id: str) -> ModelState:
        state = self.state(model_id)
        if state.status != "ready":
            raise NotReadyError(f"{model_id} is not ready ({state.status})")
        return state

    def health(self) -> dict:
        with self.registry.lock:
            persons = len(self.registry.persons)
            clips = len(self.registry.clip_keys())
        statuses = {s.status for s in self.states.values()}
        overall = "ready" if statuses == {"ready"} else "error" if "error" in statuses else "starting"
        return {
            "status": overall,
            "models": {
                model_id: {"approach": s.spec.approach, "status": s.status, "error": s.error, "info": s.info}
                for model_id, s in self.states.items()
            },
            "registry": {"persons": persons, "clips": clips},
        }

    def resolve_file(self, relative: str) -> Path:
        root = self.settings.data_root.resolve()
        path = (root / relative).resolve()
        if (
            not relative
            or Path(relative).is_absolute()
            or not path.is_relative_to(root)
            or path.suffix not in SKELETON_SUFFIXES
            or not path.is_file()
        ):
            raise KeyError(f"Unknown skeleton file: {relative}")
        return path

    def _scan_files(self) -> list[str]:
        root = self.settings.data_root.resolve()
        names = []
        for folder, _, entries in os.walk(root):
            base = Path(folder)
            for name in entries:
                if not name.endswith(SKELETON_SUFFIXES):
                    continue
                path = base / name
                if path.is_symlink() and not (path.resolve().is_relative_to(root) and path.resolve().is_file()):
                    continue
                names.append(path.relative_to(root).as_posix())
        return sorted(names)

    def refresh_files(self) -> None:
        with self._listing_lock:
            self._listing = self._scan_files()

    def files(self, prefix: str = "", offset: int = 0, limit: int = 500) -> dict:
        with self._listing_lock:
            if self._listing is None:
                self._listing = self._scan_files()
            listing = self._listing
        names = [n for n in listing if n.startswith(prefix)] if prefix else listing
        return {"files": names[offset : offset + limit], "offset": offset, "total": len(names)}

    def load_file(self, relative: str) -> np.ndarray:
        path = self.resolve_file(relative)
        if path.stat().st_size > self.settings.max_file_mb * 1024 * 1024:
            raise ValueError(f"File is larger than {self.settings.max_file_mb:g} MB: {relative}")
        try:
            if path.suffix == ".pkl":
                values = load_skeleton(path)
            elif path.suffix == ".npy":
                values = np.load(path, allow_pickle=False)
            else:
                values = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Cannot read skeleton file {relative}: {type(exc).__name__}: {exc}") from exc
        return validate_skeleton(values, self.settings.max_frames)

    def _probe(self, file: str | None, skeleton: Any) -> tuple[np.ndarray, str]:
        if (file is None) == (skeleton is None):
            raise ValueError("Give exactly one of file or skeleton")
        if file is not None:
            return self.load_file(file), file
        return validate_skeleton(skeleton, self.settings.max_frames), "upload"

    def register(self, person_id: str, files: list[str] | None = None, skeletons: list | None = None) -> dict:
        if not PERSON_ID.match(person_id or ""):
            raise ValueError("person_id must be 1-64 letters, digits, '-' or '_'")
        if (files is None) == (skeletons is None) or not (files or skeletons):
            raise ValueError("Give a non-empty list of files or skeletons")
        clips = [self._probe(f, None) for f in files] if files else [self._probe(None, s) for s in skeletons]
        for model_id in self.states:
            self.ready(model_id)
        if person_id in self.registry.persons:
            raise FileExistsError(f"Person already registered: {person_id}")
        vectors = {s.key: list(self._embed(s, [array for array, _ in clips])) for s in self.states.values()}
        return self.registry.add(person_id, [(source, array) for array, source in clips], vectors)

    def persons(self) -> list[dict]:
        with self.registry.lock:
            return [self.registry.summary(p) for p in sorted(self.registry.persons)]

    def registered_clip(self, person_id: str, clip_id: str) -> dict:
        with self.registry.lock:
            person = self.registry.persons.get(person_id)
            clip = next((c for c in (person or {}).get("clips", []) if c["key"] == f"{person_id}/{clip_id}"), None)
            if clip is None:
                raise KeyError(f"Unknown clip {clip_id} of person {person_id}")
            array = self.registry.skeleton(clip["key"])
        return {"person_id": person_id, "clip_id": clip_id, "source": clip["source"], "skeleton": array}

    def delete_person(self, person_id: str) -> None:
        self.registry.delete(person_id)

    def query(self, model_id: str, file: str | None = None, skeleton: Any = None, top_k: int = 5) -> dict:
        state = self.ready(model_id)
        array, source = self._probe(file, skeleton)
        with self.registry.lock:
            stored = self.registry.vectors(state.key)
            sources = {
                clip["key"]: clip["source"] for person in self.registry.persons.values() for clip in person["clips"]
            }
        if not stored:
            raise EmptyRegistryError("The registry is empty; register people first")
        vector = self._embed(state, [array])[0].astype(np.float64)
        keys = list(stored)
        distances = np.linalg.norm(np.stack([stored[k] for k in keys]).astype(np.float64) - vector, axis=1)
        best: dict[str, tuple[float, str]] = {}
        for key, distance in zip(keys, distances):
            person = self.registry.owner(key)
            if person not in best or distance < best[person][0]:
                best[person] = (float(distance), key)
        ranked = sorted(best.items(), key=lambda item: (item[1][0], item[0]))[:top_k]
        matches = [
            {
                "rank": rank,
                "person_id": person,
                "distance": distance,
                "closest_clip": sources[key],
                "clip_id": self.registry.clip_id(key),
            }
            for rank, (person, (distance, key)) in enumerate(ranked, start=1)
        ]
        return {
            "model": model_id,
            "probe": {"source": source, "frames": int(len(array))},
            "predicted_person": matches[0]["person_id"],
            "matches": matches,
            "registered_persons": len(best),
            "registered_clips": len(keys),
        }
