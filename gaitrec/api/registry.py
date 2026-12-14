"""Registered people: stored skeletons, their sources and per-checkpoint embeddings under registry_dir."""

from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REGISTRY_FORMAT = 1
PERSON_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
PERSON_ID = re.compile(PERSON_ID_PATTERN)


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.lock = threading.RLock()
        self.persons: dict[str, dict] = {}
        self._vectors: dict[str, dict[str, np.ndarray]] = {}
        index = self.root / "index.json"
        if index.is_file():
            values = json.loads(index.read_text(encoding="utf-8"))
            if values.get("format") != REGISTRY_FORMAT:
                raise ValueError(f"Unsupported registry format in {index}: {values.get('format')}")
            self.persons = values["persons"]

    def clip_keys(self) -> list[str]:
        with self.lock:
            return [clip["key"] for person in self.persons.values() for clip in person["clips"]]

    def owner(self, clip_key: str) -> str:
        return clip_key.rsplit("/", 1)[0]

    def skeleton(self, clip_key: str) -> np.ndarray:
        return np.load(self.root / "skeletons" / f"{clip_key}.npy", allow_pickle=False)

    def summary(self, person_id: str) -> dict:
        person = self.persons[person_id]
        return {
            "person_id": person_id,
            "created_at": person["created_at"],
            "clips": [{"source": c["source"], "frames": c["frames"]} for c in person["clips"]],
        }

    def add(self, person_id: str, clips: list[tuple[str, np.ndarray]], vectors: dict[str, list[np.ndarray]]) -> dict:
        with self.lock:
            if person_id in self.persons:
                raise FileExistsError(f"Person already registered: {person_id}")
            folder = self.root / "skeletons" / person_id
            folder.mkdir(parents=True, exist_ok=True)
            entries = []
            for source, skeleton in clips:
                name = uuid.uuid4().hex[:12]
                key = f"{person_id}/{name}"
                np.save(folder / f"{name}.npy", skeleton, allow_pickle=False)
                entries.append({"key": key, "source": source, "frames": int(len(skeleton))})
            self.persons[person_id] = {
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "clips": entries,
            }
            self._save_index()
            for model_key, values in vectors.items():
                self._loaded(model_key).update({entry["key"]: vector for entry, vector in zip(entries, values)})
                self._save_vectors(model_key)
            return self.summary(person_id)

    def delete(self, person_id: str) -> None:
        with self.lock:
            if self.persons.pop(person_id, None) is None:
                raise KeyError(f"Unknown person: {person_id}")
            self._save_index()
            shutil.rmtree(self.root / "skeletons" / person_id, ignore_errors=True)
            folder = self.root / "embeddings"
            on_disk = {p.stem for p in folder.glob("*.npz") if not p.stem.endswith(".partial")}
            for model_key in sorted(on_disk | set(self._vectors)):
                stored = self._loaded(model_key)
                for key in [k for k in stored if self.owner(k) == person_id]:
                    del stored[key]
                self._save_vectors(model_key)

    def vectors(self, model_key: str) -> dict[str, np.ndarray]:
        with self.lock:
            current = set(self.clip_keys())
            return {k: v for k, v in self._loaded(model_key).items() if k in current}

    def store_vectors(self, model_key: str, values: dict[str, np.ndarray]) -> None:
        with self.lock:
            self._loaded(model_key).update(values)
            self._save_vectors(model_key)

    def _loaded(self, model_key: str) -> dict[str, np.ndarray]:
        if model_key not in self._vectors:
            self._vectors[model_key] = self._read_vectors(model_key)
        return self._vectors[model_key]

    def _vector_file(self, model_key: str) -> Path:
        return self.root / "embeddings" / f"{model_key}.npz"

    def _read_vectors(self, model_key: str) -> dict[str, np.ndarray]:
        path = self._vector_file(model_key)
        if not path.is_file():
            return {}
        with np.load(path, allow_pickle=False) as stored:
            return {str(k): v.astype(np.float32) for k, v in zip(stored["keys"], stored["vectors"])}

    def _save_vectors(self, model_key: str) -> None:
        stored = self._vectors.get(model_key, {})
        path = self._vector_file(model_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(stored)
        vectors = np.stack([stored[k] for k in keys]) if keys else np.zeros((0, 0), dtype=np.float32)
        temporary = path.with_name(path.stem + ".partial.npz")
        np.savez(temporary, keys=np.array(keys, dtype=str), vectors=vectors)
        temporary.replace(path)

    def _save_index(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "index.json"
        temporary = path.with_name("index.partial.json")
        temporary.write_text(
            json.dumps({"format": REGISTRY_FORMAT, "persons": self.persons}, indent=2, sort_keys=True), encoding="utf-8"
        )
        temporary.replace(path)
