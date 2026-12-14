"""Registered people under registry_dir; index.json is written last, so a failed write changes nothing."""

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
            written: list[Path] = []
            try:
                folder.mkdir(parents=True, exist_ok=True)
                entries = []
                for source, skeleton in clips:
                    name = uuid.uuid4().hex[:12]
                    path = folder / f"{name}.npy"
                    written.append(path)
                    np.save(path, skeleton, allow_pickle=False)
                    entries.append({"key": f"{person_id}/{name}", "source": source, "frames": int(len(skeleton))})
                staged = {}
                for model_key, values in vectors.items():
                    merged = {**self._loaded(model_key), **{e["key"]: v for e, v in zip(entries, values)}}
                    self._save_vectors(model_key, merged)
                    staged[model_key] = merged
                created = datetime.now(timezone.utc).isoformat(timespec="seconds")
                persons = {**self.persons, person_id: {"created_at": created, "clips": entries}}
                self._save_index(persons)
            except BaseException:
                for path in written:
                    path.unlink(missing_ok=True)
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
                raise
            self.persons = persons
            self._vectors.update(staged)
            return self.summary(person_id)

    def delete(self, person_id: str) -> None:
        with self.lock:
            if person_id not in self.persons:
                raise KeyError(f"Unknown person: {person_id}")
            persons = {k: v for k, v in self.persons.items() if k != person_id}
            self._save_index(persons)
            self.persons = persons
            for model_key in list(self._vectors):
                self._vectors[model_key] = {
                    k: v for k, v in self._vectors[model_key].items() if self.owner(k) != person_id
                }
            try:
                shutil.rmtree(self.root / "skeletons" / person_id, ignore_errors=True)
                for model_key, stored in self._vectors.items():
                    self._save_vectors(model_key, stored)
            except OSError:
                pass

    def vectors(self, model_key: str) -> dict[str, np.ndarray]:
        with self.lock:
            current = set(self.clip_keys())
            return {k: v for k, v in self._loaded(model_key).items() if k in current}

    def store_vectors(self, model_key: str, values: dict[str, np.ndarray]) -> None:
        with self.lock:
            merged = {**self._loaded(model_key), **values}
            self._save_vectors(model_key, merged)
            self._vectors[model_key] = merged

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

    def _save_vectors(self, model_key: str, stored: dict[str, np.ndarray]) -> None:
        path = self._vector_file(model_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(stored)
        vectors = np.stack([stored[k] for k in keys]) if keys else np.zeros((0, 0), dtype=np.float32)
        temporary = path.with_name(path.stem + ".partial.npz")
        np.savez(temporary, keys=np.array(keys, dtype=str), vectors=vectors)
        temporary.replace(path)

    def _save_index(self, persons: dict[str, dict]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "index.json"
        temporary = path.with_name("index.partial.json")
        temporary.write_text(
            json.dumps({"format": REGISTRY_FORMAT, "persons": persons}, indent=2, sort_keys=True), encoding="utf-8"
        )
        temporary.replace(path)
