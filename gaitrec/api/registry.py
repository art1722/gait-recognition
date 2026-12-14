"""Registered people under registry_dir; index.json is written last, so a failed write changes nothing."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REGISTRY_FORMAT = 1
PERSON_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
PERSON_ID = re.compile(PERSON_ID_PATTERN)
CLIP_ID_PATTERN = r"^[0-9a-f]{12}$"
log = logging.getLogger(__name__)


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.lock = threading.RLock()
        self.persons: dict[str, dict] = {}
        self._vectors: dict[str, dict[str, np.ndarray]] = {}
        index = self.root / "index.json"
        if index.is_file():
            try:
                values = json.loads(index.read_text(encoding="utf-8"))
                persons = values["persons"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"{index} cannot be read ({type(exc).__name__}: {exc}). Restore or fix it; no files were changed."
                ) from exc
            if values.get("format") != REGISTRY_FORMAT:
                raise ValueError(f"Unsupported registry format in {index}: {values.get('format')}")
            problem = self._index_problem(persons)
            if problem:
                raise ValueError(f"{index} is not valid: {problem}. Restore or fix it; no files were changed.")
            self.persons = persons
        elif any(p.is_file() for folder in ("skeletons", "embeddings") for p in (self.root / folder).rglob("*")):
            raise ValueError(
                f"{self.root} holds stored skeletons or embeddings but no index.json. Restore index.json, "
                "or move the folder away to start a new registry; no files were changed."
            )
        else:
            self._save_index({})
        try:
            self._prune()
        except Exception:
            log.warning("Registry cleanup failed in %s", self.root, exc_info=True)

    def _index_problem(self, persons) -> str | None:
        if not isinstance(persons, dict):
            return "persons is not a mapping"
        for person_id, person in persons.items():
            clips = person.get("clips") if isinstance(person, dict) else None
            if not PERSON_ID.match(str(person_id)) or not isinstance(clips, list) or not clips:
                return f"person {person_id!r} has no clips"
            if not isinstance(person.get("created_at"), str) or not person["created_at"]:
                return f"person {person_id!r} has no registration time"
            for clip in clips:
                key = clip.get("key") if isinstance(clip, dict) else None
                if (
                    not isinstance(key, str)
                    or "/" not in key
                    or self.owner(key) != person_id
                    or not re.match(CLIP_ID_PATTERN, self.clip_id(key))
                ):
                    return f"person {person_id!r} has an invalid clip entry"
                source, frames = clip.get("source"), clip.get("frames")
                if not isinstance(source, str) or not source:
                    return f"clip {key} has no source"
                if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1:
                    return f"clip {key} has no valid frame count"
                if not (self.root / "skeletons" / f"{key}.npy").is_file():
                    return f"the skeleton of clip {key} is missing"
        return None

    def clip_keys(self) -> list[str]:
        with self.lock:
            return [clip["key"] for person in self.persons.values() for clip in person["clips"]]

    def owner(self, clip_key: str) -> str:
        return clip_key.rsplit("/", 1)[0]

    def clip_id(self, clip_key: str) -> str:
        return clip_key.rsplit("/", 1)[1]

    def skeleton(self, clip_key: str) -> np.ndarray:
        return np.load(self.root / "skeletons" / f"{clip_key}.npy", allow_pickle=False)

    def summary(self, person_id: str) -> dict:
        person = self.persons[person_id]
        return {
            "person_id": person_id,
            "created_at": person["created_at"],
            "clips": [
                {"clip_id": self.clip_id(c["key"]), "source": c["source"], "frames": c["frames"]}
                for c in person["clips"]
            ],
        }

    def add(self, person_id: str, clips: list[tuple[str, np.ndarray]], vectors: dict[str, list[np.ndarray]]) -> dict:
        with self.lock:
            if person_id in self.persons:
                raise FileExistsError(f"Person already registered: {person_id}")
            folder = self.root / "skeletons" / person_id
            staged = {}
            try:
                folder.mkdir(parents=True, exist_ok=True)
                entries = []
                for source, skeleton in clips:
                    name = uuid.uuid4().hex[:12]
                    np.save(folder / f"{name}.npy", skeleton, allow_pickle=False)
                    entries.append({"key": f"{person_id}/{name}", "source": source, "frames": int(len(skeleton))})
                for model_key, values in vectors.items():
                    merged = {**self._loaded(model_key), **{e["key"]: v for e, v in zip(entries, values)}}
                    self._save_vectors(model_key, merged)
                    staged[model_key] = merged
                created = datetime.now(timezone.utc).isoformat(timespec="seconds")
                persons = {**self.persons, person_id: {"created_at": created, "clips": entries}}
                self._save_index(persons)
            except BaseException:
                self._settle()
                if person_id in self.persons:
                    self._vectors.update(staged)
                raise
            self.persons = persons
            self._vectors.update(staged)
            return self.summary(person_id)

    def delete(self, person_id: str) -> None:
        with self.lock:
            if person_id not in self.persons:
                raise KeyError(f"Unknown person: {person_id}")
            persons = {k: v for k, v in self.persons.items() if k != person_id}
            try:
                self._save_index(persons)
            except BaseException:
                self._settle()
                raise
            self.persons = persons
            try:
                self._prune()
            except Exception:
                log.warning("Registry cleanup after deleting %s failed", person_id, exc_info=True)

    def vectors(self, model_key: str) -> dict[str, np.ndarray]:
        with self.lock:
            current = set(self.clip_keys())
            return {k: v for k, v in self._loaded(model_key).items() if k in current}

    def store_vectors(self, model_key: str, values: dict[str, np.ndarray]) -> None:
        with self.lock:
            current = set(self.clip_keys())
            merged = {**self._loaded(model_key), **{k: v for k, v in values.items() if k in current}}
            self._save_vectors(model_key, merged)
            self._vectors[model_key] = merged

    def _settle(self) -> None:
        try:
            self.persons = self._read_index()
            self._prune()
        except Exception:
            log.warning("Registry recovery in %s failed; it is retried at the next start", self.root, exc_info=True)

    def _read_index(self) -> dict[str, dict]:
        index = self.root / "index.json"
        if not index.is_file():
            return {}
        return json.loads(index.read_text(encoding="utf-8"))["persons"]

    def _prune(self) -> None:
        current = set(self.clip_keys())
        skeletons = self.root / "skeletons"
        if skeletons.is_dir():
            for path in skeletons.glob("*/*.npy"):
                if f"{path.parent.name}/{path.stem}" not in current:
                    path.unlink(missing_ok=True)
            for folder in skeletons.iterdir():
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
        for path in sorted((self.root / "embeddings").glob("*.npz")):
            if path.stem.endswith(".partial"):
                path.unlink(missing_ok=True)
                continue
            stored = self._read_vectors(path.stem)
            kept = {k: v for k, v in stored.items() if k in current}
            if len(kept) != len(stored):
                self._save_vectors(path.stem, kept)
            self._vectors[path.stem] = kept
        (self.root / "index.partial.json").unlink(missing_ok=True)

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
