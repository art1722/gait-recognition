"""Hashing, atomic file writes and progress bars (copied from V3 notebook cells 7, 9, 11)."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path

import numpy as np

# Set by the pipeline from config. Colab keeps bars; Slurm logs usually disable them.
PROGRESS_BARS = True


def progress(iterable, **kwargs):
    from tqdm.auto import tqdm

    return tqdm(iterable, disable=not PROGRESS_BARS, **kwargs)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def atomic_torch_save(value, destination, local_dir):
    import torch

    destination, local_dir = Path(destination), Path(local_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)
    temporary = local_dir / f"checkpoint_{uuid.uuid4().hex}.pt"
    partial = destination.with_name(destination.name + ".partial")
    try:
        torch.save(value, temporary)
        shutil.copyfile(temporary, partial)
        partial.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_npz(path, embeddings, records, fingerprint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            embeddings=embeddings,
            clip_keys=np.array([r["relative"] for r in records]),
            fingerprint=np.array(fingerprint),
        )
    temp.replace(path)
