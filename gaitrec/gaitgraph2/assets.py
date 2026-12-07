"""Official GaitGraph2 v0.1 assets: verified download, extraction and source import (V3 cell 8).

Changes from V3 (no numerical effect):
- ``allow_download=False`` refuses network access and asks for pre-staged assets
  (LANTA compute nodes). Run ``scripts/gaitgraph2/fetch_gg2_assets.py`` on the login node first.
- Already-extracted source and already-verified checkpoints are not rewritten,
  so concurrent Slurm jobs sharing ``assets_dir`` do not race on extraction.
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .constants import (
    CASIA_B_CHECKPOINT_RELATIVE,
    CASIA_B_CHECKPOINT_SHA256,
    CHECKPOINTS,
    RELEASE_SHA,
    RELEASE_URL,
    SOURCE_SHA,
    SOURCE_URL,
)
from .utils import sha256_file

FETCH_HINT = (
    "Run `python scripts/gaitgraph2/fetch_gg2_assets.py --assets-dir <assets_dir>` on a machine "
    "with internet access (LANTA login node), or set allow_download: true."
)


def download_verified(url, destination, expected_sha, drive_cache=None, allow_download=True):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def matches(path):
        return path.is_file() and sha256_file(path) == expected_sha

    if not matches(destination):
        if drive_cache and matches(Path(drive_cache)):
            shutil.copyfile(drive_cache, destination)
        elif not allow_download:
            raise FileNotFoundError(f"Missing or unverified official asset: {destination}. {FETCH_HINT}")
        else:
            partial = destination.with_name(destination.name + ".partial")
            req = urllib.request.Request(url, headers={"User-Agent": "GaitGraph2-CASIA-B-research"})
            print("Downloading official asset:", destination.name)
            with urllib.request.urlopen(req, timeout=90) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if sha256_file(partial) != expected_sha:
                raise RuntimeError(f"Asset hash mismatch: {destination.name}; refusing different bytes")
            partial.replace(destination)
    if drive_cache and not matches(Path(drive_cache)):
        cache = Path(drive_cache)
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_name(cache.name + ".partial")
        shutil.copyfile(destination, partial)
        partial.replace(cache)
    return destination


def _extract_member(archive, relative, dest, expected):
    if dest.is_file() and sha256_file(dest) == expected:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    partial.write_bytes(archive.read(relative))
    if sha256_file(partial) != expected:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Checkpoint hash mismatch: {relative}")
    partial.replace(dest)


def get_official_assets(assets_dir, project_dir=None, cache_on_drive=True, include_weights=True, allow_download=True):
    """Return (GaitGraph source dir, checkpoint root). Layout matches V3 ``official_assets``."""
    assets = Path(assets_dir)
    cache = Path(project_dir) / "pretrained_cache" if project_dir and cache_on_drive else None
    weights = None
    if include_weights:
        weights = download_verified(
            RELEASE_URL,
            assets / "model_weights.zip",
            RELEASE_SHA,
            cache / "model_weights.zip" if cache else None,
            allow_download,
        )
    source_zip = download_verified(
        SOURCE_URL, assets / "source_v0.1.zip", SOURCE_SHA, cache / "source_v0.1.zip" if cache else None, allow_download
    )
    source_root = assets / "source"
    marker = source_root / ".extracted_sha256"
    candidates = list(source_root.glob("*/GaitGraph"))
    if not (len(candidates) == 1 and marker.is_file() and marker.read_text().strip() == SOURCE_SHA):
        source_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source_zip) as archive:
            for item in archive.infolist():
                target = (source_root / item.filename).resolve()
                if not target.is_relative_to(source_root.resolve()):
                    raise ValueError("Unsafe source archive member")
            archive.extractall(source_root)
        marker.write_text(SOURCE_SHA)
        candidates = list(source_root.glob("*/GaitGraph"))
    if len(candidates) != 1:
        raise RuntimeError("Unexpected official source archive layout")
    checkpoint_root = assets / "checkpoints"
    if include_weights:
        with zipfile.ZipFile(weights) as archive:
            for relative, expected in CHECKPOINTS.values():
                _extract_member(archive, relative, checkpoint_root / relative, expected)
    return candidates[0], checkpoint_root


def casia_b_checkpoint_path(assets_dir):
    """Extract and verify the official CASIA-B checkpoint (V3 cell 27)."""
    assets = Path(assets_dir)
    weights_zip = assets / "model_weights.zip"
    if sha256_file(weights_zip) != RELEASE_SHA:
        raise RuntimeError("Official release archive hash mismatch")
    destination = assets / "checkpoints" / CASIA_B_CHECKPOINT_RELATIVE
    with zipfile.ZipFile(weights_zip) as archive:
        _extract_member(archive, CASIA_B_CHECKPOINT_RELATIVE, destination, CASIA_B_CHECKPOINT_SHA256)
    return destination


@dataclass(frozen=True)
class Source:
    """The official v0.1 modules used by this pipeline (V3 globals Graph/Aug/MultiInput/create_resgcn)."""

    root: Path
    Graph: Any
    Aug: Any
    MultiInput: Any
    create_resgcn: Any


def load_source(source) -> Source:
    source = Path(source).resolve()
    existing = sys.modules.get("models")
    if existing and Path(getattr(existing, "__file__", "")).resolve() != source / "models/__init__.py":
        raise RuntimeError(
            "Another `models` package is loaded (e.g. GaitGraph-1 via gaitrec.gaitgraph1.external). "
            "Use a fresh process for GaitGraph2."
        )
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    create_resgcn = importlib.import_module("models.ResGCNv1").create

    def source_module(name, relative):
        spec = importlib.util.spec_from_file_location(name, source / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    graph = source_module("gg2_graph", "datasets/graph.py").Graph
    aug = source_module("gg2_aug", "transforms/augmentation.py")
    multi = source_module("gg2_multi", "transforms/multi_input.py").MultiInput
    return Source(root=source, Graph=graph, Aug=aug, MultiInput=multi, create_resgcn=create_resgcn)
