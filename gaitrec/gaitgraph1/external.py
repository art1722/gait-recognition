"""Explicit adapter for the official GaitGraph source; safe to import on its own."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any


@dataclass(frozen=True)
class GaitGraphComponents:
    Graph: Any
    MirrorPoses: Any
    FlipSequence: Any
    PointNoise: Any
    JointNoise: Any
    MultiInput: Any
    ToTensor: Any
    SupConLoss: Any
    ResGCNv1: ModuleType


def _inside(path, root):
    try:
        Path(path).resolve().relative_to(root)
        return True
    except (ValueError, TypeError):
        return False


def load_gaitgraph(repo_path: str | Path) -> GaitGraphComponents:
    """Load the exact legacy symbols from an explicitly selected repository.

    Generic upstream package names (datasets, losses, models) can collide with
    other libraries. Refuse already-loaded foreign modules instead of silently
    using them or deleting unrelated modules from sys.modules. Call at startup,
    before concurrent inference/training work, and use one upstream repo/process.
    """
    src = (Path(repo_path) / "src").resolve()
    if not src.is_dir():
        raise FileNotFoundError(
            f"Official GaitGraph source not found: {src}. "
            "Place the upstream repository in external/GaitGraph or configure gaitgraph_repo."
        )
    prefixes = ("datasets", "losses", "models")
    for name, module in tuple(sys.modules.items()):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            origin = getattr(module, "__file__", None)
            if origin is None or not _inside(origin, src):
                raise ImportError(
                    f"Module collision: {name!r} is already loaded from {origin!r}, "
                    f"outside {src}. Start a fresh process and load GaitGraph first."
                )
    # Retain upstream src for any later absolute imports inside GaitGraph.
    source_path = str(src)
    inserted = not sys.path or sys.path[0] != source_path
    before = set(sys.modules)
    if inserted:
        sys.path.insert(0, source_path)
    try:
        graph = import_module("datasets.graph")
        augmentation = import_module("datasets.augmentation")
        losses = import_module("losses")
        resgcn = import_module("models.ResGCNv1")
        for module in (graph, augmentation, losses, resgcn):
            if not _inside(getattr(module, "__file__", None), src):
                raise ImportError(f"Unexpected module origin: {module.__name__}")
        return GaitGraphComponents(
            Graph=graph.Graph,
            MirrorPoses=augmentation.MirrorPoses,
            FlipSequence=augmentation.FlipSequence,
            PointNoise=augmentation.PointNoise,
            JointNoise=augmentation.JointNoise,
            MultiInput=augmentation.MultiInput,
            ToTensor=augmentation.ToTensor,
            SupConLoss=losses.SupConLoss,
            ResGCNv1=resgcn,
        )
    except Exception as exc:
        if inserted:
            sys.path.remove(source_path)
        # Clear only upstream modules introduced by this failed call, so retry is safe.
        for name in set(sys.modules) - before:
            module = sys.modules.get(name)
            if _inside(getattr(module, "__file__", None), src):
                del sys.modules[name]
        raise ImportError(f"Could not load GaitGraph from {src}: {exc}") from exc
