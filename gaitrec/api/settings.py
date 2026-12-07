"""API settings: one YAML file, paths relative to the repository root."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
APPROACHES = ("gaitgraph1", "gaitgraph2")
MODEL_KEYS = {
    "gaitgraph1": {"approach", "checkpoint", "config", "split", "gaitgraph_repo", "batch_size"},
    "gaitgraph2": {"approach", "checkpoint", "assets_dir", "sequence_length", "tta", "batch_size"},
}
REQUIRED_MODEL_KEYS = {
    "gaitgraph1": {"approach", "checkpoint", "config", "split"},
    "gaitgraph2": {"approach", "checkpoint", "assets_dir"},
}
TOP_KEYS = {"data_root", "split", "known_missing_clips", "cache_dir", "device", "torch_threads", "max_frames", "models"}


def resolve(path: str | Path, root: Path = REPO_ROOT) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    approach: str
    checkpoint: Path
    batch_size: int = 16
    config: Path | None = None
    split: str | None = None
    gaitgraph_repo: Path | None = None
    assets_dir: Path | None = None
    sequence_length: int = 60
    tta: bool = True

    def worker_args(self) -> dict[str, Any]:
        return {key: (str(value) if isinstance(value, Path) else value) for key, value in self.__dict__.items()}


@dataclass(frozen=True)
class Settings:
    data_root: Path
    split: str
    models: dict[str, ModelSpec]
    known_missing_clips: tuple[str, ...] = ()
    cache_dir: Path = field(default_factory=lambda: REPO_ROOT / "results/api_cache")
    device: str = "auto"
    torch_threads: int = 4
    max_frames: int = 2000


def _model_spec(model_id: str, values: dict[str, Any], root: Path) -> ModelSpec:
    approach = values.get("approach")
    if approach not in APPROACHES:
        raise ValueError(f"models.{model_id}.approach must be one of {APPROACHES}")
    unknown = set(values) - MODEL_KEYS[approach]
    missing = REQUIRED_MODEL_KEYS[approach] - set(values)
    if unknown or missing:
        raise ValueError(f"models.{model_id}: unknown {sorted(unknown)}, missing {sorted(missing)}")
    paths = {
        key: resolve(values[key], root)
        for key in ("checkpoint", "config", "gaitgraph_repo", "assets_dir")
        if values.get(key) is not None
    }
    if approach == "gaitgraph1" and "gaitgraph_repo" not in paths:
        paths["gaitgraph_repo"] = root / "external/GaitGraph"
    if approach == "gaitgraph1" and values["split"] not in {"dev", "final"}:
        raise ValueError(f"models.{model_id}.split must be dev or final")
    batch_size = int(values.get("batch_size", 16))
    if batch_size < 1:
        raise ValueError(f"models.{model_id}.batch_size must be positive")
    return ModelSpec(
        model_id=model_id,
        approach=approach,
        batch_size=batch_size,
        split=values.get("split"),
        sequence_length=int(values.get("sequence_length", 60)),
        tta=bool(values.get("tta", True)),
        **paths,
    )


def load_settings(path: str | Path, root: Path = REPO_ROOT) -> Settings:
    with Path(path).open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    if not isinstance(values, dict):
        raise ValueError("API settings must be a mapping")
    unknown = set(values) - TOP_KEYS
    if unknown:
        raise ValueError(f"Unknown API settings: {sorted(unknown)}")
    if values.get("split") not in {"dev", "final"}:
        raise ValueError("split must be dev or final")
    if values.get("device", "auto") not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu or cuda")
    models = values.get("models") or {}
    if not models:
        raise ValueError("At least one model is required")
    for model_id in models:
        if not str(model_id).replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Invalid model id: {model_id}")
    return Settings(
        data_root=resolve(values["data_root"], root),
        split=values["split"],
        models={str(k): _model_spec(str(k), v or {}, root) for k, v in models.items()},
        known_missing_clips=tuple(values.get("known_missing_clips") or ()),
        cache_dir=resolve(values.get("cache_dir", "results/api_cache"), root),
        device=values.get("device", "auto"),
        torch_threads=int(values.get("torch_threads", 4)),
        max_frames=int(values.get("max_frames", 2000)),
    )
