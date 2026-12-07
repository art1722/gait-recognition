"""Run configuration: every V3 notebook CONFIG variable, as one dataclass.

Field names are the notebook names in lower case. Two names changed meaning-neutrally:
``drive_project_dir`` -> ``project_dir`` and ``cache_on_drive`` -> ``persistent_cache``,
because on LANTA the project folder is on /project, not Google Drive.

New, platform-only fields (no effect on numbers): ``data_source="direct"``,
``data_root``, ``assets_dir``, ``allow_download``, ``torch_threads``, ``progress_bars``.
Precedence: CLI ``--set`` > YAML > defaults below. Defaults = V3 dev notebook.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import yaml

from .constants import CONDITION_SEQUENCES

PATH_FIELDS = {"project_dir", "workspace", "data_root", "assets_dir"}
PATH_LIST_FIELDS = {"existing_history_paths", "confusion_prediction_paths", "comparison_run_dirs"}


@dataclass
class GG2Config:
    # --- locations ---
    project_dir: Path = Path("/content/drive/MyDrive/gait-recognition")
    workspace: Path = Path("/content/gaitgraph2_nm_finetune")
    data_source: str = "auto"  # auto | zip | folder (stage a local copy) | direct (read in place)
    data_root: Optional[Path] = None  # direct mode: dataset folder; default project_dir/dataset_folder_name
    dataset_zip_name: str = "CASIA-B_HRNet.zip"
    dataset_folder_name: str = "CASIA-B_HRNet"
    assets_dir: Optional[Path] = None  # default workspace/official_assets (V3 layout)
    allow_download: bool = True  # False on LANTA compute nodes: assets must be pre-staged
    known_missing_eval_clips: list = field(
        default_factory=lambda: [
            "094/nm-01/000/000.pkl",
            "094/nm-03/000/000.pkl",
            "109/nm-01/144/144.pkl",
        ]
    )

    train_conditions: list = field(default_factory=lambda: ["nm"])
    known_missing_train_clips: list = field(default_factory=list)

    # --- what to run ---
    stage: str = "train"  # audit | frozen | train | plots
    sequence_length: int = 60
    run_official_casia_b: bool = False
    export_identity_confusion: bool = True
    confusion_prediction_paths: list = field(default_factory=list)
    export_result_zip: bool = False
    existing_history_paths: list = field(default_factory=list)
    comparison_run_dirs: list = field(default_factory=list)

    mode: str = "dev"  # dev | final
    run_name: str = "nm_adabn60_v1"
    model_variants: list = field(default_factory=lambda: ["alphapose"])
    initialization: str = "oumvlp"  # oumvlp | random
    trainable_scope: str = "last_blocks"  # all | projection | last_blocks
    last_backbone_blocks: int = 2
    resume: bool = True
    adabn_scope: Optional[str] = "all"  # all | input | None

    # --- optimisation ---
    epochs: int = 60
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-6
    weight_decay: float = 0.0
    temperature: float = 0.01
    identities_per_batch: int = 8
    clips_per_id: int = 2
    augmented_views: int = 2
    steps_per_epoch: Optional[int] = None
    temporal_flip_p: float = 0.5
    left_right_flip_p: float = 0.5
    gradient_clip_norm: float = 5.0
    seed: int = 0

    # --- optional training-only spatial augmentation (uniform half-widths) ---
    # All zero preserves the V3/V4 baseline, including RNG use and confidence values.
    joint_noise_xy: float = 0.0
    point_noise_xy: float = 0.0
    point_noise_confidence: float = 0.0
    random_move: list = field(default_factory=lambda: [0.0, 0.0])

    # --- evaluation / checkpoints ---
    plot_train_val_loss: bool = True
    loss_eval_every_epochs: int = 1
    loss_diagnostic_batches: int = 4
    loss_diagnostic_seed: int = 0
    eval_every_epochs: int = 5
    eval_batch_size: int = 16
    use_tta: bool = True
    compare_frozen_baseline: bool = True
    checkpoint_every_steps: int = 50
    session_max_steps: Optional[int] = None
    stop_after_epoch: Optional[int] = None
    final_selected_epoch: Optional[int] = None

    # --- runtime ---
    require_gpu: bool = True
    persistent_cache: bool = True  # V3 CACHE_ON_DRIVE: caches under project_dir
    torch_threads: int = 2
    progress_bars: bool = True

    def __post_init__(self):
        for name in PATH_FIELDS:
            value = getattr(self, name)
            if value is not None and not isinstance(value, Path):
                setattr(self, name, Path(value))
        for name in PATH_LIST_FIELDS:
            setattr(self, name, [Path(p) for p in getattr(self, name)])

    # ---- derived values (V3 config cell, bottom) ----
    @property
    def scope_tag(self):
        return (
            f"last_blocks{self.last_backbone_blocks}" if self.trainable_scope == "last_blocks" else self.trainable_scope
        )

    @property
    def run_root(self):
        return (
            self.project_dir
            / "finetune_runs"
            / f"{self.run_name}_{self.mode}_{self.initialization}_T{self.sequence_length}_{self.scope_tag}"
        )

    @property
    def plot_root(self):
        return self.run_root / "figures"

    @property
    def do_train(self):
        return self.stage == "train"

    @property
    def do_frozen(self):
        return self.stage == "frozen" or (
            self.do_train and self.compare_frozen_baseline and self.mode == "dev" and self.initialization == "oumvlp"
        )

    @property
    def needs_model(self):
        return self.do_train or self.stage == "frozen" or self.run_official_casia_b

    @property
    def resolved_assets_dir(self):
        return self.assets_dir or (self.workspace / "official_assets")

    @property
    def resolved_data_root(self):
        return self.data_root or (self.project_dir / self.dataset_folder_name)

    def to_dict(self):
        out = asdict(self)
        for k, v in out.items():
            if isinstance(v, Path):
                out[k] = str(v)
            elif isinstance(v, list):
                out[k] = [str(x) if isinstance(x, Path) else x for x in v]
        return out

    # ---- V3 notebook cell 3 checks (torch-dependent checks live in the pipeline) ----
    def validate(self):
        if self.stage not in {"audit", "frozen", "train", "plots"}:
            raise ValueError("stage must be audit, frozen, train, or plots")
        if self.sequence_length != 60:
            raise ValueError("This pipeline implements matched 60-frame experiments. Keep sequence_length=60.")
        if self.run_official_casia_b and (self.mode != "final" or self.stage not in {"frozen", "train"}):
            raise ValueError("Official CASIA-B inference is FINAL-only and requires frozen/train stage.")
        if self.stage == "frozen" and self.initialization != "oumvlp":
            raise ValueError("The frozen stage evaluates released OUMVLP checkpoints; use initialization='oumvlp'.")
        if self.mode not in {"dev", "final"}:
            raise ValueError("mode must be dev or final")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.run_name):
            raise ValueError("run_name may contain letters, digits, underscore and hyphen")
        if self.initialization not in {"oumvlp", "random"}:
            raise ValueError("initialization must be oumvlp or random")
        if self.trainable_scope not in {"all", "projection", "last_blocks"}:
            raise ValueError("trainable_scope must be all, projection, or last_blocks")
        if self.trainable_scope == "last_blocks" and (
            type(self.last_backbone_blocks) is not int or self.last_backbone_blocks < 1
        ):
            raise ValueError("last_backbone_blocks must be a positive integer")
        mv = self.model_variants
        if not mv or len(set(mv)) != len(mv) or any(v not in {"openpose", "alphapose"} for v in mv):
            raise ValueError("model_variants must contain unique openpose/alphapose values")
        if self.initialization == "random" and len(mv) != 1:
            raise ValueError(
                "Random initialization uses the same architecture for both variants. "
                "Select one variant to avoid duplicate controls."
            )
        if self.initialization == "random" and self.trainable_scope != "all":
            raise ValueError("The random-initialization control should train the full backbone.")
        if self.adabn_scope not in {None, "all", "input"}:
            raise ValueError("adabn_scope must be 'all', 'input' or None")
        if self.data_source not in {"auto", "zip", "folder", "direct"}:
            raise ValueError("data_source must be auto, zip, folder, or direct")
        conditions = self.train_conditions
        if (
            not isinstance(conditions, list)
            or not conditions
            or conditions != [c for c in ["nm", "bg", "cl"] if c in conditions]
        ):
            raise ValueError("train_conditions must be a non-empty subset of [nm, bg, cl], in that order")
        if not isinstance(self.known_missing_train_clips, list) or any(
            not isinstance(c, str) for c in self.known_missing_train_clips
        ):
            raise ValueError("known_missing_train_clips must be a list of relative clip paths")
        for name in [
            "epochs",
            "identities_per_batch",
            "clips_per_id",
            "augmented_views",
            "loss_eval_every_epochs",
            "loss_diagnostic_batches",
            "eval_every_epochs",
            "eval_batch_size",
            "torch_threads",
        ]:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.identities_per_batch < 2 or self.clips_per_id * self.augmented_views < 2:
            raise ValueError("SupCon needs at least two identities and two examples per identity in every batch")
        if self.steps_per_epoch is not None and (not isinstance(self.steps_per_epoch, int) or self.steps_per_epoch < 1):
            raise ValueError("steps_per_epoch must be None or a positive integer")
        if not isinstance(self.checkpoint_every_steps, int) or self.checkpoint_every_steps < 0:
            raise ValueError("checkpoint_every_steps must be a nonnegative integer")
        for name in ["session_max_steps", "stop_after_epoch"]:
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be None or a positive integer")
        if self.final_selected_epoch is not None and not (
            isinstance(self.final_selected_epoch, int) and 1 <= self.final_selected_epoch <= self.epochs
        ):
            raise ValueError("final_selected_epoch must be None or between 1 and epochs")
        if not (
            self.learning_rate > 0
            and 0 <= self.min_learning_rate <= self.learning_rate
            and self.weight_decay >= 0
            and self.temperature > 0
            and self.gradient_clip_norm > 0
        ):
            raise ValueError("Invalid learning rate, weight decay, temperature, or gradient clipping")
        if not (0 <= self.temporal_flip_p <= 1 and 0 <= self.left_right_flip_p <= 1):
            raise ValueError("Flip probabilities must be between 0 and 1")
        for name in ["joint_noise_xy", "point_noise_xy", "point_noise_confidence"]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if (
            not isinstance(self.random_move, (list, tuple))
            or len(self.random_move) != 2
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                for v in self.random_move
            )
        ):
            raise ValueError("random_move must contain two finite nonnegative half-widths [x, y]")
        return self


def train_sequences(cfg):
    return [s for c in cfg.train_conditions for s in CONDITION_SEQUENCES[c]]


def spatial_augmentation_config(cfg):
    """Pure-data fingerprint entry; None keeps every old training fingerprint unchanged."""
    if not (cfg.joint_noise_xy or cfg.point_noise_xy or cfg.point_noise_confidence or any(cfg.random_move)):
        return None
    return {
        "version": "gg2-spatial-uniform-v1",
        "joint_noise_xy": float(cfg.joint_noise_xy),
        "point_noise_xy": float(cfg.point_noise_xy),
        "point_noise_confidence": float(cfg.point_noise_confidence),
        "random_move": [float(v) for v in cfg.random_move],
        "point_confidence_policy": "clip_0_1_if_point_noise_enabled",
    }


def _known_fields():
    return {f.name for f in fields(GG2Config)}


def parse_override(text: str):
    """Parse ``key=value``; the value is YAML, so 60, null, true, [a, b] all work."""
    if "=" not in text:
        raise ValueError(f"Override must look like key=value, got {text!r}")
    key, raw = text.split("=", 1)
    key = key.strip()
    if key not in _known_fields():
        raise KeyError(f"Unknown config field: {key}")
    return key, yaml.safe_load(raw)


def load_config(path=None, overrides: Optional[dict[str, Any]] = None) -> GG2Config:
    values: dict[str, Any] = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(loaded) - _known_fields()
        if unknown:
            raise KeyError(f"Unknown config field(s) in {path}: {sorted(unknown)}")
        values.update(loaded)
    if overrides:
        unknown = set(overrides) - _known_fields()
        if unknown:
            raise KeyError(f"Unknown config override(s): {sorted(unknown)}")
        values.update(overrides)
    return GG2Config(**values).validate()
