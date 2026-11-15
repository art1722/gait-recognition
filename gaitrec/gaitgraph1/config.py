"""Experiment settings; importing this module does not inspect hardware or write files.

Priority: explicit keyword overrides > environment > YAML > defaults.
Relative user-supplied paths are relative to the working directory, as in 08_2.
The default external repository is relative to the project root, not gaitrec/.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

EXPERIMENTS = {"mock_2_0": (2, 0), "100_10": (100, 10), "300_100": (300, 100)}
ENV_FIELDS = {
    "GAITGRAPH_SPLIT": "split",
    "GAITGRAPH_EXPERIMENT": "experiment",
    "GAITGRAPH_REPO": "gaitgraph_repo",
    "GAITGRAPH_OUTPUT_DIR": "output_dir",
    "GAITGRAPH_SELECTED_CHECKPOINT": "selected_checkpoint",
    "GAITGRAPH_RUN_UNTIL_EPOCH": "run_until_epoch",
    "GAITGRAPH_LOSS_EVAL_BATCHES": "loss_eval_num_batches",
    "GAITGRAPH_EVAL_ONLY_CHECKPOINT": "eval_only_checkpoint",
    "GAITGRAPH_DATA_ROOT": "data_root",
}


@dataclass(frozen=True)
class ExperimentConfig:
    data_root: Path = Path("/content/data/CASIA-B_HRNet")
    gaitgraph_repo: Path = (
        Path(__file__).resolve().parents[2] / "external" / "GaitGraph"
    )
    output_dir: Path | None = None
    split: str = "dev"
    experiment: str = "100_10"
    selected_checkpoint: str = "best_val_rank1"
    run_until_epoch: int | None = None
    eval_only_checkpoint: Path | None = None
    sequence_length: int = 60
    network_name: str = "resgcn-n39-r8"
    embedding_dim: int = 128
    batch_size: int = 64
    weight_decay: float = 1e-5
    supcon_temperature: float = 0.01
    phase1_max_lr: float = 1e-2
    phase2_max_lr: float = 1e-5
    mirror_probability: float = 0.5
    reverse_probability: float = 0.5
    point_noise_std: float = 0.05
    joint_noise_std: float = 0.1
    num_workers: int = 0
    seed: int = 0
    use_eval_time_reverse: bool = True
    loss_eval_num_batches: int | None = None

    def __post_init__(self):
        for name in (
            "data_root",
            "gaitgraph_repo",
            "output_dir",
            "eval_only_checkpoint",
        ):
            value = getattr(self, name)
            if value is None:
                if name in {"data_root", "gaitgraph_repo"}:
                    raise ValueError(f"{name} cannot be None")
                continue
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{name} must be a nonempty path")
            object.__setattr__(self, name, Path(value))
        if self.split not in {"dev", "final"}:
            raise ValueError("split must be 'dev' or 'final'")
        if self.experiment not in EXPERIMENTS:
            raise ValueError(
                f"experiment must be one of {list(EXPERIMENTS)}; quote numeric-looking presets in YAML, e.g. '300_100'"
            )
        # Preserve legacy ordering: final mode forces 'final' before validation.
        if self.split == "final":
            object.__setattr__(self, "selected_checkpoint", "final")
        if self.selected_checkpoint not in {"best_val_loss", "best_val_rank1", "final"}:
            raise ValueError("Invalid selected_checkpoint")
        if self.output_dir is None:
            object.__setattr__(
                self,
                "output_dir",
                Path(f"results_gaitgraph_{self.experiment}_{self.split}"),
            )
        if self.loss_eval_num_batches is None:
            object.__setattr__(
                self, "loss_eval_num_batches", 2 if self.is_smoke_test else 16
            )
        for name in (
            "sequence_length",
            "embedding_dim",
            "batch_size",
            "loss_eval_num_batches",
        ):
            self._check_integer(name, minimum=1)
        for name in ("num_workers", "seed"):
            self._check_integer(name, minimum=0)
        if self.run_until_epoch is not None:
            self._check_integer("run_until_epoch", minimum=1)
            if self.run_until_epoch > sum(self.schedule_epochs):
                raise ValueError("run_until_epoch exceeds the configured schedule")
        for name in (
            "weight_decay",
            "point_noise_std",
            "joint_noise_std",
            "supcon_temperature",
            "phase1_max_lr",
            "phase2_max_lr",
            "mirror_probability",
            "reverse_probability",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("supcon_temperature", "phase1_max_lr", "phase2_max_lr"):
            if getattr(self, name) == 0:
                raise ValueError(f"{name} must be positive")
        for name in ("mirror_probability", "reverse_probability"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not isinstance(self.use_eval_time_reverse, bool):
            raise ValueError("use_eval_time_reverse must be boolean")
        if not isinstance(self.network_name, str) or not self.network_name.strip():
            raise ValueError("network_name must be nonempty")

    def _check_integer(self, name, minimum):
        value = getattr(self, name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    @property
    def train_subjects(self):
        return tuple(f"{i:03d}" for i in range(1, 60 if self.split == "dev" else 75))

    @property
    def eval_subjects(self):
        return tuple(
            f"{i:03d}"
            for i in (range(60, 75) if self.split == "dev" else range(75, 125))
        )

    @property
    def reserved_test_subjects(self):
        return tuple(f"{i:03d}" for i in range(75, 125)) if self.split == "dev" else ()

    @property
    def eval_label(self):
        return "validation" if self.split == "dev" else "test"

    @property
    def per_epoch_eval(self):
        return self.split == "dev"

    @property
    def train_rank1_subset_subjects(self):
        return self.train_subjects[:15]

    @property
    def schedule_epochs(self):
        """Configured OneCycle horizons, preserved even for evaluate-only runs."""
        return EXPERIMENTS[self.experiment]

    @property
    def phase1_epochs(self):
        return 0 if self.eval_only_checkpoint is not None else self.schedule_epochs[0]

    @property
    def phase2_epochs(self):
        return 0 if self.eval_only_checkpoint is not None else self.schedule_epochs[1]

    @property
    def is_smoke_test(self):
        return self.experiment == "mock_2_0"

    @property
    def max_batches_per_epoch(self):
        return 2 if self.is_smoke_test else None

    @property
    def loss_eval_identities_per_batch(self):
        return 15

    @property
    def loss_eval_samples_per_identity(self):
        return 4

    @property
    def loss_eval_seed(self):
        return self.seed + 10_000

    @property
    def comparable_supcon_policy(self):
        return (
            "fixed identity-balanced P=15,K=4 batches; deterministic center crop + "
            "temporal reverse; model.eval(); torch.no_grad()"
        )

    @property
    def training_history_path(self):
        return self.output_dir / "training_history.csv"

    @property
    def best_val_loss_checkpoint(self):
        return self.output_dir / "gaitgraph_best_val_loss.pth"

    @property
    def best_val_rank1_checkpoint(self):
        return self.output_dir / "gaitgraph_best_val_rank1.pth"

    @property
    def phase1_checkpoint(self):
        return self.output_dir / "gaitgraph_after_cycle1.pth"

    @property
    def final_checkpoint(self):
        return self.output_dir / "gaitgraph_final.pth"


def load_config(
    yaml_path: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    **overrides,
) -> ExperimentConfig:
    """Load a flat YAML mapping, then environment, then explicit keyword values.

    Pass environ={} to ignore the process environment. Explicit None clears an
    optional setting. Unknown keys fail fast rather than silently misspell a knob.
    No directories are created; no datasets/checkpoints are opened.
    """
    values = {}
    if yaml_path is not None:
        import yaml

        with Path(yaml_path).open(encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
        if document is not None:
            if not isinstance(document, dict):
                raise ValueError("Configuration YAML must be a flat mapping")
            values.update(document)
    allowed = {field.name for field in fields(ExperimentConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown YAML settings: {sorted(map(str, unknown))}")
    env = os.environ if environ is None else environ
    for variable, field in ENV_FIELDS.items():
        if variable in env:
            value = env[variable]
            if field == "run_until_epoch":
                value = value.strip()
                value = int(value) if value else None
            elif field == "loss_eval_num_batches":
                value = int(value)
            elif field == "eval_only_checkpoint":
                value = value.strip() or None
            values[field] = value
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unknown overrides: {sorted(unknown)}")
    values.update(overrides)
    return ExperimentConfig(**values)


def validate_eval_checkpoint(cfg: ExperimentConfig) -> None:
    """Explicit preflight; preserves legacy missing-checkpoint failure at run time."""
    if cfg.eval_only_checkpoint is not None and not cfg.eval_only_checkpoint.is_file():
        raise FileNotFoundError(
            f"Evaluate-only checkpoint not found: {cfg.eval_only_checkpoint}"
        )


def resolve_runtime():
    """Call at run startup: same automatic device/AMP choice as legacy 08_2."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, device.type == "cuda"
