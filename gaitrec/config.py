from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional

import torch


EXPERIMENTS = {
    "mock_2_0": (2, 0),
    "100_10": (100, 10),
    "300_100": (300, 100),
}

VALID_SPLITS = {"dev", "final"}
VALID_SELECTED_CHECKPOINTS = {"best_val_loss", "best_val_rank1", "final"}

DEFAULT_DATA_ROOT = "/content/data/CASIA-B_HRNet"

_NETWORK_NAME = "resgcn-n39-r8"
_EMBEDDING_DIM = 128
_BATCH_SIZE = 64
_WEIGHT_DECAY = 1e-5
_SUPCON_TEMPERATURE = 0.01

_PHASE1_MAX_LR = 1e-2
_PHASE2_MAX_LR = 1e-5

_MIRROR_PROBABILITY = 0.5
_REVERSE_PROBABILITY = 0.5
_POINT_NOISE_STD = 0.05
_JOINT_NOISE_STD = 0.1
_NUM_WORKERS = 0

_SEED = 0
_USE_EVAL_TIME_REVERSE = True
_LOSS_EVAL_IDENTITIES_PER_BATCH = 15
_LOSS_EVAL_SAMPLES_PER_IDENTITY = 4

COMPARABLE_SUPCON_POLICY = (
    "fixed identity-balanced P=15, K=4 batches; deterministic center crop + "
    "temporal reverse; model.eval(); torch.no_grad()"
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable description of one experiment run.

    Fields fall into three groups:
      * raw inputs      - what the user chose (split, experiment, paths)
      * derived         - computed once from the raw inputs (subject lists,
                          epoch counts, the eval label)
      * fixed defaults  - hyperparameters 08_2 never exposed as env-vars
    """

    split: str
    experiment_mode: str
    data_root: Path
    gaitgraph_repo: Path
    output_directory: Path
    selected_checkpoint: str
    run_until_epoch: Optional[int]
    eval_only_checkpoint: Optional[Path]
    loss_eval_num_batches: int

    train_subjects: List[str] = field(default_factory=list)
    val_subjects: List[str] = field(default_factory=list)
    reserved_test_subjects: List[str] = field(default_factory=list)
    eval_label: str = "validation"
    per_epoch_eval: bool = True
    phase1_epochs: int = 0
    phase2_epochs: int = 0
    is_smoke_test: bool = False
    max_batches_per_epoch: Optional[int] = None

    network_name: str = _NETWORK_NAME
    embedding_dim: int = _EMBEDDING_DIM
    batch_size: int = _BATCH_SIZE
    weight_decay: float = _WEIGHT_DECAY
    supcon_temperature: float = _SUPCON_TEMPERATURE
    seq_len: int = 60
    phase1_max_lr: float = _PHASE1_MAX_LR
    phase2_max_lr: float = _PHASE2_MAX_LR
    mirror_probability: float = _MIRROR_PROBABILITY
    reverse_probability: float = _REVERSE_PROBABILITY
    point_noise_std: float = _POINT_NOISE_STD
    joint_noise_std: float = _JOINT_NOISE_STD
    num_workers: int = _NUM_WORKERS
    seed: int = _SEED
    use_eval_time_reverse: bool = _USE_EVAL_TIME_REVERSE
    loss_eval_identities_per_batch: int = _LOSS_EVAL_IDENTITIES_PER_BATCH
    loss_eval_samples_per_identity: int = _LOSS_EVAL_SAMPLES_PER_IDENTITY

    @property
    def train_range_str(self) -> str:
        return f"{self.train_subjects[0]}-{self.train_subjects[-1]}"

    @property
    def eval_range_str(self) -> str:
        return f"{self.val_subjects[0]}-{self.val_subjects[-1]}"

    @property
    def loss_eval_seed(self) -> int:
        return self.seed + 10_000

    @property
    def use_amp_default(self) -> bool:
        return torch.cuda.is_available()

    @property
    def training_history_path(self) -> Path:
        return self.output_directory / "training_history.csv"

    @property
    def best_val_loss_checkpoint(self) -> Path:
        return self.output_directory / "gaitgraph_best_val_loss.pth"

    @property
    def best_val_rank1_checkpoint(self) -> Path:
        return self.output_directory / "gaitgraph_best_val_rank1.pth"

    @property
    def phase1_checkpoint(self) -> Path:
        return self.output_directory / "gaitgraph_after_cycle1.pth"

    @property
    def final_checkpoint(self) -> Path:
        return self.output_directory / "gaitgraph_final.pth"


def _env(name: str) -> Optional[str]:
    """Read an environment variable, returning None if unset or blank."""
    value = os.environ.get(name, "").strip()
    return value or None


def _load_yaml(path: Optional[Path]) -> dict:
    if path is None:
        return {}
    import yaml

    with open(path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config YAML must be a mapping, got {type(data)} in {path}")
    return data


def _pick(key, env_name, kwargs, yaml_data, default):
    """Resolve one setting by priority: kwarg > yaml > env > default."""
    if key in kwargs and kwargs[key] is not None:
        return kwargs[key]
    if key in yaml_data and yaml_data[key] is not None:
        return yaml_data[key]
    env_value = _env(env_name) if env_name else None
    if env_value is not None:
        return env_value
    return default


def load_config(
    yaml_path: Optional[str | Path] = None,
    **overrides,
) -> ExperimentConfig:
    """Build a validated, fully-derived ExperimentConfig.
    reads from (kwargs > YAML > env-var > default).
    """
    yaml_data = _load_yaml(Path(yaml_path) if yaml_path else None)

    split = _pick("split", "GAITGRAPH_SPLIT", overrides, yaml_data, "dev")
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be 'dev' or 'final', got {split!r}")

    if split == "dev":
        train_subjects = [f"{i:03d}" for i in range(1, 60)]
        val_subjects = [f"{i:03d}" for i in range(60, 75)]
        reserved_test_subjects = [f"{i:03d}" for i in range(75, 125)]
        eval_label = "validation"
        per_epoch_eval = True
    else:
        train_subjects = [f"{i:03d}" for i in range(1, 75)]
        val_subjects = [f"{i:03d}" for i in range(75, 125)]
        reserved_test_subjects = []
        eval_label = "test"
        per_epoch_eval = False

    experiment_mode = _pick(
        "experiment_mode", "GAITGRAPH_EXPERIMENT", overrides, yaml_data, "100_10"
    )
    if experiment_mode not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment_mode={experiment_mode!r}. "
            f"Choose one of {sorted(EXPERIMENTS)}."
        )
    phase1_epochs, phase2_epochs = EXPERIMENTS[experiment_mode]
    is_smoke_test = experiment_mode.startswith("mock")
    max_batches_per_epoch = 2 if is_smoke_test else None

    run_until_raw = _pick(
        "run_until_epoch", "GAITGRAPH_RUN_UNTIL_EPOCH", overrides, yaml_data, None
    )
    run_until_epoch = int(run_until_raw) if run_until_raw not in (None, "") else None
    if run_until_epoch is not None:
        if run_until_epoch < 1:
            raise ValueError("run_until_epoch must be >= 1")
        if run_until_epoch > phase1_epochs + phase2_epochs:
            raise ValueError("run_until_epoch exceeds the configured training schedule")

    eval_only_raw = _pick(
        "eval_only_checkpoint",
        "GAITGRAPH_EVAL_ONLY_CHECKPOINT",
        overrides,
        yaml_data,
        None,
    )
    eval_only_checkpoint = Path(eval_only_raw) if eval_only_raw else None
    if eval_only_checkpoint is not None:
        if not eval_only_checkpoint.is_file():
            raise FileNotFoundError(
                f"eval_only_checkpoint not found: {eval_only_checkpoint}"
            )
        phase1_epochs, phase2_epochs = 0, 0

    loss_eval_raw = _pick(
        "loss_eval_num_batches",
        "GAITGRAPH_LOSS_EVAL_BATCHES",
        overrides,
        yaml_data,
        "2" if is_smoke_test else "16",
    )
    loss_eval_num_batches = int(loss_eval_raw)

    selected_checkpoint = _pick(
        "selected_checkpoint",
        "GAITGRAPH_SELECTED_CHECKPOINT",
        overrides,
        yaml_data,
        "best_val_rank1",
    )
    if split == "final" and selected_checkpoint != "final":
        selected_checkpoint = "final"
    if selected_checkpoint not in VALID_SELECTED_CHECKPOINTS:
        raise ValueError(
            f"selected_checkpoint must be one of {sorted(VALID_SELECTED_CHECKPOINTS)}"
        )

    data_root = Path(
        _pick(
            "data_root", "GAITGRAPH_DATA_ROOT", overrides, yaml_data, DEFAULT_DATA_ROOT
        )
    )

    default_repo = Path.cwd() / "external" / "GaitGraph"
    gaitgraph_repo = Path(
        _pick("gaitgraph_repo", "GAITGRAPH_REPO", overrides, yaml_data, default_repo)
    )

    default_output = Path(f"results_gaitgraph_{experiment_mode}_{split}")
    output_directory = Path(
        _pick(
            "output_directory", "GAITGRAPH_output_directory", overrides, yaml_data, default_output
        )
    )

    return ExperimentConfig(
        split=split,
        experiment_mode=experiment_mode,
        data_root=data_root,
        gaitgraph_repo=gaitgraph_repo,
        output_directory=output_directory,
        selected_checkpoint=selected_checkpoint,
        run_until_epoch=run_until_epoch,
        eval_only_checkpoint=eval_only_checkpoint,
        loss_eval_num_batches=loss_eval_num_batches,
        train_subjects=train_subjects,
        val_subjects=val_subjects,
        reserved_test_subjects=reserved_test_subjects,
        eval_label=eval_label,
        per_epoch_eval=per_epoch_eval,
        phase1_epochs=phase1_epochs,
        phase2_epochs=phase2_epochs,
        is_smoke_test=is_smoke_test,
        max_batches_per_epoch=max_batches_per_epoch,
    )


def resolve_device() -> torch.device:
    """Resolve the compute device at run time.

    Deliberately NOT stored on the frozen config so the config stays hardware
    independent and picklable. Call this in scripts and pass the result down.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_output_directory(cfg: ExperimentConfig) -> None:
    """Create the output directory. Separated out so importing the
    config never touches the disk."""
    cfg.output_directory.mkdir(parents=True, exist_ok=True)