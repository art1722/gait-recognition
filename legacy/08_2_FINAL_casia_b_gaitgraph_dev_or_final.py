from __future__ import annotations

import csv
import json
import os
import pickle
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm

# =============================================================================
# Experiment configuration
# =============================================================================

DATA_ROOT = Path("/content/data/CASIA-B_HRNet")

# -----------------------------------------------------------------------------
# Split mode
# -----------------------------------------------------------------------------
#   "dev"   : official GaitGraph development split.
#             train 001-059, evaluate 060-074 every epoch (validation),
#             best-checkpoint selection allowed.  Test 075-124 is NOT touched.
#   "final" : train on 001-074, evaluate ONCE on 075-124 at the very end with the
#             final checkpoint.  No per-epoch evaluation, no checkpoint selection.
#             Run this only after the configuration has been frozen on "dev".
SPLIT = os.environ.get("GAITGRAPH_SPLIT", "dev")
if SPLIT not in {"dev", "final"}:
    raise ValueError(f"GAITGRAPH_SPLIT must be 'dev' or 'final', got {SPLIT!r}")

if SPLIT == "dev":
    TRAIN_SUBJECTS = [f"{i:03d}" for i in range(1, 60)]
    VAL_SUBJECTS = [f"{i:03d}" for i in range(60, 75)]  # validation identities
    RESERVED_TEST_SUBJECTS = [f"{i:03d}" for i in range(75, 125)]
    EVAL_LABEL = "validation"
    PER_EPOCH_EVAL = True
else:
    TRAIN_SUBJECTS = [f"{i:03d}" for i in range(1, 75)]
    VAL_SUBJECTS = [f"{i:03d}" for i in range(75, 125)]  # TEST identities
    RESERVED_TEST_SUBJECTS = []
    EVAL_LABEL = "test"
    PER_EPOCH_EVAL = False

# NOTE: throughout this file the evaluation split is held in variables named
# val_* for historical reasons.  In SPLIT="final" they hold the TEST subjects.
TRAIN_RANGE_STR = f"{TRAIN_SUBJECTS[0]}-{TRAIN_SUBJECTS[-1]}"
EVAL_RANGE_STR = f"{VAL_SUBJECTS[0]}-{VAL_SUBJECTS[-1]}"

VIEWS = [
    "000",
    "018",
    "036",
    "054",
    "072",
    "090",
    "108",
    "126",
    "144",
    "162",
    "180",
]

NM_SEQUENCES = [f"nm-{i:02d}" for i in range(1, 7)]
BG_SEQUENCES = ["bg-01", "bg-02"]
CL_SEQUENCES = ["cl-01", "cl-02"]
ALL_SEQUENCES = NM_SEQUENCES + BG_SEQUENCES + CL_SEQUENCES

GALLERY_SEQUENCES = ["nm-01", "nm-02", "nm-03", "nm-04"]
PROBE_NM_SEQUENCES = ["nm-05", "nm-06"]
PROBE_BG_SEQUENCES = ["bg-01", "bg-02"]
PROBE_CL_SEQUENCES = ["cl-01", "cl-02"]

NUM_KEYPOINTS = 17
INPUT_CHANNELS = 3
SEQ_LEN = 60

NETWORK_NAME = "resgcn-n39-r8"
EMBEDDING_DIM = 128
BATCH_SIZE = 64
WEIGHT_DECAY = 1e-5
SUPCON_TEMPERATURE = 0.01

# Choose one of:
#   "100_10"  -> 100 epochs in cycle 1 + 10 epochs in cycle 2
#   "300_100" -> paper schedule: 300 + 100
#   "mock_2_0" -> 2 epochs x 2 batches: pipeline smoke test only, NOT a result
EXPERIMENT_MODE = os.environ.get("GAITGRAPH_EXPERIMENT", "100_10")
EXPERIMENTS = {
    "mock_2_0": (2, 0),
    "100_10": (100, 10),
    "300_100": (300, 100),
}
if EXPERIMENT_MODE not in EXPERIMENTS:
    raise ValueError(
        f"Unknown GAITGRAPH_EXPERIMENT={EXPERIMENT_MODE!r}. "
        f"Choose one of {sorted(EXPERIMENTS)}."
    )

PHASE1_EPOCHS, PHASE2_EPOCHS = EXPERIMENTS[EXPERIMENT_MODE]
IS_SMOKE_TEST = EXPERIMENT_MODE.startswith("mock")
MAX_BATCHES_PER_EPOCH = 2 if IS_SMOKE_TEST else None

# Optional: stop training at a selected global epoch while preserving
# the original OneCycleLR schedule horizon.
RUN_UNTIL_EPOCH_STR = os.environ.get("GAITGRAPH_RUN_UNTIL_EPOCH", "").strip()
RUN_UNTIL_EPOCH = int(RUN_UNTIL_EPOCH_STR) if RUN_UNTIL_EPOCH_STR else None

if RUN_UNTIL_EPOCH is not None:
    if RUN_UNTIL_EPOCH < 1:
        raise ValueError("GAITGRAPH_RUN_UNTIL_EPOCH must be >= 1")

    if RUN_UNTIL_EPOCH > PHASE1_EPOCHS + PHASE2_EPOCHS:
        raise ValueError(
            "GAITGRAPH_RUN_UNTIL_EPOCH exceeds the configured training schedule"
        )

# Evaluate-only: point this at an existing gaitgraph_final.pth to skip training and
# run only the epoch-0 diagnostics + detailed evaluation with those weights.
# Use it to re-run the evaluation section after a bug fix without retraining.
EVAL_ONLY_CHECKPOINT = (
    os.environ.get("GAITGRAPH_EVAL_ONLY_CHECKPOINT", "").strip() or None
)
if EVAL_ONLY_CHECKPOINT is not None:
    if not Path(EVAL_ONLY_CHECKPOINT).is_file():
        raise FileNotFoundError(
            f"GAITGRAPH_EVAL_ONLY_CHECKPOINT not found: {EVAL_ONLY_CHECKPOINT}"
        )
    print(
        f"[INFO] Evaluate-only mode: loading {EVAL_ONLY_CHECKPOINT}; training is skipped."
    )
    PHASE1_EPOCHS, PHASE2_EPOCHS = 0, 0

PHASE1_MAX_LR = 1e-2
PHASE2_MAX_LR = 1e-5

MIRROR_PROBABILITY = 0.5
REVERSE_PROBABILITY = 0.5
POINT_NOISE_STD = 0.05
JOINT_NOISE_STD = 0.1

NUM_WORKERS = 0
SEED = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

# The existing evaluation used reverse-time test-time augmentation (TTA).
# Keep it for validation Rank-1 so the validation retrieval protocol matches
# the current adapter as closely as possible.
USE_EVAL_TIME_REVERSE = True

# -----------------------------------------------------------------------------
# Comparable train-vs-validation SupCon diagnostic
# -----------------------------------------------------------------------------
# SupCon is batch-composition dependent.  To compare train and validation loss
# fairly, both diagnostic losses use the SAME fixed P x K identity-balanced
# batches, SAME deterministic preprocessing, and model.eval()/no_grad().
# The normal shuffled/augmented training loss is still recorded separately as
# the optimization loss, but is NOT plotted against validation loss.
LOSS_EVAL_IDENTITIES_PER_BATCH = 15  # P = 15 (fixed for dev AND final)
LOSS_EVAL_SAMPLES_PER_IDENTITY = 4  # K = 4
LOSS_EVAL_NUM_BATCHES = int(
    os.environ.get("GAITGRAPH_LOSS_EVAL_BATCHES", "2" if IS_SMOKE_TEST else "16")
)
LOSS_EVAL_SEED = SEED + 10_000
COMPARABLE_SUPCON_POLICY = (
    "fixed identity-balanced P=15,K=4 batches; deterministic center crop + "
    "temporal reverse; model.eval(); torch.no_grad()"
)

# No automatic early stopping. Both requested schedules run to completion.
# Rank-1 is the primary task metric, so detailed evaluation defaults to the
# best validation Rank-1 checkpoint.  Override with GAITGRAPH_SELECTED_CHECKPOINT.
SELECTED_VALIDATION_CHECKPOINT = os.environ.get(
    "GAITGRAPH_SELECTED_CHECKPOINT", "best_val_rank1"
)
if SPLIT == "final" and SELECTED_VALIDATION_CHECKPOINT != "final":
    print(
        f"[INFO] GAITGRAPH_SPLIT=final: overriding checkpoint policy "
        f"{SELECTED_VALIDATION_CHECKPOINT!r} -> 'final' (no selection on the test set)."
    )
    SELECTED_VALIDATION_CHECKPOINT = "final"
VALID_SELECTED_CHECKPOINTS = {"best_val_loss", "best_val_rank1", "final"}
if SELECTED_VALIDATION_CHECKPOINT not in VALID_SELECTED_CHECKPOINTS:
    raise ValueError(
        f"SELECTED_VALIDATION_CHECKPOINT must be one of "
        f"{sorted(VALID_SELECTED_CHECKPOINTS)}"
    )

OUTPUT_DIR = Path(
    os.environ.get(
        "GAITGRAPH_OUTPUT_DIR",
        f"results_gaitgraph_{EXPERIMENT_MODE}_{SPLIT}",
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAINING_HISTORY_PATH = OUTPUT_DIR / "training_history.csv"
BEST_VAL_LOSS_CHECKPOINT = OUTPUT_DIR / "gaitgraph_best_val_loss.pth"
BEST_VAL_RANK1_CHECKPOINT = OUTPUT_DIR / "gaitgraph_best_val_rank1.pth"
PHASE1_CHECKPOINT = OUTPUT_DIR / "gaitgraph_after_cycle1.pth"
FINAL_CHECKPOINT = OUTPUT_DIR / "gaitgraph_final.pth"


# =============================================================================
# Official GaitGraph imports
# =============================================================================

_DEFAULT_GAITGRAPH_REPO = Path(__file__).resolve().parent / "external" / "GaitGraph"
GAITGRAPH_REPO = Path(os.environ.get("GAITGRAPH_REPO", _DEFAULT_GAITGRAPH_REPO))
GAITGRAPH_SRC = GAITGRAPH_REPO / "src"

if not GAITGRAPH_SRC.exists():
    raise FileNotFoundError(
        "Official GaitGraph source was not found.\n\n"
        f"Expected: {GAITGRAPH_SRC}\n\n"
        "Clone it with:\n"
        "  git clone https://github.com/tteepe/GaitGraph.git external/GaitGraph\n\n"
        "or set environment variable GAITGRAPH_REPO to the repository path."
    )

sys.path.insert(0, str(GAITGRAPH_SRC))

try:
    from datasets.augmentation import (
        FlipSequence,
        JointNoise,
        MirrorPoses,
        MultiInput,
        PointNoise,
        ToTensor,
    )
    from datasets.graph import Graph
    from losses import SupConLoss
    from models import ResGCNv1
except Exception as exc:
    raise ImportError(
        "Could not import the official GaitGraph modules. "
        "Install the dependencies required by the GaitGraph repository, "
        "then run this script again."
    ) from exc


# =============================================================================
# Reproducibility
# =============================================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =============================================================================
# Dataset preparation
# =============================================================================


def build_samples(subject_ids: list[str], sequences: list[str], views: list[str]):
    samples = []
    missing = []

    for subject in subject_ids:
        for sequence in sequences:
            for view in views:
                pkl_path = DATA_ROOT / subject / sequence / view / f"{view}.pkl"

                if pkl_path.exists():
                    samples.append(
                        {
                            "path": pkl_path,
                            "subject": subject,
                            "sequence": sequence,
                            "view": view,
                        }
                    )
                else:
                    missing.append(pkl_path)

    if missing:
        print(f"[WARNING] Missing {len(missing)} expected .pkl files.")
        for path in missing[:10]:
            print(f"          {path}")
        if len(missing) > 10:
            print("          ...")

    return samples, missing


def condition_and_sequence_number(sequence_name: str) -> tuple[str, int]:
    condition, number = sequence_name.split("-")
    return condition, int(number)


train_samples, train_missing = build_samples(
    TRAIN_SUBJECTS,
    ALL_SEQUENCES,
    VIEWS,
)

val_samples, val_missing = build_samples(
    VAL_SUBJECTS,
    ALL_SEQUENCES,
    VIEWS,
)

if not train_samples:
    raise RuntimeError("No training files found. Check DATA_ROOT.")
if not val_samples:
    raise RuntimeError("No validation files found. Check DATA_ROOT.")


def load_raw_skeleton(path: Path) -> np.ndarray:
    with open(path, "rb") as file:
        skeleton = pickle.load(file)

    skeleton = np.asarray(skeleton, dtype=np.float32)

    if skeleton.ndim != 3:
        raise ValueError(f"Expected (T,17,3), got {skeleton.shape} in {path}")
    if skeleton.shape[1] != NUM_KEYPOINTS:
        raise ValueError(
            f"Expected {NUM_KEYPOINTS} joints, got {skeleton.shape[1]} in {path}"
        )
    if skeleton.shape[2] < INPUT_CHANNELS:
        raise ValueError(
            f"Expected x,y,confidence channels, got {skeleton.shape} in {path}"
        )

    skeleton = skeleton[:, :, :3]

    if not np.isfinite(skeleton).all():
        raise ValueError(f"NaN/Inf found in {path}")

    return skeleton


class GaitGraph2StylePadSequence:
    """
    Reflect-pad only sequences shorter than the required length.

    GaitGraph 1 assumes the input is already long enough for a 60-frame crop.
    The provided HRNet CASIA-B data contain some shorter clips, so this adapter
    uses GaitGraph2-style reflection padding rather than temporal interpolation.
    Long sequences are left untouched.
    """

    def __init__(self, sequence_length: int):
        self.sequence_length = sequence_length

    def __call__(self, data: np.ndarray) -> np.ndarray:
        input_length = data.shape[0]

        if input_length <= 0:
            raise ValueError("Skeleton sequence has zero frames")

        if input_length >= self.sequence_length:
            return data.copy()

        diff = self.sequence_length + 1 - input_length
        len_pre = int(np.ceil(diff / 2.0))
        len_post = int(diff / 2.0) + 1

        padded = data.copy()
        while len_pre > padded.shape[0] or len_post > padded.shape[0]:
            padded = np.concatenate(
                [np.flip(padded, axis=0), padded, np.flip(padded, axis=0)],
                axis=0,
            )

        pre = np.flip(padded[1:len_pre], axis=0)
        post = np.flip(padded[-1 - len_post : -1], axis=0)
        padded = np.concatenate([pre, padded, post], axis=0)

        return padded[: self.sequence_length].copy()


class SafeRandomSelectSequence:
    """Random contiguous 60-frame crop; no interpolation."""

    def __init__(self, sequence_length: int):
        self.sequence_length = sequence_length

    def __call__(self, data: np.ndarray) -> np.ndarray:
        T = data.shape[0]
        if T < self.sequence_length:
            raise ValueError(f"T={T} is shorter than {self.sequence_length}")
        if T == self.sequence_length:
            return data.copy()

        start = np.random.randint(0, T - self.sequence_length + 1)
        end = start + self.sequence_length
        return data[start:end].copy()


class SafeSelectSequenceCenter:
    """Center contiguous 60-frame crop; no interpolation."""

    def __init__(self, sequence_length: int):
        self.sequence_length = sequence_length

    def __call__(self, data: np.ndarray) -> np.ndarray:
        T = data.shape[0]
        if T < self.sequence_length:
            raise ValueError(f"T={T} is shorter than {self.sequence_length}")
        if T == self.sequence_length:
            return data.copy()

        start = (T - self.sequence_length) // 2
        end = start + self.sequence_length
        return data[start:end].copy()


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x


graph = Graph("coco")

# Training follows the current GaitGraph-style adapter:
# two independently augmented views are produced per sample.
train_transform = Compose(
    [
        GaitGraph2StylePadSequence(SEQ_LEN),
        MirrorPoses(MIRROR_PROBABILITY),
        FlipSequence(REVERSE_PROBABILITY),
        SafeRandomSelectSequence(SEQ_LEN),
        PointNoise(std=POINT_NOISE_STD),
        JointNoise(std=JOINT_NOISE_STD),
        MultiInput(graph.connect_joint, enabled=False),
        ToTensor(),
    ]
)

# Validation keeps the deterministic evaluation preprocessing:
# pad if necessary -> center 60-frame crop -> MultiInput -> tensor.
eval_transform = Compose(
    [
        GaitGraph2StylePadSequence(SEQ_LEN),
        SafeSelectSequenceCenter(SEQ_LEN),
        MultiInput(graph.connect_joint, enabled=False),
        ToTensor(),
    ]
)


def make_two_augmented_views(skeleton: np.ndarray):
    view1 = train_transform(skeleton.copy())
    view2 = train_transform(skeleton.copy())
    return view1, view2


subject_to_label = {subject: index for index, subject in enumerate(TRAIN_SUBJECTS)}


class CASIABGaitGraphTrainDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        skeleton = load_raw_skeleton(sample["path"])
        view1, view2 = make_two_augmented_views(skeleton)
        label = subject_to_label[sample["subject"]]

        return (view1, view2), torch.tensor(label, dtype=torch.long)


class CASIABGaitGraphEvalDataset(Dataset):
    CONDITION_CODE = {"nm": 0, "bg": 1, "cl": 2}

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        skeleton = load_raw_skeleton(sample["path"])
        clip = eval_transform(skeleton)

        condition, sequence_number = condition_and_sequence_number(sample["sequence"])

        return (
            clip,
            int(sample["subject"]),
            self.CONDITION_CODE[condition],
            sequence_number,
            int(sample["view"]),
        )


class FixedIdentityBalancedBatchSampler(Sampler[list[int]]):
    """
    Fixed P x K batches for comparable SupCon loss evaluation.

    Every batch contains exactly P identities and exactly K clips per identity.
    The batches are generated once from a fixed seed and then reused unchanged
    at every epoch, so changes in the loss curve come from the model rather than
    from changing batch composition.
    """

    def __init__(
        self,
        samples,
        identities_per_batch: int,
        samples_per_identity: int,
        num_batches: int,
        seed: int,
    ):
        self.identities_per_batch = identities_per_batch
        self.samples_per_identity = samples_per_identity
        self.num_batches = num_batches

        indices_by_subject: dict[str, list[int]] = {}
        for index, sample in enumerate(samples):
            indices_by_subject.setdefault(sample["subject"], []).append(index)

        subjects = sorted(indices_by_subject)
        if identities_per_batch > len(subjects):
            raise ValueError(
                f"Need P={identities_per_batch} identities per loss-eval batch, "
                f"but dataset has only {len(subjects)} identities."
            )

        too_small = [
            subject
            for subject, indices in indices_by_subject.items()
            if len(indices) < samples_per_identity
        ]
        if too_small:
            raise ValueError(
                f"Some identities have fewer than K={samples_per_identity} clips: "
                f"{too_small[:10]}"
            )

        rng = random.Random(seed)
        batches: list[list[int]] = []

        for _ in range(num_batches):
            if identities_per_batch == len(subjects):
                selected_subjects = subjects.copy()
                rng.shuffle(selected_subjects)
            else:
                selected_subjects = rng.sample(subjects, identities_per_batch)

            batch = []
            for subject in selected_subjects:
                batch.extend(
                    rng.sample(indices_by_subject[subject], samples_per_identity)
                )
            batches.append(batch)

        self._batches = batches

    def __iter__(self):
        # Return fresh lists so a DataLoader cannot mutate the stored batches.
        return iter([batch.copy() for batch in self._batches])

    def __len__(self):
        return len(self._batches)


train_dataset = CASIABGaitGraphTrainDataset(train_samples)
train_eval_dataset = CASIABGaitGraphEvalDataset(train_samples)
val_dataset = CASIABGaitGraphEvalDataset(val_samples)

# Actual optimization loader: unchanged GaitGraph-style shuffled + augmented data.
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=False,
)

# Full deterministic validation loader used ONLY for Rank-1 embedding evaluation.
val_rank1_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)

# Train-side Rank-1 on a FIXED subset of training identities, evaluated with the
# same gallery/probe protocol and the same identity count as validation (15).
# This gives an apples-to-apples "train accuracy vs validation accuracy" curve.
# (The in-batch retrieval accuracy is a different metric and is kept separately.)
TRAIN_RANK1_SUBSET_SUBJECTS = TRAIN_SUBJECTS[
    : len(VAL_SUBJECTS) if PER_EPOCH_EVAL else 15
]
_train_rank1_subset_set = set(TRAIN_RANK1_SUBSET_SUBJECTS)
train_rank1_subset_samples = [
    sample for sample in train_samples if sample["subject"] in _train_rank1_subset_set
]
train_rank1_subset_loader = DataLoader(
    CASIABGaitGraphEvalDataset(train_rank1_subset_samples),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)
TRAIN_RANK1_SUBSET_RANGE_STR = (
    f"{TRAIN_RANK1_SUBSET_SUBJECTS[0]}-{TRAIN_RANK1_SUBSET_SUBJECTS[-1]}"
)

# Fixed, matched P x K loaders used ONLY for comparable SupCon loss curves.
train_loss_batch_sampler = FixedIdentityBalancedBatchSampler(
    train_samples,
    identities_per_batch=LOSS_EVAL_IDENTITIES_PER_BATCH,
    samples_per_identity=LOSS_EVAL_SAMPLES_PER_IDENTITY,
    num_batches=LOSS_EVAL_NUM_BATCHES,
    seed=LOSS_EVAL_SEED,
)
val_loss_batch_sampler = FixedIdentityBalancedBatchSampler(
    val_samples,
    identities_per_batch=LOSS_EVAL_IDENTITIES_PER_BATCH,
    samples_per_identity=LOSS_EVAL_SAMPLES_PER_IDENTITY,
    num_batches=LOSS_EVAL_NUM_BATCHES,
    seed=LOSS_EVAL_SEED + 1,
)

train_loss_loader = DataLoader(
    train_eval_dataset,
    batch_sampler=train_loss_batch_sampler,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)
val_loss_loader = DataLoader(
    val_dataset,
    batch_sampler=val_loss_batch_sampler,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)


# =============================================================================
# Model
# =============================================================================

(example_views, example_label) = train_dataset[0]
example_view1, example_view2 = example_views

print("=" * 84)
print("CASIA-B GAITGRAPH — TRAIN + VALIDATION DEVELOPMENT EXPERIMENT")
print("=" * 84)
print(f"Experiment:              {EXPERIMENT_MODE}")
print(f"Official GaitGraph repo: {GAITGRAPH_REPO}")
print(f"Dataset root:            {DATA_ROOT}")
print(f"Device:                  {DEVICE}")
print("Short clips:             reflection-pad to 60 (GaitGraph2-style adapter)")
print(f"Train subjects:          {TRAIN_RANGE_STR}")
print(f"Split mode:              {SPLIT}")
if PER_EPOCH_EVAL:
    print(
        f"Train Rank-1 subset:     {TRAIN_RANK1_SUBSET_RANGE_STR} ({len(train_rank1_subset_samples)} clips)"
    )
print(f"Eval ({EVAL_LABEL}) subjects: {EVAL_RANGE_STR}")
if SPLIT == "final":
    print(
        "*** FINAL MODE: the reserved TEST set 075-124 WILL be evaluated once at the end. ***"
    )
print("Reserved final test:     075-124 (NOT evaluated in this script)")
print(
    f"Train clips found:       {len(train_samples)} / {len(TRAIN_SUBJECTS) * 10 * 11}"
)
print(f"Eval clips found:        {len(val_samples)} / {len(VAL_SUBJECTS) * 10 * 11}")
print(f"One augmented view:      {tuple(example_view1.shape)}")
print("Expected model input:    (1, 3, 60, 17)")
print(f"Example training label:  {example_label.item()}")
print(f"Comparable loss policy:  {COMPARABLE_SUPCON_POLICY}")
print(
    f"Loss-eval batches:        {LOSS_EVAL_NUM_BATCHES} x "
    f"({LOSS_EVAL_IDENTITIES_PER_BATCH} identities x "
    f"{LOSS_EVAL_SAMPLES_PER_IDENTITY} clips)"
)
print()

A = torch.tensor(graph.A, dtype=torch.float32, requires_grad=False)

model = ResGCNv1.create(
    NETWORK_NAME,
    A=A,
    num_class=EMBEDDING_DIM,
    num_input=1,
    num_channel=3,
    parts=graph.parts,
).to(DEVICE)

criterion = SupConLoss(temperature=SUPCON_TEMPERATURE).to(DEVICE)

EVAL_ONLY_SOURCE_EPOCH = None
if EVAL_ONLY_CHECKPOINT is not None:
    _ckpt = torch.load(EVAL_ONLY_CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(_ckpt["model_state_dict"])
    EVAL_ONLY_SOURCE_EPOCH = _ckpt.get("epoch")
    print(
        f"Loaded weights from {EVAL_ONLY_CHECKPOINT} "
        f"(trained epoch {EVAL_ONLY_SOURCE_EPOCH}, experiment {_ckpt.get('experiment_mode', '?')})"
    )
    del _ckpt

parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model:                   {NETWORK_NAME}")
print(f"Embedding dimension:     {EMBEDDING_DIM}")
print(f"Trainable parameters:    {parameter_count:,}")
print(f"SupCon temperature:      {SUPCON_TEMPERATURE}")
print()


# =============================================================================
# Rank-1 evaluation helpers
# =============================================================================


def evaluate_casia_b_rank1(embeddings, collect_predictions: bool = False):
    """
    Evaluate CASIA-B cross-view Rank-1.

    Gallery: nm-01..04
    Probe:   NM nm-05..06, BG bg-01..02, CL cl-01..02
    Identical gallery/probe camera views are excluded from the reported result.
    """

    view_angles = [int(v) for v in VIEWS]

    gallery = {
        key: value for key, value in embeddings.items() if key[1] == 0 and key[2] <= 4
    }

    probes = {
        "NM#5-6": {
            key: value
            for key, value in embeddings.items()
            if key[1] == 0 and key[2] >= 5
        },
        "BG#1-2": {key: value for key, value in embeddings.items() if key[1] == 1},
        "CL#1-2": {key: value for key, value in embeddings.items() if key[1] == 2},
    }

    probe_names = list(probes.keys())
    correct = np.zeros((3, 11, 11), dtype=np.float64)
    total = np.zeros((3, 11, 11), dtype=np.float64)

    predictions_by_condition = {
        probe_name: {"true": [], "pred": []} for probe_name in probe_names
    }

    for gallery_index, gallery_angle in enumerate(view_angles):
        gallery_at_angle = {
            key: value for key, value in gallery.items() if key[3] == gallery_angle
        }

        if not gallery_at_angle:
            print(f"[WARNING] No gallery samples for view {gallery_angle:03d}.")
            continue

        gallery_keys = list(gallery_at_angle.keys())
        gallery_vectors = np.stack(
            [gallery_at_angle[key] for key in gallery_keys],
            axis=0,
        )

        for probe_index, probe_name in enumerate(probe_names):
            for key, probe_embedding in probes[probe_name].items():
                true_subject, _, _, probe_angle = key
                probe_view_index = view_angles.index(probe_angle)

                distances = np.linalg.norm(
                    gallery_vectors - probe_embedding,
                    ord=2,
                    axis=1,
                )

                nearest_index = int(np.argmin(distances))
                predicted_subject = gallery_keys[nearest_index][0]

                if predicted_subject == true_subject:
                    correct[
                        probe_index,
                        gallery_index,
                        probe_view_index,
                    ] += 1

                total[
                    probe_index,
                    gallery_index,
                    probe_view_index,
                ] += 1

                if collect_predictions and gallery_angle != probe_angle:
                    predictions_by_condition[probe_name]["true"].append(true_subject)
                    predictions_by_condition[probe_name]["pred"].append(
                        predicted_subject
                    )

    accuracy = np.divide(
        correct,
        total,
        out=np.full_like(correct, np.nan),
        where=total > 0,
    )

    rank1_by_view = np.zeros((3, 11), dtype=np.float64)

    for probe_index in range(3):
        for probe_view_index in range(11):
            values = []
            for gallery_index in range(11):
                if gallery_index == probe_view_index:
                    continue
                value = accuracy[probe_index, gallery_index, probe_view_index]
                if not np.isnan(value):
                    values.append(value)

            rank1_by_view[probe_index, probe_view_index] = (
                float(np.mean(values)) if values else np.nan
            )

    rank1_means = np.nanmean(rank1_by_view, axis=1)
    rank1_macro_mean = float(np.nanmean(rank1_means))

    return {
        "probe_names": probe_names,
        "rank1_by_view": rank1_by_view,
        "rank1_means": rank1_means,
        "rank1_macro_mean": rank1_macro_mean,
        "predictions_by_condition": predictions_by_condition,
    }


# =============================================================================
# Validation: deterministic SupCon loss + Rank-1 in one pass
# =============================================================================


@torch.no_grad()
def compute_comparable_supcon_loss(loader, desc: str):
    """
    Compute SupCon loss under the SAME deterministic evaluation protocol for
    both training identities and validation identities.

    The loader must use the fixed P x K identity-balanced batch sampler.
    Each clip contributes two deterministic views:
      1) center-cropped clip
      2) temporal reverse of the same center-cropped clip

    This loss is intended for train-vs-validation generalization curves.
    It is deliberately separate from the stochastic optimization loss.
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0

    for clips, subjects, _conditions, _sequence_numbers, _views in tqdm(
        loader,
        desc=desc,
        unit="batch",
        leave=False,
    ):
        clips = clips.to(DEVICE, non_blocking=True)
        labels = subjects.to(DEVICE, dtype=torch.long, non_blocking=True)

        reversed_clips = torch.flip(clips, dims=[3])
        points = torch.cat([clips, reversed_clips], dim=0)
        batch_size = clips.size(0)

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=USE_AMP,
        ):
            features = model(points)
            f1, f2 = torch.split(features, [batch_size, batch_size], dim=0)
            contrastive_features = torch.stack([f1, f2], dim=1)
            loss = criterion(contrastive_features, labels)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite comparable SupCon loss in {desc}: {loss.item()}"
            )

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError(f"{desc} loader produced zero samples.")

    return total_loss / total_samples


@torch.no_grad()
def train_subset_rank1(desc: str):
    """Gallery/probe Rank-1 on the fixed training-identity subset (dev mode only)."""
    embeddings = collect_eval_embeddings(train_rank1_subset_loader, desc=desc)
    result = evaluate_casia_b_rank1(embeddings, collect_predictions=False)
    return result["rank1_means"], result["rank1_macro_mean"]


@torch.no_grad()
def collect_eval_embeddings(loader, desc: str):
    """Collect deterministic center-crop embeddings for detailed evaluation."""

    model.eval()
    embeddings: dict[tuple[int, int, int, int], np.ndarray] = {}

    for clips, subjects, conditions, sequence_numbers, views in tqdm(
        loader,
        desc=desc,
        unit="batch",
    ):
        clips = clips.to(DEVICE, non_blocking=True)

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=USE_AMP,
        ):
            embedding_forward = model(clips)

            if USE_EVAL_TIME_REVERSE:
                reversed_clips = torch.flip(clips, dims=[3])
                embedding_reverse = model(reversed_clips)
                output = (embedding_forward + embedding_reverse) / 2.0
            else:
                output = embedding_forward

        output = output.float().cpu().numpy()

        for i in range(output.shape[0]):
            key = (
                int(subjects[i]),
                int(conditions[i]),
                int(sequence_numbers[i]),
                int(views[i]),
            )
            embeddings[key] = output[i]

    return embeddings


# =============================================================================
# History + checkpoint helpers
# =============================================================================

HISTORY_FIELDNAMES = [
    "epoch",
    "phase",
    "phase_epoch",
    "learning_rate",
    "train_supcon_loss",
    "train_eval_supcon_loss",
    "train_retrieval_accuracy",
    "val_supcon_loss",
    "val_nm_rank1_percent",
    "val_bg_rank1_percent",
    "val_cl_rank1_percent",
    "val_mean_rank1_percent",
    "train_subset_nm_rank1_percent",
    "train_subset_bg_rank1_percent",
    "train_subset_cl_rank1_percent",
    "train_subset_mean_rank1_percent",
]


def write_training_history(history):
    """Write after every epoch so a Colab disconnect does not erase the table."""

    temp_path = TRAINING_HISTORY_PATH.with_suffix(".csv.tmp")
    with open(temp_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(history)
    temp_path.replace(TRAINING_HISTORY_PATH)


def checkpoint_payload(
    *,
    epoch: int,
    phase_name: str,
    phase_epoch: int,
    metrics: dict,
    optimizer: torch.optim.Optimizer,
):
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "phase": phase_name,
        "phase_epoch": phase_epoch,
        "network_name": NETWORK_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "train_subjects": TRAIN_SUBJECTS,
        "validation_subjects": VAL_SUBJECTS,
        "reserved_test_subjects": RESERVED_TEST_SUBJECTS,
        "sequence_length": SEQ_LEN,
        "short_sequence_policy": "GaitGraph2-style reflection padding for T<60",
        "experiment_mode": EXPERIMENT_MODE,
        "phase1_epochs": PHASE1_EPOCHS,
        "phase1_max_lr": PHASE1_MAX_LR,
        "phase2_epochs": PHASE2_EPOCHS,
        "phase2_max_lr": PHASE2_MAX_LR,
        "weight_decay": WEIGHT_DECAY,
        "supcon_temperature": SUPCON_TEMPERATURE,
        "comparable_supcon_policy": COMPARABLE_SUPCON_POLICY,
        "loss_eval_identities_per_batch": LOSS_EVAL_IDENTITIES_PER_BATCH,
        "loss_eval_samples_per_identity": LOSS_EVAL_SAMPLES_PER_IDENTITY,
        "loss_eval_num_batches": LOSS_EVAL_NUM_BATCHES,
        "metrics": metrics,
        "seed": SEED,
    }


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    phase_name: str,
    phase_epoch: int,
    metrics: dict,
    optimizer: torch.optim.Optimizer,
):
    torch.save(
        checkpoint_payload(
            epoch=epoch,
            phase_name=phase_name,
            phase_epoch=phase_epoch,
            metrics=metrics,
            optimizer=optimizer,
        ),
        path,
    )


# =============================================================================
# Training
# =============================================================================


def run_training_phase(
    phase_name: str,
    epochs: int,
    max_lr: float,
    optimizer: torch.optim.Optimizer,
    global_epoch_start: int,
    history: list,
    best_state: dict,
):
    if epochs <= 0:
        return global_epoch_start, history, best_state

    steps_this_epoch = (
        len(train_loader)
        if MAX_BATCHES_PER_EPOCH is None
        else min(len(train_loader), MAX_BATCHES_PER_EPOCH)
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=epochs,
        steps_per_epoch=steps_this_epoch,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP,
    )

    global_epoch = global_epoch_start

    print("=" * 84)
    print(f"{phase_name}: {epochs} epochs, OneCycle max_lr={max_lr:g}")
    print("=" * 84)

    for phase_epoch in range(1, epochs + 1):
        global_epoch += 1
        model.train()

        total_loss = 0.0
        total_samples = 0
        retrieval_correct = 0
        retrieval_total = 0

        progress = tqdm(
            train_loader,
            desc=(f"{phase_name} {phase_epoch}/{epochs} (global {global_epoch})"),
            unit="batch",
        )

        for batch_index, ((view1, view2), labels) in enumerate(progress, start=1):
            if (
                MAX_BATCHES_PER_EPOCH is not None
                and batch_index > MAX_BATCHES_PER_EPOCH
            ):
                break

            view1 = view1.to(DEVICE, non_blocking=True)
            view2 = view2.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            batch_size = labels.size(0)
            points = torch.cat([view1, view2], dim=0)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP,
            ):
                features = model(points)

                f1, f2 = torch.split(
                    features,
                    [batch_size, batch_size],
                    dim=0,
                )

                contrastive_features = torch.stack([f1, f2], dim=1)
                loss = criterion(contrastive_features, labels)

            # Secondary training diagnostic retained from the previous script.
            with torch.no_grad():
                retrieval_features = features.detach().float()
                retrieval_labels = torch.cat([labels, labels], dim=0)

                distances = torch.cdist(
                    retrieval_features,
                    retrieval_features,
                    p=2,
                )
                distances.fill_diagonal_(float("inf"))

                indices = torch.arange(batch_size, device=distances.device)
                distances[indices, indices + batch_size] = float("inf")
                distances[indices + batch_size, indices] = float("inf")

                same_identity = retrieval_labels[:, None] == retrieval_labels[None, :]
                same_identity.fill_diagonal_(False)
                same_identity[indices, indices + batch_size] = False
                same_identity[indices + batch_size, indices] = False

                valid = same_identity.any(dim=1)
                nearest_indices = distances.argmin(dim=1)
                predicted_labels = retrieval_labels[nearest_indices]

                retrieval_correct += (
                    ((predicted_labels == retrieval_labels) & valid).sum().item()
                )
                retrieval_total += valid.sum().item()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            running_retrieval_accuracy = (
                retrieval_correct / retrieval_total
                if retrieval_total > 0
                else float("nan")
            )

            progress.set_postfix(
                train_loss=f"{total_loss / total_samples:.4f}",
                retrieval=f"{running_retrieval_accuracy:.2%}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        if total_samples == 0:
            raise RuntimeError("Training epoch processed zero samples.")

        train_loss = total_loss / total_samples
        train_retrieval_accuracy = (
            retrieval_correct / retrieval_total if retrieval_total > 0 else float("nan")
        )

        # ----------------------------
        # Validation after every epoch
        # ----------------------------
        # Comparable train/validation loss: same deterministic preprocessing,
        # same P x K batch composition, and model.eval() for BOTH datasets.
        train_eval_loss = compute_comparable_supcon_loss(
            train_loss_loader,
            desc="Train eval SupCon",
        )
        if PER_EPOCH_EVAL:
            val_loss = compute_comparable_supcon_loss(
                val_loss_loader,
                desc="Validation eval SupCon",
            )

            # Rank-1 still uses every validation sequence in the official
            # gallery/probe protocol; it is intentionally separate from the
            # sampled loss diagnostic.
            val_embeddings = collect_eval_embeddings(
                val_rank1_loader,
                desc="Validation Rank-1 embeddings",
            )
            val_result = evaluate_casia_b_rank1(
                val_embeddings, collect_predictions=False
            )
            val_rank1_means = val_result["rank1_means"]
            val_rank1_macro_mean = val_result["rank1_macro_mean"]

            # Same protocol, same identity count, but on TRAINING identities.
            train_sub_rank1_means, train_sub_rank1_macro_mean = train_subset_rank1(
                desc="Train-subset Rank-1 embeddings",
            )
        else:
            # SPLIT="final": the test set is never evaluated during training.
            val_loss = float("nan")
            val_rank1_means = np.full(3, np.nan)
            val_rank1_macro_mean = float("nan")
            train_sub_rank1_means = np.full(3, np.nan)
            train_sub_rank1_macro_mean = float("nan")

        learning_rate = float(scheduler.get_last_lr()[0])

        row = {
            "epoch": global_epoch,
            "phase": phase_name,
            "phase_epoch": phase_epoch,
            "learning_rate": f"{learning_rate:.12g}",
            "train_supcon_loss": f"{train_loss:.8f}",
            "train_eval_supcon_loss": f"{train_eval_loss:.8f}",
            "train_retrieval_accuracy": f"{train_retrieval_accuracy:.8f}",
            "val_supcon_loss": f"{val_loss:.8f}",
            "val_nm_rank1_percent": f"{val_rank1_means[0] * 100.0:.6f}",
            "val_bg_rank1_percent": f"{val_rank1_means[1] * 100.0:.6f}",
            "val_cl_rank1_percent": f"{val_rank1_means[2] * 100.0:.6f}",
            "val_mean_rank1_percent": f"{val_rank1_macro_mean * 100.0:.6f}",
            "train_subset_nm_rank1_percent": f"{train_sub_rank1_means[0] * 100.0:.6f}",
            "train_subset_bg_rank1_percent": f"{train_sub_rank1_means[1] * 100.0:.6f}",
            "train_subset_cl_rank1_percent": f"{train_sub_rank1_means[2] * 100.0:.6f}",
            "train_subset_mean_rank1_percent": f"{train_sub_rank1_macro_mean * 100.0:.6f}",
        }
        history.append(row)
        write_training_history(history)

        metrics = {
            "train_supcon_loss": float(train_loss),
            "train_eval_supcon_loss": float(train_eval_loss),
            "train_retrieval_accuracy": float(train_retrieval_accuracy),
            "val_supcon_loss": float(val_loss),
            "val_nm_rank1_percent": float(val_rank1_means[0] * 100.0),
            "val_bg_rank1_percent": float(val_rank1_means[1] * 100.0),
            "val_cl_rank1_percent": float(val_rank1_means[2] * 100.0),
            "val_mean_rank1_percent": float(val_rank1_macro_mean * 100.0),
            "learning_rate": learning_rate,
        }

        # No early stopping: these checkpoints do not interrupt training.
        # In SPLIT="final" val_* are NaN, so neither branch ever fires.
        if PER_EPOCH_EVAL and val_loss < best_state["val_loss"]:
            best_state["val_loss"] = float(val_loss)
            best_state["val_loss_epoch"] = global_epoch
            save_checkpoint(
                BEST_VAL_LOSS_CHECKPOINT,
                epoch=global_epoch,
                phase_name=phase_name,
                phase_epoch=phase_epoch,
                metrics=metrics,
                optimizer=optimizer,
            )
            print(
                f"  -> new best validation loss {val_loss:.6f} "
                f"at epoch {global_epoch}; saved {BEST_VAL_LOSS_CHECKPOINT.name}"
            )

        if PER_EPOCH_EVAL and val_rank1_macro_mean > best_state["val_rank1"]:
            best_state["val_rank1"] = float(val_rank1_macro_mean)
            best_state["val_rank1_epoch"] = global_epoch
            save_checkpoint(
                BEST_VAL_RANK1_CHECKPOINT,
                epoch=global_epoch,
                phase_name=phase_name,
                phase_epoch=phase_epoch,
                metrics=metrics,
                optimizer=optimizer,
            )
            print(
                f"  -> new best validation mean Rank-1 "
                f"{val_rank1_macro_mean * 100.0:.2f}% at epoch {global_epoch}; "
                f"saved {BEST_VAL_RANK1_CHECKPOINT.name}"
            )

        print(
            f"global_epoch={global_epoch:3d} | "
            f"{phase_name} epoch={phase_epoch:3d}/{epochs} | "
            f"train_opt_loss={train_loss:.5f} | "
            f"train_eval_loss={train_eval_loss:.5f} | "
            f"val_eval_loss={val_loss:.5f} | "
            f"val_rank1 NM={val_rank1_means[0] * 100.0:6.2f}% "
            f"BG={val_rank1_means[1] * 100.0:6.2f}% "
            f"CL={val_rank1_means[2] * 100.0:6.2f}% "
            f"mean={val_rank1_macro_mean * 100.0:6.2f}% | "
            f"train_subset_rank1 mean={train_sub_rank1_macro_mean * 100.0:6.2f}% | "
            f"lr={learning_rate:.3e}"
        )
        if RUN_UNTIL_EPOCH is not None and global_epoch >= RUN_UNTIL_EPOCH:
            print(
                f"[INFO] Reached selected stopping epoch "
                f"{RUN_UNTIL_EPOCH}; stopping training."
            )
            break

    return global_epoch, history, best_state


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=PHASE1_MAX_LR,
    weight_decay=WEIGHT_DECAY,
)

history = []
best_state = {
    "val_loss": float("inf"),
    "val_loss_epoch": None,
    "val_rank1": float("-inf"),
    "val_rank1_epoch": None,
}
global_epoch = 0

# -----------------------------------------------------------------------------
# Epoch-0 baseline BEFORE any optimizer update.
# This is useful when checking whether train/validation losses start on the same
# scale.  The stochastic training loss/retrieval fields are NaN because no
# training epoch has happened yet.
# -----------------------------------------------------------------------------
print("=" * 84)
print("EPOCH-0 COMPARABLE LOSS BASELINE (before training)")
print("=" * 84)
initial_train_eval_loss = compute_comparable_supcon_loss(
    train_loss_loader,
    desc="Epoch 0 train eval SupCon",
)
if PER_EPOCH_EVAL:
    initial_val_loss = compute_comparable_supcon_loss(
        val_loss_loader,
        desc="Epoch 0 validation eval SupCon",
    )
    initial_val_embeddings = collect_eval_embeddings(
        val_rank1_loader,
        desc="Epoch 0 validation Rank-1 embeddings",
    )
    initial_val_result = evaluate_casia_b_rank1(
        initial_val_embeddings,
        collect_predictions=False,
    )
    initial_val_rank1_means = initial_val_result["rank1_means"]
    initial_val_rank1_macro_mean = initial_val_result["rank1_macro_mean"]
    initial_train_sub_means, initial_train_sub_macro = train_subset_rank1(
        desc="Epoch 0 train-subset Rank-1 embeddings",
    )
else:
    initial_val_loss = float("nan")
    initial_val_rank1_means = np.full(3, np.nan)
    initial_val_rank1_macro_mean = float("nan")
    initial_train_sub_means = np.full(3, np.nan)
    initial_train_sub_macro = float("nan")

initial_row = {
    "epoch": 0,
    "phase": "initial",
    "phase_epoch": 0,
    "learning_rate": f"{optimizer.param_groups[0]['lr']:.12g}",
    "train_supcon_loss": "nan",
    "train_eval_supcon_loss": f"{initial_train_eval_loss:.8f}",
    "train_retrieval_accuracy": "nan",
    "val_supcon_loss": f"{initial_val_loss:.8f}",
    "val_nm_rank1_percent": f"{initial_val_rank1_means[0] * 100.0:.6f}",
    "val_bg_rank1_percent": f"{initial_val_rank1_means[1] * 100.0:.6f}",
    "val_cl_rank1_percent": f"{initial_val_rank1_means[2] * 100.0:.6f}",
    "val_mean_rank1_percent": f"{initial_val_rank1_macro_mean * 100.0:.6f}",
    "train_subset_nm_rank1_percent": f"{initial_train_sub_means[0] * 100.0:.6f}",
    "train_subset_bg_rank1_percent": f"{initial_train_sub_means[1] * 100.0:.6f}",
    "train_subset_cl_rank1_percent": f"{initial_train_sub_means[2] * 100.0:.6f}",
    "train_subset_mean_rank1_percent": f"{initial_train_sub_macro * 100.0:.6f}",
}
history.append(initial_row)
write_training_history(history)
print(
    f"epoch=0 | train_eval_loss={initial_train_eval_loss:.5f} | "
    f"val_eval_loss={initial_val_loss:.5f} | "
    f"val_rank1_mean={initial_val_rank1_macro_mean * 100.0:.2f}%"
)
print()

# ----------------------------
# Cycle 1
# ----------------------------
global_epoch, history, best_state = run_training_phase(
    "cycle-1",
    PHASE1_EPOCHS,
    PHASE1_MAX_LR,
    optimizer,
    global_epoch,
    history,
    best_state,
)

phase1_metrics = {
    key: value
    for key, value in history[-1].items()
    if key not in {"phase", "phase_epoch"}
}
save_checkpoint(
    PHASE1_CHECKPOINT,
    epoch=global_epoch,
    phase_name="cycle-1",
    phase_epoch=int(history[-1]["phase_epoch"]),
    metrics=phase1_metrics,
    optimizer=optimizer,
)
print(f"Saved cycle-1 checkpoint: {PHASE1_CHECKPOINT}")

# ----------------------------
# Cycle 2
# ----------------------------
if PHASE2_EPOCHS > 0 and (RUN_UNTIL_EPOCH is None or global_epoch < RUN_UNTIL_EPOCH):
    for param_group in optimizer.param_groups:
        param_group["lr"] = PHASE2_MAX_LR

    global_epoch, history, best_state = run_training_phase(
        "cycle-2",
        PHASE2_EPOCHS,
        PHASE2_MAX_LR,
        optimizer,
        global_epoch,
        history,
        best_state,
    )

# ----------------------------
# Final checkpoint
# ----------------------------
final_row = history[-1]
final_metrics = {
    "train_supcon_loss": float(final_row["train_supcon_loss"]),
    "train_eval_supcon_loss": float(final_row["train_eval_supcon_loss"]),
    "train_retrieval_accuracy": float(final_row["train_retrieval_accuracy"]),
    "val_supcon_loss": float(final_row["val_supcon_loss"]),
    "val_nm_rank1_percent": float(final_row["val_nm_rank1_percent"]),
    "val_bg_rank1_percent": float(final_row["val_bg_rank1_percent"]),
    "val_cl_rank1_percent": float(final_row["val_cl_rank1_percent"]),
    "val_mean_rank1_percent": float(final_row["val_mean_rank1_percent"]),
    "learning_rate": float(final_row["learning_rate"]),
}
save_checkpoint(
    FINAL_CHECKPOINT,
    epoch=global_epoch,
    phase_name=final_row["phase"],
    phase_epoch=int(final_row["phase_epoch"]),
    metrics=final_metrics,
    optimizer=optimizer,
)
print(f"Saved final checkpoint: {FINAL_CHECKPOINT}")


# =============================================================================
# Training-history plots
# =============================================================================


def history_float(key: str):
    return np.asarray([float(row[key]) for row in history], dtype=np.float64)


epochs = history_float("epoch")
train_optimization_losses = history_float("train_supcon_loss")
train_eval_losses = history_float("train_eval_supcon_loss")
val_losses = history_float("val_supcon_loss")
train_retrieval = history_float("train_retrieval_accuracy")
val_nm = history_float("val_nm_rank1_percent")
val_bg = history_float("val_bg_rank1_percent")
val_cl = history_float("val_cl_rank1_percent")
val_mean = history_float("val_mean_rank1_percent")
train_sub_nm = history_float("train_subset_nm_rank1_percent")
train_sub_bg = history_float("train_subset_bg_rank1_percent")
train_sub_cl = history_float("train_subset_cl_rank1_percent")
train_sub_mean = history_float("train_subset_mean_rank1_percent")

# 0) Train vs validation ACCURACY on one axis, same gallery/probe protocol,
#    same number of identities (15 train identities vs 15 validation identities).
train_val_rank1_path = None
if PER_EPOCH_EVAL:
    fig = plt.figure(figsize=(9, 5.5))
    plt.plot(
        epochs,
        train_sub_mean,
        label=f"Train Rank-1 mean (subjects {TRAIN_RANK1_SUBSET_RANGE_STR})",
    )
    plt.plot(
        epochs, val_mean, label=f"Validation Rank-1 mean (subjects {EVAL_RANGE_STR})"
    )
    plt.plot(epochs, train_sub_cl, linestyle=":", label="Train Rank-1 CL")
    plt.plot(epochs, val_cl, linestyle=":", label="Validation Rank-1 CL")
    plt.plot(
        epochs,
        train_retrieval * 100.0,
        alpha=0.35,
        label="In-batch train retrieval accuracy (different metric)",
    )
    if PHASE2_EPOCHS > 0:
        plt.axvline(PHASE1_EPOCHS, linestyle="--", color="gray", label="Phase boundary")
    plt.xlabel("Epoch")
    plt.ylabel("Rank-1 (%)")
    plt.title(
        f"Train vs validation Rank-1 — same gallery/probe protocol — {EXPERIMENT_MODE}"
    )
    plt.legend()
    plt.tight_layout()
    train_val_rank1_path = OUTPUT_DIR / "train_vs_validation_rank1_by_epoch.png"
    plt.savefig(train_val_rank1_path, dpi=150)
    plt.close(fig)
    print(f"Saved train vs validation Rank-1 curve: {train_val_rank1_path}")

# 1) Apples-to-apples train-eval vs validation-eval SupCon loss.
# Both curves use the same fixed P x K sampler, deterministic preprocessing,
# model.eval(), and no_grad().
train_val_loss_path = None
if PER_EPOCH_EVAL:
    fig = plt.figure(figsize=(9, 5.5))
    plt.plot(epochs, train_eval_losses, label="Train eval SupCon loss")
    plt.plot(epochs, val_losses, label="Validation eval SupCon loss")
    if PHASE2_EPOCHS > 0:
        plt.axvline(PHASE1_EPOCHS, linestyle="--", label="Phase boundary")
    plt.xlabel("Epoch")
    plt.ylabel("Supervised contrastive loss")
    plt.title(f"GaitGraph comparable train vs validation loss — {EXPERIMENT_MODE}")
    plt.legend()
    plt.tight_layout()
    train_val_loss_path = OUTPUT_DIR / "train_validation_loss.png"
    plt.savefig(train_val_loss_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparable train/validation loss curve: {train_val_loss_path}")

# Keep the stochastic optimization loss separate so it is not mistaken for the
# directly comparable training-evaluation loss above.
fig = plt.figure(figsize=(9, 5.5))
plt.plot(epochs, train_optimization_losses, label="Training optimization SupCon loss")
if PHASE2_EPOCHS > 0:
    plt.axvline(PHASE1_EPOCHS, linestyle="--", label="Phase boundary")
plt.xlabel("Epoch")
plt.ylabel("Supervised contrastive loss")
plt.title(f"GaitGraph stochastic optimization loss — {EXPERIMENT_MODE}")
plt.legend()
plt.tight_layout()
training_optimization_loss_path = OUTPUT_DIR / "training_optimization_loss.png"
plt.savefig(training_optimization_loss_path, dpi=150)
plt.close(fig)
print(f"Saved training optimization loss curve: {training_optimization_loss_path}")

# 1b) All three loss curves on ONE axis (requested for the meeting slide).
# The optimization loss is the stochastic loss seen by the optimizer
# (model.train(), random augmentation, shuffled batches).  The two eval
# losses share the same fixed P x K batches and deterministic preprocessing.
# Any gap between "train optimization" and "train eval" is due to
# augmentation / batch composition / train-vs-eval mode, NOT generalization.
# Any gap between "train eval" and "validation eval" IS the generalization gap.
fig = plt.figure(figsize=(9, 5.5))
plt.plot(
    epochs,
    train_optimization_losses,
    label="Train optimization loss (stochastic, model.train())",
    alpha=0.6,
)
plt.plot(epochs, train_eval_losses, label="Train eval loss (fixed P x K, model.eval())")
if PER_EPOCH_EVAL:
    plt.plot(
        epochs, val_losses, label="Validation eval loss (fixed P x K, model.eval())"
    )
if PHASE2_EPOCHS > 0:
    plt.axvline(PHASE1_EPOCHS, linestyle="--", color="gray", label="Phase boundary")
plt.xlabel("Epoch")
plt.ylabel("Supervised contrastive loss")
plt.title(f"GaitGraph SupCon losses — one axis — {EXPERIMENT_MODE} ({SPLIT})")
plt.legend()
plt.tight_layout()
all_losses_path = OUTPUT_DIR / "train_validation_loss_all_three.png"
plt.savefig(all_losses_path, dpi=150)
plt.close(fig)
print(f"Saved three-curve loss figure: {all_losses_path}")

# 2) Retain previous secondary training retrieval curve
fig = plt.figure(figsize=(9, 5.5))
plt.plot(epochs, train_retrieval * 100.0, label="Train retrieval accuracy")
if PHASE2_EPOCHS > 0:
    plt.axvline(PHASE1_EPOCHS, linestyle="--", label="Phase boundary")
plt.xlabel("Epoch")
plt.ylabel("Retrieval accuracy (%)")
plt.title(f"GaitGraph training retrieval accuracy — {EXPERIMENT_MODE}")
plt.legend()
plt.tight_layout()
retrieval_curve_path = OUTPUT_DIR / "training_retrieval_accuracy.png"
plt.savefig(retrieval_curve_path, dpi=150)
plt.close(fig)
print(f"Saved training retrieval curve: {retrieval_curve_path}")

# 3) Validation Rank-1 across epoch: NM, BG, CL, macro mean (dev split only)
val_rank1_epoch_path = None
if PER_EPOCH_EVAL:
    fig = plt.figure(figsize=(9, 5.5))
    plt.plot(epochs, val_nm, label="NM")
    plt.plot(epochs, val_bg, label="BG")
    plt.plot(epochs, val_cl, label="CL")
    plt.plot(epochs, val_mean, label="Mean")
    if PHASE2_EPOCHS > 0:
        plt.axvline(PHASE1_EPOCHS, linestyle="--", label="Phase boundary")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Rank-1 (%)")
    plt.title(f"GaitGraph validation Rank-1 across epochs — {EXPERIMENT_MODE}")
    plt.legend()
    plt.tight_layout()
    val_rank1_epoch_path = OUTPUT_DIR / "validation_rank1_by_epoch.png"
    plt.savefig(val_rank1_epoch_path, dpi=150)
    plt.close(fig)
    print(f"Saved validation Rank-1 epoch curve: {val_rank1_epoch_path}")


# =============================================================================
# Detailed validation evaluation from a saved checkpoint
# =============================================================================


def selected_checkpoint_path():
    if SELECTED_VALIDATION_CHECKPOINT == "best_val_loss":
        return BEST_VAL_LOSS_CHECKPOINT
    if SELECTED_VALIDATION_CHECKPOINT == "best_val_rank1":
        return BEST_VAL_RANK1_CHECKPOINT
    return FINAL_CHECKPOINT


selected_path = selected_checkpoint_path()
if not selected_path.exists():
    raise FileNotFoundError(f"Selected checkpoint not found: {selected_path}")

selected_checkpoint = torch.load(selected_path, map_location=DEVICE)
model.load_state_dict(selected_checkpoint["model_state_dict"])
selected_epoch = int(selected_checkpoint["epoch"])

print()
print("=" * 84)
print(f"DETAILED {EVAL_LABEL.upper()} EVALUATION — subjects {EVAL_RANGE_STR}")
print("=" * 84)
print(f"Checkpoint policy: {SELECTED_VALIDATION_CHECKPOINT}")
print(f"Checkpoint file:   {selected_path}")
print(f"Selected epoch:    {selected_epoch}")
if EVAL_ONLY_CHECKPOINT is not None:
    print(
        f"(evaluate-only: weights come from {EVAL_ONLY_CHECKPOINT}, trained epoch {EVAL_ONLY_SOURCE_EPOCH})"
    )

# Comparable SupCon loss on the evaluation identities, computed ONCE from the
# selected checkpoint (same fixed P x K protocol as the training curve).  In
# SPLIT="final" this is the only time the test identities touch the loss.
final_eval_supcon_loss = compute_comparable_supcon_loss(
    val_loss_loader,
    desc=f"{EVAL_LABEL} eval SupCon (selected checkpoint)",
)
final_train_eval_supcon_loss = compute_comparable_supcon_loss(
    train_loss_loader,
    desc="train eval SupCon (selected checkpoint)",
)
print(
    f"Comparable SupCon at selected epoch: train-eval={final_train_eval_supcon_loss:.6f} | "
    f"{EVAL_LABEL}-eval={final_eval_supcon_loss:.6f}"
)

val_embeddings = collect_eval_embeddings(
    val_rank1_loader,
    desc=f"Detailed validation embeddings (epoch {selected_epoch})",
)
print(
    f"{EVAL_LABEL.capitalize()} embeddings collected: {len(val_embeddings)} / {len(val_samples)}"
)

validation_result = evaluate_casia_b_rank1(
    val_embeddings,
    collect_predictions=True,
)

probe_names = validation_result["probe_names"]
rank1_by_view = validation_result["rank1_by_view"]
rank1_means = validation_result["rank1_means"]
rank1_macro_mean = validation_result["rank1_macro_mean"]
predictions_by_condition = validation_result["predictions_by_condition"]

# Detailed validation Rank-1 table by probe view.
validation_rank1_csv_path = OUTPUT_DIR / f"{EVAL_LABEL}_rank1_results.csv"
header = VIEWS + ["mean"]
with open(validation_rank1_csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["probe"] + header)

    for row_index, probe_name in enumerate(probe_names):
        values = list(rank1_by_view[row_index] * 100.0) + [
            rank1_means[row_index] * 100.0
        ]
        writer.writerow([probe_name] + [f"{value:.4f}" for value in values])

print(f"Saved detailed validation Rank-1 table: {validation_rank1_csv_path}")

print()
print(f"{EVAL_LABEL.upper()} RANK-1 (%)")
print("-" * 84)
for i, probe_name in enumerate(probe_names):
    values = " ".join(f"{x * 100:6.2f}" for x in rank1_by_view[i])
    print(f"{probe_name:8s} {values} | mean {rank1_means[i] * 100:6.2f}")
print(f"Macro mean across NM/BG/CL: {rank1_macro_mean * 100.0:.2f}%")

# Per-view NM / BG / CL comparison plot.
fig = plt.figure(figsize=(10, 5.5))
view_angles = [int(v) for v in VIEWS]
for i, probe_name in enumerate(probe_names):
    plt.plot(view_angles, rank1_by_view[i] * 100.0, marker="o", label=probe_name)
plt.xlabel("Probe view angle (degrees)")
plt.ylabel("Rank-1 (%)")
plt.title(
    f"{EVAL_LABEL.capitalize()} Rank-1 by camera view — subjects {EVAL_RANGE_STR}, epoch {selected_epoch}"
)
plt.xticks(view_angles)
plt.legend()
plt.tight_layout()
rank1_by_view_plot_path = OUTPUT_DIR / f"{EVAL_LABEL}_rank1_by_view_nm_bg_cl.png"
plt.savefig(rank1_by_view_plot_path, dpi=150)
plt.close(fig)
print(f"Saved per-view NM/BG/CL plot: {rank1_by_view_plot_path}")

# Three condition-specific confusion matrices.
validation_labels = [
    int(subject) for subject in VAL_SUBJECTS
]  # 060-074 in dev, 075-124 in final
condition_to_short_name = {
    "NM#5-6": "nm",
    "BG#1-2": "bg",
    "CL#1-2": "cl",
}
condition_matrices = {}

for probe_name in probe_names:
    true_values = predictions_by_condition[probe_name]["true"]
    pred_values = predictions_by_condition[probe_name]["pred"]

    cm = confusion_matrix(
        true_values,
        pred_values,
        labels=validation_labels,
    )
    condition_matrices[probe_name] = cm

    fig = plt.figure(figsize=(11, 11))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[f"{i:03d}" for i in validation_labels],
    )
    display.plot(
        xticks_rotation=90,
        ax=plt.gca(),
        include_values=False,
        colorbar=False,
    )
    plt.title(
        f"CASIA-B GaitGraph {EVAL_LABEL} confusion matrix — {probe_name}\n"
        f"Subjects {EVAL_RANGE_STR}; selected epoch {selected_epoch}"
    )
    plt.tight_layout()

    short_name = condition_to_short_name[probe_name]
    confusion_path = OUTPUT_DIR / f"{EVAL_LABEL}_confusion_matrix_{short_name}.png"
    plt.savefig(confusion_path, dpi=150)
    plt.close(fig)
    print(f"Saved {probe_name} confusion matrix: {confusion_path}")

# Optional presentation figure: same three matrices side-by-side, common scale.
common_vmax = max(int(cm.max()) for cm in condition_matrices.values())
fig, axes = plt.subplots(1, 3, figsize=(22, 7))
for ax, probe_name in zip(axes, probe_names):
    cm = condition_matrices[probe_name]
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[f"{i:03d}" for i in validation_labels],
    )
    display.plot(
        xticks_rotation=90,
        ax=ax,
        include_values=False,
        colorbar=False,
        im_kw={"vmin": 0, "vmax": common_vmax},
    )
    ax.set_title(probe_name)

fig.suptitle(
    f"CASIA-B GaitGraph {EVAL_LABEL} confusion matrices — subjects {EVAL_RANGE_STR}, epoch {selected_epoch}"
)
fig.tight_layout()
combined_confusion_path = OUTPUT_DIR / f"{EVAL_LABEL}_confusion_matrices_nm_bg_cl.png"
fig.savefig(combined_confusion_path, dpi=150)
plt.close(fig)
print(f"Saved combined confusion matrices: {combined_confusion_path}")


# =============================================================================
# Metadata
# =============================================================================

best_loss_epoch = best_state["val_loss_epoch"]
best_rank1_epoch = best_state["val_rank1_epoch"]

metadata = {
    "model": "GaitGraph",
    "network": NETWORK_NAME,
    "official_repo": str(GAITGRAPH_REPO),
    "dataset": "CASIA-B HRNet skeleton .pkl",
    "experiment_mode": EXPERIMENT_MODE,
    "split_mode": SPLIT,
    "eval_only_checkpoint": EVAL_ONLY_CHECKPOINT,
    "eval_only_source_epoch": EVAL_ONLY_SOURCE_EPOCH,
    "train_subjects": TRAIN_RANGE_STR,
    "evaluation_role": EVAL_LABEL,
    "evaluation_subjects": EVAL_RANGE_STR,
    "reserved_final_test_subjects": "075-124",
    "reserved_final_test_evaluated": SPLIT == "final",
    "per_epoch_evaluation": PER_EPOCH_EVAL,
    "gallery": GALLERY_SEQUENCES,
    "probe_nm": PROBE_NM_SEQUENCES,
    "probe_bg": PROBE_BG_SEQUENCES,
    "probe_cl": PROBE_CL_SEQUENCES,
    "views": VIEWS,
    "input": "(T,17,3) = x,y,confidence",
    "sequence_length": SEQ_LEN,
    "sequence_handling_train_optimization": "reflection pad if T<60; random contiguous crop + random augmentation",
    "sequence_handling_train_loss_eval": "reflection pad if T<60; center contiguous crop",
    "sequence_handling_validation_loss_eval": "reflection pad if T<60; center contiguous crop",
    "temporal_interpolation": False,
    "pelvis_centering": False,
    "torso_scaling": False,
    "embedding_dim": EMBEDDING_DIM,
    "loss": "supervised contrastive",
    "supcon_temperature": SUPCON_TEMPERATURE,
    "comparable_supcon_policy": COMPARABLE_SUPCON_POLICY,
    "loss_eval_identities_per_batch": LOSS_EVAL_IDENTITIES_PER_BATCH,
    "loss_eval_samples_per_identity": LOSS_EVAL_SAMPLES_PER_IDENTITY,
    "loss_eval_num_batches": LOSS_EVAL_NUM_BATCHES,
    "validation_random_augmentation": False,
    "validation_time_reverse_for_rank1": USE_EVAL_TIME_REVERSE,
    "batch_size": BATCH_SIZE,
    "optimizer": "Adam",
    "weight_decay": WEIGHT_DECAY,
    "phase1_epochs": PHASE1_EPOCHS,
    "phase1_max_lr": PHASE1_MAX_LR,
    "phase2_epochs": PHASE2_EPOCHS,
    "phase2_max_lr": PHASE2_MAX_LR,
    "automatic_early_stopping": False,
    "best_validation_loss": float(best_state["val_loss"]) if PER_EPOCH_EVAL else None,
    "best_validation_loss_epoch": best_loss_epoch,
    "best_validation_mean_rank1_percent": (
        float(best_state["val_rank1"] * 100.0) if PER_EPOCH_EVAL else None
    ),
    "best_validation_mean_rank1_epoch": best_rank1_epoch,
    "selected_epoch_train_eval_supcon_loss": float(final_train_eval_supcon_loss),
    f"selected_epoch_{EVAL_LABEL}_eval_supcon_loss": float(final_eval_supcon_loss),
    "selected_validation_checkpoint_policy": SELECTED_VALIDATION_CHECKPOINT,
    "selected_validation_checkpoint_file": str(selected_path),
    "selected_validation_epoch": selected_epoch,
    "selected_validation_rank1_nm_percent": float(rank1_means[0] * 100.0),
    "selected_validation_rank1_bg_percent": float(rank1_means[1] * 100.0),
    "selected_validation_rank1_cl_percent": float(rank1_means[2] * 100.0),
    "selected_validation_rank1_mean_percent": float(rank1_macro_mean * 100.0),
    "missing_train_files": len(train_missing),
    "missing_validation_files": len(val_missing),
    "seed": SEED,
}

metadata_path = OUTPUT_DIR / "experiment_metadata.json"
with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=2)

print(f"Saved experiment metadata: {metadata_path}")


# =============================================================================
# Final summary
# =============================================================================

print()
print("=" * 84)
print(
    f"GAITGRAPH {SPLIT.upper()} EXPERIMENT SUMMARY — eval on {EVAL_LABEL} subjects {EVAL_RANGE_STR}"
)
print("=" * 84)
print(f"Experiment:                         {EXPERIMENT_MODE}")
print(f"Total epochs completed:             {global_epoch}")
if PER_EPOCH_EVAL:
    print(
        f"Best validation SupCon loss:        {best_state['val_loss']:.6f} "
        f"(epoch {best_loss_epoch})"
    )
    print(
        f"Best validation mean Rank-1:        {best_state['val_rank1'] * 100.0:.2f}% "
        f"(epoch {best_rank1_epoch})"
    )
print(
    f"Comparable SupCon @ selected epoch:  train-eval={final_train_eval_supcon_loss:.6f} "
    f"| {EVAL_LABEL}-eval={final_eval_supcon_loss:.6f}"
)
print(f"Detailed validation checkpoint:     {SELECTED_VALIDATION_CHECKPOINT}")
print(f"Detailed validation epoch:          {selected_epoch}")
print(f"Selected NM Rank-1:                 {rank1_means[0] * 100.0:.2f}%")
print(f"Selected BG Rank-1:                 {rank1_means[1] * 100.0:.2f}%")
print(f"Selected CL Rank-1:                 {rank1_means[2] * 100.0:.2f}%")
print(f"Selected mean Rank-1:               {rank1_macro_mean * 100.0:.2f}%")
print()
print(f"Epoch table:                        {TRAINING_HISTORY_PATH}")
if PER_EPOCH_EVAL:
    print(f"Comparable train/val loss graph:    {train_val_loss_path}")
    print(f"Validation Rank-1 epoch graph:      {val_rank1_epoch_path}")
    print(f"Train vs validation Rank-1 graph:   {train_val_rank1_path}")
print(f"Three-curve loss graph:             {all_losses_path}")
print(f"Training optimization loss graph:   {training_optimization_loss_path}")
print(f"Detailed validation Rank-1 table:   {validation_rank1_csv_path}")
print(f"Per-view NM/BG/CL graph:            {rank1_by_view_plot_path}")
print()
if SPLIT == "dev":
    print("Subjects 075-124 remain reserved for the later final retrain/test stage.")
else:
    print(
        "FINAL MODE: these are TEST numbers on subjects 075-124. Do not re-run to tune."
    )
