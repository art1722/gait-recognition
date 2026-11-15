"""CASIA-B discovery, keypoint loading, datasets, and fixed diagnostic batches.

Paths and transforms are injected; nothing scans data or builds a loader at import.
Only load trusted project pickle files.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import pickle
import random
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from .constants import NUM_KEYPOINTS, INPUT_CHANNELS


def build_samples(
    data_root: Path, subject_ids: List[str], sequences: List[str], views: List[str]
):
    data_root = Path(data_root)
    samples = []
    missing = []

    for subject in subject_ids:
        for sequence in sequences:
            for view in views:
                pkl_path = data_root / subject / sequence / view / f"{view}.pkl"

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


def condition_and_sequence_number(sequence_name: str) -> Tuple[str, int]:
    condition, number = sequence_name.split("-")
    return condition, int(number)


def validate_skeleton(skeleton, source="input") -> np.ndarray:
    """The same shape, channel truncation, float32, finite checks as legacy loading."""
    skeleton = np.asarray(skeleton, dtype=np.float32)

    if skeleton.ndim != 3:
        raise ValueError(f"Expected (T,17,3), got {skeleton.shape} in {source}")
    if skeleton.shape[1] != NUM_KEYPOINTS:
        raise ValueError(
            f"Expected {NUM_KEYPOINTS} joints, got {skeleton.shape[1]} in {source}"
        )
    if skeleton.shape[2] < INPUT_CHANNELS:
        raise ValueError(
            f"Expected x,y,confidence channels, got {skeleton.shape} in {source}"
        )

    skeleton = skeleton[:, :, :3]

    if not np.isfinite(skeleton).all():
        raise ValueError(f"NaN/Inf found in {source}")

    return skeleton


def load_raw_skeleton(path: Path) -> np.ndarray:
    with open(path, "rb") as file:
        skeleton = pickle.load(file)
    return validate_skeleton(skeleton, source=path)


def make_two_augmented_views(skeleton: np.ndarray, train_transform):
    view1 = train_transform(skeleton.copy())
    view2 = train_transform(skeleton.copy())
    return view1, view2


class CASIABGaitGraphTrainDataset(Dataset):
    def __init__(self, samples, train_transform, subject_ids):
        self.samples = samples
        self.train_transform = train_transform
        self.subject_to_label = {subject: i for i, subject in enumerate(subject_ids)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        skeleton = load_raw_skeleton(sample["path"])
        view1, view2 = make_two_augmented_views(skeleton, self.train_transform)
        label = self.subject_to_label[sample["subject"]]

        return (view1, view2), torch.tensor(label, dtype=torch.long)


class CASIABGaitGraphEvalDataset(Dataset):
    CONDITION_CODE = {"nm": 0, "bg": 1, "cl": 2}

    def __init__(self, samples, eval_transform):
        self.samples = samples
        self.eval_transform = eval_transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        skeleton = load_raw_skeleton(sample["path"])
        clip = self.eval_transform(skeleton)

        condition, sequence_number = condition_and_sequence_number(sample["sequence"])

        return (
            clip,
            int(sample["subject"]),
            self.CONDITION_CODE[condition],
            sequence_number,
            int(sample["view"]),
        )


class FixedIdentityBalancedBatchSampler(Sampler[List[int]]):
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

        indices_by_subject: Dict[str, List[int]] = {}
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
        batches: List[List[int]] = []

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
