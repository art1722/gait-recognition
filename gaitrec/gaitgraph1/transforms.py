"""Training and evaluation transforms with explicit configuration and upstream dependencies."""

from __future__ import annotations

import numpy as np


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


def make_train_transform(cfg, upstream, graph):
    return Compose(
        [
            GaitGraph2StylePadSequence(cfg.sequence_length),
            upstream.MirrorPoses(cfg.mirror_probability),
            upstream.FlipSequence(cfg.reverse_probability),
            SafeRandomSelectSequence(cfg.sequence_length),
            upstream.PointNoise(std=cfg.point_noise_std),
            upstream.JointNoise(std=cfg.joint_noise_std),
            upstream.MultiInput(graph.connect_joint, enabled=False),
            upstream.ToTensor(),
        ]
    )


def make_eval_transform(cfg, upstream, graph):
    return Compose(
        [
            GaitGraph2StylePadSequence(cfg.sequence_length),
            SafeSelectSequenceCenter(cfg.sequence_length),
            upstream.MultiInput(graph.connect_joint, enabled=False),
            upstream.ToTensor(),
        ]
    )
