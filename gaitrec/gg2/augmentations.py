"""Optional training-only spatial augmentation, before release MultiInput packing.

Equal point-position/confidence bounds call the actual official PointNoise class.
Separate bounds support a spatial-strength comparison without increasing confidence
noise. All-zero settings return None and consume no additional random numbers.
"""

import torch

from .config import spatial_augmentation_config


class SeparatedPointNoise:
    """Independent uniform noise per frame/joint/channel, then confidence clipping."""

    def __init__(self, xy, confidence):
        self.xy = xy
        self.confidence = confidence

    def __call__(self, data):
        bounds = data.x.new_tensor([self.xy, self.xy, self.confidence])
        data.x += torch.zeros_like(data.x).uniform_(-1.0, 1.0) * bounds
        data.x[:, :, 2] = torch.clamp(data.x[:, :, 2], min=0.0, max=1.0)
        return data


class SpatialAugmentations:
    """Official order: joint noise, point noise, global translation."""

    def __init__(self, src, protocol):
        self.transforms = []
        joint = protocol["joint_noise_xy"]
        point = protocol["point_noise_xy"]
        confidence = protocol["point_noise_confidence"]
        move = protocol["random_move"]
        if joint:
            self.transforms.append(src.Aug.JointNoise(joint))
        if point or confidence:
            self.transforms.append(src.Aug.PointNoise(point) if point == confidence
                                   else SeparatedPointNoise(point, confidence))
        if any(move):
            self.transforms.append(src.Aug.RandomMove(tuple(move)))

    def __call__(self, data):
        for transform in self.transforms:
            data = transform(data)
        return data


def make_spatial_augmentation(src, cfg):
    protocol = spatial_augmentation_config(cfg)
    return None if protocol is None else SpatialAugmentations(src, protocol)
