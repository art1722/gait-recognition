"""Regression and augmentation checks against the staged official v0.1 source."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaitrec.gaitgraph2.augmentations import make_spatial_augmentation
from gaitrec.gaitgraph2.config import GG2Config, spatial_augmentation_config
from gaitrec.gaitgraph2.pipeline import build_base_config
from gaitrec.gaitgraph2.train import BalancedNMBatches, training_fingerprint


@pytest.fixture(scope="module")
def official_src():
    root = Path(__file__).resolve().parents[2]
    given = os.environ.get("GG2_SOURCE_DIR")
    assets = Path(os.environ.get("GG2_ASSETS_DIR", root / "external/gaitgraph2_v0.1"))
    candidates = ([Path(given)] if given else list((assets / "source").glob("*/GaitGraph")))
    if not candidates:
        pytest.skip("Stage official source or set GG2_SOURCE_DIR for official augmentation tests")
    source = candidates[0]

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, source / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return SimpleNamespace(
        Aug=load("gg2_aug_test", "transforms/augmentation.py"),
        Graph=load("gg2_graph_test", "datasets/graph.py").Graph,
        MultiInput=load("gg2_multi_test", "transforms/multi_input.py").MultiInput,
    )


def pose(frames=100):
    x = torch.arange(frames * 18 * 3, dtype=torch.float32).reshape(frames, 18, 3) / 100
    x[:, :, 2] = 1.04
    return x


def base_config(cfg):
    return build_base_config(cfg, ["001", "002"], ["060", "061"],
                             {"data_sha256": "t"}, {"data_sha256": "v"}, 244,
                             {"missing_clips": []})


def test_disabled_has_no_new_fingerprint_entry():
    cfg = GG2Config().validate()
    assert spatial_augmentation_config(cfg) is None
    assert "spatial_augmentation" not in base_config(cfg)


@pytest.mark.parametrize("overrides", [
    {"joint_noise_xy": -1}, {"point_noise_xy": float("nan")},
    {"point_noise_confidence": float("inf")}, {"random_move": [1]},
    {"random_move": [1, -1]}, {"joint_noise_xy": True},
])
def test_invalid_augmentation_config(overrides):
    with pytest.raises(ValueError):
        GG2Config(**overrides).validate()


def test_fingerprints_distinguish_official_and_scaled():
    off = GG2Config()
    official = GG2Config(joint_noise_xy=.1, point_noise_xy=.05,
                         point_noise_confidence=.05, random_move=[3, 1])
    scaled = GG2Config(joint_noise_xy=1, point_noise_xy=.5,
                       point_noise_confidence=.05, random_move=[3, 1])
    assert len({training_fingerprint(base_config(c)) for c in [off, official, scaled]}) == 3
    assert base_config(scaled)["spatial_augmentation"]["point_noise_confidence"] == .05


def test_disabled_does_not_consume_rng_or_clip_confidence(official_src):
    x = pose()
    before = x.clone()
    torch.manual_seed(7)
    rng = torch.get_rng_state().clone()
    assert make_spatial_augmentation(official_src, GG2Config()) is None
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(x, before) and x[:, :, 2].max() > 1


def test_official_bundle_is_bit_exact_to_release(official_src):
    cfg = GG2Config(joint_noise_xy=.1, point_noise_xy=.05,
                    point_noise_confidence=.05, random_move=[3, 1])
    actual_transform = make_spatial_augmentation(official_src, cfg)
    expected = SimpleNamespace(x=pose().clone())
    torch.manual_seed(17)
    for transform in [official_src.Aug.JointNoise(.1), official_src.Aug.PointNoise(.05),
                      official_src.Aug.RandomMove((3, 1))]:
        expected = transform(expected)
    expected_rng = torch.get_rng_state().clone()
    torch.manual_seed(17)
    actual = actual_transform(SimpleNamespace(x=pose().clone()))
    assert torch.equal(actual.x, expected.x)
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_scaled_point_noise_keeps_confidence_bound(official_src):
    x = torch.zeros(100, 18, 3)
    x[:, :, 2] = .5
    cfg = GG2Config(point_noise_xy=.5, point_noise_confidence=.05)
    torch.manual_seed(3)
    out = make_spatial_augmentation(official_src, cfg)(SimpleNamespace(x=x.clone())).x
    delta = out - x
    assert delta[:, :, :2].abs().max() <= .500001
    assert delta[:, :, :2].abs().max() > .4
    assert delta[:, :, 2].abs().max() <= .050001
    assert not torch.equal(delta[0], delta[1])
    assert out[:, :, 2].min() >= 0 and out[:, :, 2].max() <= 1


def test_joint_noise_is_constant_across_frames(official_src):
    x = torch.zeros(100, 18, 3)
    out = make_spatial_augmentation(official_src, GG2Config(joint_noise_xy=.1))(
        SimpleNamespace(x=x.clone())).x
    assert torch.equal(out[0], out[-1])
    assert out[:, :, :2].abs().max() <= .100001
    assert torch.count_nonzero(out[:, :, 2]) == 0
    assert not torch.equal(out[0, 0], out[0, 1])


def test_translation_is_global_and_preserves_confidence(official_src):
    x = pose()
    out = make_spatial_augmentation(official_src, GG2Config(random_move=[3, 1]))(
        SimpleNamespace(x=x.clone())).x
    delta = out - x
    assert torch.allclose(delta[:, :, :2], delta[0, 0, :2].expand(100, 18, 2), atol=1e-5)
    assert delta[:, :, 0].abs().max() <= 3.00001
    assert delta[:, :, 1].abs().max() <= 1.00001
    assert torch.equal(out[:, :, 2], x[:, :, 2])


def legacy_v4_augment(sampler, value):
    """Frozen regression reference: original V4 augment method, commit 029884f."""
    T = sampler.sequence_length
    x = value.clone()
    if torch.rand(()) < sampler.flip_time:
        x = x.flip(0)
    start = int(torch.randint(0, len(x) - T + 1, ()).item())
    x = x[start:start + T]
    if torch.rand(()) < sampler.flip_lr:
        x = x[:, sampler.graph.flip_idx]
    return sampler.multi(SimpleNamespace(x=x)).x


@pytest.mark.parametrize("frames", [60, 61, 100])
def test_disabled_sampler_preserves_legacy_output_and_rng(official_src, frames):
    records = [{"subject": s} for s in ["001", "001", "002", "002"]]
    poses = [pose(frames) for _ in records]
    sampler = BalancedNMBatches(official_src, records, poses, 2, 2, 2, 0)
    torch.manual_seed(91)
    expected = legacy_v4_augment(sampler, poses[0])
    expected_rng = torch.get_rng_state().clone()
    torch.manual_seed(91)
    actual = sampler.augment(poses[0])
    assert torch.equal(actual, expected)
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_sampler_builds_features_after_spatial_noise_and_preserves_cache(official_src):
    cfg = GG2Config(joint_noise_xy=.1, point_noise_xy=.05,
                    point_noise_confidence=.05, random_move=[3, 1])
    transform = make_spatial_augmentation(official_src, cfg)
    records = [{"subject": s} for s in ["001", "001", "002", "002"]]
    poses = [pose() for _ in records]
    before = poses[0].clone()
    sampler = BalancedNMBatches(official_src, records, poses, 2, 2, 2, 0,
                                spatial_augmentation=transform)
    torch.manual_seed(12)
    output, labels = sampler.next_batch()
    assert output.shape == (8, 60, 18, 3, 5) and torch.isfinite(output).all()
    assert sorted(labels.tolist()) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert not torch.equal(output[0], output[1])
    assert torch.equal(poses[0], before)
    for value in output:
        raw = value[:, :, 0, :3]
        rebuilt = sampler.multi(SimpleNamespace(x=raw.clone())).x
        assert torch.equal(rebuilt, value)
