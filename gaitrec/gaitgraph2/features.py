"""HRNet COCO-17 -> OUMVLP-18 adapter, clip preparation and embedding (V3 cells 8, 11, 15, 27).

Unchanged logic; ``src`` (official modules) and ``sequence_length`` are explicit arguments
instead of notebook globals.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .constants import COCO_TO_OUMVLP, EMBEDDING_SIZE


def map_coco17(raw):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (17, 3) or len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError("Expected finite nonempty (T,17,3)")
    original = torch.from_numpy(raw.copy())
    out = original[:, [max(i, 0) for i in COCO_TO_OUMVLP]].clone()
    out[:, 1, :2] = (original[:, 5, :2] + original[:, 6, :2]) / 2
    out[:, 1, 2] = torch.minimum(original[:, 5, 2], original[:, 6, 2])
    missing = (original[:, 5, 0] == 0) | (original[:, 6, 0] == 0)
    out[missing, 1] = 0
    return out


def prepare_clip(src, raw, sequence_length):
    """Evaluation / AdaBN input: adapter, NormalizeEmpty, mirror pad, centred crop, MultiInput."""
    data = SimpleNamespace(x=map_coco17(raw))
    for transform in [
        src.Aug.NormalizeEmpty(),
        src.Aug.PadSequence(sequence_length),
        src.Aug.SelectSequenceCenter(sequence_length),
    ]:
        data = transform(data)
    graph = src.Graph("oumvlp")
    features = src.MultiInput(graph.connect_joint, graph.center, enabled=True)(data).x
    if tuple(features.shape) != (sequence_length, 18, 3, 5) or not torch.isfinite(features).all():
        raise ValueError("Invalid prepared features")
    return features


def training_pose(src, raw, sequence_length):
    """Training cache: adapter, NormalizeEmpty, mirror pad (random crop happens per batch)."""
    data = SimpleNamespace(x=map_coco17(raw))
    data = src.Aug.NormalizeEmpty()(data)
    return src.Aug.PadSequence(sequence_length)(data).x.contiguous()


def embed_batch(src, model, features, sequence_length, tta=True):
    device = next(model.parameters()).device
    x = features.to(device)
    batch = len(x)
    if tuple(x.shape[1:]) != (sequence_length, 18, 3, 5):
        raise ValueError(f"Expected (B,{sequence_length},18,3,5)")
    if tta:
        graph = src.Graph("oumvlp")
        multi = src.MultiInput(graph.connect_joint, graph.center, enabled=True)
        reverse = torch.stack([multi(SimpleNamespace(x=d[:, :, 0, :3].flip(0))).x for d in x])
        swapped = torch.stack([multi(SimpleNamespace(x=d[:, graph.flip_idx, 0, :3])).x for d in x])
        x = torch.cat([x, reverse, swapped], dim=0)
    with torch.inference_mode():
        embedding, _ = model(x)
        embedding = embedding.reshape(len(x), EMBEDDING_SIZE)
        if tta:
            embedding = torch.cat(embedding.split(batch, dim=0), dim=1)
        if not torch.isfinite(embedding).all() or torch.any(embedding.norm(dim=1) <= 0):
            raise ValueError("Invalid or zero-norm embeddings")
        return F.normalize(embedding, p=2, dim=1).cpu().numpy()


# ---- official CASIA-B reference: COCO-17 graph, no adapter (V3 cell 27) ----


def prepare_casia_b_clip(src, raw, sequence_length):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (17, 3) or len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError("Expected finite nonempty HRNet/COCO array shaped (T,17,3)")
    data = SimpleNamespace(x=torch.from_numpy(raw.copy()))
    for transform in [
        src.Aug.NormalizeEmpty(),
        src.Aug.PadSequence(sequence_length),
        src.Aug.SelectSequenceCenter(sequence_length),
    ]:
        data = transform(data)
    graph = src.Graph("coco")
    features = src.MultiInput(graph.connect_joint, graph.center, enabled=True)(data).x
    if tuple(features.shape) != (sequence_length, 17, 3, 5) or not torch.isfinite(features).all():
        raise ValueError("Invalid CASIA-B checkpoint input features")
    return features


def embed_casia_b_batch(src, model, features, sequence_length, tta=True):
    device = next(model.parameters()).device
    x = features.to(device)
    batch = len(x)
    if tuple(x.shape[1:]) != (sequence_length, 17, 3, 5):
        raise ValueError(f"Expected CASIA-B model input (B,{sequence_length},17,3,5)")
    if tta:
        graph = src.Graph("coco")
        multi = src.MultiInput(graph.connect_joint, graph.center, enabled=True)
        reverse = torch.stack([multi(SimpleNamespace(x=item[:, :, 0, :3].flip(0))).x for item in x])
        swapped = torch.stack([multi(SimpleNamespace(x=item[:, graph.flip_idx, 0, :3])).x for item in x])
        x = torch.cat([x, reverse, swapped], dim=0)
    with torch.inference_mode():
        embeddings, _ = model(x)
        embeddings = embeddings.reshape(len(x), EMBEDDING_SIZE)
        if tta:
            embeddings = torch.cat(embeddings.split(batch, dim=0), dim=1)
        if not torch.isfinite(embeddings).all() or torch.any(embeddings.norm(dim=1) <= 0):
            raise ValueError("Invalid CASIA-B checkpoint embeddings")
        return F.normalize(embeddings, p=2, dim=1).cpu().numpy()


def run_input_checks(src, sequence_length):
    """Deterministic adapter and release-packing checks (V3 cell 15). Raises on failure."""
    probe = np.zeros((65, 17, 3), dtype=np.float32)
    for t in range(len(probe)):
        probe[t, :, 0] = 10 + np.arange(17) + 2 * t
        probe[t, :, 1] = 20 + 2 * np.arange(17) + 3 * t
        probe[t, :, 2] = 0.7
    probe[:, 5, 2] = 0.8
    probe[:, 6, 2] = 0.6
    mapped = map_coco17(probe)
    assert torch.allclose(mapped[:, 1, :2], torch.from_numpy((probe[:, 5, :2] + probe[:, 6, :2]) / 2))
    assert torch.allclose(mapped[:, 1, 2], torch.full((65,), 0.6))
    missing_probe = probe.copy()
    missing_probe[0, 5] = 0
    assert not map_coco17(missing_probe)[0, 1].any()
    for length in [1, 25, 30, 60, 65]:
        features = prepare_clip(src, probe[:length], sequence_length)
        assert features.shape == (sequence_length, 18, 3, 5) and torch.isfinite(features).all()
    graph = src.Graph("oumvlp")
    packed = src.MultiInput(graph.connect_joint, graph.center, enabled=True)(SimpleNamespace(x=mapped)).x
    assert torch.all(packed[:, :, 1, 2] == 0) and torch.allclose(packed[:, :, 1, 3], mapped[:, :, 2])
    assert torch.all(packed[:, :, 2, 2] == 0) and torch.allclose(packed[:, :, 2, 3], mapped[:, :, 2])
    assert torch.allclose(packed[:-2, :, 1, 0], mapped[1:-1, :, 0] - mapped[:-2, :, 0])
    assert torch.allclose(packed[:-2, :, 1, 4], mapped[2:, :, 1] - mapped[:-2, :, 1])
    return True


def input_pipeline_rows(sequence_length, mode, train_subjects, eval_subjects, train_conditions=("nm",)):
    """Human-readable pipeline table (V3 cell 15)."""
    target = (
        "CASIA-B HRNet, NM only"
        if list(train_conditions) == ["nm"]
        else f"CASIA-B HRNet, training {'/'.join(c.upper() for c in train_conditions)}, evaluation NM only"
    )
    return [
        {"component": "Target data", "implementation": f"{target}; raw (T,17,3): x/y/confidence"},
        {
            "component": "OUMVLP joint mapping",
            "implementation": "COCO17 reorder + shoulder-midpoint neck; neck confidence=min shoulders; zero neck if either shoulder missing",
        },
        {
            "component": "Confidence / coordinates",
            "implementation": "Preserve supplied values; release NormalizeEmpty repairs missing joints; no clipping/rescaling",
        },
        {
            "component": "Temporal preparation",
            "implementation": f"Mirror pad to {sequence_length}; random contiguous crop for training, centered crop for evaluation",
        },
        {
            "component": "OUMVLP model input",
            "implementation": f"({sequence_length},18,3,5): time/joints/streams/channels; same for AlphaPose and OpenPose",
        },
        {
            "component": "Official CASIA-B input",
            "implementation": f"({sequence_length},17,3,5), COCO graph; final-only reference with a different backbone",
        },
        {"component": "Joint stream", "implementation": "x, y, confidence, relative-x, relative-y"},
        {
            "component": "Velocity stream (actual release)",
            "implementation": "one-frame dx, one-frame dy, zero, confidence, two-frame dy",
        },
        {
            "component": "Bone stream (actual release)",
            "implementation": "bone-x, bone-y, zero, confidence, angle-to-y-axis",
        },
        {
            "component": "Feature packing decision",
            "implementation": "Retain exact v0.1 packing for pretrained compatibility: confidence overwrites slot 3 in velocity/bone; no silent feature correction",
        },
        {
            "component": "Split",
            "implementation": f"{mode}: train {train_subjects[0]}–{train_subjects[-1]}, evaluate {eval_subjects[0]}–{eval_subjects[-1]}",
        },
        {
            "component": "Evaluation",
            "implementation": "NM01–04 gallery; NM05–06 probe; 11 views; exclude identical-view pairs; same available clips and TTA",
        },
    ]
