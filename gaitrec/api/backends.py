"""Model backends. Each runs in its own worker process and reuses its approach's evaluation path."""

from __future__ import annotations

from typing import Sequence

import numpy as np

PREPROCESSING_VERSION = 1


def _device(name: str):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device: cuda requested but CUDA is unavailable")
    if name == "cpu":
        torch.set_flush_denormal(True)
    return torch.device(name)


def _sha256(path) -> str:
    from gaitrec.gaitgraph2.utils import sha256_file

    return sha256_file(path)


class GaitGraph1Backend:
    def __init__(self, spec: dict, device: str):
        import torch

        from gaitrec.gaitgraph1.config import load_config
        from gaitrec.gaitgraph1.external import load_gaitgraph
        from gaitrec.gaitgraph1.models import build_resgcn, read_checkpoint, validate_checkpoint_config
        from gaitrec.gaitgraph1.transforms import make_eval_transform

        self.device = _device(device)
        self.use_amp = self.device.type == "cuda"
        self.cfg = load_config(spec["config"], environ={}, split=spec["split"], gaitgraph_repo=spec["gaitgraph_repo"])
        upstream = load_gaitgraph(self.cfg.gaitgraph_repo)
        graph = upstream.Graph("coco")
        self.transform = make_eval_transform(self.cfg, upstream, graph)
        checkpoint = read_checkpoint(spec["checkpoint"], device=self.device)
        missing_metadata = validate_checkpoint_config(checkpoint, self.cfg)
        self.model = build_resgcn(self.cfg, upstream, graph, self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()
        self.torch = torch
        self.info = {
            "approach": "gaitgraph1",
            "network": self.cfg.network_name,
            "embedding_dim": self.cfg.embedding_dim,
            "sequence_length": self.cfg.sequence_length,
            "test_time_augmentation": "mean of forward and time-reversed" if self.cfg.use_eval_time_reverse else "none",
            "normalization": "none",
            "distance": "euclidean",
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_sha256": _sha256(spec["checkpoint"]),
            "missing_checkpoint_metadata": missing_metadata,
            "precision": "amp" if self.use_amp else "fp32",
            "preprocessing_version": PREPROCESSING_VERSION,
            "device": str(self.device),
        }

    def embed(self, skeletons: Sequence[np.ndarray]) -> np.ndarray:
        from gaitrec.gaitgraph1.data import validate_skeleton
        from gaitrec.gaitgraph1.inference import embed_batch

        clips = self.torch.stack([self.transform(validate_skeleton(s)) for s in skeletons])
        return embed_batch(
            self.model, clips, device=self.device, use_amp=self.use_amp, use_time_reverse=self.cfg.use_eval_time_reverse
        )


class GaitGraph2Backend:
    def __init__(self, spec: dict, device: str):
        import torch

        from gaitrec.gaitgraph2.assets import get_official_assets, load_source
        from gaitrec.gaitgraph2.models import load_selected, make_random_backbone, require_restricted_loader

        require_restricted_loader()
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = _device(device)
        self.sequence_length = int(spec["sequence_length"])
        self.tta = bool(spec["tta"])
        source, _ = get_official_assets(spec["assets_dir"], None, False, include_weights=False, allow_download=False)
        self.src = load_source(source)
        self.model = make_random_backbone(self.src, self.device)
        chosen = load_selected(self.model, spec["checkpoint"])
        self.torch = torch
        self.info = {
            "approach": "gaitgraph2",
            "network": "resgcn-n51-r4",
            "embedding_dim": 384 if self.tta else 128,
            "sequence_length": self.sequence_length,
            "test_time_augmentation": "original, reversed and left/right swapped, concatenated" if self.tta else "none",
            "normalization": "l2",
            "distance": "euclidean",
            "checkpoint_epoch": chosen["next_epoch"] - 1 if "next_epoch" in chosen else None,
            "training_mode": (chosen.get("config") or {}).get("mode"),
            "checkpoint_sha256": _sha256(spec["checkpoint"]),
            "precision": "fp32",
            "preprocessing_version": PREPROCESSING_VERSION,
            "device": str(self.device),
        }

    def embed(self, skeletons: Sequence[np.ndarray]) -> np.ndarray:
        from gaitrec.gaitgraph2.features import embed_batch, prepare_clip

        features = self.torch.stack([prepare_clip(self.src, s, self.sequence_length) for s in skeletons])
        return embed_batch(self.src, self.model, features, self.sequence_length, tta=self.tta)


BACKENDS = {"gaitgraph1": GaitGraph1Backend, "gaitgraph2": GaitGraph2Backend}
