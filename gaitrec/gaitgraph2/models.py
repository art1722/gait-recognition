"""Checkpoint loading (V3 cells 8, 11, 27). Unchanged logic; ``src`` passed explicitly."""

from __future__ import annotations

from pathlib import Path

import torch

from .assets import casia_b_checkpoint_path
from .constants import CASIA_B_CHECKPOINT_RELATIVE, CASIA_B_CHECKPOINT_SHA256, CASIA_B_LABEL, CHECKPOINTS, RELEASE_SHA
from .utils import sha256_file


def require_restricted_loader():
    if not hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"):
        raise RuntimeError("Use PyTorch 2.6+ for restricted checkpoint loading.")


def checked_swa_getattr(obj, name):
    from torch.optim.swa_utils import SWALR

    if obj is SWALR and name in {"_cosine_anneal", "_linear_anneal"}:
        return getattr(obj, name)
    raise ValueError("Unexpected serialized scheduler attribute")


def load_pretrained(src, checkpoint_root, variant, device):
    from torch.optim.swa_utils import SWALR

    relative, expected = CHECKPOINTS[variant]
    path = Path(checkpoint_root) / relative
    if sha256_file(path) != expected:
        raise RuntimeError("Unexpected checkpoint bytes")
    require_restricted_loader()
    allowed = {"builtins.getattr", "torch.optim.swa_utils.SWALR"}
    found = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    if not found.issubset(allowed):
        raise RuntimeError(f"Unexpected checkpoint serialization types: {found - allowed}")
    with torch.serialization.safe_globals([(checked_swa_getattr, "builtins.getattr"), SWALR]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    h = checkpoint["hyper_parameters"]
    expected_h = {"backend_name": "resgcn-n51-r4", "embedding_layer_size": 128, "multi_input": True}
    if any(h[k] != v for k, v in expected_h.items()):
        raise RuntimeError("Unexpected checkpoint architecture metadata")
    graph = src.Graph("oumvlp")
    model = src.create_resgcn(
        h["backend_name"],
        A=torch.tensor(graph.A, dtype=torch.float32),
        num_input=3,
        num_channel=5,
        num_class=128,
        parts=graph.parts,
    )
    state = {k.removeprefix("backbone."): v for k, v in checkpoint["state_dict"].items()}
    loaded = model.load_state_dict(state, strict=True)
    model.requires_grad_(False).to(device).eval()
    provenance = {
        "variant": variant,
        "checkpoint_file": relative,
        "sha256": expected,
        "stored_epoch": checkpoint["epoch"],
        "lightning_version": checkpoint["pytorch-lightning_version"],
        "strict_load": str(loaded),
        "state_tensors": len(state),
        "parameters": sum(p.numel() for p in model.parameters()),
        "hyper_parameters": dict(h),
    }
    return model, provenance


def make_random_backbone(src, device):
    graph = src.Graph("oumvlp")
    return src.create_resgcn(
        "resgcn-n51-r4",
        A=torch.tensor(graph.A, dtype=torch.float32),
        num_input=3,
        num_channel=5,
        num_class=128,
        parts=graph.parts,
    ).to(device)


def load_selected(model, checkpoint_path):
    value = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(value["model_state"], strict=True)
    model.requires_grad_(False).eval()
    return value


def load_official_casia_b_checkpoint(src, assets_dir, device):
    destination = casia_b_checkpoint_path(assets_dir)
    if sha256_file(destination) != CASIA_B_CHECKPOINT_SHA256:
        raise RuntimeError("Official CASIA-B checkpoint hash mismatch")
    # This 2022 checkpoint uses an older pickle protocol unsupported by PyTorch's
    # restricted weights-only reader. Loading is allowed only after both the full
    # official release archive and exact checkpoint hashes have been verified.
    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    h = checkpoint["hyper_parameters"]
    expected = {"backend_name": "resgcn-n31-r8", "embedding_layer_size": 128, "multi_input": True}
    if any(h.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Unexpected CASIA-B checkpoint metadata: {h}")
    # The released checkpoint records n31-r8 in its metadata, but that model name
    # does not exist in the tagged source. Its bundled config specifies n21-r8,
    # which strictly matches every saved tensor in this exact checkpoint.
    effective_backend = "resgcn-n21-r8"
    graph = src.Graph("coco")
    model = src.create_resgcn(
        effective_backend,
        A=torch.tensor(graph.A, dtype=torch.float32),
        num_input=3,
        num_channel=5,
        num_class=128,
        parts=graph.parts,
    )
    state = {key.removeprefix("backbone."): value for key, value in checkpoint["state_dict"].items()}
    loaded = model.load_state_dict(state, strict=True)
    model.requires_grad_(False).to(device).eval()
    provenance = {
        "variant": CASIA_B_LABEL,
        "checkpoint_file": CASIA_B_CHECKPOINT_RELATIVE,
        "sha256": CASIA_B_CHECKPOINT_SHA256,
        "stored_epoch": checkpoint["epoch"],
        "lightning_version": checkpoint["pytorch-lightning_version"],
        "strict_load": str(loaded),
        "state_tensors": len(state),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "hyper_parameters": dict(h),
        "recorded_backend": h["backend_name"],
        "effective_backend": effective_backend,
        "source_release_sha256": RELEASE_SHA,
    }
    return model, provenance
