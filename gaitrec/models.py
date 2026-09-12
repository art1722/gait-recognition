"""Construct the original ResGCN and SupCon using explicit upstream components."""

from __future__ import annotations
import torch


def build_resgcn(cfg, upstream, graph, device):
    A = torch.tensor(graph.A, dtype=torch.float32, requires_grad=False)
    return upstream.ResGCNv1.create(
        cfg.network_name,
        A=A,
        num_class=cfg.embedding_dim,
        num_input=1,
        num_channel=3,
        parts=graph.parts,
    ).to(device)


def build_criterion(cfg, upstream, device):
    return upstream.SupConLoss(temperature=cfg.supcon_temperature).to(device)


def read_checkpoint(path, *, device):
    """Read the tensor/primitive dictionary format written by legacy 08_2.

    Explicit weights_only=True avoids dependence on the installed torch default.
    No fallback to unrestricted pickle loading. Only use your own checkpoints.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            "Expected a version-08 checkpoint dictionary with model_state_dict"
        )
    return checkpoint


def validate_checkpoint_config(checkpoint, cfg):
    """Refuse known model/protocol mismatches; older missing metadata is reported."""
    expected = {
        "network_name": cfg.network_name,
        "embedding_dim": cfg.embedding_dim,
        "sequence_length": cfg.sequence_length,
        "train_subjects": list(cfg.train_subjects),
        "validation_subjects": list(cfg.eval_subjects),
    }
    missing = []
    for field, value in expected.items():
        if field not in checkpoint:
            missing.append(field)
        else:
            actual = checkpoint[field]
            if field.endswith("_subjects"):
                actual = list(actual)
            if actual != value:
                raise ValueError(
                    f"Checkpoint/config mismatch for {field}: saved={actual!r}, requested={value!r}"
                )
    return missing
