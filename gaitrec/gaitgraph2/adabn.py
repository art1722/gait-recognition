"""AdaBN: re-estimate BatchNorm running statistics on TRAINING clips (V3 cell 11).

Li et al., "Revisiting Batch Normalization For Practical Domain Adaptation", arXiv:1603.04779.
Weights (including BatchNorm gamma/beta) are unchanged; only running mean/var change.
"""

from __future__ import annotations

import torch

from .data import load_skeleton
from .features import prepare_clip


def adabn(src, model, records, sequence_length, scope="all", batch_size=64):
    if scope not in {"all", "input"}:
        raise ValueError("adabn_scope must be 'all', 'input' or None")
    layers = (
        [branch.bn for branch in model.input_branches]
        if scope == "input"
        else [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    )
    momenta = [bn.momentum for bn in layers]
    model.eval()
    for bn in layers:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average over all training clips
        bn.train()
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = torch.stack(
                [
                    prepare_clip(src, load_skeleton(r["path"]), sequence_length)
                    for r in records[start : start + batch_size]
                ]
            )
            model(batch.to(device))
    for bn, momentum in zip(layers, momenta):
        bn.momentum = momentum  # restore normal BN momentum for later fine-tuning
    model.eval()
    return {"scope": scope, "layers": len(layers), "clips": len(records)}
