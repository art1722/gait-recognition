"""Shared embedding path for dataset evaluation and future single-clip API use."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def embed_batch(model, clips, *, device, use_amp: bool, use_time_reverse: bool = True):
    """Return (B,D) float32 NumPy embeddings; preserve legacy TTA arithmetic.

    clips has shape (B,1,3,T,17). Forward and reverse are separate model calls;
    their outputs are averaged before float32 conversion, exactly as in 08_2.
    No extra embedding normalization is applied. Model is left in eval mode.
    """
    model.eval()
    clips = clips.to(device, non_blocking=True)
    batch_size = clips.shape[0]
    # Upstream ResGCN uses squeeze() before its final layer: B=1 loses the
    # batch axis. In eval mode two copies are independent; retain one result.
    if batch_size == 1:
        clips = torch.cat([clips, clips], dim=0)
    with torch.autocast(device_type=device.type, enabled=use_amp):
        embedding_forward = model(clips)
        if use_time_reverse:
            reversed_clips = torch.flip(clips, dims=[3])
            embedding_reverse = model(reversed_clips)
            output = (embedding_forward + embedding_reverse) / 2.0
        else:
            output = embedding_forward
    return output[:batch_size].float().cpu().numpy()


def embed(
    model,
    skeleton: np.ndarray,
    *,
    eval_transform,
    device,
    use_amp: bool,
    use_time_reverse: bool = True,
) -> np.ndarray:
    """Raw (T,17,3) keypoints -> one D-vector via the SAME evaluation path.

    D=128 for the current model. Single-sample versus batched floating-point
    execution can differ slightly on real hardware; compare with tolerances.
    """
    from .data import validate_skeleton

    clip = eval_transform(validate_skeleton(skeleton))
    return embed_batch(
        model,
        clip.unsqueeze(0),
        device=device,
        use_amp=use_amp,
        use_time_reverse=use_time_reverse,
    )[0]
