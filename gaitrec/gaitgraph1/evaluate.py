"""CASIA-B retrieval and controlled SupCon diagnostics extracted from version 08."""

from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
import torch
from tqdm.auto import tqdm
from .constants import VIEWS

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
from .inference import embed_batch


def evaluate_casia_b_rank1(
    embeddings,
    collect_predictions: bool = False,
    confidence_stats=None,
):
    """
    Evaluate CASIA-B cross-view Rank-1.

    Gallery: nm-01..04
    Probe:   NM nm-05..06, BG bg-01..02, CL cl-01..02
    Identical gallery/probe camera views are excluded from the reported result.
    """

    view_angles = [int(v) for v in VIEWS]

    gallery = {
        key: value for key, value in embeddings.items() if key[1] == 0 and key[2] <= 4
    }

    probes = {
        "NM#5-6": {
            key: value
            for key, value in embeddings.items()
            if key[1] == 0 and key[2] >= 5
        },
        "BG#1-2": {key: value for key, value in embeddings.items() if key[1] == 1},
        "CL#1-2": {key: value for key, value in embeddings.items() if key[1] == 2},
    }

    probe_names = list(probes.keys())
    correct = np.zeros((3, 11, 11), dtype=np.float64)
    total = np.zeros((3, 11, 11), dtype=np.float64)

    predictions_by_condition = {
        probe_name: {"true": [], "pred": []} for probe_name in probe_names
    }
    prediction_records = []

    for gallery_index, gallery_angle in enumerate(view_angles):
        gallery_at_angle = {
            key: value for key, value in gallery.items() if key[3] == gallery_angle
        }

        if not gallery_at_angle:
            print(f"[WARNING] No gallery samples for view {gallery_angle:03d}.")
            continue

        gallery_keys = list(gallery_at_angle.keys())
        gallery_vectors = np.stack(
            [gallery_at_angle[key] for key in gallery_keys],
            axis=0,
        )

        for probe_index, probe_name in enumerate(probe_names):
            for key, probe_embedding in probes[probe_name].items():
                true_subject, _, _, probe_angle = key
                probe_view_index = view_angles.index(probe_angle)

                distances = np.linalg.norm(
                    gallery_vectors - probe_embedding,
                    ord=2,
                    axis=1,
                )

                nearest_index = int(np.argmin(distances))
                predicted_subject = gallery_keys[nearest_index][0]

                if predicted_subject == true_subject:
                    correct[
                        probe_index,
                        gallery_index,
                        probe_view_index,
                    ] += 1

                total[
                    probe_index,
                    gallery_index,
                    probe_view_index,
                ] += 1

                if collect_predictions and gallery_angle != probe_angle:
                    predictions_by_condition[probe_name]["true"].append(true_subject)
                    predictions_by_condition[probe_name]["pred"].append(
                        predicted_subject
                    )

                    condition_id = key[1]
                    sequence_number = key[2]

                    nearest_gallery_key = gallery_keys[nearest_index]

                    gallery_subject = int(nearest_gallery_key[0])
                    gallery_condition = int(nearest_gallery_key[1])
                    gallery_sequence = int(nearest_gallery_key[2])
                    nearest_gallery_view = int(nearest_gallery_key[3])

                    record = {
                        "probe_condition_name": probe_name,
                        "probe_condition_id": int(condition_id),
                        "true_subject": int(true_subject),
                        "predicted_subject": int(predicted_subject),
                        "probe_sequence": int(sequence_number),
                        "probe_view": int(probe_angle),
                        "gallery_subject": gallery_subject,
                        "gallery_condition_id": gallery_condition,
                        "gallery_sequence": gallery_sequence,
                        "gallery_view": nearest_gallery_view,
                        "distance": float(distances[nearest_index]),
                        "correct": bool(predicted_subject == true_subject),
                    }

                    if confidence_stats is not None and key in confidence_stats:
                        record.update(
                            {
                                f"probe_{name}": value
                                for name, value in confidence_stats[key].items()
                            }
                        )

                    prediction_records.append(record)

    accuracy = np.divide(
        correct,
        total,
        out=np.full_like(correct, np.nan),
        where=total > 0,
    )

    rank1_by_view = np.zeros((3, 11), dtype=np.float64)

    for probe_index in range(3):
        for probe_view_index in range(11):
            values = []
            for gallery_index in range(11):
                if gallery_index == probe_view_index:
                    continue
                value = accuracy[probe_index, gallery_index, probe_view_index]
                if not np.isnan(value):
                    values.append(value)

            rank1_by_view[probe_index, probe_view_index] = (
                float(np.mean(values)) if values else np.nan
            )

    rank1_means = np.nanmean(rank1_by_view, axis=1)
    rank1_macro_mean = float(np.nanmean(rank1_means))

    return {
        "probe_names": probe_names,
        "rank1_by_view": rank1_by_view,
        "rank1_means": rank1_means,
        "rank1_macro_mean": rank1_macro_mean,
        "predictions_by_condition": predictions_by_condition,
        "prediction_records": prediction_records,
        "confidence_stats": confidence_stats or {},
    }


@torch.no_grad()
def compute_comparable_supcon_loss(
    loader, desc: str, *, model, criterion, device, use_amp: bool
):
    """
    Compute SupCon loss under the SAME deterministic evaluation protocol for
    both training identities and validation identities.

    The loader must use the fixed P x K identity-balanced batch sampler.
    Each clip contributes two deterministic views:
      1) center-cropped clip
      2) temporal reverse of the same center-cropped clip

    This loss is intended for train-vs-validation generalization curves.
    It is deliberately separate from the stochastic optimization loss.
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0

    for clips, subjects, _conditions, _sequence_numbers, _views in tqdm(
        loader,
        desc=desc,
        unit="batch",
        leave=False,
    ):
        clips = clips.to(device, non_blocking=True)
        labels = subjects.to(device, dtype=torch.long, non_blocking=True)

        reversed_clips = torch.flip(clips, dims=[3])
        points = torch.cat([clips, reversed_clips], dim=0)
        batch_size = clips.size(0)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):
            features = model(points)
            f1, f2 = torch.split(features, [batch_size, batch_size], dim=0)
            contrastive_features = torch.stack([f1, f2], dim=1)
            loss = criterion(contrastive_features, labels)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite comparable SupCon loss in {desc}: {loss.item()}"
            )

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError(f"{desc} loader produced zero samples.")

    return total_loss / total_samples


@torch.no_grad()
def collect_eval_embeddings(
    loader,
    desc: str,
    *,
    model,
    device,
    use_amp: bool,
    use_time_reverse: bool = True,
    collect_confidence: bool = False,
):
    """
    Collect deterministic center-crop embeddings for detailed evaluation.

    When ``collect_confidence`` is true, also return per-clip confidence
    summaries computed from the exact deterministic clip fed to the model.
    The expected clip shape is (B, 1, 3, T, 17), where channel 2 is HRNet
    keypoint confidence.
    """

    model.eval()
    embeddings: Dict[Tuple[int, int, int, int], np.ndarray] = {}
    confidence_stats: Dict[Tuple[int, int, int, int], dict] = {}

    for clips, subjects, conditions, sequence_numbers, views in tqdm(
        loader,
        desc=desc,
        unit="batch",
    ):
        if collect_confidence:
            if clips.ndim != 5 or clips.shape[1] != 1 or clips.shape[2] < 3:
                raise ValueError(
                    "Expected evaluation clips with shape (B,1,3,T,17) "
                    f"for confidence analysis, got {tuple(clips.shape)}"
                )
            confidence_batch = clips[:, 0, 2, :, :].detach().cpu().numpy()

        output = embed_batch(
            model,
            clips,
            device=device,
            use_amp=use_amp,
            use_time_reverse=use_time_reverse,
        )

        for i in range(output.shape[0]):
            key = (
                int(subjects[i]),
                int(conditions[i]),
                int(sequence_numbers[i]),
                int(views[i]),
            )
            embeddings[key] = output[i]

            if collect_confidence:
                confidence = confidence_batch[i]
                flat = confidence.reshape(-1)
                stats = {
                    "mean_confidence": float(np.mean(flat)),
                    "median_confidence": float(np.median(flat)),
                    "min_confidence": float(np.min(flat)),
                    "p10_confidence": float(np.percentile(flat, 10)),
                    "low_conf_fraction_lt_0_5": float(np.mean(flat < 0.5)),
                }
                joint_means = np.mean(confidence, axis=0)
                for joint_name, value in zip(KEYPOINT_NAMES, joint_means):
                    stats[f"joint_mean_{joint_name}"] = float(value)
                confidence_stats[key] = stats

    if collect_confidence:
        return embeddings, confidence_stats
    return embeddings


@torch.no_grad()
def train_subset_rank1(
    loader, desc: str, *, model, device, use_amp: bool, use_time_reverse: bool = True
):
    embeddings = collect_eval_embeddings(
        loader,
        desc,
        model=model,
        device=device,
        use_amp=use_amp,
        use_time_reverse=use_time_reverse,
    )
    result = evaluate_casia_b_rank1(embeddings, collect_predictions=False)
    return result["rank1_means"], result["rank1_macro_mean"]
