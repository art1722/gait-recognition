"""Embedding extraction with verified caches and per-view NM Rank-1 (V3 cells 9, 11, 27)."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .constants import CASIA_B_LABEL, PIPELINE_VERSION
from .data import load_skeleton, nm_view_coverage
from .features import embed_batch, embed_casia_b_batch, prepare_casia_b_clip
from .utils import progress, save_npz


def extract_embeddings(
    src,
    model,
    features,
    records,
    variant,
    provenance,
    audit_summary,
    output_dir,
    sequence_length,
    project_dir=None,
    batch_size=32,
    tta=True,
):
    device = next(model.parameters()).device
    protocol = {
        "checkpoint_sha": provenance["sha256"],
        "data_sha": audit_summary["data_sha256"],
        "pipeline_version": PIPELINE_VERSION,
        "sequence_length": sequence_length,
        "tta": tta,
        "normalization": "l2-after-concat",
        "torch": str(torch.__version__),
        "device": str(device),
        "batch_size": batch_size,
        "gpu_name": torch.cuda.get_device_name(device) if next(model.parameters()).is_cuda else None,
        "tf32": False,
        "precision": "float32",
    }
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    output_path = Path(output_dir) / f"{variant}_embeddings.npz"
    cache_path = Path(project_dir) / "embedding_cache" / f"{variant}_{fingerprint}.npz" if project_dir else None
    keys = np.array([r["relative"] for r in records])
    for candidate in [output_path, cache_path]:
        if candidate and candidate.is_file():
            with np.load(candidate, allow_pickle=False) as cached:
                if str(cached["fingerprint"].item()) != fingerprint or not np.array_equal(cached["clip_keys"], keys):
                    continue
                embeddings = cached["embeddings"].copy()
            if (
                embeddings.shape != (len(records), 384 if tta else 128)
                or not np.isfinite(embeddings).all()
                or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5)
            ):
                raise ValueError("Malformed embedding cache")
            save_npz(output_path, embeddings, records, fingerprint)
            print(f"{variant}: reused matching saved embeddings")
            return embeddings, {"fingerprint": fingerprint, "cache_reused": True, **protocol}
    width = 384 if tta else 128
    embeddings = np.empty((len(records), width), dtype=np.float32)
    partial_dir = (
        (cache_path.parent / "batches" / fingerprint) if cache_path else Path(output_dir) / f"{variant}_batches"
    )
    partial_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    for start in progress(range(0, len(records), batch_size), desc=f"{variant} frozen inference"):
        end = min(start + batch_size, len(records))
        part = partial_dir / f"{fingerprint}_{start:06d}_{end:06d}.npz"
        reused = False
        if part.exists():
            with np.load(part, allow_pickle=False) as saved:
                values = saved["embeddings"].copy()
                reused = (
                    values.shape == (end - start, width)
                    and np.isfinite(values).all()
                    and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5)
                    and str(saved["fingerprint"].item()) == fingerprint
                    and np.array_equal(saved["clip_keys"], keys[start:end])
                )
        if not reused:
            values = embed_batch(src, model, features[start:end], sequence_length, tta=tta)
            save_npz(part, values, records[start:end], fingerprint)
        embeddings[start:end] = values
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5):
        raise ValueError("Expected normalized retrieval embeddings")
    save_npz(output_path, embeddings, records, fingerprint)
    if cache_path:
        save_npz(cache_path, embeddings, records, fingerprint)
    return embeddings, {
        "fingerprint": fingerprint,
        "cache_reused": False,
        "inference_seconds": time.perf_counter() - start_time,
        **protocol,
    }


def rank1_nm(embeddings, records):
    if len({r["subject"] for r in records}) < 2:
        raise ValueError("At least two identities are needed; one-person rank-1 is not a meaningful benchmark")
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if len(embeddings) != len(records) or not np.isfinite(embeddings).all():
        raise ValueError("Embedding/record alignment error")
    # Known omitted clips must not silently remove an identity from a gallery/probe view.
    subjects = {r["subject"] for r in records}
    nm_view_coverage(records, subjects)
    views = [f"{i:03d}" for i in range(0, 181, 18)]
    matrix = np.full((11, 11), np.nan, dtype=np.float64)
    predictions, pair_counts = [], []
    for gi, gallery_view in enumerate(views):
        gallery_idx = [
            i
            for i, r in enumerate(records)
            if r["view"] == gallery_view and r["sequence"] in {"nm-01", "nm-02", "nm-03", "nm-04"}
        ]
        if not gallery_idx:
            raise ValueError(f"Empty gallery view {gallery_view}")
        gallery = embeddings[gallery_idx].astype(np.float64)
        for pi, probe_view in enumerate(views):
            if gi == pi:
                continue
            probe_idx = [
                i for i, r in enumerate(records) if r["view"] == probe_view and r["sequence"] in {"nm-05", "nm-06"}
            ]
            if not probe_idx:
                raise ValueError(f"Empty probe view {probe_view}")
            probe = embeddings[probe_idx].astype(np.float64)
            squared = np.maximum(
                0, (probe * probe).sum(1)[:, None] + (gallery * gallery).sum(1)[None, :] - 2 * probe @ gallery.T
            )
            best = np.argmin(squared, axis=1)
            correct = []
            for pos, probe_id in enumerate(probe_idx):
                q, g = records[probe_id], records[gallery_idx[best[pos]]]
                hit = q["subject"] == g["subject"]
                correct.append(hit)
                predictions.append(
                    {
                        "probe_subject": q["subject"],
                        "probe_sequence": q["sequence"],
                        "probe_view": probe_view,
                        "gallery_view": gallery_view,
                        "predicted_subject": g["subject"],
                        "matched_gallery_sequence": g["sequence"],
                        "distance": float(np.sqrt(squared[pos, best[pos]])),
                        "correct": int(hit),
                    }
                )
            matrix[gi, pi] = np.mean(correct) * 100
            pair_counts.append(
                {
                    "gallery_view": gallery_view,
                    "probe_view": probe_view,
                    "gallery_clips": len(gallery_idx),
                    "gallery_identities": len(subjects),
                    "probe_clips": len(probe_idx),
                    "probe_identities": len(subjects),
                    "correct_probes": int(sum(correct)),
                    "nm_rank1_percent": float(matrix[gi, pi]),
                }
            )
    by_probe = np.nanmean(matrix, axis=0)
    return {
        "matrix": matrix,
        "by_probe": by_probe,
        "mean": float(by_probe.mean()),
        "predictions": predictions,
        "pair_counts": pair_counts,
    }


def write_rank1_outputs(output_dir, variant, result):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    views = [f"{i:03d}" for i in range(0, 181, 18)]
    with (output_dir / f"{variant}_nm_rank1_by_view.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["probe_view", "nm_rank1_percent"])
        writer.writerows(zip(views, result["by_probe"]))
        writer.writerow(["mean", result["mean"]])
    with (output_dir / f"{variant}_nm_crossview_matrix.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gallery_view / probe_view"] + views)
        for view, row in zip(views, result["matrix"]):
            writer.writerow([view] + ["" if np.isnan(x) else x for x in row])
    with (output_dir / f"{variant}_nm_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["predictions"][0]))
        writer.writeheader()
        writer.writerows(result["predictions"])
    with (output_dir / f"{variant}_nm_pair_counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["pair_counts"][0]))
        writer.writeheader()
        writer.writerows(result["pair_counts"])


def evaluate_model(src, model, features, records, sequence_length, batch_size=32, tta=True):
    was_training = model.training
    model.eval()
    arrays = [
        embed_batch(src, model, features[start : start + batch_size], sequence_length, tta)
        for start in range(0, len(records), batch_size)
    ]
    embeddings = np.concatenate(arrays, axis=0)
    result = rank1_nm(embeddings, records)
    if was_training:
        model.train()
    return embeddings, result


def extract_casia_b_embeddings(
    src, model, records, provenance, output_dir, audit_summary, sequence_length, batch_size=32, tta=True
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "checkpoint_sha": provenance["sha256"],
        "data_sha": audit_summary["data_sha256"],
        "pipeline_version": "gg2-official-casia-b-coco17-v1",
        "sequence_length": sequence_length,
        "num_joints": 17,
        "tta": tta,
        "normalization": "l2-after-concat",
        "torch": str(torch.__version__),
        "precision": "float32",
        "tf32": False,
    }
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    output_path = output_dir / f"{CASIA_B_LABEL}_embeddings.npz"
    keys = np.array([record["relative"] for record in records])
    expected_shape = (len(records), 384 if tta else 128)
    if output_path.is_file():
        with np.load(output_path, allow_pickle=False) as saved:
            cached = saved["embeddings"].copy()
            cache_valid = (
                str(saved["fingerprint"].item()) == fingerprint
                and np.array_equal(saved["clip_keys"], keys)
                and cached.shape == expected_shape
                and np.isfinite(cached).all()
                and np.allclose(np.linalg.norm(cached, axis=1), 1, atol=1e-5)
            )
        if cache_valid:
            print("Official CASIA-B: reused matching saved embeddings")
            return cached, {"fingerprint": fingerprint, "cache_reused": True, **protocol}
    embeddings = np.empty(expected_shape, dtype=np.float32)
    partial_dir = output_dir / "embedding_batches" / fingerprint
    partial_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    for start in progress(range(0, len(records), batch_size), desc="official CASIA-B frozen inference"):
        end = min(start + batch_size, len(records))
        part = partial_dir / f"{start:06d}_{end:06d}.npz"
        reused = False
        if part.is_file():
            with np.load(part, allow_pickle=False) as saved:
                values = saved["embeddings"].copy()
                reused = (
                    str(saved["fingerprint"].item()) == fingerprint
                    and np.array_equal(saved["clip_keys"], keys[start:end])
                    and values.shape == (end - start, expected_shape[1])
                    and np.isfinite(values).all()
                    and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5)
                )
        if not reused:
            feats = torch.stack(
                [
                    prepare_casia_b_clip(src, load_skeleton(record["path"]), sequence_length)
                    for record in records[start:end]
                ]
            )
            values = embed_casia_b_batch(src, model, feats, sequence_length, tta=tta)
            save_npz(part, values, records[start:end], fingerprint)
        embeddings[start:end] = values
    save_npz(output_path, embeddings, records, fingerprint)
    return embeddings, {
        "fingerprint": fingerprint,
        "cache_reused": False,
        "inference_seconds": time.perf_counter() - start_time,
        **protocol,
    }
