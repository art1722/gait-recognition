"""Cross-view Rank-1 for NM, BG and CL probes against the NM-01–04 gallery (evaluation only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .constants import BG_SEQUENCES, CL_SEQUENCES, NM_SEQUENCES, NM_VIEWS

GALLERY_SEQUENCES = NM_SEQUENCES[:4]
PROBE_SEQUENCES = {"nm": NM_SEQUENCES[4:], "bg": BG_SEQUENCES, "cl": CL_SEQUENCES}


def discover_condition_records(root, subjects, nm_allowed_missing=()):
    """Gallery plus NM/BG/CL probe clips. Missing NM clips must be declared; missing BG/CL clips are reported."""
    allowed = set(nm_allowed_missing)
    sequences = GALLERY_SEQUENCES + [s for c in ("nm", "bg", "cl") for s in PROBE_SEQUENCES[c]]
    records, missing = [], []
    for subject in sorted(subjects):
        for sequence in sequences:
            for view in NM_VIEWS:
                relative = f"{subject}/{sequence}/{view}/{view}.pkl"
                path = Path(root) / relative
                if path.is_file():
                    records.append(
                        {
                            "subject": subject,
                            "sequence": sequence,
                            "view": view,
                            "relative": relative,
                            "path": str(path),
                        }
                    )
                else:
                    missing.append(relative)
    undeclared = [r for r in missing if r.split("/")[1].startswith("nm") and r not in allowed]
    if undeclared:
        raise FileNotFoundError(f"Undeclared missing NM evaluation clips: {undeclared[:8]}")
    stale = sorted(allowed - set(missing))
    if stale:
        raise ValueError(f"Declared missing NM clips exist on disk: {stale[:8]}")
    gallery = {(r["subject"], r["view"]) for r in records if r["sequence"] in GALLERY_SEQUENCES}
    gaps = [(s, v) for s in sorted(subjects) for v in NM_VIEWS if (s, v) not in gallery]
    if gaps:
        raise ValueError(f"Identities without any gallery clip at a view: {gaps[:8]}")
    coverage = {}
    for condition, probe_sequences in PROBE_SEQUENCES.items():
        expected = len(subjects) * len(probe_sequences) * len(NM_VIEWS)
        absent = sorted(r for r in missing if r.split("/")[1] in probe_sequences)
        coverage[condition] = {
            "expected_probes": expected,
            "available_probes": expected - len(absent),
            "missing": absent,
        }
    coverage["gallery"] = {
        "expected": len(subjects) * len(GALLERY_SEQUENCES) * len(NM_VIEWS),
        "missing": sorted(r for r in missing if r.split("/")[1] in GALLERY_SEQUENCES),
    }
    return records, coverage


def rank1_by_condition(embeddings, records, condition):
    """Same rule as the NM protocol: nearest gallery clip, identical views excluded, view-averaged."""
    probe_sequences = set(PROBE_SEQUENCES[condition])
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if len(embeddings) != len(records) or not np.isfinite(embeddings).all():
        raise ValueError("Embedding/record alignment error")
    views = list(NM_VIEWS)
    matrix = np.full((len(views), len(views)), np.nan)
    predictions, pair_counts = [], []
    for gi, gallery_view in enumerate(views):
        gallery_idx = [
            i for i, r in enumerate(records) if r["view"] == gallery_view and r["sequence"] in GALLERY_SEQUENCES
        ]
        if not gallery_idx:
            raise ValueError(f"Empty gallery view {gallery_view}")
        gallery = embeddings[gallery_idx]
        for pi, probe_view in enumerate(views):
            if gi == pi:
                continue
            probe_idx = [
                i for i, r in enumerate(records) if r["view"] == probe_view and r["sequence"] in probe_sequences
            ]
            if not probe_idx:
                continue
            probe = embeddings[probe_idx]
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
                        "condition": condition,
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
                    "condition": condition,
                    "gallery_view": gallery_view,
                    "probe_view": probe_view,
                    "gallery_clips": len(gallery_idx),
                    "probe_clips": len(probe_idx),
                    "correct_probes": int(sum(correct)),
                    "rank1_percent": float(matrix[gi, pi]),
                }
            )
    by_probe = np.nanmean(matrix, axis=0)
    return {
        "condition": condition,
        "matrix": matrix,
        "by_probe": by_probe,
        "mean": float(np.nanmean(by_probe)),
        "predictions": predictions,
        "pair_counts": pair_counts,
    }
