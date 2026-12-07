"""CASIA-B NM discovery, staging, loading and audit (V3 notebook cell 7 + subject_splits).

Logic is unchanged. Added: ``data_source="direct"`` reads the dataset folder in place
(LANTA /project storage) instead of copying it. Record ``relative`` keys and the audit
fingerprint are path-independent, so direct and staged data give identical fingerprints.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import zipfile
from pathlib import Path

import numpy as np

from .constants import NM_SEQUENCES, NM_VIEWS
from .utils import atomic_json, sha256_file


def subject_splits(mode):
    if mode == "dev":
        return [f"{i:03d}" for i in range(1, 60)], [f"{i:03d}" for i in range(60, 75)]
    if mode == "final":
        return [f"{i:03d}" for i in range(1, 75)], [f"{i:03d}" for i in range(75, 125)]
    raise ValueError("mode must be dev or final")


def clip_key(name, sequences=NM_SEQUENCES):
    parts = Path(name).parts
    if len(parts) < 4:
        return None
    subject, sequence, view, filename = parts[-4:]
    if (
        len(subject) == 3
        and subject.isdigit()
        and sequence in sequences
        and view in NM_VIEWS
        and filename == f"{view}.pkl"
    ):
        return subject, sequence, view
    return None


def stage_nm(
    project_dir,
    workspace,
    subjects,
    source_mode="auto",
    zip_name="CASIA-B_HRNet.zip",
    folder_name="CASIA-B_HRNet",
    data_root=None,
    sequences=NM_SEQUENCES,
):
    project_dir, workspace = Path(project_dir), Path(workspace)
    sequences = list(sequences)
    if source_mode == "direct":
        root = Path(data_root) if data_root else project_dir / folder_name
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset folder not found: {root}")
        print(f"Reading clips in place (no copy): {root}")
        return root, {"mode": "direct", "path": str(root), "selected_clips": None, "archive_size_bytes": None}
    zip_source = project_dir / zip_name
    folder_source = Path(data_root) if data_root else project_dir / folder_name
    if source_mode == "auto":
        source_mode = "folder" if folder_source.is_dir() else "zip"
    if source_mode not in {"zip", "folder"}:
        raise ValueError("data_source must be auto, zip, folder, or direct")
    source = zip_source if source_mode == "zip" else folder_source
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset not found: {source}. Set dataset_zip_name / dataset_folder_name / data_root. "
            "Use your CASIA-B HRNet dataset; no OUMVLP dataset is needed."
        )
    # Different selections get separate local staging folders; originals are preserved.
    selected_key = sorted(subjects) if sequences == NM_SEQUENCES else [sorted(subjects), sequences]
    selection = hashlib.sha256(json.dumps(selected_key).encode()).hexdigest()[:12]
    local_root = workspace / f"casia_nm_{selection}"
    local_root.mkdir(parents=True, exist_ok=True)
    selected = set(subjects)
    copied = 0
    if source_mode == "zip":
        local_archive = workspace / "dataset_download" / source.name
        local_archive.parent.mkdir(parents=True, exist_ok=True)
        marker = local_archive.with_suffix(local_archive.suffix + ".source.json")
        info = {"source": str(source), "size": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}
        old = json.loads(marker.read_text()) if marker.exists() else None
        if not local_archive.exists() or old != info:
            print(f"Copying CASIA-B archive to local disk: {info['size'] / 1e6:.1f} MB")
            temp = local_archive.with_name(local_archive.name + ".partial")
            shutil.copyfile(source, temp)
            temp.replace(local_archive)
            atomic_json(marker, info)
        with zipfile.ZipFile(local_archive) as archive:
            seen = set()
            for item in archive.infolist():
                key = clip_key(item.filename, sequences)
                if key is None or key[0] not in selected:
                    continue
                if key in seen:
                    raise ValueError(f"Duplicate dataset clip in archive: {key}")
                seen.add(key)
                subject, sequence, view = key
                dest = local_root / subject / sequence / view / f"{view}.pkl"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(item))
                copied += 1
        # Files staged by a previous source version cannot hide newly missing clips.
        for path in local_root.rglob("*.pkl"):
            if clip_key(path, sequences) not in seen:
                path.unlink()
    else:
        for subject in subjects:
            for sequence in sequences:
                for view in NM_VIEWS:
                    rel = Path(subject) / sequence / view / f"{view}.pkl"
                    src, dest = source / rel, local_root / rel
                    if not src.is_file():
                        if dest.exists():
                            dest.unlink()
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
                    copied += 1
    print(
        f"Selected {copied} clips ({', '.join(sequences)}); "
        f"expected {len(subjects) * len(sequences) * len(NM_VIEWS)}. Source: {source_mode}"
    )
    return local_root, {
        "mode": source_mode,
        "path": str(source),
        "selected_clips": copied,
        "archive_size_bytes": source.stat().st_size if source_mode == "zip" else None,
    }


def load_skeleton(path):
    # These are the project's own HRNet pickle arrays, not downloaded dataset pickles.
    with Path(path).open("rb") as stream:
        raw = np.asarray(pickle.load(stream))
    if raw.ndim != 3 or raw.shape[1] != 17 or raw.shape[2] < 3 or len(raw) == 0:
        raise ValueError(f"Expected nonempty (T,17,>=3), got {raw.shape}: {path}")
    raw = np.asarray(raw[:, :, :3], dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError(f"NaN/Inf in {path}")
    return raw


def nm_view_coverage(records, subjects):
    """Keep every evaluation identity represented at each gallery and probe view."""
    subjects = set(subjects)
    if {r["subject"] for r in records} != subjects:
        raise ValueError("Available NM records do not represent every requested identity")
    counts = {}
    for r in records:
        role = "gallery" if r["sequence"] in NM_SEQUENCES[:4] else "probe"
        key = r["subject"], r["view"], role
        counts[key] = counts.get(key, 0) + 1
    rows, gaps = [], []
    for subject in sorted(subjects):
        for view in NM_VIEWS:
            for role, expected in [("gallery", 4), ("probe", 2)]:
                count = counts.get((subject, view, role), 0)
                rows.append(
                    {
                        "subject": subject,
                        "view": view,
                        "role": role,
                        "available_clips": count,
                        "expected_clips": expected,
                    }
                )
                if count == 0:
                    gaps.append(f"{subject}/{view}/{role}")
    if gaps:
        raise ValueError(
            "Missing all gallery or probe clips for an identity/view. "
            f"First gaps: {gaps[:8]}. Evaluation cannot keep the declared identity set at every view."
        )
    return rows


def discover_nm(root, subjects, allowed_missing=(), return_coverage=False):
    allowed = set(allowed_missing)
    for relative in allowed:
        key = clip_key(relative)
        if key is None or relative != f"{key[0]}/{key[1]}/{key[2]}/{key[2]}.pkl":
            raise ValueError(f"Invalid declared missing-clip path: {relative}")
    records, missing = [], []
    for subject in sorted(subjects):
        for sequence in NM_SEQUENCES:
            for view in NM_VIEWS:
                relative = f"{subject}/{sequence}/{view}/{view}.pkl"
                path = Path(root) / relative
                if not path.is_file():
                    missing.append(relative)
                else:
                    records.append(
                        {
                            "subject": subject,
                            "sequence": sequence,
                            "view": view,
                            "relative": relative,
                            "path": str(path),
                        }
                    )
    unexpected = [relative for relative in missing if relative not in allowed]
    if unexpected:
        raise FileNotFoundError(
            f"Missing {len(unexpected)} undeclared NM clips out of {len(subjects) * 66} expected. "
            f"First missing: {unexpected[:8]}. Confirm evaluation omissions before adding them "
            "to known_missing_eval_clips. Training coverage remains strict."
        )
    view_rows = nm_view_coverage(records, subjects)
    gallery = [r for r in records if r["sequence"] in NM_SEQUENCES[:4]]
    probes = [r for r in records if r["sequence"] in NM_SEQUENCES[4:]]
    coverage = {
        "expected_clips": len(subjects) * 66,
        "available_clips": len(records),
        "identities": len(subjects),
        "missing_clips": missing,
        "missing_count": len(missing),
        "gallery_expected": len(subjects) * 44,
        "gallery_available": len(gallery),
        "probe_expected": len(subjects) * 22,
        "probe_available": len(probes),
        "missing_gallery_clips": [r for r in missing if r.split("/")[1] in NM_SEQUENCES[:4]],
        "missing_probe_clips": [r for r in missing if r.split("/")[1] in NM_SEQUENCES[4:]],
        "every_identity_present_at_every_gallery_and_probe_view": True,
        "policy": "use available declared clips; no replacement; preserve view-macro averaging",
        "view_coverage": view_rows,
    }
    if missing:
        print(f"Declared evaluation omissions: {len(missing)}. Using {len(records)}/{len(subjects) * 66} clips.")
        for relative in missing:
            print("  Missing:", relative)
    return (records, coverage) if return_coverage else records


def discover_train(root, subjects, sequences=NM_SEQUENCES, allowed_missing=()):
    """Training clips for the requested sequences. Missing clips must be declared."""
    sequences = list(sequences)
    allowed = set(allowed_missing)
    for relative in allowed:
        key = clip_key(relative, sequences)
        if key is None or relative != f"{key[0]}/{key[1]}/{key[2]}/{key[2]}.pkl" or key[0] not in subjects:
            raise ValueError(f"Invalid declared missing training clip: {relative}")
    records, missing = [], []
    for subject in sorted(subjects):
        for sequence in sequences:
            for view in NM_VIEWS:
                relative = f"{subject}/{sequence}/{view}/{view}.pkl"
                path = Path(root) / relative
                if not path.is_file():
                    missing.append(relative)
                else:
                    records.append(
                        {
                            "subject": subject,
                            "sequence": sequence,
                            "view": view,
                            "relative": relative,
                            "path": str(path),
                        }
                    )
    unexpected = [relative for relative in missing if relative not in allowed]
    if unexpected:
        raise FileNotFoundError(
            f"Missing {len(unexpected)} undeclared training clips out of "
            f"{len(subjects) * len(sequences) * len(NM_VIEWS)} expected. First missing: {unexpected[:8]}. "
            "Declare confirmed omissions in known_missing_train_clips."
        )
    stale = sorted(allowed - set(missing))
    if stale:
        raise ValueError(f"Declared missing training clips exist on disk: {stale[:8]}")
    if {r["subject"] for r in records} != set(subjects):
        raise ValueError("Available training records do not represent every training identity")
    if missing:
        print(f"Declared training omissions: {len(missing)}. Using {len(records)} training clips.")
    return records


def audit_nm(records):
    rows = []
    for record in records:
        raw = load_skeleton(record["path"])
        confidence = raw[:, :, 2]
        rows.append(
            {
                "clip": record["relative"],
                "subject": record["subject"],
                "sequence": record["sequence"],
                "view": record["view"],
                "frames": len(raw),
                "sha256": sha256_file(record["path"]),
                "x_min": float(raw[:, :, 0].min()),
                "x_max": float(raw[:, :, 0].max()),
                "y_min": float(raw[:, :, 1].min()),
                "y_max": float(raw[:, :, 1].max()),
                "confidence_min": float(confidence.min()),
                "confidence_max": float(confidence.max()),
                "confidence_mean": float(confidence.mean()),
                "confidence_outside_0_1": int(((confidence < 0) | (confidence > 1)).sum()),
                "x_zero": int((raw[:, :, 0] == 0).sum()),
            }
        )
    fingerprint = hashlib.sha256(json.dumps([(r["clip"], r["sha256"]) for r in rows]).encode()).hexdigest()
    summary = {
        "clips": len(rows),
        "identities": len({r["subject"] for r in rows}),
        "frames_min": min(r["frames"] for r in rows),
        "frames_max": max(r["frames"] for r in rows),
        "x_range": [min(r["x_min"] for r in rows), max(r["x_max"] for r in rows)],
        "y_range": [min(r["y_min"] for r in rows), max(r["y_max"] for r in rows)],
        "confidence_range": [min(r["confidence_min"] for r in rows), max(r["confidence_max"] for r in rows)],
        "confidence_outside_0_1": sum(r["confidence_outside_0_1"] for r in rows),
        "x_zero": sum(r["x_zero"] for r in rows),
        "data_sha256": fingerprint,
        "confidence_policy": "preserve original values; no clipping",
        "coordinate_policy": "preserve supplied x/y; no rescaling",
    }
    return rows, summary
