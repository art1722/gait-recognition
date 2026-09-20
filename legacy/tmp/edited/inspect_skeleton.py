"""Inspect one or more CASIA-B HRNet skeleton clips side by side.

Examples (Windows cmd):
  python inspect_skeleton.py --clip 101/cl-01/090 --loop
  python inspect_skeleton.py --clip 101/cl-01/090 --clip 100/nm-01/090 --loop

  python inspect_skeleton.py --clip 101/cl-01/090 --loop --eval-60
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np


DEFAULT_DATA_ROOT = Path(
    r"C:\programming\python_programme\part_time\skeleton\data\CASIA-B_HRNet"
)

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

SKELETON = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay CASIA-B HRNet skeleton clips and inspect joint confidence."
    )
    parser.add_argument(
        "--clip",
        action="append",
        required=True,
        metavar="SUBJECT/SEQUENCE/VIEW",
        help="May be repeated, for example 101/cl-01/090.",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument(
        "--loop", action="store_true", help="Replay until q is pressed."
    )
    parser.add_argument("--names", action="store_true", help="Show joint names.")
    parser.add_argument(
        "--eval-60",
        action="store_true",
        help="Apply the project's evaluation preprocessing: reflect-pad, then center-crop to 60 frames.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="Optional MP4 output. The display works without this option.",
    )
    return parser.parse_args()


def resolve_clip(data_root: Path, clip: str) -> tuple[str, Path]:
    parts = clip.replace("\\", "/").split("/")
    if len(parts) != 3:
        raise ValueError(f"Expected SUBJECT/SEQUENCE/VIEW, received {clip!r}")

    subject, sequence, view = parts
    subject = f"{int(subject):03d}"
    view = f"{int(view):03d}"
    if sequence not in {
        "nm-01",
        "nm-02",
        "nm-03",
        "nm-04",
        "nm-05",
        "nm-06",
        "bg-01",
        "bg-02",
        "cl-01",
        "cl-02",
    }:
        raise ValueError(f"Unsupported sequence: {sequence}")
    if view not in {
        "000",
        "018",
        "036",
        "054",
        "072",
        "090",
        "108",
        "126",
        "144",
        "162",
        "180",
    }:
        raise ValueError(f"Unsupported view: {view}")

    label = f"{subject}/{sequence}/{view}"
    return label, data_root / subject / sequence / view / f"{view}.pkl"


def load_clip(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Clip not found: {path}")
    with path.open("rb") as stream:
        skeleton = np.asarray(pickle.load(stream), dtype=np.float32)
    if skeleton.ndim != 3 or skeleton.shape[1] != 17 or skeleton.shape[2] < 3:
        raise ValueError(f"Expected (T,17,3+), got {skeleton.shape} in {path}")
    if not np.isfinite(skeleton[:, :, :3]).all():
        raise ValueError(f"NaN/Inf found in {path}")
    return skeleton[:, :, :3]


def eval_preprocess_60(skeleton: np.ndarray) -> np.ndarray:
    """Match GaitGraph2StylePadSequence + SafeSelectSequenceCenter."""
    target_length = 60
    input_length = skeleton.shape[0]
    if input_length <= 0:
        raise ValueError("Skeleton sequence has zero frames")

    if input_length < target_length:
        diff = target_length + 1 - input_length
        length_before = int(np.ceil(diff / 2.0))
        length_after = int(diff / 2.0) + 1
        padded = skeleton.copy()
        while length_before > padded.shape[0] or length_after > padded.shape[0]:
            padded = np.concatenate(
                [np.flip(padded, axis=0), padded, np.flip(padded, axis=0)], axis=0
            )
        before = np.flip(padded[1:length_before], axis=0)
        after = np.flip(padded[-1 - length_after : -1], axis=0)
        skeleton = np.concatenate([before, padded, after], axis=0)[:target_length]

    start = (skeleton.shape[0] - target_length) // 2
    return skeleton[start : start + target_length].copy()


def confidence_color(confidence: float) -> tuple[int, int, int]:
    confidence = float(np.clip(confidence, 0.0, 1.0))
    red = round(255 * (1.0 - confidence))
    green = round(255 * confidence)
    return 0, green, red


def render_frame(
    frame: np.ndarray,
    label: str,
    frame_index: int,
    *,
    show_names: bool,
    width: int = 640,
    height: int = 520,
) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    coordinates = frame[:, :2].copy()
    confidences = frame[:, 2]

    valid = (coordinates[:, 0] > 0) | (coordinates[:, 1] > 0)
    if np.any(valid):
        minimum = coordinates[valid].min(axis=0)
        maximum = coordinates[valid].max(axis=0)
        span = np.maximum(maximum - minimum, 1.0)
        scale = min((width - 80) / span[0], (height - 130) / span[1])
        coordinates = (coordinates - minimum) * scale + np.array([40.0, 95.0])

    for first, second in SKELETON:
        if not valid[first] or not valid[second]:
            continue
        color = confidence_color(min(confidences[first], confidences[second]))
        cv2.line(
            canvas,
            tuple(np.rint(coordinates[first]).astype(int)),
            tuple(np.rint(coordinates[second]).astype(int)),
            color,
            3,
            cv2.LINE_AA,
        )

    for index, ((x, y), confidence) in enumerate(zip(coordinates, confidences)):
        if not valid[index]:
            continue
        point = round(float(x)), round(float(y))
        color = confidence_color(confidence)
        cv2.circle(canvas, point, 7, color, -1, cv2.LINE_AA)
        name = KEYPOINT_NAMES[index] if show_names else str(index)
        cv2.putText(
            canvas,
            f"{name}:{confidence:.2f}",
            (point[0] + 8, point[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    mean_confidence = float(np.mean(confidences))
    cv2.putText(
        canvas,
        label,
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"frame={frame_index}  mean_conf={mean_confidence:.3f}",
        (18, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        confidence_color(mean_confidence),
        2,
        cv2.LINE_AA,
    )
    return canvas


def tile(images: list[np.ndarray]) -> np.ndarray:
    if len(images) == 1:
        return images[0]
    rows = []
    for start in range(0, len(images), 2):
        row = images[start : start + 2]
        if len(row) == 1:
            row.append(np.zeros_like(row[0]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def main() -> None:
    args = parse_args()
    resolved = [resolve_clip(args.data_root, clip) for clip in args.clip]
    labels = [label for label, _ in resolved]
    clips = [load_clip(path) for _, path in resolved]
    if args.eval_60:
        clips = [eval_preprocess_60(clip) for clip in clips]
        labels = [f"{label} [eval-60]" for label in labels]

    for label, path, clip in zip(labels, (x[1] for x in resolved), clips):
        print(f"{label}: {clip.shape[0]} frames, {path}")

    preview = tile(
        [
            render_frame(clip[0], label, 0, show_names=args.names)
            for label, clip in zip(labels, clips)
        ]
    )
    writer = None
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.save),
            cv2.VideoWriter_fourcc(*"mp4v"),
            args.fps,
            (preview.shape[1], preview.shape[0]),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create video: {args.save}")

    window = "CASIA-B skeleton inspector | q=quit space=pause r=restart"
    frame_index = 0
    paused = False
    maximum_frames = max(len(clip) for clip in clips)
    delay = max(1, round(1000 / args.fps))

    try:
        while True:
            images = []
            for label, clip in zip(labels, clips):
                local_index = min(frame_index, len(clip) - 1)
                images.append(
                    render_frame(
                        clip[local_index], label, local_index, show_names=args.names
                    )
                )
            canvas = tile(images)
            cv2.imshow(window, canvas)
            if writer is not None and not paused:
                writer.write(canvas)

            key = cv2.waitKey(0 if paused else delay) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
                continue
            if key == ord("r"):
                frame_index = 0
                paused = False
                continue
            if paused:
                continue

            frame_index += 1
            if frame_index >= maximum_frames:
                if args.loop:
                    frame_index = 0
                else:
                    break
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if args.save:
        print(f"Saved: {args.save.resolve()}")


if __name__ == "__main__":
    main()
