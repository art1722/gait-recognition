from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import cv2
import numpy as np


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

DEFAULT_DATA_ROOT = Path(
    r"C:\programming\python_programme\part_time\skeleton\data\CASIA-B_HRNet"
)

SOURCE_WIDTH = 320
SOURCE_HEIGHT = 240

OUTPUT_WIDTH = 960
OUTPUT_HEIGHT = 720

VIDEO_FPS = 25.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two CASIA-B HRNet skeleton clips side by side."
    )
    parser.add_argument(
        "--clip1",
        required=True,
        metavar="SUBJECT/SEQUENCE/VIEW",
        help="First clip, e.g. 101/cl-01/090",
    )
    parser.add_argument(
        "--clip2",
        required=True,
        metavar="SUBJECT/SEQUENCE/VIEW",
        help="Second clip, e.g. 084/cl-01/090",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="CASIA-B_HRNet dataset root.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=VIDEO_FPS,
        help="Display and saved-video FPS.",
    )
    parser.add_argument(
        "--names",
        action="store_true",
        help="Show COCO joint names instead of only joint indices.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="Optional MP4 output path.",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop until q is pressed.",
    )
    return parser.parse_args()


def is_valid_keypoint(x, y):
    return not (x <= 0 and y <= 0)


def draw_keypoints(
    keypoints,
    source_width=320,
    source_height=240,
    output_width=960,
    output_height=720,
    point_radius=8,
    line_thickness=4,
    show_names=False,
):
    canvas = np.zeros((output_height, output_width, 3), dtype=np.uint8)

    keypoints = np.asarray(keypoints, dtype=np.float32)

    if keypoints.shape != (17, 2):
        raise ValueError(
            f"Expected keypoints with shape (17, 2), but received {keypoints.shape}"
        )

    scale_x = output_width / source_width
    scale_y = output_height / source_height

    scaled_keypoints = keypoints.copy()
    scaled_keypoints[:, 0] *= scale_x
    scaled_keypoints[:, 1] *= scale_y

    for i, j in SKELETON:
        original_x1, original_y1 = keypoints[i]
        original_x2, original_y2 = keypoints[j]

        if not is_valid_keypoint(original_x1, original_y1):
            continue
        if not is_valid_keypoint(original_x2, original_y2):
            continue

        x1, y1 = scaled_keypoints[i]
        x2, y2 = scaled_keypoints[j]

        cv2.line(
            canvas,
            (round(x1), round(y1)),
            (round(x2), round(y2)),
            color=(0, 255, 0),
            thickness=line_thickness,
            lineType=cv2.LINE_AA,
        )

    for idx, ((original_x, original_y), (x, y)) in enumerate(
        zip(keypoints, scaled_keypoints)
    ):
        if not is_valid_keypoint(original_x, original_y):
            continue

        x = round(x)
        y = round(y)

        point_color = ((idx * 100) % 255, (idx * 100) % 255, 255)

        cv2.circle(
            canvas,
            (x, y),
            point_radius,
            color=point_color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

        # label = f"{idx}:{KEYPOINT_NAMES[idx]}" if show_names else str(idx)

        # text_position = (
        #     min(x + point_radius + 4, output_width - 120),
        #     max(y - point_radius - 4, 20),
        # )

        # cv2.putText(
        #     canvas,
        #     label,
        #     text_position,
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     0.65,
        #     (0, 0, 0),
        #     thickness=4,
        #     lineType=cv2.LINE_AA,
        # )

        # cv2.putText(
        #     canvas,
        #     label,
        #     text_position,
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     0.65,
        #     (255, 255, 255),
        #     thickness=2,
        #     lineType=cv2.LINE_AA,
        # )

    return canvas


def resolve_clip(data_root: Path, clip: str) -> tuple[str, Path]:
    parts = clip.replace("\\", "/").split("/")

    if len(parts) != 3:
        raise ValueError(
            f"Expected SUBJECT/SEQUENCE/VIEW, received {clip!r}"
        )

    subject, sequence, view = parts
    subject = f"{int(subject):03d}"
    view = f"{int(view):03d}"

    path = data_root / subject / sequence / view / f"{view}.pkl"
    label = f"{subject}/{sequence}/{view}"

    return label, path


def load_clip(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Clip not found: {path}")

    with path.open("rb") as file:
        skel_data = np.asarray(pickle.load(file))

    if skel_data.ndim != 3 or skel_data.shape[1] != 17:
        raise ValueError(
            "Expected skeleton data with shape "
            f"(num_frames, 17, 2 or 3), but received {skel_data.shape}"
        )

    if skel_data.shape[2] not in (2, 3):
        raise ValueError(
            "Each keypoint must contain either [x, y] "
            f"or [x, y, confidence], but received {skel_data.shape[2]} values."
        )

    return skel_data


def render_clip_frame(
    skeleton: np.ndarray,
    label: str,
    frame_idx: int,
    show_names: bool,
) -> np.ndarray:
    canvas = draw_keypoints(
        keypoints=skeleton[:, :2],
        source_width=SOURCE_WIDTH,
        source_height=SOURCE_HEIGHT,
        output_width=OUTPUT_WIDTH,
        output_height=OUTPUT_HEIGHT,
        point_radius=8,
        line_thickness=4,
        show_names=show_names,
    )

    cv2.putText(
        canvas,
        f"Frame: {frame_idx}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        f"Sequence: {label}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    return canvas


def main() -> None:
    args = parse_args()

    label1, path1 = resolve_clip(args.data_root, args.clip1)
    label2, path2 = resolve_clip(args.data_root, args.clip2)

    clip1 = load_clip(path1)
    clip2 = load_clip(path2)

    print(f"Clip 1: {label1} | {clip1.shape[0]} frames | {path1}")
    print(f"Clip 2: {label2} | {clip2.shape[0]} frames | {path2}")

    # Compare only the common duration so both subjects advance together.
    num_frames = min(len(clip1), len(clip2))

    if len(clip1) != len(clip2):
        print(
            f"Different clip lengths; comparing the first {num_frames} frames "
            "of both clips."
        )

    combined_width = OUTPUT_WIDTH * 2
    combined_height = OUTPUT_HEIGHT

    writer = None
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(args.save),
            fourcc,
            args.fps,
            (combined_width, combined_height),
        )

        if not writer.isOpened():
            raise RuntimeError(
                "Could not create output video. "
                "Your OpenCV installation may not support the mp4v codec."
            )

    window_name = "Skeleton comparison | q=quit r=restart"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, combined_width, combined_height)

    delay = max(1, round(1000 / args.fps))
    frame_idx = 0

    try:
        while True:
            left = render_clip_frame(
                clip1[frame_idx],
                label1,
                frame_idx,
                args.names,
            )
            right = render_clip_frame(
                clip2[frame_idx],
                label2,
                frame_idx,
                args.names,
            )

            combined = np.hstack([left, right])

            if writer is not None:
                writer.write(combined)

            cv2.imshow(window_name, combined)

            key = cv2.waitKey(delay) & 0xFF

            if key == ord("q"):
                print("Rendering stopped by user.")
                break

            if key == ord("r"):
                frame_idx = 0
                continue

            frame_idx += 1

            if frame_idx >= num_frames:
                if args.loop:
                    frame_idx = 0
                else:
                    break

    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if args.save:
        print(f"Video saved to: {args.save.resolve()}")


if __name__ == "__main__":
    main()
