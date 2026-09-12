import os
import pickle
from pathlib import Path

import cv2
import numpy as np

# ----------------------------
# COCO-17 keypoint order
# ----------------------------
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


# Skeleton connections in COCO format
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


def is_valid_keypoint(x, y):
    """
    HRNet may represent a missing keypoint as (0, 0)
    or sometimes negative coordinates.
    """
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
    """
    Draw a COCO-17 skeleton on a larger canvas.

    Parameters
    ----------
    keypoints:
        Array with shape (17, 2).

    source_width, source_height:
        Coordinate resolution used by the original keypoints.

    output_width, output_height:
        Resolution of the displayed and saved skeleton video.

    show_names:
        False -> label points as 0, 1, ..., 16
        True  -> label points as "0:nose", "1:left_eye", etc.
    """

    canvas = np.zeros((output_height, output_width, 3), dtype=np.uint8)

    keypoints = np.asarray(keypoints, dtype=np.float32)

    if keypoints.shape != (17, 2):
        raise ValueError(
            f"Expected keypoints with shape (17, 2), but received {keypoints.shape}"
        )

    # Scale coordinates from the original resolution to output resolution
    scale_x = output_width / source_width
    scale_y = output_height / source_height

    scaled_keypoints = keypoints.copy()
    scaled_keypoints[:, 0] *= scale_x
    scaled_keypoints[:, 1] *= scale_y

    # Draw skeleton lines first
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

    # Draw keypoints and their indices
    for idx, ((original_x, original_y), (x, y)) in enumerate(
        zip(keypoints, scaled_keypoints)
    ):
        if not is_valid_keypoint(original_x, original_y):
            continue

        x = round(x)
        y = round(y)

        # Create a deterministic point color
        point_color = ((idx * 100) % 255, (idx * 100) % 255, 255)

        cv2.circle(
            canvas,
            (x, y),
            point_radius,
            color=point_color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

        if show_names:
            label = f"{idx}:{KEYPOINT_NAMES[idx]}"
        else:
            label = str(idx)

        # Put the label slightly above and to the right of the point
        text_position = (
            min(x + point_radius + 4, output_width - 120),
            max(y - point_radius - 4, 20),
        )

        # Black outline to keep text readable
        cv2.putText(
            canvas,
            label,
            text_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            thickness=4,
            lineType=cv2.LINE_AA,
        )

        cv2.putText(
            canvas,
            label,
            text_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    return canvas


# --------------------------------------------------
# Configuration
# --------------------------------------------------

pickle_path = (
    r"C:\art_work_2\semester_4_1"
    r"\CASIA-B_HRNet\002\nm-02\000\000.pkl"
)
pickle_file = Path(pickle_path)

subject_id = pickle_file.parents[2].name
sequence = pickle_file.parents[1].name
view_angle = pickle_file.parent.name

# Text displayed inside the video
sequence_info = f"{subject_id}/{sequence}/{view_angle}"

# Safe text used in the output filename
sequence_filename = f"{subject_id}_{sequence}_{view_angle}"

print("Sequence:", sequence_info)

# Resolution of coordinates stored in the pickle file
SOURCE_WIDTH = 320
SOURCE_HEIGHT = 240

# Actual display and saved-video resolution
OUTPUT_WIDTH = 960
OUTPUT_HEIGHT = 720

# 25 ms per frame is approximately 40 FPS
VIDEO_FPS = 40.0

output_video_path = os.path.join(
    os.getcwd(), f"skeleton_keypoints_{sequence_filename}.mp4"
)

# --------------------------------------------------
# Load skeleton data
# --------------------------------------------------

with open(pickle_path, "rb") as file:
    skel_data = pickle.load(file)

skel_data = np.asarray(skel_data)

print("Skeleton data type:", type(skel_data))
print("Skeleton data shape:", skel_data.shape)
print("Number of frames:", skel_data.shape[0])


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


# --------------------------------------------------
# Create MP4 writer
# --------------------------------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_writer = cv2.VideoWriter(
    output_video_path, fourcc, VIDEO_FPS, (OUTPUT_WIDTH, OUTPUT_HEIGHT)
)

if not video_writer.isOpened():
    raise RuntimeError(
        "Could not create the output video. "
        "Your OpenCV installation may not support the mp4v codec."
    )


# Create a resizable display window
window_name = "Skeleton Keypoints"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

cv2.resizeWindow(window_name, OUTPUT_WIDTH, OUTPUT_HEIGHT)


# --------------------------------------------------
# Render, display, and save every frame
# --------------------------------------------------

try:
    for frame_idx, this_skeleton in enumerate(skel_data):
        # Use only x and y for drawing
        keypoint_coordinates = this_skeleton[:, :2]

        canvas = draw_keypoints(
            keypoints=keypoint_coordinates,
            source_width=SOURCE_WIDTH,
            source_height=SOURCE_HEIGHT,
            output_width=OUTPUT_WIDTH,
            output_height=OUTPUT_HEIGHT,
            point_radius=8,
            line_thickness=4,
            show_names=False,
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
            f"Sequence: {sequence_info}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

        video_writer.write(canvas)
        cv2.imshow(window_name, canvas)

        if cv2.waitKey(round(1000 / VIDEO_FPS)) & 0xFF == ord("q"):
            print("Rendering stopped by user.")
            break

finally:
    video_writer.release()
    cv2.destroyAllWindows()


print(f"Video saved to: {output_video_path}")
