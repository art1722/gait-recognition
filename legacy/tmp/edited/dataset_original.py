import pickle

import cv2
import numpy as np

# ----------------------------
# COCO-17 keypoint order (มาตรฐานที่ HRNet ใช้)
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

# เส้นเชื่อมโครงกระดูก (skeleton connections) ตาม COCO format
SKELETON = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),  # หัว-ใบหน้า
    (5, 6),  # ไหล่ซ้าย-ไหล่ขวา
    (5, 7),
    (7, 9),  # แขนซ้าย: shoulder-elbow-wrist
    (6, 8),
    (8, 10),  # แขนขวา
    (5, 11),
    (6, 12),
    (11, 12),  # ลำตัว (shoulder-hip)
    (11, 13),
    (13, 15),  # ขาซ้าย: hip-knee-ankle
    (12, 14),
    (14, 16),  # ขาขวา
]


def draw_keypoints(
    keypoint, img_width=640, img_height=480, point_radius=4, line_thickness=2
):
    """
    keypoints: list/array รูปแบบ [(x0,y0), (x1,y1), ..., (x16,y16)]
                  หรือ numpy array shape (17, 2)
    """

    canvas = np.zeros((img_height, img_width, 3), dtype=np.uint8)
    keypoints = np.array(keypoint, dtype=np.float32)

    ##### วาดเส้น skeleton ก่อน (ให้จุดทับเส้นทีหลัง) ####
    for i, j in SKELETON:
        x1, y1 = keypoints[i]
        x2, y2 = keypoints[j]

        ###  ข้ามจุดที่ไม่ valid (เช่น (0,0) หรือ negative จาก HRNet ที่ตรวจไม่เจอ)
        if (x1 <= 0 and y1 <= 0) or (x2 <= 0 and y2 <= 0):
            continue

        cv2.line(
            canvas,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color=(0, 255, 0),
            thickness=line_thickness,
        )

    ### วาดจุด keypoint ###
    for idx, (x, y) in enumerate(keypoints):
        if x <= 0 and y <= 0:
            continue
        cv2.circle(
            canvas, (int(x), int(y)), point_radius, color=(0, 0, 255), thickness=-1
        )

    return canvas


"""
Ref: http://www.cbsr.ia.ac.cn/english/Gait%20Databases.asp

The format of the dataset is 'xxx/mm-nn/ttt', where
 - xxx: subject id, from 001 to 124.
 - mm: walking status, can be 'nm' (normal), 'cl' (in a coat) or 'bg' (with a bag).
 - nn: sequence number.
 - ttt: view angle, can be '000', '018', ..., '180'.
"""


# pickle_dir 	= '/Volumes/Extreme SSD/NECTEC/(2026)_gait_recognition_dataset/CASIA-B_HRNet/120/nm-02/090/090.pkl'
# python legacy\tmp\edited\dataset_original.py
pickle_dir = (
    r"C:\programming\python_programme\part_time\skeleton"
    r"\data\CASIA-B_HRNet\101\cl-01\090\090.pkl"
)

# Open the file in read-binary mode
with open(pickle_dir, "rb") as file:
    data = pickle.load(file)


skel_data = data

num_frame = skel_data.shape[0]


print(num_frame)


for idx in range(num_frame):
    this_skel = skel_data[idx, :, :]

    num_keypoint = len(this_skel)
    this_keypoint = []

    for pose_idx in range(num_keypoint):
        this_x = int(this_skel[pose_idx][0])
        this_y = int(this_skel[pose_idx][1])

        this_keypoint.append((this_x, this_y))

        # print(this_x,this_y)

    canvas = draw_keypoints(this_keypoint, img_width=320, img_height=240)

    cv2.imshow("Skeleton Keypoints", canvas)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

    # break


cv2.destroyAllWindows()


# print(num_keypoint)
