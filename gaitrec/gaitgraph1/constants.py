"""Fixed CASIA-B protocol definitions, extracted unchanged from legacy 08_2."""

VIEWS = [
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
]

NM_SEQUENCES = [f"nm-{i:02d}" for i in range(1, 7)]
BG_SEQUENCES = ["bg-01", "bg-02"]
CL_SEQUENCES = ["cl-01", "cl-02"]
ALL_SEQUENCES = NM_SEQUENCES + BG_SEQUENCES + CL_SEQUENCES

GALLERY_SEQUENCES = ["nm-01", "nm-02", "nm-03", "nm-04"]
PROBE_NM_SEQUENCES = ["nm-05", "nm-06"]
PROBE_BG_SEQUENCES = ["bg-01", "bg-02"]
PROBE_CL_SEQUENCES = ["cl-01", "cl-02"]

NUM_KEYPOINTS = 17
INPUT_CHANNELS = 3
