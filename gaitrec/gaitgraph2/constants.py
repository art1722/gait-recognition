"""Fixed protocol constants and official GaitGraph2 v0.1 asset hashes (from V3 notebook)."""

NM_SEQUENCES = [f"nm-{i:02d}" for i in range(1, 7)]
NM_VIEWS = [f"{i:03d}" for i in range(0, 181, 18)]
BG_SEQUENCES = ["bg-01", "bg-02"]
CL_SEQUENCES = ["cl-01", "cl-02"]
CONDITION_SEQUENCES = {"nm": NM_SEQUENCES, "bg": BG_SEQUENCES, "cl": CL_SEQUENCES}
GALLERY_SEQUENCES = NM_SEQUENCES[:4]
PROBE_SEQUENCES = NM_SEQUENCES[4:]

# Changing this string changes every training/cache fingerprint. Keep it identical
# to the V3 notebook so V4 runs can resume V3 run folders and reuse caches.
PIPELINE_VERSION = "gg2-coco17-midpointneck-releasefeatures-matched60-v2"

RELEASE_URL = "https://github.com/tteepe/GaitGraph2/releases/download/v0.1/model_weights.zip"
SOURCE_URL = "https://api.github.com/repos/tteepe/GaitGraph2/zipball/v0.1"
RELEASE_SHA = "43c42256710f1b5e8b3aaf9bac964ff77e8081e98666afca1c6c3ca9740800c9"
SOURCE_SHA = "5be1550d835b10047c4f1a8ed56b0a26c0a2dae60e6cfcd7110bb2d109376224"
CHECKPOINTS = {
    "openpose": (
        "oumvlp_openpose/checkpoints/gaitgraph-oumvlp-epoch=699-val_loss_epoch=0.80.ckpt",
        "eb882c1e355655501ed96f19827c4c4a905c8a0b9de890f58ae19f288bc95e28",
    ),
    "alphapose": (
        "oumvlp_alphapose/checkpoints/gaitgraph-oumvlp-epoch=709-val_loss_epoch=0.80.ckpt",
        "854d94b0c448aed122c9dd85d0dc49820be651a8da64cd5012fb770e21b311cc",
    ),
}
CASIA_B_CHECKPOINT_RELATIVE = "casia-b/checkpoints/gaitgraph-casia-b-epoch=69-val_loss_epoch=0.92.ckpt"
CASIA_B_CHECKPOINT_SHA256 = "c5a3d4343ac656af7ec36cd664c114ead02700076ad29f57cb3603ae6aa7fe52"
CASIA_B_LABEL = "official_casia_b_frozen"

# HRNet COCO-17 index for each OUMVLP/OpenPose-18 joint; -1 = synthesized neck.
COCO_TO_OUMVLP = [0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
EMBEDDING_SIZE = 128
