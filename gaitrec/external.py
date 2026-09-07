from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class GaitGraphModules:
    """Handles to the official GaitGraph symbols we use.

    Bundled so callers get one object instead of importing six names from a
    module whose contents only exist after load_gaitgraph() has run.
    """

    Graph: type
    MirrorPoses: type
    FlipSequence: type
    PointNoise: type
    JointNoise: type
    MultiInput: type
    ToTensor: type
    SupConLoss: type
    ResGCNv1: object


_CACHE: Optional[GaitGraphModules] = None


def load_gaitgraph(repo_path: Path) -> GaitGraphModules:
    """Locate the official GaitGraph source and import the symbols we use.

    Args:
        repo_path: path to the cloned GaitGraph repo (the folder containing
            `src/`). Passed in explicitly (typically cfg.gaitgraph_repo).

    Returns:
        A GaitGraphModules bundle. Cached after the first successful call.
    """
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    repo_path = Path(repo_path)
    src = repo_path / "src"

    if not src.exists():
        raise FileNotFoundError(
            "Official GaitGraph source was not found.\n\n"
            f"Expected: {src}\n\n"
            "Clone it with:\n"
            "  git clone https://github.com/tteepe/GaitGraph.git external/GaitGraph\n\n"
            "or set the gaitgraph_repo config value / GAITGRAPH_REPO env-var to "
            "the repository path."
        )

    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    try:
        from datasets.graph import Graph
        from datasets.augmentation import (
            MirrorPoses,
            FlipSequence,
            PointNoise,
            JointNoise,
            MultiInput,
            ToTensor,
        )
        from losses import SupConLoss
        import models.ResGCNv1 as ResGCNv1
    except Exception as exc:
        raise ImportError(
            "Could not import the official GaitGraph modules. "
            "Install the dependencies required by the GaitGraph repository, "
            "then run again."
        ) from exc

    _CACHE = GaitGraphModules(
        Graph=Graph,
        MirrorPoses=MirrorPoses,
        FlipSequence=FlipSequence,
        PointNoise=PointNoise,
        JointNoise=JointNoise,
        MultiInput=MultiInput,
        ToTensor=ToTensor,
        SupConLoss=SupConLoss,
        ResGCNv1=ResGCNv1,
    )
    return _CACHE


def build_graph(repo_path: Path, layout: str = "coco"):
    """Construct the COCO graph object (graph = Graph("coco")).

    The graph is shared state: transforms need graph.connect_joint, and the
    model builder needs graph.A and graph.parts.

    Building it once here and passing it down avoids three modules
    each constructing their own.
    """
    modules = load_gaitgraph(repo_path)
    return modules.Graph(layout)
