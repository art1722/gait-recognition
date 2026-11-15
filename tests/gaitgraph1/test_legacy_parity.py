"""Compare extracted functions against selective definitions from your legacy file.

Only named function/class definitions are executed; never import the training script.
"""

import ast
from pathlib import Path
import random
from typing import Dict, List
import unittest
import numpy as np
import torch
from torch.utils.data import Sampler
from gaitrec.gaitgraph1 import transforms
from gaitrec.gaitgraph1.constants import VIEWS
from gaitrec.gaitgraph1.data import FixedIdentityBalancedBatchSampler
from gaitrec.gaitgraph1.evaluate import evaluate_casia_b_rank1

LEGACY = (
    Path(__file__).resolve().parents[2]
    / "legacy/08_2_FINAL_casia_b_gaitgraph_dev_or_final.py"
)


@unittest.skipUnless(LEGACY.is_file(), "Legacy 08_2 not present; source parity not run")
class LegacyParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(LEGACY.read_text(encoding="utf-8"))
        names = {
            "GaitGraph2StylePadSequence",
            "SafeRandomSelectSequence",
            "SafeSelectSequenceCenter",
            "FixedIdentityBalancedBatchSampler",
            "evaluate_casia_b_rank1",
        }
        selected = [
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
        ]
        cls.old = {
            "np": np,
            "torch": torch,
            "Sampler": Sampler,
            "List": List,
            "Dict": Dict,
            "random": random,
            "VIEWS": VIEWS,
        }
        exec(
            compile(ast.Module(body=selected, type_ignores=[]), str(LEGACY), "exec"),
            cls.old,
        )

    def test_transforms_equal_legacy(self):
        rng = np.random.default_rng(12)
        for length in (1, 2, 7, 59, 60, 61, 110):
            data = rng.normal(size=(length, 17, 3)).astype(np.float32)
            for name in (
                "GaitGraph2StylePadSequence",
                "SafeRandomSelectSequence",
                "SafeSelectSequenceCenter",
            ):
                if length < 60 and name != "GaitGraph2StylePadSequence":
                    continue
                np.random.seed(34)
                expected = self.old[name](60)(data.copy())
                np.random.seed(34)
                actual = getattr(transforms, name)(60)(data.copy())
                np.testing.assert_array_equal(actual, expected)

    def test_sampler_equal_legacy(self):
        samples = [
            {"subject": f"{subject:03d}"}
            for subject in range(1, 60)
            for _ in range(110)
        ]
        args = (samples, 15, 4, 16, 10000)
        self.assertEqual(
            list(FixedIdentityBalancedBatchSampler(*args)),
            list(self.old["FixedIdentityBalancedBatchSampler"](*args)),
        )

    def test_rank1_equal_legacy(self):
        rng = np.random.default_rng(23)
        embeddings = {
            (subject, condition, sequence, int(view)): rng.normal(size=128).astype(
                np.float32
            )
            for subject in (75, 76, 77)
            for condition, seqs in [
                (0, range(1, 7)),
                (1, range(1, 3)),
                (2, range(1, 3)),
            ]
            for sequence in seqs
            for view in VIEWS
        }
        a = evaluate_casia_b_rank1(embeddings, True)
        b = self.old["evaluate_casia_b_rank1"](embeddings, True)
        np.testing.assert_array_equal(a["rank1_by_view"], b["rank1_by_view"])
        self.assertEqual(a["predictions_by_condition"], b["predictions_by_condition"])
