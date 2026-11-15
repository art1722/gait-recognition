import contextlib
import io
import tempfile
from pathlib import Path
import unittest
import numpy as np
from gaitrec.gaitgraph1.evaluate import evaluate_casia_b_rank1
from gaitrec.gaitgraph1.report import write_rank1_csv, compare_rank1_csv


def perfect_embeddings():
    return {
        (subject, condition, seq, view): np.array([subject], dtype=np.float32)
        for subject in (75, 76)
        for condition, seqs in [(0, range(1, 7)), (1, range(1, 3)), (2, range(1, 3))]
        for seq in seqs
        for view in range(0, 181, 18)
    }


class Rank1Tests(unittest.TestCase):
    def test_perfect_retrieval_and_prediction_counts(self):
        result = evaluate_casia_b_rank1(perfect_embeddings(), True)
        np.testing.assert_array_equal(result["rank1_by_view"], np.ones((3, 11)))
        self.assertEqual(result["rank1_macro_mean"], 1.0)
        for p in result["predictions_by_condition"].values():
            self.assertEqual(len(p["true"]), 2 * 2 * 11 * 10)
            self.assertEqual(p["true"], p["pred"])

    def test_same_view_is_excluded(self):
        # Own-view nearest neighbors are wrong; other-view nearest are correct.
        data = {}
        for subject, values, probes in [
            (75, (0.0, 10.0), (10.0, 0.0)),
            (76, (11.0, 1.0), (1.0, 11.0)),
        ]:
            for view, gallery, probe in zip((0, 18), values, probes):
                data[(subject, 0, 1, view)] = np.array([gallery])
                for condition, seq in [(0, 5), (1, 1), (2, 1)]:
                    data[(subject, condition, seq, view)] = np.array([probe])
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_casia_b_rank1(data, True)
        np.testing.assert_array_equal(result["rank1_by_view"][:, :2], np.ones((3, 2)))
        for p in result["predictions_by_condition"].values():
            self.assertEqual(len(p["true"]), 4)
            self.assertEqual(p["true"], p["pred"])

    def test_csv_regression_checks_each_view_not_only_mean(self):
        result = evaluate_casia_b_rank1(perfect_embeddings())
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.csv", Path(folder) / "b.csv"
            write_rank1_csv(result, a)
            write_rank1_csv(result, b)
            self.assertTrue(compare_rank1_csv(a, b)["passed"])
            b.write_text(b.read_text().replace("100.0000", "99.0000", 1))
            comparison = compare_rank1_csv(a, b)
            self.assertFalse(comparison["passed"])
            self.assertEqual(comparison["max_abs_difference_percentage_points"], 1.0)
            self.assertEqual(comparison["different_cells"][0]["view_or_mean"], "000")
            b.write_text(b.read_text().replace("99.0000", "nan", 1))
            with self.assertRaises(ValueError):
                compare_rank1_csv(a, b)

    def test_confusion_uses_evaluation_ids(self):
        from gaitrec.gaitgraph1.report import write_evaluation_report
        from gaitrec.gaitgraph1.config import load_config

        result = evaluate_casia_b_rank1(perfect_embeddings(), True)
        with tempfile.TemporaryDirectory() as folder:
            cfg = load_config(environ={}, split="final", output_dir=folder)
            write_evaluation_report(result, cfg, epoch=110, metadata={}, plots=False)
            header = (
                (Path(folder) / "test_confusion_matrix_nm.csv")
                .read_text()
                .splitlines()[0]
            )
            self.assertTrue(header.startswith("true/pred,075,076"))
            self.assertTrue(header.endswith("124"))
