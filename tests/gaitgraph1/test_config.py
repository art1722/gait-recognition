"""Run with unittest (standard library) or pytest. No GPU/dataset required."""

import os
import subprocess
import sys
import types
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from gaitrec.gaitgraph1 import constants
from gaitrec.gaitgraph1.config import (
    ExperimentConfig,
    load_config,
    resolve_runtime,
    validate_eval_checkpoint,
)


class ConfigurationTests(TestCase):
    def test_defaults(self):
        c = load_config(environ={})
        self.assertEqual(
            (c.network_name, c.embedding_dim, c.batch_size), ("resgcn-n39-r8", 128, 64)
        )
        self.assertEqual((c.sequence_length, c.seed, c.num_workers), (60, 0, 0))
        self.assertEqual((c.supcon_temperature, c.weight_decay), (0.01, 1e-5))
        self.assertEqual((c.phase1_max_lr, c.phase2_max_lr), (1e-2, 1e-5))
        self.assertEqual(
            (
                c.mirror_probability,
                c.reverse_probability,
                c.point_noise_std,
                c.joint_noise_std,
            ),
            (0.5, 0.5, 0.05, 0.1),
        )
        self.assertTrue(c.use_eval_time_reverse)
        self.assertEqual(c.data_root, Path("/content/data/CASIA-B_HRNet"))
        self.assertEqual(
            c.gaitgraph_repo, Path(__file__).resolve().parents[2] / "external/GaitGraph"
        )
        self.assertEqual(c.output_dir, Path("results_gaitgraph_100_10_dev"))

    def test_splits_and_checkpoint_policy(self):
        for mode, train, evaluation, label in [
            ("dev", range(1, 60), range(60, 75), "validation"),
            ("final", range(1, 75), range(75, 125), "test"),
        ]:
            with self.subTest(mode=mode):
                c = load_config(environ={}, split=mode)
                self.assertEqual(c.train_subjects, tuple(f"{x:03d}" for x in train))
                self.assertEqual(c.eval_subjects, tuple(f"{x:03d}" for x in evaluation))
                self.assertFalse(set(c.train_subjects) & set(c.eval_subjects))
                self.assertEqual(c.eval_label, label)
                self.assertEqual(c.per_epoch_eval, mode == "dev")
                self.assertEqual(
                    c.train_rank1_subset_subjects,
                    tuple(f"{x:03d}" for x in range(1, 16)),
                )
                self.assertEqual(
                    (
                        c.loss_eval_identities_per_batch,
                        c.loss_eval_samples_per_identity,
                    ),
                    (15, 4),
                )
                self.assertEqual(
                    c.selected_checkpoint,
                    "best_val_rank1" if mode == "dev" else "final",
                )
        self.assertEqual(
            ExperimentConfig(
                split="final", selected_checkpoint="invalid"
            ).selected_checkpoint,
            "final",
        )
        self.assertEqual(len(ExperimentConfig().reserved_test_subjects), 50)
        self.assertEqual(ExperimentConfig(split="final").reserved_test_subjects, ())

    def test_presets(self):
        for name, epochs, batches in [
            ("mock_2_0", (2, 0), 2),
            ("100_10", (100, 10), 16),
            ("300_100", (300, 100), 16),
        ]:
            with self.subTest(name=name):
                c = load_config(environ={}, experiment=name)
                self.assertEqual((c.phase1_epochs, c.phase2_epochs), epochs)
                self.assertEqual(c.loss_eval_num_batches, batches)
                self.assertEqual(
                    c.max_batches_per_epoch, 2 if name == "mock_2_0" else None
                )

    def test_stop_keeps_scheduler_horizon(self):
        c = load_config(environ={}, experiment="300_100", run_until_epoch=217)
        self.assertEqual(c.schedule_epochs, (300, 100))
        self.assertEqual(c.phase1_epochs, 300)
        self.assertEqual(c.run_until_epoch, 217)

    def test_evaluate_only_is_separate_from_configured_schedule(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "checkpoint.pth"
            c = load_config(environ={}, eval_only_checkpoint=file)
            self.assertEqual((c.phase1_epochs, c.phase2_epochs), (0, 0))
            self.assertEqual(c.schedule_epochs, (100, 10))
            with self.assertRaises(FileNotFoundError):
                validate_eval_checkpoint(c)
            file.touch()
            validate_eval_checkpoint(c)

    def test_all_environment_names(self):
        env = {
            "GAITGRAPH_SPLIT": "final",
            "GAITGRAPH_EXPERIMENT": "300_100",
            "GAITGRAPH_REPO": "vendor/GaitGraph",
            "GAITGRAPH_OUTPUT_DIR": "results/custom",
            "GAITGRAPH_SELECTED_CHECKPOINT": "best_val_loss",
            "GAITGRAPH_RUN_UNTIL_EPOCH": "217",
            "GAITGRAPH_LOSS_EVAL_BATCHES": "5",
            "GAITGRAPH_EVAL_ONLY_CHECKPOINT": " saved.pth ",
            "GAITGRAPH_DATA_ROOT": "data/CASIA-B_HRNet",
        }
        c = load_config(environ=env)
        self.assertEqual(
            (c.split, c.experiment, c.selected_checkpoint),
            ("final", "300_100", "final"),
        )
        self.assertEqual((c.run_until_epoch, c.loss_eval_num_batches), (217, 5))
        self.assertEqual(c.eval_only_checkpoint, Path("saved.pth"))
        self.assertEqual(c.data_root, Path("data/CASIA-B_HRNet"))
        self.assertEqual(c.gaitgraph_repo, Path("vendor/GaitGraph"))
        self.assertEqual(c.output_dir, Path("results/custom"))

    def test_yaml_precedence_and_clearing(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_text(
                'experiment: "300_100"\nbatch_size: 128\nrun_until_epoch: 217\n',
                encoding="utf-8",
            )
            c = load_config(
                path,
                environ={
                    "GAITGRAPH_EXPERIMENT": "100_10",
                    "GAITGRAPH_RUN_UNTIL_EPOCH": "100",
                },
                experiment="mock_2_0",
                run_until_epoch=None,
            )
            self.assertEqual(
                (c.experiment, c.batch_size, c.run_until_epoch), ("mock_2_0", 128, None)
            )
            self.assertEqual(c.loss_eval_num_batches, 2)
            self.assertEqual(load_config(path, environ={}).run_until_epoch, 217)
            path.write_text("batch_szie: 128", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path, environ={})
            path.write_text("- dev\n- final", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path, environ={})

    def test_environment_is_read_at_call_time(self):
        with mock.patch.dict(os.environ, {"GAITGRAPH_SPLIT": "final"}):
            self.assertEqual(load_config().split, "final")
            self.assertEqual(load_config(environ={}).split, "dev")

    def test_blanks_clear_optional_env(self):
        c = load_config(
            environ={
                "GAITGRAPH_RUN_UNTIL_EPOCH": " ",
                "GAITGRAPH_EVAL_ONLY_CHECKPOINT": "",
            }
        )
        self.assertIsNone(c.run_until_epoch)
        self.assertIsNone(c.eval_only_checkpoint)

    def test_invalid_values(self):
        for change in [
            dict(split="paper"),
            dict(experiment="bad"),
            dict(selected_checkpoint="bad"),
            dict(run_until_epoch=0),
            dict(run_until_epoch=111),
            dict(batch_size=0),
            dict(batch_size=True),
            dict(batch_size="64"),
            dict(seed=-1),
            dict(num_workers=-1),
            dict(loss_eval_num_batches=0),
            dict(supcon_temperature=0),
            dict(weight_decay=float("nan")),
            dict(mirror_probability=1.1),
            dict(use_eval_time_reverse="false"),
            dict(data_root=""),
        ]:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    load_config(environ={}, **change)
        with self.assertRaises(ValueError):
            load_config(environ={}, batch_szie=128)

    def test_frozen_and_no_output_creation(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "not-created"
            c = load_config(environ={}, output_dir=output)
            self.assertFalse(output.exists())
            with self.assertRaises(FrozenInstanceError):
                c.batch_size = 128
            self.assertEqual(c.final_checkpoint, output / "gaitgraph_final.pth")
            self.assertEqual(c.phase1_checkpoint, output / "gaitgraph_after_cycle1.pth")
            self.assertEqual(
                c.best_val_loss_checkpoint, output / "gaitgraph_best_val_loss.pth"
            )
            self.assertEqual(
                c.best_val_rank1_checkpoint, output / "gaitgraph_best_val_rank1.pth"
            )
            self.assertEqual(c.training_history_path, output / "training_history.csv")

    def test_constants(self):
        self.assertEqual(constants.VIEWS, [f"{v:03d}" for v in range(0, 181, 18)])
        self.assertEqual((constants.NUM_KEYPOINTS, constants.INPUT_CHANNELS), (17, 3))
        self.assertEqual(len(constants.ALL_SEQUENCES), 10)
        self.assertEqual(
            constants.GALLERY_SEQUENCES, ["nm-01", "nm-02", "nm-03", "nm-04"]
        )
        self.assertEqual(constants.PROBE_NM_SEQUENCES, ["nm-05", "nm-06"])
        self.assertEqual(constants.PROBE_BG_SEQUENCES, ["bg-01", "bg-02"])
        self.assertEqual(constants.PROBE_CL_SEQUENCES, ["cl-01", "cl-02"])

    def test_runtime_policy_without_gpu(self):
        for available in (False, True):
            fake = types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: available),
                device=lambda value: types.SimpleNamespace(type=value),
            )
            with mock.patch.dict(sys.modules, {"torch": fake}):
                device, amp = resolve_runtime()
                self.assertEqual(device.type, "cuda" if available else "cpu")
                self.assertEqual(amp, available)

    def test_import_is_inert(self):
        root = str(Path(__file__).resolve().parents[2])
        code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
before = list(sys.path)
import gaitrec.gaitgraph1.constants, gaitrec.gaitgraph1.config, gaitrec.gaitgraph1.external
assert list(sys.path) == before
assert 'torch' not in sys.modules
assert 'yaml' not in sys.modules
assert not list(Path.cwd().iterdir())
"""
        with TemporaryDirectory() as folder:
            subprocess.run([sys.executable, "-c", code, root], cwd=folder, check=True)


class ExternalLoaderTests(TestCase):
    def test_missing_repository(self):
        from gaitrec.gaitgraph1.external import load_gaitgraph

        with TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                load_gaitgraph(folder)

    def test_foreign_module_collision(self):
        from gaitrec.gaitgraph1.external import load_gaitgraph

        with TemporaryDirectory() as folder:
            (Path(folder) / "src").mkdir()
            foreign = types.ModuleType("datasets")
            foreign.__file__ = str(Path(folder) / "unrelated.py")
            with mock.patch.dict(sys.modules, {"datasets": foreign}):
                before = list(sys.path)
                with self.assertRaisesRegex(ImportError, "collision"):
                    load_gaitgraph(folder)
                self.assertEqual(sys.path, before)
                self.assertIs(sys.modules["datasets"], foreign)

    def test_loader_with_synthetic_upstream(self):
        # Exercises import plumbing only; these dummy classes are NOT GaitGraph.
        root = str(Path(__file__).resolve().parents[2])
        with TemporaryDirectory() as folder:
            src = Path(folder) / "src"
            for package in ("datasets", "models"):
                (src / package).mkdir(parents=True)
                (src / package / "__init__.py").touch()
            (src / "datasets/graph.py").write_text("class Graph: pass\n")
            (src / "datasets/augmentation.py").write_text(
                "\n".join(
                    f"class {n}: pass"
                    for n in (
                        "MirrorPoses",
                        "FlipSequence",
                        "PointNoise",
                        "JointNoise",
                        "MultiInput",
                        "ToTensor",
                    )
                )
            )
            (src / "losses.py").write_text("class SupConLoss: pass\n")
            (src / "models/ResGCNv1.py").write_text("def create(): pass\n")
            code = """
import sys
sys.path.insert(0, sys.argv[1])
from gaitrec.gaitgraph1.external import load_gaitgraph
one = load_gaitgraph(sys.argv[2])
two = load_gaitgraph(sys.argv[2])
assert one.Graph is two.Graph
assert one.SupConLoss.__name__ == 'SupConLoss'
assert callable(one.ResGCNv1.create)
"""
            subprocess.run([sys.executable, "-c", code, root, folder], check=True)

    def test_failed_load_restores_path(self):
        from gaitrec.gaitgraph1.external import load_gaitgraph

        with TemporaryDirectory() as folder:
            src = Path(folder) / "src"
            (src / "datasets").mkdir(parents=True)
            (src / "datasets/__init__.py").touch()
            (src / "datasets/graph.py").write_text(
                'raise RuntimeError("broken dependency")\n'
            )
            before = list(sys.path)
            with self.assertRaises(ImportError):
                load_gaitgraph(folder)
            self.assertEqual(sys.path, before)
            self.assertNotIn("datasets", sys.modules)


if __name__ == "__main__":
    import unittest

    unittest.main()
