"""CPU tests for training policy, checkpoints, and direct version-08 parity."""

from pathlib import Path
from functools import partial
import ast
import contextlib
import copy
import io
import math
import tempfile
import unittest
import numpy as np
import torch
from tqdm.auto import tqdm
from gaitrec.gaitgraph1.config import load_config
from gaitrec.gaitgraph1.models import read_checkpoint
from gaitrec.gaitgraph1.report import write_training_history
from gaitrec.gaitgraph1.train import (
    TrainingRuntime,
    run_training_phase,
    train_cycles,
    finish_training,
    run_experiment,
)

LEGACY = (
    Path(__file__).resolve().parents[2]
    / "legacy/08_2_FINAL_casia_b_gaitgraph_dev_or_final.py"
)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 4)

    def forward(self, x):
        return torch.nn.functional.normalize(self.linear(x), dim=1)


class PairLoss(torch.nn.Module):
    def forward(self, features, labels):
        # Differentiable supervised pair loss: train numerical updates without upstream dependencies.
        z = features.mean(dim=1)
        distances = torch.cdist(z, z).square()
        target = (labels[:, None] != labels[None, :]).float()
        return (distances - target).square().mean() + (
            features[:, 0] - features[:, 1]
        ).square().mean()


def runtime_at(folder, split="dev", **overrides):
    cfg = load_config(
        environ={}, split=split, experiment="mock_2_0", output_dir=folder, **overrides
    )
    cfg.output_dir.mkdir(parents=True)
    torch.manual_seed(17)
    model = TinyModel()
    generator = torch.Generator().manual_seed(13)
    labels = torch.tensor([0, 0, 1, 1])
    batches = [
        (
            (
                torch.randn(4, 3, generator=generator),
                torch.randn(4, 3, generator=generator),
            ),
            labels,
        )
        for _ in range(2)
    ]
    runtime = TrainingRuntime(
        cfg,
        model,
        PairLoss(),
        torch.device("cpu"),
        False,
        batches,
        "train-loss",
        "eval-loss",
        "eval-rank",
        "train-rank",
        {"synthetic_data": True, "found_train_clips": 8, "found_eval_clips": 8},
    )
    runtime.events = []

    def loss(loader, desc):
        runtime.events.append(("loss", loader, cfg.final_checkpoint.exists()))
        if (
            split == "final"
            and loader == "eval-loss"
            and not cfg.final_checkpoint.exists()
        ):
            raise AssertionError("Test data used before the final checkpoint")
        return 0.5 if loader == "train-loss" else 0.7

    def embeddings(loader, desc):
        runtime.events.append(("rank", loader, cfg.final_checkpoint.exists()))
        if split == "final" and not cfg.final_checkpoint.exists():
            raise AssertionError("Test Rank-1 used during training")
        ids = [int(x) for x in cfg.eval_subjects[:2]]
        return {
            (subject, condition, seq, angle): np.eye(2)[i].astype(np.float32)
            for i, subject in enumerate(ids)
            for angle in range(0, 181, 18)
            for condition, seq in ((0, 1), (0, 5), (1, 1), (2, 1))
        }

    runtime.loss = loss
    runtime.embeddings = embeddings
    runtime.train_rank1 = lambda desc: (np.ones(3), 1.0)
    return runtime


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.quiet = contextlib.ExitStack()
        self.quiet.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.quiet.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def tearDown(self):
        self.quiet.close()

    def test_final_defers_test_access_and_writes_compatible_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_at(Path(folder) / "run", "final")
            initial = copy.deepcopy(runtime.model.state_dict())
            result = train_cycles(runtime)
            self.assertEqual([row["epoch"] for row in result["history"]], [0, 1, 2])
            self.assertTrue(all(event[1] == "train-loss" for event in runtime.events))
            self.assertTrue(
                all(
                    math.isnan(float(row["val_supcon_loss"]))
                    for row in result["history"]
                )
            )
            self.assertFalse(runtime.cfg.best_val_loss_checkpoint.exists())
            self.assertFalse(runtime.cfg.best_val_rank1_checkpoint.exists())
            checkpoint = read_checkpoint(
                runtime.cfg.final_checkpoint, device=runtime.device
            )
            self.assertEqual(checkpoint["epoch"], 2)
            self.assertEqual(
                checkpoint["train_subjects"], list(runtime.cfg.train_subjects)
            )
            self.assertEqual(
                checkpoint["validation_subjects"], list(runtime.cfg.eval_subjects)
            )
            self.assertTrue(checkpoint["optimizer_state_dict"]["state"])
            self.assertTrue(
                any(
                    not torch.equal(initial[k], v)
                    for k, v in checkpoint["model_state_dict"].items()
                )
            )
            self.assertEqual(list(runtime.cfg.output_dir.glob("*.tmp")), [])
            final = finish_training(runtime, result, plots=False)
            self.assertEqual(final["selected_epoch"], 2)
            self.assertEqual(sum(e[1] == "eval-loss" for e in runtime.events), 1)
            self.assertEqual(sum(e[1] == "eval-rank" for e in runtime.events), 1)
            self.assertTrue(final["rank1_csv"].is_file())
            self.assertIsNone(final["metadata"]["best_state"]["val_loss"])

    def test_dev_best_checkpoints_ignore_epoch_zero_and_keep_first_tie(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_at(Path(folder) / "run")
            result = train_cycles(runtime)
            # Equal metrics every epoch: strict < and > retain epoch one; epoch zero is not selected.
            self.assertEqual(result["best_state"]["val_loss_epoch"], 1)
            self.assertEqual(result["best_state"]["val_rank1_epoch"], 1)
            self.assertEqual(
                read_checkpoint(
                    runtime.cfg.best_val_rank1_checkpoint, device=runtime.device
                )["epoch"],
                1,
            )
            self.assertEqual(
                read_checkpoint(runtime.cfg.final_checkpoint, device=runtime.device)[
                    "epoch"
                ],
                2,
            )
            final = finish_training(runtime, result, plots=False)
            self.assertEqual(final["selected_epoch"], 1)
            self.assertEqual(final["completed_epoch"], 2)

    def test_nonfinite_optimization_loss_stops_before_weight_update(self):
        class BadLoss(torch.nn.Module):
            def forward(self, features, labels):
                return features.sum() * float("nan")

        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_at(Path(folder) / "run", "final")
            runtime.criterion = BadLoss()
            initial = copy.deepcopy(runtime.model.state_dict())
            with self.assertRaises(FloatingPointError):
                train_cycles(runtime)
            for key, value in runtime.model.state_dict().items():
                torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
            self.assertFalse(runtime.cfg.final_checkpoint.exists())

    def test_refuses_existing_output_and_eval_only_training(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = load_config(environ={}, output_dir=folder)
            with self.assertRaises(FileExistsError):
                run_experiment(cfg, device=torch.device("cpu"), use_amp=False)
            cfg = load_config(
                environ={},
                output_dir=Path(folder) / "new",
                eval_only_checkpoint="some.pth",
            )
            with self.assertRaises(ValueError):
                run_experiment(cfg, device=torch.device("cpu"), use_amp=False)

    @unittest.skipUnless(
        LEGACY.is_file(), "Original version-08 file is needed for source parity"
    )
    def test_phase_updates_and_cycle_transition_equal_version08(self):
        self.compare_legacy(stop=None, phases=(3, 2))

    @unittest.skipUnless(
        LEGACY.is_file(), "Original version-08 file is needed for source parity"
    )
    def test_stopping_keeps_full_scheduler_horizon_equal_version08(self):
        self.compare_legacy(stop=1, phases=(100,))

    def compare_legacy(self, stop, phases):
        with tempfile.TemporaryDirectory() as folder:
            new = runtime_at(Path(folder) / "new", run_until_epoch=stop)
            old = runtime_at(Path(folder) / "old", run_until_epoch=stop)
            # Both operate on the same initial weights and precomputed augmented batches.
            old.model.load_state_dict(new.model.state_dict())
            tree = ast.parse(LEGACY.read_text(encoding="utf-8"))
            node = next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "run_training_phase"
            )
            cfg = old.cfg
            ns = {
                "torch": torch,
                "np": np,
                "tqdm": tqdm,
                "model": old.model,
                "criterion": old.criterion,
                "train_loader": old.train_loader,
                "train_loss_loader": old.train_loss_loader,
                "val_loss_loader": old.val_loss_loader,
                "val_rank1_loader": old.val_rank1_loader,
                "DEVICE": old.device,
                "USE_AMP": False,
                "MAX_BATCHES_PER_EPOCH": cfg.max_batches_per_epoch,
                "PER_EPOCH_EVAL": cfg.per_epoch_eval,
                "RUN_UNTIL_EPOCH": stop,
                "compute_comparable_supcon_loss": old.loss,
                "collect_eval_embeddings": old.embeddings,
                "train_subset_rank1": old.train_rank1,
                "save_checkpoint": old.save,
                "write_training_history": partial(
                    write_training_history, path=cfg.training_history_path
                ),
                "BEST_VAL_LOSS_CHECKPOINT": cfg.best_val_loss_checkpoint,
                "BEST_VAL_RANK1_CHECKPOINT": cfg.best_val_rank1_checkpoint,
            }
            from gaitrec.gaitgraph1.evaluate import evaluate_casia_b_rank1

            ns["evaluate_casia_b_rank1"] = evaluate_casia_b_rank1
            exec(
                compile(ast.Module(body=[node], type_ignores=[]), str(LEGACY), "exec"),
                ns,
            )
            opts = [
                torch.optim.Adam(r.model.parameters(), lr=0.01, weight_decay=1e-5)
                for r in (new, old)
            ]
            states = [
                (
                    0,
                    [],
                    {
                        "val_loss": float("inf"),
                        "val_loss_epoch": None,
                        "val_rank1": float("-inf"),
                        "val_rank1_epoch": None,
                    },
                )
                for _ in range(2)
            ]
            for i, epochs in enumerate(phases):
                lr = 0.01 if i == 0 else 1e-5
                if i:
                    for optimizer in opts:
                        for group in optimizer.param_groups:
                            group["lr"] = lr
                states[0] = run_training_phase(
                    f"cycle-{i + 1}", epochs, lr, opts[0], *states[0], runtime=new
                )
                states[1] = ns["run_training_phase"](
                    f"cycle-{i + 1}", epochs, lr, opts[1], *states[1]
                )
                self.assertEqual(states[0], states[1])
                self.assertEqual(
                    opts[0].param_groups[0]["lr"], opts[1].param_groups[0]["lr"]
                )
                for key, value in new.model.state_dict().items():
                    torch.testing.assert_close(
                        value, old.model.state_dict()[key], rtol=0, atol=0
                    )
                for p, q in zip(new.model.parameters(), old.model.parameters()):
                    for key in opts[0].state[p]:
                        torch.testing.assert_close(
                            opts[0].state[p][key], opts[1].state[q][key], rtol=0, atol=0
                        )
            if stop:
                self.assertEqual(states[0][0], 1)
                self.assertEqual(len(states[0][1]), 1)
