"""Exercise the actual final-mode loop and resume path using a small CPU model."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaitrec.gaitgraph2.train import fit_nm, seed_training


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.main_stream = torch.nn.ModuleList([torch.nn.Linear(5, 5)])
        self.fcn = torch.nn.Linear(5, 128)

    def forward(self, x):
        value = self.main_stream[0](x.mean((1, 2, 3)))
        return self.fcn(value), value


class TinySampler:
    def __init__(self):
        self.subjects = ["001", "002"]
        self.rng = np.random.default_rng(0)

    def next_batch(self):
        return torch.randn(4, 60, 18, 3, 5), torch.tensor([0, 0, 1, 1])


def config(target):
    return dict(mode="final", train_subjects=["001", "002"], eval_subjects=["075", "076"],
                epochs=6, final_selected_epoch=target, steps_per_epoch=2, sequence_length=60,
                trainable_scope="all", learning_rate=1e-4, min_learning_rate=1e-6,
                weight_decay=0.0, temperature=.01, gradient_clip_norm=5.,
                checkpoint_every_steps=0, eval_every_epochs=5, eval_batch_size=4, tta=True)


@pytest.mark.parametrize("target,expected_epoch", [(None, 6), (2, 2)])
def test_final_budget_preserves_horizon_and_resumes_without_test_selection(tmp_path, monkeypatch,
                                                                         target, expected_epoch):
    import gaitrec.gaitgraph2.train as train
    monkeypatch.setattr(train, "evaluate_model", lambda *a, **kw: pytest.fail("Test evaluation inside training"))
    seed_training(0)
    state, chosen = fit_nm(SimpleNamespace(), TinyModel(), TinySampler(), config(target), tmp_path)
    saved = torch.load(chosen, map_location="cpu", weights_only=True)
    assert state["next_epoch"] == expected_epoch + 1
    assert state["global_step"] == expected_epoch * 2
    assert saved["scheduler_state"]["T_max"] == 6
    assert state["best_epoch"] is None and state["best_dev_rank1"] is None
    assert state["complete"] == (target is None)
    if target:
        assert state["final_stop_reached"] and chosen.name == "final_epoch002.pt"
    else:
        assert chosen.name == "last.pt"
    resumed, resumed_path = fit_nm(SimpleNamespace(), TinyModel(), TinySampler(), config(target), tmp_path)
    assert resumed["global_step"] == state["global_step"] and resumed_path == chosen


def test_final_loop_rejects_test_tensors(tmp_path):
    with pytest.raises(ValueError, match="must not receive test data"):
        fit_nm(SimpleNamespace(), TinyModel(), TinySampler(), config(2), tmp_path,
               eval_features=torch.zeros(1))
