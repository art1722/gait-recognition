"""GaitGraph2 V4 config: defaults, presets and validation. No torch needed."""

from pathlib import Path

import pytest

from gaitrec.gaitgraph2.config import GG2Config, load_config, parse_override

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_FIELDS = ["stage", "mode", "run_name", "model_variants", "initialization", "trainable_scope",
                     "last_backbone_blocks", "adabn_scope", "epochs", "final_selected_epoch",
                     "run_official_casia_b", "resume", "learning_rate", "identities_per_batch",
                     "clips_per_id", "augmented_views", "seed", "temperature"]


def test_defaults_match_v3_dev_notebook():
    c = GG2Config().validate()
    assert (c.mode, c.run_name, c.epochs, c.adabn_scope) == ("dev", "nm_adabn60_v1", 60, "all")
    assert (c.trainable_scope, c.last_backbone_blocks, c.learning_rate) == ("last_blocks", 2, 1e-4)
    assert (c.identities_per_batch, c.clips_per_id, c.augmented_views) == (8, 2, 2)
    # Same run-folder name as the V3 Colab runs, so folders can be copied and resumed.
    assert c.run_root.name == "nm_adabn60_v1_dev_oumvlp_T60_last_blocks2"
    assert c.do_train and c.do_frozen and c.needs_model


@pytest.mark.parametrize("preset", ["gg2_lanta.yaml", "gg2_colab.yaml"])
def test_presets_load(preset):
    c = load_config(ROOT / "configs/gaitgraph2" / preset)
    assert c.sequence_length == 60


def test_presets_share_experiment_settings():
    lanta = load_config(ROOT / "configs/gaitgraph2/gg2_lanta.yaml")
    colab = load_config(ROOT / "configs/gaitgraph2/gg2_colab.yaml")
    for name in EXPERIMENT_FIELDS:
        assert getattr(lanta, name) == getattr(colab, name), name
    assert lanta.data_source == "direct" and not lanta.allow_download


def test_overrides_and_errors():
    assert parse_override("epochs=2") == ("epochs", 2)
    assert parse_override("adabn_scope=null") == ("adabn_scope", None)
    assert parse_override("model_variants=[alphapose, openpose]")[1] == ["alphapose", "openpose"]
    with pytest.raises(KeyError):
        parse_override("epoch=2")
    with pytest.raises(ValueError):
        load_config(None, {"run_official_casia_b": True})          # dev mode
    with pytest.raises(ValueError):
        load_config(None, {"final_selected_epoch": 61})            # > epochs
    with pytest.raises(ValueError):
        load_config(None, {"adabn_scope": "late"})
    with pytest.raises(ValueError):
        load_config(None, {"sequence_length": 30})
    c = load_config(None, {"mode": "final", "run_official_casia_b": True})
    assert c.run_root.name == "nm_adabn60_v1_final_oumvlp_T60_last_blocks2"
    assert not c.do_frozen
