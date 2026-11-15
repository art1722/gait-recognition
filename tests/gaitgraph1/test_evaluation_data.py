import tempfile
from pathlib import Path
import pickle
import unittest
import numpy as np
import torch
from gaitrec.gaitgraph1.data import (
    load_raw_skeleton,
    validate_skeleton,
    build_samples,
    CASIABGaitGraphEvalDataset,
    CASIABGaitGraphTrainDataset,
)
from gaitrec.gaitgraph1.inference import embed, embed_batch
from gaitrec.gaitgraph1.evaluate import collect_eval_embeddings
from gaitrec.gaitgraph1.models import read_checkpoint, validate_checkpoint_config
from gaitrec.gaitgraph1.config import load_config


def simple_transform(data):
    return torch.tensor(data[:60].transpose(2, 0, 1)[None], dtype=torch.float32)


class TimeSensitiveModel(torch.nn.Module):
    def forward(self, x):
        # Match upstream's restriction so the singleton adapter is exercised.
        if x.shape[0] == 1:
            raise RuntimeError("Upstream squeeze would remove the batch axis")
        x = x[:, 0, 0, :, 0]
        return torch.stack([x[:, 0], x[:, -1], x.mean(1)], dim=1)


class DataInferenceTests(unittest.TestCase):
    def test_loading_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.pkl"
            data = np.ones((60, 17, 4), dtype=np.float64)
            with path.open("wb") as f:
                pickle.dump(data, f)
            out = load_raw_skeleton(path)
            self.assertEqual(out.shape, (60, 17, 3))
            self.assertEqual(out.dtype, np.float32)
        for data in (
            np.zeros((60, 16, 3)),
            np.zeros((60, 17, 2)),
            np.full((60, 17, 3), np.nan),
        ):
            with self.assertRaises(ValueError):
                validate_skeleton(data)

    def test_discovery_and_dataset_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "075/bg-02/090/090.pkl"
            path.parent.mkdir(parents=True)
            with path.open("wb") as f:
                pickle.dump(np.ones((60, 17, 3)), f)
            samples, missing = build_samples(folder, ["075"], ["bg-02"], ["090", "108"])
            self.assertEqual(len(samples), 1)
            self.assertEqual(len(missing), 1)
            dataset = CASIABGaitGraphEvalDataset(samples, simple_transform)
            clip, subject, condition, sequence, view = dataset[0]
            self.assertEqual(tuple(clip.shape), (1, 3, 60, 17))
            self.assertEqual((subject, condition, sequence, view), (75, 1, 2, 90))
            train = CASIABGaitGraphTrainDataset(
                samples, simple_transform, ["074", "075"]
            )
            views, label = train[0]
            self.assertEqual(label.item(), 1)
            self.assertEqual(len(views), 2)

    def test_shared_inference_and_reverse_axis(self):
        model = TimeSensitiveModel()
        device = torch.device("cpu")
        data = np.arange(60, dtype=np.float32)[:, None, None] * np.ones(
            (1, 17, 3), np.float32
        )
        original = embed(
            model,
            data,
            eval_transform=simple_transform,
            device=device,
            use_amp=False,
            use_time_reverse=False,
        )
        np.testing.assert_array_equal(original, [0, 59, 29.5])
        averaged = embed(
            model, data, eval_transform=simple_transform, device=device, use_amp=False
        )
        np.testing.assert_array_equal(averaged, [29.5, 29.5, 29.5])
        clips = torch.stack([simple_transform(data), simple_transform(data)])
        batch = embed_batch(model, clips, device=device, use_amp=False)
        np.testing.assert_array_equal(batch, np.stack([averaged, averaged]))
        loader = [
            (
                clips,
                torch.tensor([75, 76]),
                torch.tensor([0, 0]),
                torch.tensor([5, 5]),
                torch.tensor([90, 90]),
            )
        ]
        collected = collect_eval_embeddings(
            loader, "test", model=model, device=device, use_amp=False
        )
        np.testing.assert_array_equal(collected[(75, 0, 5, 90)], averaged)
        self.assertFalse(model.training)

    def test_checkpoint_contract(self):
        cfg = load_config(environ={}, split="final")
        checkpoint = {
            "model_state_dict": {},
            "network_name": cfg.network_name,
            "embedding_dim": 128,
            "sequence_length": 60,
            "train_subjects": list(cfg.train_subjects),
            "validation_subjects": list(cfg.eval_subjects),
            "epoch": 110,
        }
        self.assertEqual(validate_checkpoint_config(checkpoint, cfg), [])
        with self.assertRaises(ValueError):
            validate_checkpoint_config(checkpoint, load_config(environ={}))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pth"
            torch.save(checkpoint, path)
            loaded = read_checkpoint(path, device=torch.device("cpu"))
            self.assertEqual(loaded["epoch"], 110)
