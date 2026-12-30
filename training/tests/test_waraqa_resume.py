import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from waraqa_resume import load_progress, restore_progress, save_progress


@unittest.skipIf(torch is None, "Requires the training environment")
class ResumeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "training-progress.pt"
        self.run = {"labels": {"val": "a"}, "device": "cpu"}
        self.model = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.Dropout(0.3))
        self.optimizer = torch.optim.AdamW(self.model.parameters())
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.rng = random.Random(11)
        self.parts = dict(model=self.model, optimizer=self.optimizer, scaler=self.scaler,
                          augmentation_rng=self.rng)

    def step(self):
        self.optimizer.zero_grad()
        x = torch.tensor([[random.random(), self.rng.random(), float(np.random.rand()), 1.]])
        self.model(x).square().mean().backward()
        self.optimizer.step()

    def save(self):
        save_progress(self.path, run=self.run, **self.parts, ema=self.model.state_dict(),
                      best=self.model.state_dict(), history=[{"epoch": 3}], step=1,
                      start_metrics={})

    def test_resume_reproduces_next_update(self):
        self.step()
        self.save()
        self.step()
        expected = [w.detach().clone() for w in self.model.parameters()]
        self.step()
        restore_progress(load_progress(self.path, self.run), **self.parts)
        self.step()
        for wanted, actual in zip(expected, self.model.parameters()):
            self.assertTrue(torch.equal(wanted, actual))

    def test_changed_data_is_rejected(self):
        self.save()
        with self.assertRaises(ValueError):
            load_progress(self.path, dict(self.run, labels={"val": "b"}))

    def test_failed_save_preserves_last_checkpoint(self):
        self.save()
        with patch("waraqa_resume.torch.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(load_progress(self.path, self.run)["step"], 1)
