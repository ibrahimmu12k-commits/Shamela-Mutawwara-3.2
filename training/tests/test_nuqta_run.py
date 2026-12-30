import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nuqta_run import checked_vulkan, load_phase, save_phase, suspected_loop


class RunTests(unittest.TestCase):
    def test_checkpoint_cannot_cross_runs(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "checkpoint.json"
            self.assertIsNone(load_phase(p, "v1"))
            save_phase(p, "v1", {"step": 100})
            self.assertEqual(load_phase(p, "v1"), {"step": 100})
            with self.assertRaises(ValueError):
                load_phase(p, "v2")

    def test_vulkan_requires_actual_offload(self):
        device = "Vulkan0: NVIDIA GeForce RTX 4050 Laptop GPU"
        with self.assertRaises(RuntimeError):
            checked_vulkan(device)
        with self.assertRaises(RuntimeError):
            checked_vulkan(device + "\noffloaded 0/35 layers to GPU")
        self.assertTrue(checked_vulkan(device + "\noffloaded 35/35 layers to GPU"))

    def test_repetition_flag_does_not_require_truncation(self):
        self.assertFalse(suspected_loop("عبارة عربية " * 2))
        self.assertTrue(suspected_loop("عبارة عربية " * 6))
