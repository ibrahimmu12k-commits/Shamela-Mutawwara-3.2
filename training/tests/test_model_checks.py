import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_checks as checks


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.names = checks.WARAQA_SPLITS
        self.before = {k: dict(samples=4, errors=5, characters=500000) for k in self.names}
        self.after = {k: dict(v) for k, v in self.before.items()}

    def improved(self):
        return checks.improves(self.before, self.after, self.names)

    def test_exact_counts_even_when_percentages_round_to_same_value(self):
        self.assertFalse(self.improved())
        self.after["val"]["errors"] -= 1
        self.assertTrue(self.improved())
        self.after["test_manuscript"]["errors"] += 1
        self.assertFalse(self.improved())

    def test_incomplete_or_different_split(self):
        for field in ("samples", "characters"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.after["test_print"] = dict(self.before["test_print"], **{field: 0})
                self.improved()
        self.after.pop("test_hard_turath")
        with self.assertRaises(KeyError):
            self.improved()

    def test_manifest_required(self):
        with self.assertRaises(ValueError):
            checks.require_dataset("waraqa", {"train": 22243})

    def test_reads_all_images_including_empty_predictions(self):
        class Reader:
            def read(self, image):
                return image

        data = {k: [("ق", "قّ"), ("", "خط")] for k in self.names}
        for result in checks.benchmark_onnx(Reader(), data).values():
            self.assertEqual((result["errors"], result["characters"]), (3, 4))

    def test_reject_failed_server_instead_of_scoring_it(self):
        for status, body in [(500, b"internal"), (200, b'{"error":"busy"}'),
                             (200, b'{"choices":[]}')]:
            with self.subTest(status=status), self.assertRaises((ValueError, RuntimeError)):
                checks.completion(status, body)
        valid = b'{"choices":[{"message":{"content":" "},"finish_reason":"length"}]}'
        self.assertEqual(checks.completion(200, valid), ("", True))

    def test_nuqta_must_improve_without_more_truncations(self):
        before = dict(samples=512, errors=15, characters=900, length_loops=1)
        self.assertFalse(checks.nuqta_improves(before, before))
        self.assertFalse(checks.nuqta_improves(before, dict(before, errors=10, length_loops=2)))
        self.assertTrue(checks.nuqta_improves(before, dict(before, errors=14)))

    def test_atomic_copy(self):
        with TemporaryDirectory() as directory:
            source, active = (Path(directory) / name for name in ("candidate", "active"))
            active.write_bytes(b"installed")
            source.write_bytes(b"candidate")
            with patch("model_checks.shutil.copyfile", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    checks.atomic_copy(source, active)
            self.assertEqual(active.read_bytes(), b"installed")
            self.assertEqual(set(Path(directory).iterdir()), {source, active})
            checks.atomic_copy(source, active)
            self.assertEqual(active.read_bytes(), b"candidate")


if __name__ == "__main__":
    unittest.main()
