import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_book import audit, check_profile


class BookAudit(unittest.TestCase):
    def setUp(self):
        self.data = dict(total_pages=3, mode="vlm_max", skip_manuscripts=False, pages={
            "3": dict(page=3, engine_tier="waraqa", text="نور"),
            "1": dict(page=1, engine_tier="nuqta_vlm", model="Nuqta-4B", text="خطّ"),
            "2": dict(page=2, engine_tier="blank", text=""),
        })

    def test_preserves_blank_pages_order_and_diacritics(self):
        report = audit(self.data, "خط\n\nنور", 3)
        self.assertEqual(report["edits"], 1)
        self.assertEqual(report["blank"], [2])
        self.assertEqual(report["outside_nuqta_4b"], [3])

    def test_invalid_scan(self):
        for invalid in ("error", "skipped_manuscript"):
            self.data["pages"]["3"]["engine_tier"] = invalid
            with self.assertRaises(ValueError):
                audit(self.data, "خط", 3)
        del self.data["pages"]["3"]
        with self.assertRaises(ValueError):
            audit(self.data, "خط", 3)

    def test_live_model_not_just_installed_files(self):
        status = dict(ok=True, engines=dict(waraqa_ready=True, nuqta_4b_gguf_ready=True,
                                           vlm_live_health=True),
                      selected_vlm_profile=dict(model_name="Nuqta-0.8B", backend="vulkan_gpu"))
        with self.assertRaises(RuntimeError):
            check_profile(status)
        status["selected_vlm_profile"]["model_name"] = "Nuqta-4B"
        check_profile(status)

    def test_vulkan_fallback_and_manuscript_route_are_separate(self):
        first = self.data["pages"]["1"]
        first.update(provider="cpu", vlm_pass="manuscript_bands_6")
        report = audit(self.data, "خط", 3)
        self.assertEqual(report["vlm_without_verified_vulkan"], [1])
        self.assertEqual(report["manuscript_pages"], [1])
        first.update(provider="vulkan_gpu (Vulkan0)")
        self.assertFalse(audit(self.data, "خط", 3)["vlm_without_verified_vulkan"])

    def test_inconsistent_blank_page(self):
        self.data["pages"]["2"]["text"] = "نص"
        with self.assertRaises(ValueError):
            audit(self.data, "خط", 3)

    def test_reference_encoding_and_newlines(self):
        from tempfile import TemporaryDirectory
        from audit_book import read_reference
        with TemporaryDirectory() as tmp:
            ref = Path(tmp) / "reference.txt"
            for encoding in ("utf-8-sig", "utf-16"):
                ref.write_bytes("خَطّ\r\nمتن".encode(encoding))
                self.assertEqual(read_reference(ref), "خَطّ\nمتن")

    def test_whole_book_metrics_keep_raw_marks_and_page_breaks(self):
        report = audit(self.data, "خط\n\nنور", 3)
        self.assertEqual((report["insertions"], report["deletions"], report["substitutions"]), (1, 0, 0))
        self.assertEqual(report["wer_pct"], 50)
        self.assertEqual(report["cer_no_tashkeel_pct"], 0)
        self.assertEqual(report["cer_base_pct"], 0)
        self.assertEqual(report["engine_counts"], {"nuqta_vlm": 1, "blank": 1, "waraqa": 1})

    def test_deletions_and_substitutions_are_directional(self):
        report = audit(self.data, "خطّ\n\nنار!", 3)
        self.assertEqual((report["insertions"], report["deletions"], report["substitutions"]), (0, 1, 1))

    def test_mixed_backend_requires_review(self):
        self.data["pages"]["1"].update(model="mixed", provider="mixed")
        report = audit(self.data, "خط\n\nنور", 3)
        self.assertIn(1, report["outside_nuqta_4b"])
        self.assertIn(1, report["vlm_without_verified_vulkan"])
        self.assertIn(1, report["review_pages"])
