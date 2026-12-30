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
