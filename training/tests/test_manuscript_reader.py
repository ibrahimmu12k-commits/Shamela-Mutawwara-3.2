import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2] / "ext_runtime" / "ocr_core"))
import manuscript_reader as mr
import turath
import vlm_local


class ManuscriptReading(unittest.TestCase):
    def read(self, responses):
        gray = np.full((160, 160), 255, dtype=np.uint8)
        prep = SimpleNamespace(gray=gray, raw_gray=gray)
        with (patch.object(turath, "model"), patch.object(turath, "detect_lines", return_value=[]),
              patch.object(mr, "_separate_printed_margins_and_folio_box",
                           return_value=(["عنوان"], (0, 0, 160, 160), ["تعليق"])),
              patch.object(mr, "enhance_manuscript_folio", return_value=gray),
              patch.object(mr, "_extract_marginalia_regions", return_value=(gray, [gray])),
              patch.object(mr, "compute_manuscript_band_cuts", return_value=[(0, 90), (70, 160)]),
              patch.object(vlm_local, "get_manager") as manager):
            manager.return_value.transcribe_many.return_value = responses
            return mr.transcribe_manuscript_page(prep)

    def test_captions_do_not_mask_missing_text(self):
        self.assertIsNone(self.read([{}, {}, {}]))

    def test_partial_result_requires_review(self):
        result = self.read([dict(ok=True, text="بداية"), {}, {}])
        self.assertEqual(result["review_queue"], [
            {"reason": "manuscript-band-unreadable", "band": 2},
            {"reason": "manuscript-note-unreadable", "note": 1},
        ])

    def test_missing_response(self):
        with self.assertRaises(ValueError):
            self.read([dict(ok=True, text="بداية")])

    def test_readable_note_and_duplicate_seam(self):
        result = self.read([dict(ok=True, text="بداية\nكلام مشترك"),
                            dict(ok=True, text="كلام مشترك\nخاتمة"),
                            dict(ok=True, text="توضيح")])
        self.assertEqual(result["review_queue"], [])
        self.assertEqual(result["text"].count("كلام مشترك"), 1)
        self.assertEqual(result["text"].count("توضيح"), 1)

    def test_missing_profile_must_not_claim_vulkan_4b(self):
        part = dict(ok=True, text="متن")
        result = self.read([part, part, part])
        self.assertNotIn("4B", result["model"])
        self.assertNotIn("vulkan", result["backend"])

    def test_mixed_profile_cannot_hide_cpu_note(self):
        part = dict(ok=True, text="سطر", model="Nuqta-4B", backend="vulkan_gpu", device="Vulkan0")
        note = dict(ok=True, text="حاشية", model="Nuqta-0.8B", backend="cpu", device="none")
        result = self.read([part, part, note])
        self.assertEqual(result["backend"], "mixed")
        self.assertNotIn("4B", result["model"])

    def test_near_match_cannot_delete_distinct_words(self):
        lines = ["عن أبي عبد الله عليه السلام", "عن أبي عبيد الله عليه السلام"]
        self.assertEqual(mr._deduplicate_band_seams(lines), lines)

    def test_repeated_line_without_geometric_overlap_is_retained(self):
        line = "قول متكرر في الأصل"
        self.assertEqual(mr._deduplicate_band_seams([line, line], [(0, 20), (20, 40)]), [line, line])
        self.assertEqual(mr._deduplicate_band_seams([line, "", line], [(0, 20), (15, 35), (30, 50)]),
                         [line, line])

    def test_different_marks_require_review(self):
        review = []
        lines = ["السطر الأول هنا", "السطر الأوّل هنا"]
        self.assertEqual(mr._deduplicate_band_seams(lines, [(0, 25), (20, 45)], review), lines)
        self.assertEqual(review, [{"reason": "manuscript-seam-difference", "band": 2}])
