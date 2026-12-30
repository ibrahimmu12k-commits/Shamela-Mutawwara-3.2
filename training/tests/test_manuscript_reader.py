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
