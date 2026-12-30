import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2] / "ext_runtime/ocr_core"))
from preprocess_heritage import preprocess_page_image


class ScanDust(unittest.TestCase):
    def page(self, image):
        return preprocess_page_image(Image.fromarray(image), dpi=300, mode="vlm_max",
                                     enable_illumination_norm=False, enable_deskew=False)

    def test_distant_grains_are_flagged_but_not_transcribed(self):
        image = np.full((2100, 1550), 255, np.uint8)
        for i in range(5):
            image[150*i:150*i+4, 780:785] = 30
        result = self.page(image)
        self.assertTrue(result.is_blank)
        self.assertTrue(result.diagnostics["scanner_dust"])
        np.testing.assert_array_equal(result.raw_gray, image)

    def test_two_adjacent_marks_and_isolated_folio_number_survive(self):
        for w, h, dx in [(6, 6, 14), (9, 30, 0)]:
            image = np.full((2100, 1550), 255, np.uint8)
            for pos in [745, 745 + dx]:
                image[1900:1900+h, pos:pos+w] = 0
            self.assertFalse(self.page(image).is_blank)

    def test_isolated_edge_debris(self):
        image = np.full((2100, 1550), 255, np.uint8)
        image[1880:1910, 25:35] = 40
        self.assertTrue(self.page(image).is_blank)
        image[1500:1520, 520:548] = 190
        self.assertFalse(self.page(image).is_blank)

    def test_faint_content_on_white_paper(self):
        image = np.full((2100, 1550), 255, np.uint8)
        image[400:420, 510:670] = 218
        self.assertFalse(self.page(image).is_blank)
