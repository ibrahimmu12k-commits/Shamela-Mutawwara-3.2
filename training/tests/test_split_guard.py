import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split_guard import Exclusions, tokens


class SplitGuardTests(unittest.TestCase):
    def test_marks_punctuation_and_tatweel_cannot_hide_overlap(self):
        guard = Exclusions("هذا مثال تجريبي لضمان سلامة الفحص في البرنامج اليوم")
        self.assertTrue(guard.excludes("نماذج هَذَا مـثال، تجريبي لضمان سلامة الفحص في البرنامج"))
        self.assertFalse(guard.excludes("هذا مثال تجريبي لضمان سلامة الفحص في"))
        self.assertNotEqual(tokens("إبرة"), tokens("ابرة"))

    def test_short_labels_and_independent_selection(self):
        guard = Exclusions("نص مرجعي")
        guard.add("سَطر قصير")
        self.assertTrue(guard.excludes("سطر قصير."))
        self.assertFalse(guard.excludes("سطر آخر"))
        guard.add("عنوان\nسطر جديد")
        self.assertTrue(guard.excludes("سطر جديد"))
        self.assertTrue(guard.excludes("سطر مختلف\nسطر قصير"))
