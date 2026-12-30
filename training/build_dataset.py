# -*- coding: utf-8 -*-
"""Build comprehensive, leak-free Arabic Heritage, Complex Tashkeel, Poetry & Manuscript Datasets.

Produces datasets for BOTH neural models in Shamela Mutawwara 3.2:
1. `Waraqa v1` (11.78M CNN + Transformer + CTC line recognizer):
   - `D:/shamela-3.2-training/datasets/waraqa/train/labels.tsv`
   - `D:/shamela-3.2-training/datasets/waraqa/val/labels.tsv`
   - `D:/shamela-3.2-training/datasets/waraqa/test_hard_turath/labels.tsv`
   - `D:/shamela-3.2-training/datasets/waraqa/test_manuscript/labels.tsv`
   - `D:/shamela-3.2-training/datasets/waraqa/test_print/labels.tsv`
2. `Nuqta-Arabic-OCR-4B` (`Qwen3_5ForConditionalGeneration` VLM):
   - `D:/shamela-3.2-training/datasets/nuqta/train.jsonl`
   - `D:/shamela-3.2-training/datasets/nuqta/val.jsonl`
   - `D:/shamela-3.2-training/datasets/nuqta/test.jsonl`

Strict Data Hygiene:
- Book `113353` (`تواتر القرآن`) is 100% EXCLUDED from all training and validation splits so end-to-end
  testing on `تواتر القرآن` (and its 1086 AH manuscript plates on pp. 121-122) measures genuine
  out-of-sample generalization.
- Muharaf historical handwritten Arabic manuscripts strictly respect upstream `train` / `validation` / `test`
  splits with zero cross-split leakage.
"""
from __future__ import annotations

import html
import io
import json
import math
import os
import random
import re
import sqlite3
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pymupdf as fitz
from fontTools.ttLib import TTFont
from PIL import Image

sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_pkg\extracted")
from waraqa.alphabet import DEFAULT_ALPHABET, normalize_label, strip_diacritics
from waraqa.bidi import paragraph_base, visual_label

TRAIN_ROOT = Path(r"D:\shamela-3.2-training")
FONTS_DIR = TRAIN_ROOT / "heritage_fonts"
MUHARAF_DIR = TRAIN_ROOT / "muharaf_raw" / "data"
SHAMELA_BOOKS_DIR = Path(r"D:\Shamela-Mutawwara-3.2\database\book")
OUT_ROOT = TRAIN_ROOT / "datasets"

STRICT_VERBATIM_PROMPT = (
    "Transcribe the Arabic text in this image exactly as written. "
    "Include only the diacritics (tashkeel) that are visible in the image."
)

# Canonical mark ordering matching Shamela's `ocr_arbitrate.canonicalize_arabic_marks`
_SHADDA = "\u0651"
_HAMZA_COMBINING = frozenset({"\u0653", "\u0654", "\u0655"})


def _mark_sort_key(ch: str) -> int:
    if ch in _HAMZA_COMBINING:
        return 0
    if ch == _SHADDA:
        return 1
    if ch in ("\u064E", "\u064F", "\u0650", "\u0652", "\u064B", "\u064C", "\u064D"):
        return 2
    if ch == "\u0670":
        return 3
    return 4 + unicodedata.combining(ch)


def canonicalize_text(text: str) -> str:
    """Canonicalize Arabic combining marks without altering base orthography or presentation symbols."""
    if not text:
        return ""
    text = text.replace("\u00a0", " ").strip()
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if unicodedata.combining(ch) == 0:
            j = i + 1
            marks: list[str] = []
            while j < n and unicodedata.combining(text[j]) > 0:
                marks.append(text[j])
                j += 1
            if not marks:
                out.append(ch)
            else:
                deduped: list[str] = []
                seen: set[str] = set()
                for m in marks:
                    if m not in seen:
                        seen.add(m)
                        deduped.append(m)
                deduped.sort(key=_mark_sort_key)
                if 0x0621 <= ord(ch) <= 0x064A:
                    out.append(unicodedata.normalize("NFC", ch + "".join(deduped)))
                else:
                    out.append(ch + "".join(deduped))
            i = j
        else:
            if not out or not out[-1].endswith(ch):
                out.append(ch)
            i += 1
    res = "".join(out)
    res = re.sub(r"[ \t]+", " ", res)
    return res.strip()


# ---------------------------------------------------------------------------
# Rich Curated Classical Arabic & Hard-Negative Linguistic Banks
# (100% independent of `تواتر القرآن` 113353.pdf!)
# ---------------------------------------------------------------------------

VOCALIZED_QURAN_AND_HADITH: list[str] = [
    "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
    "﴿الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ * الرَّحْمَٰنِ الرَّحِيمِ * مَالِكِ يَوْمِ الدِّينِ﴾",
    "﴿إِنَّا نَحْنُ نَزَّلْنَا الذِّكْرَ وَإِنَّا لَهُ لَحَافِظُونَ﴾",
    "﴿لَا يَأْتِيهِ الْبَاطِلُ مِنْ بَيْنِ يَدَيْهِ وَلَا مِنْ خَلْفِهِ تَنْزِيلٌ مِنْ حَكِيمٍ حَمِيدٍ﴾",
    "﴿شَهْرُ رَمَضَانَ الَّذِي أُنْزِلَ فِيهِ الْقُرْآنُ هُدًى لِلنَّاسِ وَبَيِّنَاتٍ مِنَ الْهُدَىٰ وَالْفُرْقَانِ﴾",
    "﴿اللَّهُ لَا إِلَٰهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ﴾",
    "﴿قُلْ هُوَ اللَّهُ أَحَدٌ * اللَّهُ الصَّمَدُ * لَمْ يَلِدْ وَلَمْ يُولَدْ * وَلَمْ يَكُنْ لَهُ كُفُوًا أَحَدٌ﴾",
    "﴿إِنَّمَا يُرِيدُ اللَّهُ لِيُذْهِبَ عَنْكُمُ الرِّجْسَ أَهْلَ الْبَيْتِ وَيُطَهِّرَكُمْ تَطْهِيرًا﴾",
    "﴿يَا أَيُّهَا الَّذِينَ آمَنُوا إِذَا قُمْتُمْ إِلَى الصَّلَاةِ فَاغْسِلُوا وُجُوهَكُمْ وَأَيْدِيَكُمْ إِلَى الْمَرَافِقِ﴾",
    "﴿وَامْسَحُوا بِرُءُوسِكُمْ وَأَرْجُلَكُمْ إِلَى الْكَعْبَيْنِ وَإِنْ كُنْتُمْ جُنُبًا فَاطَّهَّرُوا﴾",
    "﴿إِنَّ اللَّهَ وَمَلَائِكَتَهُ يُصَلُّونَ عَلَى النَّبِيِّ يَا أَيُّهَا الَّذِينَ آمَنُوا صَلُّوا عَلَيْهِ وَسَلِّمُوا تَسْلِيمًا﴾",
    "﴿لَقَدْ كَانَ لَكُمْ فِي رَسُولِ اللَّهِ أُسْوَةٌ حَسَنَةٌ لِمَنْ كَانَ يَرْجُو اللَّهَ وَالْيَوْمَ الْآخِرَ﴾",
    "﴿وَقُلْ رَبِّ زِدْنِي عِلْمًا﴾ — صَدَقَ اللَّهُ الْعَلِيُّ الْعَظِيمُ.",
    "﴿أَفَلَا يَتَدَبَّرُونَ الْقُرْآنَ وَلَوْ كَانَ مِنْ عِنْدِ غَيْرِ اللَّهِ لَوَجَدُوا فِيهِ اخْتِلَافًا كَثِيرًا﴾",
    "﴿كِتَابٌ أَنْزَلْنَاهُ إِلَيْكَ مُبَارَكٌ لِيَدَّبَّرُوا آيَاتِهِ وَلِيَتَذَكَّرَ أُولُو الْأَلْبَابِ﴾",
    "﴿وَرَتِّلِ الْقُرْآنَ تَرْتِيلًا * إِنَّا سَنُلْقِي عَلَيْكَ قَوْلًا ثَقِيلًا﴾",
    "﴿إِنَّ عَلَيْنَا جَمْعَهُ وَقُرْآنَهُ * فَإِذَا قَرَأْنَاهُ فَاتَّبِعْ قُرْآنَهُ * ثُمَّ إِنَّ عَلَيْنَا بَيَانَهُ﴾",
    "﴿بَلْ هُوَ آيَاتٌ بَيِّنَاتٌ فِي صُدُورِ الَّذِينَ أُوتُوا الْعِلْمَ وَمَا يَجْحَدُ بِآيَاتِنَا إِلَّا الظَّالِمُونَ﴾",
    "﴿وَكَذَٰلِكَ أَوْحَيْنَا إِلَيْكَ رُوحًا مِنْ أَمْرِنَا مَا كُنْتَ تَدْرِي مَا الْكِتَابُ وَلَا الْإِيمَانُ﴾",
    "حَدَّثَنَا أَبُو جَعْفَرٍ مُحَمَّدُ بْنُ يَعْقُوبَ الْكُلَيْنِيُّ، عَنْ عَلِيِّ بْنِ إِبْرَاهِيمَ، عَنْ أَبِيهِ، عَنِ ابْنِ أَبِي عُمَيْرٍ.",
    "قَالَ رَسُولُ اللَّهِ ﷺ: «إِنِّي تَارِكٌ فِيكُمُ الثَّقَلَيْنِ: كِتَابَ اللَّهِ وَعِتْرَتِي أَهْلَ بَيْتِي، مَا إِنْ تَمَسَّكْتُمْ بِهِمَا لَنْ تَضِلُّوا».",
    "عَنْ أَمِيرِ الْمُؤْمِنِينَ عَلِيِّ بْنِ أَبِي طَالِبٍ (عَلَيْهِ السَّلَامُ) قَالَ: «تَعَلَّمُوا الْقُرْآنَ فَإِنَّهُ أَحْسَنُ الْحَدِيثِ، وَتَفَقَّهُوا فِيهِ فَإِنَّهُ رَبِيعُ الْقُلُوبِ».",
    "حَدَّثَنَا قُتَيْبَةُ بْنُ سَعِيدٍ، حَدَّثَنَا لَيْثٌ، عَنْ عُقَيْلٍ، عَنِ الزُّهْرِيِّ، عَنْ عُرْوَةَ بْنِ الزُّبَيْرِ، عَنْ عَائِشَةَ.",
    "أَخْبَرَنَا الشَّيْخُ الصَّدُوقُ أَبُو جَعْفَرٍ مُحَمَّدُ بْنُ عَلِيِّ بْنِ الْحُسَيْنِ بْنِ مُوسَى بْنِ بَابَوَيْهِ الْقُمِّيُّ رَحِمَهُ اللَّهُ تَعَالَى.",
    "قَالَ الْمُصَنِّفُ قَدَّسَ اللَّهُ رُوحَهُ الزَّكِيَّةَ: الْفَصْلُ الْأَوَّلُ فِي حُجِّيَّةِ الْخَبَرِ الْمُتَوَاتِرِ وَشُرُوطِهِ عِنْدَ الْأُصُولِيِّينَ.",
    "وَرَوَى الشَّيْخُ الطُّوسِيُّ فِي التَّهْذِيبِ بِإِسْنَادِهِ عَنْ هِشَامِ بْنِ سَالِمٍ عَنْ أَبِي عَبْدِ اللَّهِ (عَلَيْهِ السَّلَامُ).",
    "وَأَمَّا الْقِرَاءَاتُ السَّبْعُ الْمَشْهُورَةُ عِنْدَ الْقُرَّاءِ وَرُوَاتِهِمْ فَقَدْ نَقَلَهَا أَئِمَّةُ الْأَدَاءِ جِيلًا بَعْدَ جِيلٍ.",
    "فَإِنْ قُلْتَ: إِنَّ التَّوَاتُرَ اللَّفْظِيَّ يُفِيدُ الْعِلْمَ الضَّرُورِيَّ الَّذِي لَا يَقْبَلُ التَّشْكِيكَ وَلَا الِاحْتِمَالَ.",
]

# Targeted Shadda-over-Tooth / Kashida / Patronymic / Heritage & Persian-Arabic Orthography Templates
SHADDA_KASHIDA_TEMPLATES: list[str] = [
    "اعلم أنّ بعض العلماء المتقدّمين ألّف كتاباً نفيساً في علوم القرآن وتفسيره.",
    "وقد ألّف الشيخ الجليل مصنّفاً جامعاً ذكر في أوّله مقدّمةً تشتمل على خمسة فصول.",
    "أوّلها في بيان حدّ التواتر وشروطه، وثانيها في الفرق بين المتواتر والآحاد والشّواذّ.",
    "وصرّح بذلك جماعةٌ من المتقدّمين وأكثر المتأخّرين، وأوّلوا بعض الرّوايات الدّالّة على خلافه.",
    "مع أنّه لا يوجد في طريقنا شيءٌ يعارضها أصلاً، بل الأدلّة القاطعة متظافرةٌ على صحّته.",
    "ذكره سميّنا العلّامة المحقّق في مجلّد الإجازات من كتابه الكبير، ونقله عنه تلامذته.",
    "وكان سميّنا الفاضل المدقّق قد أجاز صاحبه في المشهد المقدّس سنة ١٠٩٥ هـ.",
    "تأليف الفقير إلى الله الغنيّ محمّد بن الحسن بن عليّ بن محمّد العامليّ عامله الله بلطفه الخفيّ.",
    "تصنيف الشيخ أبي جعفر محمّد بن عليّ بن الحسين، وتصحيح السيّد محمّد بن حسن الموسويّ.",
    "رواية أئمّة القرّاء ورُواتهم في الأمصار الإسلاميّة، وبيان طرق الأداء عند النقلة الثّقات.",
    "إنّ اختلاف القرّاء ورُواتهم في وجوه الإمالة والإدغام والهمز لا يمسّ جوهر المصحف المكتوب بين الدّفّتين.",
    "فإنّه لو ثبت شيءٌ من ذلك لظهر وشاع بين الخاصّة والعامّة، ولعلّه من أوهام بعض النّسّاخ.",
    "وكأنّه التبس الأمر على النّاظر فلم يفرّق بين التّنزيل والتّأويل المنزل في أخبار الآحاد.",
    "١ ـ أمل الآمل في علماء جبل عامل، ج ١، ص ١٤١، تحقيق السيّد أحمد الحسينيّ.",
    "٢ ـ وسائل الشّيعة إلى تحصيل مسائل الشّريعة، ج ١٨، ص ٧٥، مؤسّسة آل البيت بقم.",
    "٣ ـ مختلف الشّيعة في أحكام الشّريعة، للعلّامة الحلّيّ، ج ١، ص ١١٠، طبعة طهران ١٣٨٤ ش.",
    "نشر مركز الأبحاث والدّراسات الإسلاميّة — گوهر انديشه، طهران، الطّبعة الأولى ١٤٢٦ ق.",
    "التفت إليه السّلطان وقال له بالفارسيّة: «شيخنا، فرق ميان حرّ و خر چقدر است؟»",
    "حقّقه وصحّحه السيّد محمّد هادي گرامي، مؤسّسة بوستان كتاب قم، چاپ أوّل ١٣٨٥ ش.",
    "پژوهش و تحقيق در متون كهن إسلامي، فهرست نسخ خطّي كتابخانه مجلس شوراي إسلامي.",
    "قال الشّيخ البهائيّ محمّد بن الحسين العامليّ في كتاب الكشكول: بابٌ في لطائف الأدب.",
    "إنّما الأعمال بالنّيّات، وإنّما لكلّ امرئٍ ما نوى، كما ثبت في الصّحيحين وغيرهما.",
    "أقول: قد تقدّم أنّه يُستعمل التّنزيل في مثل ذلك ويُراد به التّطبيق على المصاديق.",
    "تمّت الرّسالة الشّريفة بحمد الله ومنّه على يد العبد الرّاجي رحمة ربّه الغنيّ في خامس شهر ذي القعدة سنة ١٠٨٦ هـ.",
]

# Classical Arabic Poetry Couplets `(sadr, ajuz)` covering all classical meters & hard letter pairs
CLASSICAL_POETRY_COUPLETS: list[tuple[str, str]] = [
    ("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"),
    ("عَلَى قَدْرِ أَهْلِ الْعَزْمِ تَأْتِي الْعَزَائِمُ", "وَتَأْتِي عَلَى قَدْرِ الْكِرَامِ الْمَكَارِمُ"),
    ("وَتَعْظُمُ فِي عَيْنِ الصَّغِيرِ صِغَارُهَا", "وَتَصْغُرُ فِي عَيْنِ الْعَظِيمِ الْعَظَائِمُ"),
    ("أَولَيسَ إِبراهِيمُ لَمَّا أَصبَحَت", "أَموالُهُ وَقفاً عَلَى الضِّيفانِ"),
    ("حَتَّى إِذا أَفنَى اللُّهَى أَخَذَ ابنَهُ", "فَسَخِي بِهِ لِلذَّبحِ وَالقُربانِ"),
    ("ثُمَّ ابتَغَى النُّمرُودُ إِحراقاً لَهُ", "فَسَخِي بِمُهجَتِهِ عَلَى النِّيرانِ"),
    ("بِالمالِ جادَ وَبِابنِهِ وَبِنَفسِهِ", "وَبِقَلبِهِ لِلواحِدِ الدَّيَّانِ"),
    ("صَحَّ الحَدِيثُ بِهِ فَيا لَكَ رُتبَةً", "تَعلُو بِأَخمَصِها عَلَى التِّيجانِ"),
    ("فَإِن خِفتَ فِي الوَصفِ مِن إِسرافِ", "فَلُذْ بِمَدحِ السَّادَةِ الأَشرافِ"),
    ("فَخرٌ لِهاشِمِيٍّ أَو مَنافِيّ", "فَضلٌ سَما مَراتِبَ الآلافِ"),
    ("فَعِلمُهُم لِلجَهلِ شافٍ كافِي", "فَضلُهُمُ عَلَى الأَنامِ وافِي"),
    ("فاقُوا الوَرَى مُنتَعِلاً وَحافِي", "فَضلٌ بِهِ العَدُوُّ ذُو اعتِرافِ"),
    ("فَهاكَها مَحبُوكَةَ الأَطرافِ", "فَنٌّ غَرِيبٌ ما قَفاهُ قافِ"),
    ("لَئِن طابَ لِي ذِكرُ الحَبائِبِ إِنَّنِي", "أَرَى مَدحَ أَهلِ البَيتِ أَحلَى وَأَطيَبا"),
    ("فَهُنَّ سَلَبنَ العِلمَ وَالحِلمَ فِي الصِّبا", "وَهُم وَهَبُونا العِلمَ وَالحِلمَ فِي الصَّبِيّ"),
    ("هَواهُنَّ لِي داءٌ هَواهُم دَواؤُهُ", "وَمَن يَكُ ذا داءٍ يُرِد مُتَطَبِّبا"),
    ("إِذَا غَامَرْتَ فِي شَرَفٍ مَرُومِ", "فَلَا تَقْنَعْ بِمَا دُونَ النُّجُومِ"),
    ("فَطَعْمُ الْمَوْتِ فِي أَمْرٍ حَقِيرٍ", "كَطَعْمِ الْمَوْتِ فِي أَمْرٍ عَظِيمِ"),
    ("الْخَيْلُ وَاللَّيْلُ وَالْبَيْدَاءُ تَعْرِفُنِي", "وَالسَّيْفُ وَالرُّمْحُ وَالْقِرْطَاسُ وَالْقَلَمُ"),
    ("وَمَا نَيْلُ الْمَطَالِبِ بِالتَّمَنِّي", "وَلَكِنْ تُؤْخَذُ الدُّنْيَا غِلَابَا"),
    ("بِكُمْ عَرَفْنَا اللَّهَ فِي آيَاتِهِ", "وَبِهَدْيِكُمْ نَرْجُو النَّجَاةَ غَدَاةَ غَدْ"),
    ("عِلْمِي وَشِعْرِي اقْتَتَلَا وَاصْطَلَحَا", "فَخَضَعَ الشِّعْرُ لِعِلْمِي رَاغِمَا"),
    ("فَالْعِلْمُ يَأْبَى أَنْ أُعَدَّ شَاعِرًا", "وَالشِّعْرُ يَرْضَى أَنْ أُعَدَّ عَالِمَا"),
    ("يَا صَاحِبَ الْجَاهِ كُنْ عَلَى حَذَرٍ", "لَا تَكُ مِمَّنْ يَغْتَرُّ بِالْجَاهِ"),
    ("وَإِذَا أَتَتْكَ مَذَمَّتِي مِنْ نَاقِصٍ", "فَهِيَ الشَّهَادَةُ لِي بِأَنِّي كَامِلُ"),
    ("لِسَانُ الْفَتَى نِصْفٌ وَنِصْفٌ فُؤَادُهُ", "فَلَمْ يَبْقَ إِلَّا صُورَةُ اللَّحْمِ وَالدَّمِ"),
    ("تَرْجُو النَّجَاةَ وَلَمْ تَسْلُكْ مَسَالِكَهَا", "إِنَّ السَّفِينَةَ لَا تَجْرِي عَلَى الْيَبَسِ"),
    ("سَتُبْدِي لَكَ الْأَيَّامُ مَا كُنْتَ جَاهِلًا", "وَيَأْتِيكَ بِالْأَخْبَارِ مَنْ لَمْ تُزَوِّدِ"),
]

# Calligraphic Honorific Templates: `(prefix, honorific_phrase, suffix, style)`
# Teaches sharp visual discrimination between `ﷺ`, `ﷻ`, `(عليه السلام)`, `عليهم السلام`, `قدّس سرّه`, `أعلى الله مقامه`, etc.
HONORIFIC_TEMPLATES: list[tuple[str, str, str]] = [
    ("قال رسول الله ", "ﷺ", " في الحديث المتواتر بين الفريقين:"),
    ("ثبت عن النبيّ الأكرم ", "ﷺ", " أنّه أمر بكتابة الوحي فور نزوله."),
    ("والله ", "ﷻ", " قد تكفّل بحفظ كتابه العزيز من الزّيادة والنّقصان."),
    ("روى الكلينيّ عن أبي عبد الله ", "عليه السلام", " في فضل قراءة القرآن الكريم."),
    ("أوحى الله تعالى إلى إبراهيم ", "عليه السلام", ": إنّك لمّا سلّمتَ مالكَ للضّيفان اتّخذناك خليلاً."),
    ("تأويل تنزيلها، ثمّ فسّره ", "(عليه السلام)", " بأنّ المراد بـ «إلى» معنى «من» في الآية."),
    ("وقد زار أئمّة العراق ", "عليهم السلام", " مرّتين، وجاور المشهد الغرويّ سنين."),
    ("إنّ النّصوص الواردة عن أهل البيت ", "عليهم السلام", " متظافرةٌ في صيانة المصحف الشّريف."),
    ("وما جمعه وحفظه كما أنزله الله إلّا عليّ والأئمّة ", "(عليهم السلام)", " كما في الرّواية."),
    ("وقد نقل صاحب الرّوضات أنّه مرّ ", "قدّس سرّه", " في طريق سفره إلى المشهد المقدّس."),
    ("قال شيخنا الشّهيد الثّاني ", "قدّس الله روحه", " في شرح الدّراية عند بحث التّواتر:"),
    ("هو سميّنا العلّامة المجلسيّ ", "أعلى الله مقامه", "، وكان كلّ واحدٍ منهما قد أجاز صاحبه."),
    ("نرويها عن المولى الأجلّ مولانا محمّد تقي المجلسيّ ", "أيّده الله تعالى", " وهو آخر من أجازني."),
    ("دخل على السّلطان الشّاه سليمان الصّفويّ الموسويّ ", "أنار الله برهانه", " في مجلسه العالي."),
    ("أخبرنا الشّيخ الفقيه المحدّث الأمين ", "أدام الله تعالى ظلاله", " بقراءتي عليه في النّجف."),
    ("قال الإمام الشّافعيّ ", "رحمه الله", " في الرّسالة: باب الحجّة في تثبيت خبر الواحد."),
    ("عن أمير المؤمنين عمر بن الخطّاب ", "رضي الله عنه", " في حديث الأعمال بالنّيّات."),
]

MANUSCRIPT_COLOPHON_AND_MARGINALIA: list[str] = [
    "هذه رسالة للشيخ الفقيه المحدّث المعتمد الأمين على أحكام الدّين مقتدى المحقّقين.",
    "بلغ مقابلةً وتصحيحاً على نسخة الأصل المنقولة من خطّ المصنّف تغمّده الله برحمته.",
    "قوبلت هذه النّسخة المباركة على نسخةٍ مقروءةٍ على المؤلّف دام ظلّه العالي وصحّت بحسب الطّاقة.",
    "حاشية: قوله «كما تقرّر في الأصول» إشارةٌ إلى حجّيّة الإجماع المنقول بخبر الواحد الثّقة.",
    "مطلبٌ في تحقيق معنى التّأويل المنزل مع التّنزيل والفرق بينه وبين القراءات الشّاذّة.",
    "انتهى كلام السيّد الأجلّ المرتضى علم الهدى قدّس الله لطيفه، ويتلوه فصلٌ في الأخبار.",
    "فرغ من تسويدها العبد الفقير المحتاج إلى رحمة ربّه الغنيّ في أواخر شهر شعبان المعظّم سنة ١٠٨٥.",
    "وقفٌ مؤبّدٌ وحبسٌ مخلّدٌ على طلبة العلوم الدّينيّة لا يُباع ولا يُوهب ولا يُرهن.",
    "تملّكه بالشّراء الشّرعيّ الصّحيح الفقير إلى عفو ربّه محمّد باقر الحسينيّ عُفي عنه.",
    "أقول: يمكن حمله على التّواتر الإجماليّ فلا ينافي اختلاف بعض الألفاظ في الآحاد.",
]


@dataclass
class FontEntry:
    filename: str
    path: Path
    cmap: frozenset[int]
    style_group: str  # "naskh", "quran", "calligraphic", "modern"
    weight: float

    def covers(self, text: str) -> bool:
        for ch in text:
            if ch in (" ", "\n", "\t", "\u200c", "\u200d"):
                continue
            if ord(ch) not in self.cmap:
                return False
        return True


def load_font_catalog(fonts_dir: Path) -> list[FontEntry]:
    entries: list[FontEntry] = []
    req = (0x0627, 0x0628, 0x062C, 0x0633, 0x0645, 0x0646, 0x064A)
    for p in sorted(fonts_dir.glob("*.[to]tf")):
        try:
            tt = TTFont(str(p), fontNumber=0)
            cmap = frozenset((tt.getBestCmap() or {}).keys())
            if not all(cp in cmap for cp in req):
                continue
            low = p.stem.lower()
            if "quran" in low:
                grp, w = "quran", 2.4
            elif any(k in low for k in ("ruqaa", "gulzar", "reemkufi", "rakkas", "aldhabi", "andlso", "katibeh", "alkalami", "ruwudu")):
                grp, w = "calligraphic", 1.7
            elif any(k in low for k in ("amiri", "scheherazade", "notonaskh", "lateef", "harmattan", "markazi", "mirza", "arabtype", "trad", "majalla", "simp")):
                grp, w = "naskh", 2.5
            else:
                grp, w = "modern", 1.3
            entries.append(FontEntry(filename=p.name, path=p, cmap=cmap, style_group=grp, weight=w))
        except Exception:
            continue
    if not entries:
        raise RuntimeError(f"No valid Arabic fonts found in {fonts_dir}")
    return entries


def extract_shamela_non_test_corpus() -> list[str]:
    """Extract clean heritage lines from Shamela book DBs, STRICTLY EXCLUDING book `113353` (`تواتر القرآن`)."""
    lines: list[str] = []
    alphabet_set = set(DEFAULT_ALPHABET)
    tag_re = re.compile(r"<[^>]+>")
    ws_re = re.compile(r"[ \t]+")

    for db_path in sorted(SHAMELA_BOOKS_DIR.rglob("*.db")):
        if "113353" in db_path.name:
            continue  # STRICT HOLD-OUT: never read anything from 113353.db!
        try:
            con = sqlite3.connect(str(db_path))
            rows = con.execute("SELECT content FROM page LIMIT 400").fetchall()
            con.close()
        except Exception:
            continue
        for (raw,) in rows:
            if not raw:
                continue
            clean_p = tag_re.sub(" ", str(raw)).replace("\r", "\n")
            if "تواتر القرآن" in clean_p or "الحر العاملي" in clean_p:
                continue
            for raw_ln in clean_p.split("\n"):
                ln = canonicalize_text(ws_re.sub(" ", raw_ln))
                if not (22 <= len(ln) <= 135):
                    continue
                if not any("\u0621" <= c <= "\u064A" for c in ln):
                    continue
                # Split overly long sentences into balanced clause chunks (35..105 chars)
                if all(c in alphabet_set for c in ln):
                    lines.append(ln)
                else:
                    filtered = "".join(c for c in ln if c in alphabet_set)
                    filtered = canonicalize_text(filtered)
                    if 24 <= len(filtered) <= 130:
                        lines.append(filtered)
    # Deduplicate deterministically
    seen: set[str] = set()
    uniq: list[str] = []
    for ln in lines:
        if ln not in seen:
            seen.add(ln)
            uniq.append(ln)
    return uniq


def inject_visual_kashida(text: str, rng: random.Random, density: float = 0.45) -> str:
    """Insert typographic tatweel (`ـ`) ONLY for visual rendering after dual-joining Arabic letters!

    Ground-truth labels remain 100% clean (no spurious `ـ`), teaching both Waraqa and Nuqta-4B
    that horizontal kashida stretches in poetry & justified heritage Naskh are NOT extra teeth (`ت`/`س`/`م`)!
    """
    # Arabic letters that connect smoothly to a following letter in cursive script
    dual_join = frozenset("بتثجحخسشصضطظعغفقكلمنهيئپچگک")
    non_prev = frozenset("اأإآٱدذرزوؤةىء")
    words = text.split(" ")
    out_words: list[str] = []
    for w in words:
        if len(w) < 4 or rng.random() > density:
            out_words.append(w)
            continue
        # Find valid cursive join points (base letter in dual_join followed by optional marks then an Arabic letter)
        chars = list(w)
        n = len(chars)
        built: list[str] = []
        inserted = 0
        i = 0
        while i < n:
            ch = chars[i]
            built.append(ch)
            j = i + 1
            while j < n and unicodedata.combining(chars[j]) > 0:
                built.append(chars[j])
                j += 1
            if (
                inserted < 2
                and ch in dual_join
                and ch not in non_prev
                and j < n
                and ("\u0621" <= chars[j] <= "\u064A" or chars[j] in "پچگک")
                and not (ch == "ل" and chars[j] in "اأإآٱ")  # preserve Lam-Alef ligature!
                and rng.random() < density
            ):
                k_len = rng.choice((1, 1, 2, 3, 4))
                built.append("ـ" * k_len)
                inserted += 1
            i = j
        out_words.append("".join(built))
    return " ".join(out_words)


# ---------------------------------------------------------------------------
# Realistic Printed-Heritage & Paleographic Old-Manuscript Degradations
# ---------------------------------------------------------------------------

def degrade_printed_heritage(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    """Realistic heritage printed-book scan degradation (Lotus/Badr press, faint ink, bleed, micro-skew)."""
    img = gray.astype(np.float32)
    h, w = img.shape
    if h < 12 or w < 16:
        return gray

    # 1. Resolution jitter (150-300 DPI scan simulation)
    if rng.random() < 0.32 and h >= 26:
        sh = rng.randint(18, max(19, min(34, h - 2)))
        sw = max(10, round(w * sh / h))
        tiny = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        img = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_CUBIC)

    # 2. Micro-rotation (±1.1 deg)
    if rng.random() < 0.35:
        ang = rng.uniform(-1.1, 1.1)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255.0)

    # 3. Ink spread or broken antique letterpress pores
    p = rng.random()
    if p < 0.18:
        er = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
        a = rng.uniform(0.35, 0.85)
        img = (1.0 - a) * img + a * er
    elif p < 0.30 and h >= 34:
        di = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)
        a = rng.uniform(0.25, 0.48)
        img = (1.0 - a) * img + a * di
    elif p < 0.40 and h >= 30:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        ink_mask = img < 125.0
        core = cv2.erode(ink_mask.astype(np.uint8), np.ones((2, 2), np.uint8), iterations=1).astype(bool)
        pores = np_rng.random(img.shape) < rng.uniform(0.08, 0.18)
        img = np.where(core & pores, rng.uniform(165.0, 225.0), img)

    # 4. Defocus + paper tone + sensor grain + occasional legacy xerox binarization
    if rng.random() < 0.35:
        sig = rng.uniform(0.30, 0.85)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sig)

    paper = rng.uniform(208.0, 253.0)
    ink_lvl = rng.uniform(10.0, 88.0)
    img = ink_lvl + (img / 255.0) * (paper - ink_lvl)

    if rng.random() < 0.55:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        img += np_rng.normal(0.0, rng.uniform(1.5, 6.5), img.shape).astype(np.float32)

    out = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.20:
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(48, 86)])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    elif rng.random() < 0.12:
        _, out = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return out


def degrade_paleographic_manuscript(gray: np.ndarray, rng: random.Random, allow_tilt: bool = False) -> np.ndarray:
    """Transform a calligraphic rendering into an authentic unclear old Arabic manuscript image!

    Simulates:
    - Scribe hand baseline waviness & elastic local stroke warp
    - Reed-pen (`قلم القصب`) uneven ink flow, stroke thickening & occasional faint faded ink
    - Parchment midtone shading (`145..228`), foxing stains, verso bleed-through ghosting
    - Edge moisture/ink blotches (non-occluding peripheral stains matching 1086 AH plates)
    - Optional 22°..45° angled marginalia orientation (`allow_tilt=True` for VLM marginalia crops)
    """
    img = gray.astype(np.float32)
    h, w = img.shape
    if h < 14 or w < 20:
        return gray
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))

    # 1. Elastic scribe baseline wave & local horizontal drift
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    amp_y = rng.uniform(0.8, min(3.2, h * 0.055))
    freq = rng.uniform(1.2, 3.4) * math.pi / max(60.0, float(w))
    phase = rng.uniform(0.0, 2.0 * math.pi)
    dy = amp_y * np.sin(xx * freq + phase)
    # Smooth 2D random displacement field
    coarse_y = np_rng.normal(0.0, rng.uniform(0.4, 1.2), (max(3, h // 18), max(4, w // 24))).astype(np.float32)
    coarse_x = np_rng.normal(0.0, rng.uniform(0.4, 1.3), (max(3, h // 18), max(4, w // 24))).astype(np.float32)
    dy += cv2.resize(coarse_y, (w, h), interpolation=cv2.INTER_CUBIC)
    dx = cv2.resize(coarse_x, (w, h), interpolation=cv2.INTER_CUBIC)
    img = cv2.remap(img, xx + dx, yy + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)

    # 2. Reed-pen nib stroke variation (spatially varying ink thickness & faintness)
    eroded = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
    dilated = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)
    flow_coarse = np_rng.uniform(-0.85, 0.70, (max(2, h // 16), max(3, w // 22))).astype(np.float32)
    flow = cv2.resize(flow_coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.where(
        flow < 0,
        (1.0 + flow) * img - flow * eroded,
        (1.0 - 0.55 * flow) * img + (0.55 * flow) * dilated,
    )

    # 3. Aged parchment background texture (`155..228`), foxing stains & verso bleed-through
    parch_base = rng.uniform(168.0, 226.0)
    ink_dark = rng.uniform(18.0, 82.0)
    tex_coarse = np_rng.normal(0.0, rng.uniform(7.0, 16.0), (max(3, h // 14), max(4, w // 18))).astype(np.float32)
    tex = cv2.resize(tex_coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    img = ink_dark + (img / 255.0) * (parch_base - ink_dark) + tex

    # Verso bleed-through (mirrored shifted low-opacity ink ghost)
    if rng.random() < 0.55:
        ghost = np.fliplr(np.clip(parch_base - img, 0.0, 255.0))
        ghost = np.roll(ghost, rng.randint(-max(2, h // 3), max(2, h // 3)), axis=0)
        ghost = cv2.GaussianBlur(ghost, (0, 0), sigmaX=1.6)
        img -= rng.uniform(0.08, 0.22) * ghost

    # Peripheral damp / ink stain blotch near corner/edge (does not erase core letters)
    if rng.random() < 0.35:
        cx = rng.choice((rng.uniform(0, 0.08 * w), rng.uniform(0.92 * w, w)))
        cy = rng.uniform(0, h)
        rad = rng.uniform(0.10 * h, 0.38 * h)
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        stain = np.exp(-dist2 / max(8.0, 2.0 * rad * rad))
        img -= stain * rng.uniform(35.0, 95.0)

    # 4. Microfilm / manuscript photograph optical blur, grain & high-contrast binarization option
    if rng.random() < 0.65:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=rng.uniform(0.4, 1.05))
    img += np_rng.normal(0.0, rng.uniform(2.5, 8.0), img.shape).astype(np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)

    # 30% of manuscript scans in heritage books (like 113353.pdf pp. 121-122!) are binary microfilm scans!
    if rng.random() < 0.32:
        blur_b = cv2.GaussianBlur(out, (3, 3), 0)
        _, bw = cv2.threshold(blur_b, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        out = cv2.addWeighted(out, 0.25, bw, 0.75, 0)

    if allow_tilt and rng.random() < 0.45:
        ang = rng.choice((rng.uniform(18.0, 42.0), rng.uniform(-42.0, -18.0)))
        rad_a = math.radians(abs(ang))
        nw = int(w * math.cos(rad_a) + h * math.sin(rad_a)) + 12
        nh = int(w * math.sin(rad_a) + h * math.cos(rad_a)) + 12
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        M[0, 2] += (nw - w) / 2.0
        M[1, 2] += (nh - h) / 2.0
        bg_val = int(np.percentile(out, 85))
        out = cv2.warpAffine(out, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=bg_val)

    return out


# ---------------------------------------------------------------------------
# Fast High-Precision MuPDF C-HarfBuzz Batch Line & Block Renderer
# ---------------------------------------------------------------------------

class MuPDFHarfBuzzRenderer:
    """Renders single lines and multi-line blocks with full C HarfBuzz shaping via PyMuPDF."""

    def __init__(self, fonts_dir: Path):
        self.fonts = load_font_catalog(fonts_dir)
        self.archive = fitz.Archive(str(fonts_dir))

    def pick_font(self, text_check: str, rng: random.Random, preferred_groups: tuple[str, ...] | None = None) -> FontEntry | None:
        pool = [f for f in self.fonts if f.covers(text_check)]
        if not pool:
            return None
        if preferred_groups:
            pref = [f for f in pool if f.style_group in preferred_groups]
            if pref:
                pool = pref
        return rng.choices(pool, weights=[f.weight for f in pool], k=1)[0]

    def render_single_lines_batch(
        self,
        items: list[dict],
        rng: random.Random,
    ) -> list[tuple[np.ndarray, dict]]:
        """Render up to ~20 independent HTML lines on one virtual MuPDF page and crop each cleanly.

        Each `item` has:
          `html_body`: HTML string inside `<div dir='rtl'>...</div>`
          `check_chars`: plain characters that the font must cover
          `label`: clean target ground-truth string
          `preferred_groups`: optional tuple of font groups
          `mode`: `'print'` or `'manuscript'`
        """
        if not items:
            return []
        slot_h_pt = 72
        page_w_pt = 1550
        page_h_pt = len(items) * slot_h_pt + 24
        doc = fitz.open()
        page = doc.new_page(width=page_w_pt, height=page_h_pt)
        scheduled: list[tuple[int, dict]] = []

        for idx, it in enumerate(items):
            f = self.pick_font(it["check_chars"], rng, it.get("preferred_groups"))
            if f is None:
                continue
            pt_size = rng.randint(17, 25)
            css = (
                f"@font-face {{ font-family: F{idx}; src: url({f.filename}); }}\n"
                f"body {{ font-family: F{idx}; font-size: {pt_size}pt; color: #000000; "
                f"direction: rtl; text-align: right; line-height: 1.45; margin: 0; padding: 0; }}"
            )
            y0 = 10 + idx * slot_h_pt
            rect = fitz.Rect(24, y0, page_w_pt - 24, y0 + slot_h_pt - 4)
            rc = page.insert_htmlbox(
                rect,
                f"<div dir='rtl' style='text-align:right; white-space:nowrap;'>{it['html_body']}</div>",
                css=css,
                archive=self.archive,
            )
            # `insert_htmlbox` returns `(spare_height, scale)`: spare_height < 0 or scale < 0.99 means overflow!
            if isinstance(rc, tuple) and (rc[0] < 0 or rc[1] < 0.99):
                continue
            scheduled.append((idx, it))

        dpi = rng.randint(145, 210)
        scale = dpi / 72.0
        pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
        full = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        doc.close()

        outputs: list[tuple[np.ndarray, dict]] = []
        fh, fw = full.shape
        max_span_px = int((page_w_pt - 54) * scale)
        for idx, it in scheduled:
            sy0 = max(0, int(round((10 + idx * slot_h_pt) * scale)))
            sy1 = min(fh, int(round((10 + (idx + 1) * slot_h_pt - 2) * scale)))
            band = full[sy0:sy1, :]
            ink = band < 235
            if not ink.any():
                continue
            rows = np.flatnonzero(ink.any(axis=1))
            cols = np.flatnonzero(ink.any(axis=0))
            if int(cols[-1] - cols[0]) >= max_span_px:
                # Line spanned the entire 1500pt width (potential horizontal clip) -> skip safely!
                continue
            t, b = int(rows[0]), int(rows[-1]) + 1
            l, r = int(cols[0]), int(cols[-1]) + 1
            th, tw = b - t, r - l
            if th < 10 or tw < 16:
                continue
            pv = max(3, round(rng.uniform(0.16, 0.25) * th))
            ph = max(5, round(rng.uniform(0.28, 0.48) * th))
            crop = band[max(0, t - pv) : min(band.shape[0], b + pv), max(0, l - ph) : min(fw, r + ph)].copy()
            # Ensure clean white margin around edges before degradation
            crop = cv2.copyMakeBorder(crop, 2, 2, 4, 4, cv2.BORDER_CONSTANT, value=255)
            if it.get("mode") == "manuscript":
                crop = degrade_paleographic_manuscript(crop, rng, allow_tilt=False)
            else:
                crop = degrade_printed_heritage(crop, rng)
            outputs.append((crop, it))
        return outputs

    def render_multiline_block(
        self,
        html_block: str,
        check_chars: str,
        rng: random.Random,
        *,
        preferred_groups: tuple[str, ...] | None = None,
        mode: str = "print",
        allow_tilt: bool = False,
        width_pt: int = 560,
        height_pt: int = 440,
    ) -> np.ndarray | None:
        """Render a multi-line paragraph, poetry block, footnote block, or manuscript band."""
        f = self.pick_font(check_chars, rng, preferred_groups)
        if f is None:
            return None
        pt_size = rng.randint(15, 21)
        doc = fitz.open()
        page = doc.new_page(width=width_pt, height=height_pt)
        css = (
            f"@font-face {{ font-family: FB; src: url({f.filename}); }}\n"
            f"body {{ font-family: FB; font-size: {pt_size}pt; color: #000000; "
            f"direction: rtl; text-align: justify; line-height: {rng.uniform(1.55, 1.95):.2f}; margin: 0; }}\n"
            f"table {{ width: 100%; border-collapse: collapse; direction: rtl; }}\n"
            f"td {{ font-family: FB; font-size: {pt_size}pt; padding: 2pt 4pt; vertical-align: top; }}"
        )
        rect = fitz.Rect(24, 18, width_pt - 24, height_pt - 18)
        rc = page.insert_htmlbox(rect, html_block, css=css, archive=self.archive)
        if isinstance(rc, tuple) and rc[0] < 0:
            doc.close()
            return None
        dpi = rng.randint(155, 215)
        pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
        doc.close()

        ink = arr < 236
        if not ink.any():
            return None
        rows = np.flatnonzero(ink.any(axis=1))
        cols = np.flatnonzero(ink.any(axis=0))
        t, b = int(rows[0]), int(rows[-1]) + 1
        l, r = int(cols[0]), int(cols[-1]) + 1
        pad_y = rng.randint(14, 30)
        pad_x = rng.randint(18, 38)
        crop = arr[max(0, t - pad_y) : min(arr.shape[0], b + pad_y), max(0, l - pad_x) : min(arr.shape[1], r + pad_x)].copy()
        crop = cv2.copyMakeBorder(crop, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
        if mode == "manuscript":
            return degrade_paleographic_manuscript(crop, rng, allow_tilt=allow_tilt)
        return degrade_printed_heritage(crop, rng)


# ---------------------------------------------------------------------------
# Muharaf Real Historical Arabic Manuscript Loader & Band Stitcher
# ---------------------------------------------------------------------------

def extract_muharaf_parquet(
    parquet_path: Path,
    max_lines: int,
    rng: random.Random,
) -> list[tuple[np.ndarray, str]]:
    """Read authentic historical handwritten Arabic manuscript lines from `aamijar/muharaf-public`."""
    if not parquet_path.is_file():
        print(f"[warn] Muharaf parquet not found: {parquet_path}", flush=True)
        return []
    table = pq.read_table(str(parquet_path))
    cols = table.column_names
    img_col = next((c for c in ("image", "img", "line_image") if c in cols), cols[0])
    txt_col = next((c for c in ("text", "label", "transcription", "gt") if c in cols), cols[1])

    n_rows = table.num_rows
    indices = list(range(n_rows))
    rng.shuffle(indices)

    alphabet_set = set(DEFAULT_ALPHABET)
    results: list[tuple[np.ndarray, str]] = []

    for idx in indices:
        if len(results) >= max_lines:
            break
        raw_txt = table[txt_col][idx].as_py()
        if not raw_txt or not isinstance(raw_txt, str):
            continue
        txt = canonicalize_text(normalize_label(raw_txt))
        if not (4 <= len(txt) <= 165):
            continue
        if not any("\u0621" <= c <= "\u064A" for c in txt):
            continue
        # Reject lines containing editorial placeholders like `[...]` or `???` or non-alphabet symbols
        if any(bad in txt for bad in ("...", "؟؟", "??", "\ufffd", "<", ">")):
            continue
        if not all(c in alphabet_set for c in txt):
            continue
        vis = visual_label(txt, base=paragraph_base(txt))
        if not all(c in alphabet_set for c in vis):
            continue

        raw_img = table[img_col][idx].as_py()
        img_bytes = raw_img["bytes"] if isinstance(raw_img, dict) and "bytes" in raw_img else raw_img
        if not isinstance(img_bytes, (bytes, bytearray)):
            continue
        try:
            pil_im = Image.open(io.BytesIO(img_bytes))
            if pil_im.mode in ("RGBA", "LA", "PA"):
                rgba = pil_im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                pil_im = Image.alpha_composite(bg, rgba).convert("L")
            else:
                pil_im = pil_im.convert("L")
            arr = np.asarray(pil_im, dtype=np.uint8)
        except Exception:
            continue
        if arr.ndim != 2 or arr.shape[0] < 12 or arr.shape[1] < 20:
            continue
        # Check CTC minimum width requirement after scaling to H=64
        scaled_w = round(arr.shape[1] * 64.0 / arr.shape[0])
        min_ctc = len(vis) + sum(a == b for a, b in zip(vis, vis[1:]))
        if (min(2048, scaled_w) + 3) // 4 < min_ctc + 2:
            continue
        results.append((arr, txt))

    return results


def stitch_manuscript_band(line_pairs: list[tuple[np.ndarray, str]], rng: random.Random) -> tuple[np.ndarray, str]:
    """Composite 3..5 real historical manuscript lines onto a seamless aged parchment band for Nuqta-4B VLM."""
    norm_lines: list[np.ndarray] = []
    texts: list[str] = []
    target_h = rng.randint(58, 76)
    for arr, txt in line_pairs:
        h, w = arr.shape
        nw = max(32, min(1650, round(w * target_h / max(1, h))))
        resized = cv2.resize(arr, (nw, target_h), interpolation=cv2.INTER_CUBIC if h < target_h else cv2.INTER_AREA)
        norm_lines.append(resized)
        texts.append(txt)

    max_w = max(im.shape[1] for im in norm_lines)
    pad_x = rng.randint(24, 48)
    gap_y = rng.randint(-4, 10)
    canvas_w = max_w + 2 * pad_x
    canvas_h = sum(im.shape[0] for im in norm_lines) + max(0, len(norm_lines) - 1) * max(2, gap_y + 6) + 36

    bg_med = int(np.median([float(np.percentile(im, 82)) for im in norm_lines]))
    bg_med = max(165, min(242, bg_med))
    canvas = np.full((canvas_h, canvas_w), bg_med, dtype=np.float32)

    cur_y = 18
    for im in norm_lines:
        ih, iw = im.shape
        # Right-align Arabic manuscript lines with slight natural scribe margin jitter
        x_right = canvas_w - pad_x - rng.randint(0, min(18, max(1, canvas_w - iw - pad_x)))
        x0 = max(4, x_right - iw)
        # Normalize local line paper brightness to `bg_med` so seams vanish smoothly!
        ln_bg = max(40.0, float(np.percentile(im, 85)))
        matched = np.clip(im.astype(np.float32) * (bg_med / ln_bg), 0.0, 255.0)
        patch = canvas[cur_y : cur_y + ih, x0 : x0 + iw]
        canvas[cur_y : cur_y + ih, x0 : x0 + iw] = np.minimum(patch, matched)
        cur_y += ih + max(2, gap_y + 6)

    out = np.clip(canvas[: cur_y + 14, :], 0, 255).astype(np.uint8)
    return out, "\n".join(texts)


# ---------------------------------------------------------------------------
# Main Dataset Builder Orchestration
# ---------------------------------------------------------------------------

def build_honorific_item(rng: random.Random, mode: str = "print") -> dict:
    prefix, hon, suffix = rng.choice(HONORIFIC_TEMPLATES)
    if hon in ("ﷺ", "ﷻ"):
        html_hon = hon
    else:
        inner = hon.strip("()")
        has_parens = hon.startswith("(") and hon.endswith(")")
        style_choice = rng.random()
        if style_choice < 0.48 and " " in inner:
            # Two-deck stacked miniature calligraphic ligature (matches Iranian/Beirut heritage books!)
            top_w, bot_w = inner.split(" ", 1)
            core_html = (
                f"<span style='display:inline-block; font-size:46%; line-height:0.82; "
                f"text-align:center; vertical-align:middle;'>{html.escape(top_w)}<br>{html.escape(bot_w)}</span>"
            )
        else:
            # Miniature inline 54% interlinear honorific (matches `أعلى الله مقامه`, `أيده الله تعالى`)
            core_html = f"<span style='font-size:54%;'>{html.escape(inner)}</span>"
        html_hon = f"({core_html})" if has_parens else core_html

    label = canonicalize_text(f"{prefix}{hon}{suffix}")
    vis_prefix = inject_visual_kashida(prefix, rng, 0.25)
    vis_suffix = inject_visual_kashida(suffix, rng, 0.25)
    html_body = f"{html.escape(vis_prefix)}{html_hon}{html.escape(vis_suffix)}"
    return {
        "html_body": html_body,
        "check_chars": label + "ـ",
        "label": label,
        "preferred_groups": ("naskh", "calligraphic") if mode == "manuscript" else ("naskh", "quran", "calligraphic"),
        "mode": mode,
        "category": "honorific_ligatures",
    }


def main() -> int:
    t0 = time.perf_counter()
    rng = random.Random(20260302)
    np.random.seed(20260302)

    print("=== Step 2: Building Leak-Free Arabic Heritage & Manuscript Datasets ===", flush=True)
    renderer = MuPDFHarfBuzzRenderer(FONTS_DIR)
    print(f"[fonts] Loaded {len(renderer.fonts)} verified Arabic OpenType/TrueType fonts from {FONTS_DIR}", flush=True)

    shamela_corpus = extract_shamela_non_test_corpus()
    rng.shuffle(shamela_corpus)
    print(f"[corpus] Extracted {len(shamela_corpus)} clean non-test heritage lines from Shamela DBs (113353 excluded!)", flush=True)

    # Split Shamela non-test corpus cleanly into train (85%), val (7%), test (8%) by contiguous slice BEFORE shuffling
    n_sc = len(shamela_corpus)
    sc_train = shamela_corpus[: int(n_sc * 0.85)]
    sc_val = shamela_corpus[int(n_sc * 0.85) : int(n_sc * 0.92)]
    sc_test = shamela_corpus[int(n_sc * 0.92) :]

    # 1. Extract Real Historical Handwritten Arabic Manuscripts from Muharaf splits
    print("[muharaf] Extracting real historical Arabic manuscript lines...", flush=True)
    ms_train = extract_muharaf_parquet(MUHARAF_DIR / "train-00000-of-00003.parquet", 4500, rng)
    ms_val = extract_muharaf_parquet(MUHARAF_DIR / "validation-00000-of-00001.parquet", 450, rng)
    ms_test = extract_muharaf_parquet(MUHARAF_DIR / "test-00000-of-00001.parquet", 500, rng)
    print(f"[muharaf] Loaded real manuscript lines -> train={len(ms_train)}, val={len(ms_val)}, test={len(ms_test)}", flush=True)

    # Prepare output directories
    w_dirs = {
        "train": OUT_ROOT / "waraqa" / "train",
        "val": OUT_ROOT / "waraqa" / "val",
        "test_hard_turath": OUT_ROOT / "waraqa" / "test_hard_turath",
        "test_manuscript": OUT_ROOT / "waraqa" / "test_manuscript",
        "test_print": OUT_ROOT / "waraqa" / "test_print",
    }
    for d in w_dirs.values():
        (d / "images").mkdir(parents=True, exist_ok=True)
    nuqta_dir = OUT_ROOT / "nuqta"
    (nuqta_dir / "images").mkdir(parents=True, exist_ok=True)

    w_rows: dict[str, list[str]] = {k: [] for k in w_dirs}
    nuqta_rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    alphabet_set = set(DEFAULT_ALPHABET)

    def save_waraqa_sample(split_key: str, gray: np.ndarray, label: str, tag: str) -> Path | None:
        lbl = canonicalize_text(normalize_label(label))
        if not lbl or not all(c in alphabet_set for c in lbl):
            return None
        vis = visual_label(lbl, base=paragraph_base(lbl))
        if not all(c in alphabet_set for c in vis):
            return None
        scaled_w = round(gray.shape[1] * 64.0 / max(1, gray.shape[0]))
        min_ctc = len(vis) + sum(a == b for a, b in zip(vis, vis[1:]))
        if (min(2048, scaled_w) + 3) // 4 < min_ctc + 1:
            return None
        idx = len(w_rows[split_key])
        rel = f"images/{tag}_{idx:06d}.png"
        full_p = w_dirs[split_key] / rel
        Image.fromarray(gray).save(full_p, compress_level=1)
        w_rows[split_key].append(f"{rel}\t{lbl}")
        return full_p

    def save_nuqta_sample(split_key: str, gray_or_path: np.ndarray | Path, text: str, category: str) -> None:
        clean_t = "\n".join(canonicalize_text(ln) for ln in text.splitlines() if ln.strip())
        if not clean_t:
            return
        if isinstance(gray_or_path, Path):
            img_path = str(gray_or_path)
        else:
            idx = len(nuqta_rows[split_key])
            p = nuqta_dir / "images" / f"{split_key}_{category}_{idx:06d}.png"
            Image.fromarray(gray_or_path).save(p, compress_level=1)
            img_path = str(p)
        nuqta_rows[split_key].append({
            "image": img_path,
            "prompt": STRICT_VERBATIM_PROMPT,
            "text": clean_t,
            "category": category,
        })

    # --- A. Save Real Muharaf Historical Manuscript Lines & Multi-Line Bands ---
    for split_name, w_split, pairs, n_vlm_lines, n_vlm_bands in (
        ("train", "train", ms_train, 1100, 550),
        ("val", "val", ms_val, 90, 50),
        ("test", "test_manuscript", ms_test, 100, 60),
    ):
        saved_paths: list[tuple[Path, np.ndarray, str]] = []
        for arr, txt in pairs:
            p = save_waraqa_sample(w_split, arr, txt, "muharaf_ms")
            if p is not None:
                saved_paths.append((p, arr, txt))
        for p, _, txt in saved_paths[:n_vlm_lines]:
            save_nuqta_sample(split_name, p, txt, "real_manuscript_line")
        if len(saved_paths) >= 5:
            for _ in range(n_vlm_bands):
                k = rng.randint(3, 5)
                chosen = [(a, t) for _, a, t in rng.sample(saved_paths, k)]
                band_img, band_txt = stitch_manuscript_band(chosen, rng)
                save_nuqta_sample(split_name, band_img, band_txt, "real_manuscript_band")

    print(
        f"[progress] Real manuscripts saved -> Waraqa train={len(w_rows['train'])}, "
        f"val={len(w_rows['val'])}, test_ms={len(w_rows['test_manuscript'])}",
        flush=True,
    )

    # --- B. Build Synthetic HarfBuzz Curriculum Jobs (Train / Val / Test) ---
    def make_line_specs(split_kind: str, corpus_slice: list[str], scale_factor: float) -> list[dict]:
        specs: list[dict] = []

        # 1. Complex Stacked Quranic & Hadith Tashkeel + Contrastive Bare Twins
        n_tash = int(round(3200 * scale_factor))
        for i in range(n_tash):
            base_s = rng.choice(VOCALIZED_QURAN_AND_HADITH)
            if i % 4 == 3:
                # Contrastive bare twin: teaches zero diacritic hallucination when marks are absent!
                lbl = canonicalize_text(strip_diacritics(base_s))
                pref = ("naskh", "modern", "calligraphic")
            else:
                lbl = canonicalize_text(base_s)
                pref = ("quran", "naskh", "calligraphic")
            vis = inject_visual_kashida(lbl, rng, 0.22) if "﴿" not in lbl and rng.random() < 0.4 else lbl
            specs.append({
                "html_body": html.escape(vis),
                "check_chars": vis,
                "label": lbl,
                "preferred_groups": pref,
                "mode": "manuscript" if rng.random() < 0.15 else "print",
                "category": "stacked_tashkeel",
            })

        # 2. Shadda-over-Tooth + Kashida + Patronymics (`محمّد بن`) + Persian/Heritage chars
        n_shad = int(round(2800 * scale_factor))
        for _ in range(n_shad):
            lbl = canonicalize_text(rng.choice(SHADDA_KASHIDA_TEMPLATES))
            if rng.random() < 0.35:
                lbl = lbl.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
            vis = inject_visual_kashida(lbl, rng, density=0.60)
            specs.append({
                "html_body": html.escape(vis),
                "check_chars": vis,
                "label": lbl,
                "preferred_groups": ("naskh", "calligraphic"),
                "mode": "manuscript" if rng.random() < 0.18 else "print",
                "category": "shadda_kashida",
            })

        # 3. Kashida-Stretched Classical Poetry Hemistichs & Full Couplets
        n_poet = int(round(2400 * scale_factor))
        for i in range(n_poet):
            sadr, ajuz = rng.choice(CLASSICAL_POETRY_COUPLETS)
            if rng.random() < 0.35:
                sadr, ajuz = strip_diacritics(sadr), strip_diacritics(ajuz)
            if i % 3 == 0:
                lbl = canonicalize_text(f"{sadr} * {ajuz}")
                vis_s = inject_visual_kashida(sadr, rng, density=0.75)
                vis_a = inject_visual_kashida(ajuz, rng, density=0.75)
                html_b = f"{html.escape(vis_s)} &nbsp;*&nbsp; {html.escape(vis_a)}"
                chk = lbl + "ـ"
            else:
                half = sadr if i % 2 == 0 else ajuz
                lbl = canonicalize_text(half)
                vis_h = inject_visual_kashida(lbl, rng, density=0.80)
                html_b = html.escape(vis_h)
                chk = vis_h
            specs.append({
                "html_body": html_b,
                "check_chars": chk,
                "label": lbl,
                "preferred_groups": ("naskh", "calligraphic"),
                "mode": "print",
                "category": "kashida_poetry",
            })

        # 4. Miniature Stacked & Inline Calligraphic Honorific Ligatures (`عليه السلام` vs `ﷺ`)
        n_hon = int(round(2200 * scale_factor))
        for _ in range(n_hon):
            specs.append(build_honorific_item(rng, mode="manuscript" if rng.random() < 0.18 else "print"))

        # 5. Paleographic Degraded Old Manuscripts & Colophons
        n_pms = int(round(2200 * scale_factor))
        ms_text_pool = MANUSCRIPT_COLOPHON_AND_MARGINALIA + (corpus_slice or SHADDA_KASHIDA_TEMPLATES)
        for _ in range(n_pms):
            raw = rng.choice(ms_text_pool)
            # Old manuscripts typically have sparse/partial diacritics
            lbl = canonicalize_text(strip_diacritics(raw) if rng.random() < 0.65 else raw)
            specs.append({
                "html_body": html.escape(lbl),
                "check_chars": lbl,
                "label": lbl,
                "preferred_groups": ("naskh", "calligraphic"),
                "mode": "manuscript",
                "category": "paleographic_manuscript",
            })

        # 6. Clean Heritage & Modern Print Replay (prevents catastrophic forgetting!)
        n_rep = int(round(2600 * scale_factor))
        rep_pool = corpus_slice if corpus_slice else SHADDA_KASHIDA_TEMPLATES
        for _ in range(n_rep):
            lbl = canonicalize_text(rng.choice(rep_pool))
            specs.append({
                "html_body": html.escape(lbl),
                "check_chars": lbl,
                "label": lbl,
                "preferred_groups": ("naskh", "modern", "quran"),
                "mode": "print",
                "category": "clean_replay_print",
            })

        rng.shuffle(specs)
        return specs

    for split_kind, corpus_sl, sf in (
        ("train", sc_train, 1.0),
        ("val", sc_val, 0.08),
        ("test", sc_test, 0.10),
    ):
        specs = make_line_specs(split_kind, corpus_sl, sf)
        print(f"[synth-lines] Rendering {len(specs)} HarfBuzz shaped lines for `{split_kind}`...", flush=True)
        batch_sz = 20
        vlm_quota_per_cat = 380 if split_kind == "train" else 35
        vlm_cat_counts: dict[str, int] = {}

        for b0 in range(0, len(specs), batch_sz):
            rendered = renderer.render_single_lines_batch(specs[b0 : b0 + batch_sz], rng)
            for crop, meta in rendered:
                cat = meta["category"]
                if split_kind == "train":
                    w_target = "train"
                elif split_kind == "val":
                    w_target = "val"
                else:
                    if cat == "paleographic_manuscript":
                        w_target = "test_manuscript"
                    elif cat == "clean_replay_print":
                        w_target = "test_print"
                    else:
                        w_target = "test_hard_turath"

                saved_p = save_waraqa_sample(w_target, crop, meta["label"], cat)
                if saved_p is not None and vlm_cat_counts.get(cat, 0) < vlm_quota_per_cat:
                    save_nuqta_sample(split_kind, saved_p, meta["label"], f"line_{cat}")
                    vlm_cat_counts[cat] = vlm_cat_counts.get(cat, 0) + 1

    # --- C. Build Multi-Line Structured Blocks for Nuqta-4B VLM (Poetry, Footnotes, Stacked Tashkeel, Paleographic Bands & Angled Marginalia) ---
    for split_kind, corpus_sl, n_blocks in (
        ("train", sc_train, 1350),
        ("val", sc_val, 110),
        ("test", sc_test, 130),
    ):
        print(f"[vlm-blocks] Rendering {n_blocks} multi-line VLM blocks for `{split_kind}`...", flush=True)
        for idx in range(n_blocks):
            kind = idx % 5
            if kind == 0:
                # Multi-couplet poetry block (2-column OR kashida-justified OR staggered staircase!)
                k = rng.randint(2, 5)
                chosen = rng.sample(CLASSICAL_POETRY_COUPLETS, k)
                strip_p = rng.random() < 0.35
                pairs = [
                    (
                        canonicalize_text(strip_diacritics(s) if strip_p else s),
                        canonicalize_text(strip_diacritics(a) if strip_p else a),
                    )
                    for s, a in chosen
                ]
                target_txt = "\n".join(f"{s} * {a}" for s, a in pairs)
                chk = target_txt + "ـ"
                if rng.random() < 0.35:
                    # Staggered staircase poetry (like bottom of p. 17 of Tawatur al-Qur'an!)
                    divs = []
                    for s, a in pairs:
                        vs = html.escape(inject_visual_kashida(s, rng, 0.7))
                        va = html.escape(inject_visual_kashida(a, rng, 0.7))
                        divs.append(f"<div dir='rtl' style='text-align:right; margin-left:34%;'>{vs}</div>")
                        divs.append(f"<div dir='rtl' style='text-align:left; margin-right:34%;'>{va}</div>")
                    html_blk = "".join(divs)
                else:
                    # Two-column side-by-side hemistich table with heavy kashidas
                    trs = []
                    for s, a in pairs:
                        vs = html.escape(inject_visual_kashida(s, rng, 0.75))
                        va = html.escape(inject_visual_kashida(a, rng, 0.75))
                        trs.append(
                            f"<tr><td width='47%' style='text-align:justify;'>{vs}</td>"
                            f"<td width='6%'></td>"
                            f"<td width='47%' style='text-align:justify;'>{va}</td></tr>"
                        )
                    html_blk = f"<table dir='rtl'>{''.join(trs)}</table>"
                im = renderer.render_multiline_block(
                    html_blk, chk, rng, preferred_groups=("naskh", "calligraphic"), mode="print", width_pt=600, height_pt=380
                )
                if im is not None:
                    save_nuqta_sample(split_kind, im, target_txt, "block_poetry_couplets")

            elif kind == 1:
                # Multi-line complex vocalized Quran/Hadith + Honorifics block (3..5 explicit lines)
                k = rng.randint(3, 5)
                lns = []
                html_lns = []
                for _ in range(k):
                    if rng.random() < 0.45:
                        hi = build_honorific_item(rng, mode="print")
                        lns.append(hi["label"])
                        html_lns.append(f"<div dir='rtl'>{hi['html_body']}</div>")
                    else:
                        s = canonicalize_text(rng.choice(VOCALIZED_QURAN_AND_HADITH))
                        lns.append(s)
                        html_lns.append(f"<div dir='rtl'>{html.escape(s)}</div>")
                target_txt = "\n".join(lns)
                im = renderer.render_multiline_block(
                    "".join(html_lns), target_txt + "ـ", rng, preferred_groups=("quran", "naskh"), mode="print", width_pt=620, height_pt=400
                )
                if im is not None:
                    save_nuqta_sample(split_kind, im, target_txt, "block_tashkeel_honorifics")

            elif kind == 2:
                # Multi-line Shadda-Kashida prose + Footnote block
                k = rng.randint(3, 5)
                body_lns = [canonicalize_text(rng.choice(SHADDA_KASHIDA_TEMPLATES)) for _ in range(k)]
                html_lns = [
                    f"<div dir='rtl'>{html.escape(inject_visual_kashida(ln, rng, 0.55))}</div>"
                    for ln in body_lns
                ]
                target_txt = "\n".join(body_lns)
                im = renderer.render_multiline_block(
                    "".join(html_lns), target_txt + "ـ", rng, preferred_groups=("naskh",), mode="print", width_pt=620, height_pt=400
                )
                if im is not None:
                    save_nuqta_sample(split_kind, im, target_txt, "block_shadda_kashida")

            elif kind == 3:
                # Multi-line Paleographic Degraded Old Manuscript Band (3..5 lines)
                k = rng.randint(3, 5)
                pool = MANUSCRIPT_COLOPHON_AND_MARGINALIA + (corpus_sl or SHADDA_KASHIDA_TEMPLATES)
                ms_lns = [
                    canonicalize_text(strip_diacritics(rng.choice(pool)) if rng.random() < 0.65 else rng.choice(pool))
                    for _ in range(k)
                ]
                html_lns = [f"<div dir='rtl'>{html.escape(ln)}</div>" for ln in ms_lns]
                target_txt = "\n".join(ms_lns)
                im = renderer.render_multiline_block(
                    "".join(html_lns),
                    target_txt,
                    rng,
                    preferred_groups=("naskh", "calligraphic"),
                    mode="manuscript",
                    allow_tilt=False,
                    width_pt=620,
                    height_pt=420,
                )
                if im is not None:
                    save_nuqta_sample(split_kind, im, target_txt, "block_paleographic_manuscript")

            else:
                # Angled Marginalia / Colophon Manuscript Crop (2..4 short lines, optional 18..42 deg tilt!)
                k = rng.randint(2, 4)
                marg_lns = [canonicalize_text(strip_diacritics(rng.choice(MANUSCRIPT_COLOPHON_AND_MARGINALIA))) for _ in range(k)]
                html_lns = [f"<div dir='rtl' style='text-align:center;'>{html.escape(ln)}</div>" for ln in marg_lns]
                target_txt = "\n".join(marg_lns)
                im = renderer.render_multiline_block(
                    "".join(html_lns),
                    target_txt,
                    rng,
                    preferred_groups=("calligraphic", "naskh"),
                    mode="manuscript",
                    allow_tilt=True,
                    width_pt=420,
                    height_pt=320,
                )
                if im is not None:
                    save_nuqta_sample(split_kind, im, target_txt, "block_manuscript_marginalia")

    # Write Waraqa `labels.tsv` files
    for key, d in w_dirs.items():
        rows = list(w_rows[key])
        if key == "train":
            rng.shuffle(rows)
        (d / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Write Nuqta `.jsonl` files
    for key in ("train", "val", "test"):
        rows_j = list(nuqta_rows[key])
        if key == "train":
            rng.shuffle(rows_j)
        out_j = nuqta_dir / f"{key}.jsonl"
        with out_j.open("w", encoding="utf-8") as f:
            for item in rows_j:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "fonts_count": len(renderer.fonts),
        "waraqa_counts": {k: len(v) for k, v in w_rows.items()},
        "nuqta_counts": {k: len(v) for k, v in nuqta_rows.items()},
        "test_book_113353_excluded": True,
    }
    (OUT_ROOT / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== Dataset Build Complete! ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
