"""Read-only integration check on the 126-page scan shipped with Shamela 3.2.

Run from the project root with the OCR Python runtime. Does not require Nuqta.
"""
import os
import sys
from pathlib import Path

import cv2
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "ext_runtime" / "ocr_core"))
os.environ["SHAMELA_DISABLE_DML"] = "1"

import manuscript_reader as mr
import preprocess_heritage as ph
import turath


def main():
    cv2.setNumThreads(1)
    pdf = next((ROOT / "pdf").rglob("113353.pdf"))
    if mr._get_layout_detector() is None:
        raise RuntimeError("layout.onnx missing or invalid. Check Git LFS.")
    found = {}
    with pymupdf.open(pdf) as doc:
        if len(doc) != 126:
            raise ValueError("Expected 126 pages")
        for n, page in enumerate(doc, 1):
            pix = page.get_pixmap(dpi=500, colorspace=pymupdf.csGRAY)
            image = Image.frombytes("L", (pix.width, pix.height), pix.samples_mv)
            prep = ph.preprocess_page_image(image, dpi=500, mode="vlm_max",
                                            enable_deskew=True, enable_illumination_norm=True)
            if prep.is_blank:
                print(n, "blank", flush=True)
                continue
            raw = prep.raw_gray if prep.raw_gray is not None else prep.gray
            probe = mr.is_manuscript_for_reading(
                pdf_path=pdf, page_no=n, raw_gray=raw, norm_gray=prep.gray,
                pdf_images_count=len(page.get_images()), layer_text=page.get_text(),
            )
            print(n, probe["detector_verdict"]["reason"], flush=True)
            if not probe["is_handwritten_manuscript"]:
                continue
            reader = turath.model()
            _, (x, y, u, v), _ = mr._separate_printed_margins_and_folio_box(raw, prep.gray, reader)
            folio = mr.enhance_manuscript_folio(prep.gray[y:v, x:u])
            body, notes = mr._extract_marginalia_regions(folio, reader)
            cuts = mr.compute_manuscript_band_cuts(body, reader, target_lines_per_band=4)
            if not cuts or cuts[0][0] != 0 or cuts[-1][1] != body.shape[0]:
                raise AssertionError(f"Incomplete folio on page {n}")
            if any(a[1] < b[0] for a, b in zip(cuts, cuts[1:])):
                raise AssertionError(f"Gap in manuscript bands on page {n}")
            found[n] = len(notes)
            print(f"page {n}: {len(cuts)} bands, {len(notes)} notes", flush=True)
    if found != {121: 1, 122: 0}:
        raise AssertionError(f"Unexpected manuscript routing or marginalia counts: {found}")


if __name__ == "__main__":
    main()
