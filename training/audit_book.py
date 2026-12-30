"""Run the isolated Shamela worker and audit complete scans against an unmodified UTF-8 reference."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import re
import unicodedata
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "ext_runtime"
WORKER = [str(RUNTIME / "python" / "python.exe"), "src/shamela_ocr_worker.py"]
RUN_DIR = Path(r"D:\shamela-3.2-training\runs\book_3.2")


def scores(reference, predicted):
    """Raw edit counts, whitespace-token WER and conservative Arabic diagnostics."""
    def plain(text):
        return re.sub(r"[\u064b-\u0652\u0670]", "", unicodedata.normalize("NFC", text))

    def base(text):
        return " ".join(plain(text).replace("ـ", "").split())

    def rate(a, b):
        return 100 * Levenshtein.distance(a, b) / len(a) if a else None

    counts = Counter(op.tag for op in Levenshtein.editops(reference, predicted))
    edits = sum(counts.values())
    if edits != Levenshtein.distance(reference, predicted):
        raise ValueError("Edit accounting mismatch")
    return {
        "edits": edits, "raw_cer_pct": 100 * edits / len(reference),
        "insertions": counts["insert"], "deletions": counts["delete"],
        "substitutions": counts["replace"],
        "cer_base_pct": rate(base(reference), base(predicted)),
        "cer_no_tashkeel_pct": rate(plain(reference), plain(predicted)),
        "wer_pct": rate(reference.split(), predicted.split()),
        # No aligned per-letter reference for handwritten and unvocalized passages.
        "der_pct": None,
    }


def audit(data: dict, reference: str, expected: int) -> dict:
    pages = data["pages"]
    if data["total_pages"] != expected or set(pages) != {str(i) for i in range(1, expected + 1)}:
        raise ValueError("Incomplete page coverage or wrong scan")
    if data["mode"] != "vlm_max" or data["skip_manuscripts"]:
        raise ValueError("Expected vlm_max with manuscript reading enabled")
    if not reference.strip():
        raise ValueError("Empty reference")
    blank, fallback, review, lines = [], [], [], []
    outside_vulkan, manuscripts = [], []
    for n in range(1, expected + 1):
        record = pages[str(n)]
        tier = record["engine_tier"]
        text = record["text"]
        if record["page"] != n or tier in ("error", "skipped_manuscript"):
            raise ValueError(f"Missing or invalid page {n}")
        if tier == "blank":
            if text.strip():
                raise ValueError(f"Nonempty text marked blank on page {n}")
            blank.append(n)
        elif not text.strip():
            raise ValueError(f"Empty OCR result on page {n}")
        elif tier not in ("nuqta_vlm", "hybrid_vlm") or "4b" not in str(record.get("model")).lower():
            fallback.append(n)
        if tier in ("nuqta_vlm", "hybrid_vlm") and "vulkan" not in str(record.get("provider")).lower():
            outside_vulkan.append(n)
        if str(record.get("vlm_pass")).startswith("manuscript_bands_"):
            manuscripts.append(n)
        if record.get("review_queue") or record.get("flags"):
            review.append(n)
        lines.append(text)
    # Raw, whole-file CER includes headers, notes, line breaks and pages
    # absent from the reference. No normalization or edits to the source.
    predicted = "\n".join(lines)
    if not predicted.strip():
        raise ValueError("All pages are empty")
    tiers = Counter(row["engine_tier"] for row in pages.values())
    return {
        "pages": expected, "blank": blank, "outside_nuqta_4b": fallback,
        "vlm_without_verified_vulkan": outside_vulkan, "manuscript_pages": manuscripts,
        "flagged_pages": review, "reference_characters": len(reference),
        "ocr_characters": len(predicted), "engine_counts": dict(tiers),
        "review_pages": sorted(set(review + fallback + outside_vulkan)),
        "nonblank": expected - len(blank), **scores(reference, predicted),
    }


def check_profile(report: dict) -> None:
    engines = report["engines"]
    profile = report["selected_vlm_profile"]
    if not (report["ok"] and engines["waraqa_ready"] and engines["nuqta_4b_gguf_ready"]
            and engines["vlm_live_health"] and "4b" in str(profile["model_name"]).lower()
            and "vulkan" in str(profile["backend"]).lower()):
        raise RuntimeError("Waraqa or live Nuqta-4B Vulkan check failed")


def read_reference(path: Path) -> str:
    with path.open("rb") as stream:
        prefix = stream.read(2)
    encoding = "utf-16" if prefix in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    text = path.read_text(encoding=encoding)
    if not text.strip() or "\x00" in text:
        raise ValueError("Empty or incorrectly encoded reference text")
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path.home() / "OneDrive" / "Documents" /
                        "Skydive" / "تواتر القرآن.txt")
    parser.add_argument("--scan128", type=Path)
    args = parser.parse_args()
    reference = read_reference(args.reference)
    scans = [(126, next((ROOT / "pdf").rglob("113353.pdf")))]
    scan128 = args.scan128
    if scan128 is None:
        uploads = Path.home() / ".gemini" / "antigravity" / "brain"
        matches = list(uploads.glob("*/.user_uploaded/media_1798545472393_0d2cab00.pdf"))
        if len(matches) == 1:
            scan128 = matches[0]
    if scan128:
        scans.append((128, scan128.resolve(strict=True)))
    else:
        print("128-page scan not located. Auditing only the 126-page scan.", flush=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(WORKER + ["--command", "self-check", "--deep-vlm", "--mode", "vlm_max"],
                          cwd=RUNTIME, capture_output=True, encoding="utf-8", errors="replace")
    (RUN_DIR / "self-check.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    proc.check_returncode()
    reports = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    check_profile(next(item for item in reports if item.get("event") == "self_check"))
    incomplete = []
    for count, path in scans:
        result = RUN_DIR / f"pages-{count}.json"
        started = time.perf_counter()
        proc = subprocess.run(WORKER + ["--command", "extract-pages", "--pdf", str(path), "--pages", "all",
                                 "--mode", "vlm_max", "--skip-manuscripts", "false",
                                 "--out-json", str(result)], cwd=RUNTIME)
        elapsed = time.perf_counter() - started
        proc.check_returncode()
        data = json.loads(result.read_text(encoding="utf-8"))
        if Path(data["pdf"]).resolve() != path.resolve():
            raise ValueError("Unexpected scan in output")
        report = audit(data, reference, count)
        report.update(elapsed_seconds=elapsed, seconds_per_page=elapsed/count)
        summary = json.dumps(report, ensure_ascii=False, indent=2)
        (RUN_DIR / f"audit-{count}.json").write_text(summary, encoding="utf-8")
        print(summary, flush=True)
        if report["outside_nuqta_4b"] or report["vlm_without_verified_vulkan"]:
            incomplete.append(count)
    if incomplete:
        raise RuntimeError(f"Review the saved reports. Some nonblank pages did not use verified "
                           f"Nuqta-4B on Vulkan in scans {incomplete}")


if __name__ == "__main__":
    main()
