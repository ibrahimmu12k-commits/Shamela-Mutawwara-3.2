"""Compare exact edit counts on identical references before replacing OCR weights."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from rapidfuzz.distance import Levenshtein

WARAQA_SPLITS = ("val", "test_hard_turath", "test_manuscript", "test_print", "test_patsocr")


def require_dataset(name: str, counts: dict[str, int]) -> None:
    summary = Path(__file__).with_name("dataset_summary.json")
    expected = json.loads(summary.read_text(encoding="utf-8-sig"))[name]
    if counts != expected:
        raise ValueError(f"{name}: expected cleaned splits {expected}, got {counts}")


def read_labels(root: Path) -> dict[str, list[tuple[Path, str]]]:
    splits = {}
    for name in ("train", *WARAQA_SPLITS):
        folder = root / name
        rows = []
        for line in (folder / "labels.tsv").read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            image, text = line.split("\t", 1)
            if not text.strip() or not (folder / image).is_file():
                raise ValueError(f"Missing image or label in {name}: {image}")
            rows.append((folder / image, text))
        splits[name] = rows
    require_dataset("waraqa", {k: len(v) for k, v in splits.items()})
    return splits


def benchmark_onnx(reader, splits: dict, *, detailed=False) -> dict:
    if detailed:
        from waraqa.alphabet import base_text, strip_diacritics
        from train_waraqa import extract_diacritic_sequence
        import unicodedata
    result = {}
    for name in WARAQA_SPLITS:
        rows = splits[name]
        errors = chars = 0
        exact = base = base_n = plain = plain_n = marks = marks_n = 0
        for image, truth in rows:
            pred = reader.read(image)
            errors += Levenshtein.distance(pred, truth)
            chars += len(truth)
            if detailed:
                exact += pred == truth
                base += Levenshtein.distance(base_text(truth), base_text(pred))
                base_n += max(1, len(base_text(truth)))
                plain += Levenshtein.distance(strip_diacritics(truth), strip_diacritics(pred))
                plain_n += max(1, len(strip_diacritics(truth)))
                if sum(bool(unicodedata.combining(c)) for c in truth) >= 3:
                    a, b = (extract_diacritic_sequence(t).split("|") for t in (truth, pred))
                    marks += Levenshtein.distance(a, b if b != [""] else [])
                    marks_n += len(a)
        result[name] = {
            "samples": len(rows), "errors": errors, "characters": chars,
            "cer_strict_pct": 100 * errors / chars,
        }
        if detailed:
            result[name].update(exact_line_acc_pct=100 * exact / len(rows),
                                cer_base_pct=100 * base / base_n,
                                cer_no_tashkeel_pct=100 * plain / plain_n,
                                der_pct=100 * marks / marks_n if marks_n else None)
            print(f"[onnx] {name} {len(rows)} rows, {errors} errors", flush=True)
    return result


def improves(before: dict, after: dict, names: tuple[str, ...]) -> bool:
    """Require a strict gain somewhere and no regression on any complete split."""
    gain = False
    for name in names:
        a, b = before[name], after[name]
        for field in ("samples", "characters"):
            if a[field] <= 0 or a[field] != b[field]:
                raise ValueError(f"{name}: missing or incomparable {field}")
        if not 0 <= b["errors"] <= a["errors"]:
            return False
        gain |= b["errors"] < a["errors"]
    return gain


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_copy(source: Path, destination: Path) -> None:
    """Stage on the destination volume. Interrupted copies leave the current file intact."""
    if not source.stat().st_size:
        raise ValueError(f"Empty model: {source}")
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".tmp-ocr-", delete=False) as f:
        staged = Path(f.name)
    try:
        shutil.copyfile(source, staged)
        if fingerprint(staged) != fingerprint(source):
            raise OSError(f"Verification failed for {staged}")
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def completion(status: int, body: bytes) -> tuple[str, bool]:
    """Do not silently score transport or server failures as OCR mistakes."""
    if status != 200:
        raise RuntimeError(f"llama-server returned HTTP {status}")
    result = json.loads(body)
    choices = result.get("choices")
    if result.get("error") or not choices:
        raise ValueError("Missing llama-server completion")
    choice = choices[0]
    content = choice["message"]["content"]
    reason = choice.get("finish_reason")
    if not isinstance(content, str) or reason not in ("stop", "length"):
        raise ValueError("Invalid llama-server completion")
    return content.strip(), reason == "length"


def nuqta_improves(before: dict, after: dict) -> bool:
    return (improves({"test": before}, {"test": after}, ("test",))
            and after["length_loops"] <= before["length_loops"])
