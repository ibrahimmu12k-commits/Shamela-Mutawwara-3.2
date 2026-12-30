# -*- coding: utf-8 -*-
"""Enrich datasets with 4,000+ unique real classical vocalized/unvocalized sentences from Tashkeela v2
and export the 500-line real printed PATS-A01 external Arabic OCR benchmark (`test_patsocr`).

Strictly enforces 5-gram exclusion against `تواتر القرآن.txt` so zero test-book text leaks into training.
"""
from __future__ import annotations

import html
import io
import json
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, r"D:\shamela-3.2-training")
sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_pkg\extracted")
sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_train_src")

from waraqa.alphabet import DEFAULT_ALPHABET, base_text, normalize_label, strip_diacritics
from waraqa.bidi import paragraph_base, visual_label
from build_dataset import (
    FONTS_DIR,
    OUT_ROOT,
    STRICT_VERBATIM_PROMPT,
    MuPDFHarfBuzzRenderer,
    canonicalize_text,
    inject_visual_kashida,
)

TAWATUR_TXT = Path(r"c:\Users\ibrah\OneDrive\Documents\Skydive\تواتر القرآن.txt")


def build_5gram_set(text: str) -> set[tuple[str, ...]]:
    words = [w for w in base_text(text).split() if w]
    if len(words) < 5:
        return set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def main() -> int:
    t0 = time.perf_counter()
    rng = random.Random(20260309)
    alphabet_set = set(DEFAULT_ALPHABET)

    # 1. Build strict 5-gram exclusion table from `تواتر القرآن.txt`
    tawatur_ngrams: set[tuple[str, ...]] = set()
    if TAWATUR_TXT.is_file():
        tawatur_ngrams = build_5gram_set(TAWATUR_TXT.read_text(encoding="utf-8", errors="ignore"))
    print(f"[hygiene] Indexed {len(tawatur_ngrams)} 5-grams from `تواتر القرآن.txt` for strict exclusion.", flush=True)

    # 2. Export 500 real printed PATS-A01 Arabic line images (`ahmedheakl/arocrbench_patsocr`)
    pats_dir = OUT_ROOT / "waraqa" / "test_patsocr"
    (pats_dir / "images").mkdir(parents=True, exist_ok=True)
    p_pats = hf_hub_download("ahmedheakl/arocrbench_patsocr", "data/train-00000-of-00001.parquet", repo_type="dataset")
    t_pats = pq.read_table(p_pats)
    pats_rows: list[str] = []
    for i in range(len(t_pats)):
        im_obj = t_pats["image"][i].as_py()
        im_bytes = im_obj["bytes"] if isinstance(im_obj, dict) else im_obj
        ans = canonicalize_text(normalize_label(t_pats["answer"][i].as_py() or ""))
        if not ans or not all(c in alphabet_set for c in ans):
            continue
        rel = f"images/pats_{i:04d}.png"
        Image.open(io.BytesIO(im_bytes)).convert("L").save(pats_dir / rel)
        pats_rows.append(f"{rel}\t{ans}")
    (pats_dir / "labels.tsv").write_text("\n".join(pats_rows) + "\n", encoding="utf-8")
    print(f"[eval] Exported external printed benchmark PATS-A01: {len(pats_rows)} real lines -> {pats_dir}", flush=True)

    # Also add PATS-A01 to exclusion n-grams so zero PATS lines appear in Tashkeela training!
    for r in pats_rows:
        tawatur_ngrams.update(build_5gram_set(r.split("\t", 1)[1]))

    # 3. Download Tashkeela v2 classical vocalized Arabic shard (~14 MB)
    p_tash = hf_hub_download(
        "arbml/tashkeelav2",
        "data/test-00000-of-00001-ffd46a42fa4bfebf.parquet",
        repo_type="dataset",
    )
    t_tash = pq.read_table(p_tash, columns=["diacratized", "text"])
    idxs = list(range(len(t_tash)))
    rng.shuffle(idxs)

    unique_lines: list[str] = []
    seen_lines: set[str] = set()
    for i in idxs:
        if len(unique_lines) >= 5200:
            break
        col = "diacratized" if rng.random() < 0.72 else "text"
        raw = t_tash[col][i].as_py() or ""
        for para in raw.splitlines():
            clean_p = "".join(ch for ch in normalize_label(para) if ch in alphabet_set)
            words = [w for w in clean_p.split() if w]
            cur: list[str] = []
            cur_len = 0
            target_len = rng.randint(38, 92)
            for w in words:
                if cur and cur_len + 1 + len(w) > target_len:
                    cand = canonicalize_text(" ".join(cur))
                    if 22 <= len(strip_diacritics(cand)) <= 95 and cand not in seen_lines:
                        c_grams = build_5gram_set(cand)
                        if not (c_grams & tawatur_ngrams):
                            seen_lines.add(cand)
                            unique_lines.append(cand)
                    cur, cur_len = [w], len(w)
                    target_len = rng.randint(38, 92)
                else:
                    cur.append(w)
                    cur_len += len(w) + (1 if cur_len else 0)
            if len(unique_lines) >= 5200:
                break

    print(f"[tashkeela] Extracted {len(unique_lines)} unique leak-free classical Arabic lines!", flush=True)
    train_slice = unique_lines[:4200]
    val_slice = unique_lines[4200:4600]
    test_slice = unique_lines[4600:5050]

    renderer = MuPDFHarfBuzzRenderer(FONTS_DIR)

    def append_rendered(lines_src: list[str], w_split: str, n_split: str, vlm_cap: int) -> tuple[int, int]:
        w_dir = OUT_ROOT / "waraqa" / w_split
        tsv_path = w_dir / "labels.tsv"
        existing = [ln for ln in tsv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        base_idx = len(existing)

        specs = []
        for k, lbl in enumerate(lines_src):
            is_ms = (k % 3 == 0)
            vis = inject_visual_kashida(lbl, rng, 0.30) if (not is_ms and rng.random() < 0.40) else lbl
            specs.append({
                "html_body": html.escape(vis),
                "check_chars": vis,
                "label": lbl,
                "preferred_groups": ("naskh", "calligraphic") if is_ms else ("naskh", "quran", "modern", "calligraphic"),
                "mode": "manuscript" if is_ms else "print",
                "category": "tashkeela_diverse_ms" if is_ms else "tashkeela_diverse_print",
            })

        added_w = 0
        added_n = 0
        nuqta_jsonl = OUT_ROOT / "nuqta" / f"{n_split}.jsonl"
        new_w_rows: list[str] = []
        new_n_rows: list[str] = []

        for b0 in range(0, len(specs), 20):
            rendered = renderer.render_single_lines_batch(specs[b0 : b0 + 20], rng)
            for crop, meta in rendered:
                lbl = canonicalize_text(normalize_label(meta["label"]))
                vis = visual_label(lbl, base=paragraph_base(lbl))
                if not all(c in alphabet_set for c in vis):
                    continue
                scaled_w = round(crop.shape[1] * 64.0 / max(1, crop.shape[0]))
                min_ctc = len(vis) + sum(a == b for a, b in zip(vis, vis[1:]))
                if (min(2048, scaled_w) + 3) // 4 < min_ctc + 1:
                    continue
                rel = f"images/tashkeela_{base_idx + added_w:06d}.png"
                full_p = w_dir / rel
                Image.fromarray(crop).save(full_p, compress_level=1)
                new_w_rows.append(f"{rel}\t{lbl}")
                added_w += 1
                if added_n < vlm_cap:
                    new_n_rows.append(json.dumps({
                        "image": str(full_p),
                        "prompt": STRICT_VERBATIM_PROMPT,
                        "text": lbl,
                        "category": meta["category"],
                    }, ensure_ascii=False))
                    added_n += 1

        all_w = existing + new_w_rows
        if w_split == "train":
            rng.shuffle(all_w)
        tsv_path.write_text("\n".join(all_w) + "\n", encoding="utf-8")

        existing_n = [ln for ln in nuqta_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        all_n = existing_n + new_n_rows
        if n_split == "train":
            rng.shuffle(all_n)
        nuqta_jsonl.write_text("\n".join(all_n) + "\n", encoding="utf-8")
        return added_w, added_n

    aw_tr, an_tr = append_rendered(train_slice, "train", "train", 850)
    aw_va, an_va = append_rendered(val_slice, "val", "val", 60)
    aw_te, an_te = append_rendered(test_slice, "test_print", "test", 70)
    print(
        f"[done] Enriched in {time.perf_counter()-t0:.1f}s -> "
        f"Waraqa(+{aw_tr} train, +{aw_va} val, +{aw_te} test_print, +{len(pats_rows)} PATS-A01) | "
        f"Nuqta(+{an_tr} train, +{an_va} val, +{an_te} test)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
