# -*- coding: utf-8 -*-
"""Step 3: GPU Fine-Tuning, Evaluation & FP16-Weight ONNX Export for Waraqa v1 (Shamela 3.2).

Fine-tunes `D:/shamela-3.2-training/waraqa_base/pytorch/v1.safetensors` (11.78M CNN+Transformer+CTC)
on the multi-pillar Arabic Heritage, Stacked Tashkeel, Kashida Poetry & Historical Manuscript dataset.
Measures Before vs. After `Strict CER`, `No-Tashkeel CER`, `Base CER`, and `DER` (Diacritic Error Rate)
across 4 strictly disjoint held-out benchmarks, then exports and verifies the production `v1.onnx`.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein as Lev

sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_pkg\extracted")
sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_train_src")

from waraqa.alphabet import DEFAULT_ALPHABET, base_text, strip_diacritics
from waraqa.ocr import MAX_WIDTH, Waraqa
from reader import (
    Reader,
    collate_samples,
    decode_batch,
    edit_distance,
    load_tsv_lines,
    load_warm_start,
    save_checkpoint,
    save_safetensors,
    width_batches,
)
from quantize import export_fp16_weights

TRAIN_ROOT = Path(r"D:\shamela-3.2-training")
BASE_SAFETENSORS = TRAIN_ROOT / "waraqa_base" / "pytorch" / "v1.safetensors"
DATA_ROOT = TRAIN_ROOT / "datasets" / "waraqa"
RUN_DIR = TRAIN_ROOT / "runs" / "waraqa_3.2"
BACKUP_DIR = TRAIN_ROOT / "backups"
DEPLOY_ONNX = Path(r"D:\Shamela-Mutawwara-3.2\ext_runtime\ocr_core\models\turath\v1.onnx")


def extract_diacritic_sequence(text: str) -> str:
    """Extract per-letter combining mark signature for Diacritic Error Rate (DER) measurement."""
    norm = unicodedata.normalize("NFC", text or "")
    seq: list[str] = []
    i, n = 0, len(norm)
    while i < n:
        ch = norm[i]
        if unicodedata.combining(ch) == 0:
            j = i + 1
            marks = []
            while j < n and unicodedata.combining(norm[j]) > 0:
                marks.append(norm[j])
                j += 1
            if "\u0621" <= ch <= "\u064A":
                seq.append("".join(sorted(marks)) if marks else "_")
            i = j
        else:
            i += 1
    return "|".join(seq)


@torch.no_grad()
def evaluate_detailed(
    model: Reader,
    lines: list[tuple[np.ndarray, list[int], str]],
    alphabet: list[str],
    line_height: int,
    device: str,
    max_pixels: int = 24 * 1024,
) -> dict[str, float]:
    model.eval()
    strict_err = strict_tot = 0
    nodiac_err = nodiac_tot = 0
    base_err = base_tot = 0
    der_err = der_tot = 0
    exact_matches = 0

    for ids in width_batches(lines, max_pixels, shuffle=False):
        samples = [lines[i] for i in ids]
        x, widths, _, _ = collate_samples(samples, line_height)
        logprobs, lengths = model(x.to(device), widths.to(device))
        preds = decode_batch(logprobs, lengths, alphabet)
        for pred, (_, _, truth) in zip(preds, samples):
            if pred == truth:
                exact_matches += 1
            strict_err += Lev.distance(pred, truth)
            strict_tot += max(1, len(truth))

            p_nd, t_nd = strip_diacritics(pred), strip_diacritics(truth)
            nodiac_err += Lev.distance(p_nd, t_nd)
            nodiac_tot += max(1, len(t_nd))

            p_b, t_b = base_text(pred), base_text(truth)
            base_err += Lev.distance(p_b, t_b)
            base_tot += max(1, len(t_b))

            # Compute DER specifically on vocalized lines (>= 3 combining marks) using fast C++ sequence Levenshtein!
            n_marks = sum(1 for c in truth if unicodedata.combining(c) > 0)
            if n_marks >= 3:
                p_d = [tok for tok in extract_diacritic_sequence(pred).split("|") if tok]
                t_d = [tok for tok in extract_diacritic_sequence(truth).split("|") if tok]
                der_err += Lev.distance(p_d, t_d)
                der_tot += max(1, len(t_d))

    model.train()
    return {
        "samples": len(lines),
        "cer_strict_pct": round(100.0 * strict_err / max(1, strict_tot), 3),
        "cer_no_tashkeel_pct": round(100.0 * nodiac_err / max(1, nodiac_tot), 3),
        "cer_base_pct": round(100.0 * base_err / max(1, base_tot), 3),
        "der_pct": round(100.0 * der_err / max(1, der_tot), 3) if der_tot > 0 else 0.0,
        "exact_line_acc_pct": round(100.0 * exact_matches / max(1, len(lines)), 2),
    }


def main() -> int:
    t0 = time.perf_counter()
    seed = 20260320
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if DEPLOY_ONNX.is_file() and not (BACKUP_DIR / "v1_baseline.onnx").is_file():
        shutil.copy2(DEPLOY_ONNX, BACKUP_DIR / "v1_baseline.onnx")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    alphabet = list(DEFAULT_ALPHABET)
    line_height = 64
    max_width = MAX_WIDTH
    max_pixels = 24 * 1024

    print(f"=== Step 3: Fine-Tuning Waraqa v1 on {device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}) ===", flush=True)
    base_model, stats = load_warm_start(
        str(BASE_SAFETENSORS),
        alphabet,
        line_height=line_height,
        time_mask_prob=0.18,
        d=384,
        layers=6,
        heads=6,
    )
    base_model.to(device)
    print(f"[model] Baseline loaded from {BASE_SAFETENSORS}: {stats}", flush=True)

    cache_pt = RUN_DIR / "cached_waraqa_datasets.pt"
    if cache_pt.is_file():
        print(f"[data] Loading pre-decoded datasets from fast cache {cache_pt}...", flush=True)
        cached = torch.load(cache_pt, weights_only=False)
        train_lines = cached["train"]
        val_lines = cached["val"]
        test_hard = cached["test_hard"]
        test_ms = cached["test_ms"]
        test_print = cached["test_print"]
        test_pats = cached["test_pats"]
    else:
        print("[data] Loading training, validation, and 4 disjoint test benchmarks...", flush=True)
        train_lines = load_tsv_lines(DATA_ROOT / "train", alphabet, line_height, max_width)
        val_lines = load_tsv_lines(DATA_ROOT / "val", alphabet, line_height, max_width)
        test_hard = load_tsv_lines(DATA_ROOT / "test_hard_turath", alphabet, line_height, max_width)
        test_ms = load_tsv_lines(DATA_ROOT / "test_manuscript", alphabet, line_height, max_width)
        test_print = load_tsv_lines(DATA_ROOT / "test_print", alphabet, line_height, max_width)
        test_pats = load_tsv_lines(DATA_ROOT / "test_patsocr", alphabet, line_height, max_width) if (DATA_ROOT / "test_patsocr" / "labels.tsv").is_file() else []
        torch.save({
            "train": train_lines,
            "val": val_lines,
            "test_hard": test_hard,
            "test_ms": test_ms,
            "test_print": test_print,
            "test_pats": test_pats,
        }, cache_pt)

    print(
        f"[data] train={len(train_lines)}, val={len(val_lines)}, "
        f"test_hard_turath={len(test_hard)}, test_manuscript={len(test_ms)}, "
        f"test_print={len(test_print)}, test_patsocr={len(test_pats)}",
        flush=True,
    )

    # 1. Baseline Evaluation BEFORE Fine-Tuning (always measured on original v1.safetensors!)
    before_metrics = {
        "val": evaluate_detailed(base_model, val_lines, alphabet, line_height, device, max_pixels),
        "test_hard_turath": evaluate_detailed(base_model, test_hard, alphabet, line_height, device, max_pixels),
        "test_manuscript": evaluate_detailed(base_model, test_ms, alphabet, line_height, device, max_pixels),
        "test_print": evaluate_detailed(base_model, test_print, alphabet, line_height, device, max_pixels),
    }
    if test_pats:
        before_metrics["test_patsocr"] = evaluate_detailed(base_model, test_pats, alphabet, line_height, device, max_pixels)

    resume_ckpt = RUN_DIR / "waraqa-fp32.safetensors"
    if resume_ckpt.is_file():
        print(f"[resume] Resuming fine-tuning from saved checkpoint {resume_ckpt}!", flush=True)
        model, _ = load_warm_start(
            str(resume_ckpt),
            alphabet,
            line_height=line_height,
            time_mask_prob=0.18,
            d=384,
            layers=6,
            heads=6,
        )
        del base_model
    else:
        model = base_model

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.02
    model.to(device)
    print("[BEFORE FINE-TUNING METRICS]:", flush=True)
    for k, m in before_metrics.items():
        print(f"  {k:18s} -> strict_CER={m['cer_strict_pct']:6.2f}% | base_CER={m['cer_base_pct']:6.2f}% | DER={m['der_pct']:6.2f}% | exact={m['exact_line_acc_pct']:5.1f}%", flush=True)

    # 2. Differential LR AdamW + Cosine Schedule + EMA + FP16 AMP
    stem_params = []
    top_params = []
    for name, p in model.named_parameters():
        if name.startswith("stem."):
            stem_params.append(p)
        else:
            top_params.append(p)

    base_lr_top = 1.05e-4 if (RUN_DIR / "waraqa-fp32.safetensors").is_file() else 1.35e-4
    base_lr_stem = 4.5e-5 if (RUN_DIR / "waraqa-fp32.safetensors").is_file() else 5.5e-5
    optimizer = torch.optim.AdamW(
        [
            {"params": stem_params, "lr": base_lr_stem, "base_lr": base_lr_stem},
            {"params": top_params, "lr": base_lr_top, "base_lr": base_lr_top},
        ],
        weight_decay=0.01,
    )

    epochs = 8
    grad_accum = 2
    batches_per_epoch = len(width_batches(train_lines, max_pixels, shuffle=False))
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
    total_steps = steps_per_epoch * epochs
    warmup_steps = min(60, max(12, total_steps // 15))

    def update_lr(step: int) -> float:
        if step < warmup_steps:
            scale = (step + 1) / max(1, warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale
        return optimizer.param_groups[-1]["lr"]

    ema_decay = 0.995
    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    cur_start_val = evaluate_detailed(model, val_lines, alphabet, line_height, device, max_pixels)
    best_val_cer = min(before_metrics["val"]["cer_strict_pct"], cur_start_val["cer_strict_pct"])
    print(f"[start] Starting val strict_CER = {cur_start_val['cer_strict_pct']:.2f}% (best_so_far={best_val_cer:.2f}%)", flush=True)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    aug_rng = random.Random(seed + 777)
    global_step = 0
    history: list[dict] = []

    fp32_onnx_path = RUN_DIR / "waraqa-fp32.onnx"

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.02

        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        groups = width_batches(train_lines, max_pixels, shuffle=True)
        optimizer.zero_grad()
        total_loss = 0.0
        n_micro = 0
        n_seen = 0

        batch_seeds = [aug_rng.randint(0, 2**31 - 1) for _ in range(len(groups))]

        def _prep_batch(idx_b: int):
            return collate_samples(
                [train_lines[i] for i in groups[idx_b]],
                line_height,
                augment_rng=random.Random(batch_seeds[idx_b]),
                max_width=max_width,
            )

        # Bounded sliding window of 12 prefetched microbatches (uses < 40 MB RAM!)
        with ThreadPoolExecutor(max_workers=4) as pool:
            q = deque()
            next_submit = 0
            while next_submit < min(12, len(groups)):
                q.append(pool.submit(_prep_batch, next_submit))
                next_submit += 1

            for m_idx in range(len(groups)):
                x, widths, targets, target_lengths = q.popleft().result()
                if next_submit < len(groups):
                    q.append(pool.submit(_prep_batch, next_submit))
                    next_submit += 1

                n_seen += x.shape[0]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    logprobs, lengths = model(x.to(device, non_blocking=True), widths.to(device, non_blocking=True))
                loss = F.ctc_loss(
                    logprobs.transpose(0, 1).float(),
                    targets.to(device, non_blocking=True),
                    lengths,
                    target_lengths.to(device, non_blocking=True),
                    blank=0,
                    zero_infinity=True,
                )
                if torch.isfinite(loss):
                    scaler.scale(loss / grad_accum).backward()
                    total_loss += float(loss.item())
                    n_micro += 1
                del x, widths, targets, target_lengths, logprobs, lengths, loss

                if (m_idx + 1) % grad_accum == 0 or (m_idx + 1) == len(groups):
                    cur_lr = update_lr(global_step)
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    global_step += 1

                    d_eff = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(d_eff).add_(v.detach().float(), alpha=1.0 - d_eff)
                            else:
                                ema_state[k].copy_(v)

        # Evaluate both live weights and EMA weights on `val`
        live_val = evaluate_detailed(model, val_lines, alphabet, line_height, device, max_pixels)
        live_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema_eval_state = {
            k: (
                live_backup[k]
                if ("running_" in k or "num_batches_tracked" in k)
                else ema_state[k].to(live_backup[k].dtype)
            )
            for k in live_backup
        }
        model.load_state_dict(ema_eval_state)
        ema_val = evaluate_detailed(model, val_lines, alphabet, line_height, device, max_pixels)

        chosen_tag = "live"
        chosen_val = live_val
        chosen_weights = live_backup
        if ema_val["cer_strict_pct"] <= live_val["cer_strict_pct"]:
            chosen_tag = "ema"
            chosen_val = ema_val
            chosen_weights = ema_eval_state

        improved = chosen_val["cer_strict_pct"] < best_val_cer
        if improved:
            best_val_cer = chosen_val["cer_strict_pct"]
            best_state = {k: v.detach().cpu().clone() for k, v in chosen_weights.items()}
            model.load_state_dict(best_state)
            save_safetensors(model, alphabet, line_height, max_width, fp32_onnx_path, "v1-shamela-3.2")
            model.to(device)

        model.load_state_dict(live_backup)
        ep_sec = time.perf_counter() - ep_t0
        avg_loss = total_loss / max(1, n_micro)
        history.append({
            "epoch": epoch,
            "loss": round(avg_loss, 4),
            "val_live_strict_cer": live_val["cer_strict_pct"],
            "val_ema_strict_cer": ema_val["cer_strict_pct"],
            "best_val_strict_cer": best_val_cer,
            "seconds": round(ep_sec, 1),
        })
        mark = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs} ({ep_sec:.1f}s, loss={avg_loss:.4f}, lr={optimizer.param_groups[-1]['lr']:.2e}) -> "
            f"val_live={live_val['cer_strict_pct']:.2f}% | val_ema={ema_val['cer_strict_pct']:.2f}% ({chosen_tag}){mark}",
            flush=True,
        )

    # 3. Restore Best Checkpoint & Evaluate AFTER Fine-Tuning across ALL 4 Benchmarks
    model.load_state_dict(best_state)
    model.to(device)
    after_metrics = {
        "val": evaluate_detailed(model, val_lines, alphabet, line_height, device, max_pixels),
        "test_hard_turath": evaluate_detailed(model, test_hard, alphabet, line_height, device, max_pixels),
        "test_manuscript": evaluate_detailed(model, test_ms, alphabet, line_height, device, max_pixels),
        "test_print": evaluate_detailed(model, test_print, alphabet, line_height, device, max_pixels),
    }
    if test_pats:
        after_metrics["test_patsocr"] = evaluate_detailed(model, test_pats, alphabet, line_height, device, max_pixels)
    print("\n[AFTER FINE-TUNING METRICS]:", flush=True)
    for k, m in after_metrics.items():
        b = before_metrics[k]
        print(
            f"  {k:18s} -> strict_CER: {b['cer_strict_pct']:6.2f}% => {m['cer_strict_pct']:6.2f}% "
            f"| base_CER: {b['cer_base_pct']:6.2f}% => {m['cer_base_pct']:6.2f}% "
            f"| DER: {b['der_pct']:6.2f}% => {m['der_pct']:6.2f}% "
            f"| exact: {b['exact_line_acc_pct']:5.1f}% => {m['exact_line_acc_pct']:5.1f}%",
            flush=True,
        )

    # 4. Export FP32 ONNX -> Compress to FP16-weight ONNX (`v1.onnx`) -> Deploy & Verify with ONNX Runtime!
    print("\n[export] Exporting FP32 ONNX & FP16-weight production ONNX...", flush=True)
    save_checkpoint(model, alphabet, line_height, max_width, fp32_onnx_path, "v1-shamela-3.2")
    fp16_onnx_path = RUN_DIR / "v1.onnx"
    export_fp16_weights(fp32_onnx_path, fp16_onnx_path, version="v1-shamela-3.2")
    shutil.copy2(fp16_onnx_path, DEPLOY_ONNX)

    # Verify ONNX Runtime session loads and decodes cleanly
    ort_reader = Waraqa(DEPLOY_ONNX, threads=4)
    sample_test_img = next((DATA_ROOT / "test_hard_turath" / "images").glob("*.png"))
    sample_pred = ort_reader.read(sample_test_img)
    print(f"[verify] ONNX Runtime loaded `{DEPLOY_ONNX}` (version={ort_reader.version}, size={DEPLOY_ONNX.stat().st_size/1e6:.2f} MB)", flush=True)
    print(f"[verify] Sample ONNX decode: {sample_pred[:90]}", flush=True)

    report = {
        "version": "v1-shamela-3.2",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "deployed_onnx": str(DEPLOY_ONNX),
        "deployed_size_mb": round(DEPLOY_ONNX.stat().st_size / 1e6, 2),
        "before": before_metrics,
        "after": after_metrics,
        "history": history,
    }
    (RUN_DIR / "metrics_waraqa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== Step 3 Waraqa Fine-Tuning & Deployment Complete! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
