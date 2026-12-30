# -*- coding: utf-8 -*-
"""Step 3: GPU Fine-Tuning, Evaluation & FP16-Weight ONNX Export for Waraqa v1 (Shamela 3.2).

Fine-tunes `D:/shamela-3.2-training/waraqa_base/pytorch/v1.safetensors` (11.78M CNN+Transformer+CTC)
on the multi-pillar Arabic Heritage, Stacked Tashkeel, Kashida Poetry & Historical Manuscript dataset.
Measures Before vs. After `Strict CER`, `No-Tashkeel CER`, `Base CER`, and `DER` (Diacritic Error Rate)
across validation and four test splits, then exports and verifies the production `v1.onnx`.
"""
from __future__ import annotations

import json
import math
import random
import os
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein as Lev

sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_pkg\extracted")
sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_train_src")

from waraqa.alphabet import DEFAULT_ALPHABET, base_text, strip_diacritics
from waraqa.ocr import MAX_WIDTH, Waraqa, preprocess
from split_guard import filtered_training, selection_guards
from reader import (
    Reader,
    collate_samples,
    decode_batch,
    load_tsv_lines,
    load_warm_start,
    save_checkpoint,
    width_batches,
)
from quantize import export_fp16_weights
from waraqa_resume import load_progress, restore_progress, save_progress
from model_checks import (WARAQA_SPLITS, atomic_copy, benchmark_onnx, fingerprint,
                          improves, read_labels)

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
        if len(preds) != len(samples):
            raise ValueError("Incomplete Waraqa batch")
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
        "samples": len(lines), "errors": strict_err, "characters": strict_tot,
        "cer_strict_pct": 100.0 * strict_err / max(1, strict_tot),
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
    baseline = BACKUP_DIR / "v1_baseline.onnx"
    if not baseline.is_file():
        atomic_copy(DEPLOY_ONNX, baseline)
    current_hash = fingerprint(DEPLOY_ONNX)
    epoch2 = Path(__file__).with_name("waraqa-fp32-epoch2.safetensors")
    resume_ckpt = RUN_DIR / "waraqa-fp32.safetensors"
    if not resume_ckpt.exists():
        atomic_copy(epoch2, resume_ckpt)
    ctc_device = os.environ.get("WARAQA_CTC_DEVICE", "cpu")
    if ctc_device not in ("cpu", "cuda"):
        raise ValueError("WARAQA_CTC_DEVICE must be cpu or cuda")
    print(f"[CTC] loss on {ctc_device}", flush=True)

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

    labels = read_labels(DATA_ROOT)
    guard, selection = selection_guards(DATA_ROOT.parent)
    train_folder = RUN_DIR / "disjoint"
    labels["train"] = filtered_training(train_folder, labels["train"], guard)
    validation_ids = [i for i, (_, t) in enumerate(labels["val"]) if not selection.excludes(t)]
    if not validation_ids:
        raise ValueError("No independent validation samples")
    print(f"[guard] training={len(labels['train'])}, selection={len(validation_ids)}", flush=True)
    # Never reuse the cache from before the reference-book overlap was removed.
    cache_pt = RUN_DIR / "cached_waraqa_datasets.pt"
    manifest = {k: fingerprint(DATA_ROOT / k / "labels.tsv") for k in labels}
    manifest["filtered"] = fingerprint(train_folder / "labels.tsv")
    manifest["selection"] = validation_ids
    progress = RUN_DIR / "training-progress.pt"
    run = {
        "format": 1, "labels": manifest, "epoch2": fingerprint(epoch2),
        "base": fingerprint(BASE_SAFETENSORS), "ctc_device": ctc_device,
        "device": device, "max_pixels": max_pixels, "seed": seed,
    }
    saved = load_progress(progress, run)
    cached = torch.load(cache_pt, weights_only=False) if cache_pt.is_file() else {}
    if cached.get("manifest") != manifest:
        print("[data] Decoding cleaned splits...", flush=True)
        datasets = {"train": load_tsv_lines(train_folder, alphabet, line_height, max_width)}
        # Inference needs no CTC targets. Keep even narrow or out-of-alphabet references.
        for k in WARAQA_SPLITS:
            datasets[k] = []
            for image, truth in labels[k]:
                ink = preprocess(image, line_height=line_height, max_width=max_width)
                pixels = np.clip(np.rint(ink * 255), 0, 255).astype(np.uint8)
                datasets[k].append((pixels, [], truth))
            print(f"[data] {k}: {len(datasets[k])}", flush=True)
        if any(not v for v in datasets.values()):
            raise ValueError("No usable samples in one or more splits")
        temp_cache = cache_pt.with_suffix(".pt.tmp")
        torch.save({"manifest": manifest, "datasets": datasets}, temp_cache)
        temp_cache.replace(cache_pt)
    else:
        datasets = cached["datasets"]
    # Only the training loader can drop rows that have no usable CTC target.
    omitted = {k: len(labels[k]) - len(datasets[k]) for k in labels}
    if any(not datasets[k] or omitted[k] < 0 for k in labels):
        raise ValueError("Invalid decoded dataset counts")
    print(f"[data] excluded from CTC only: {omitted}", flush=True)
    train_lines = datasets["train"]
    val_lines = [datasets["val"][i] for i in validation_ids]

    def evaluate_all(reader):
        return {k: evaluate_detailed(reader, datasets[k], alphabet, line_height, device, max_pixels)
                for k in WARAQA_SPLITS}

    before_metrics = evaluate_all(base_model)
    del base_model

    def from_checkpoint(path):
        reader, _ = load_warm_start(str(path), alphabet, line_height=line_height,
                                    time_mask_prob=0.18, d=384, layers=6, heads=6)
        return reader.to(device)

    model = from_checkpoint(epoch2)
    epoch2_metrics = evaluate_all(model)
    if saved is not None:
        start_metrics = saved["start_metrics"]
    elif fingerprint(resume_ckpt) == run["epoch2"]:
        start_metrics = epoch2_metrics
    else:
        del model
        model = from_checkpoint(resume_ckpt)
        start_metrics = evaluate_all(model)
    if saved is None:
        start_metrics["selection"] = evaluate_detailed(model, val_lines, alphabet, line_height, device)
    (RUN_DIR / "before_waraqa.json").write_text(json.dumps({
        "labels": manifest, "baseline": before_metrics, "epoch2": epoch2_metrics,
        "resume": start_metrics,
    }, indent=2), encoding="utf-8")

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

    base_lr_top = 1.05e-4
    base_lr_stem = 4.5e-5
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
    cur_start_val = start_metrics["selection"]
    best_val_cer = cur_start_val["cer_strict_pct"]
    print(f"[start] Starting independent validation strict_CER = {cur_start_val['cer_strict_pct']:.2f}% (best_so_far={best_val_cer:.2f}%)", flush=True)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    aug_rng = random.Random(seed + 777)
    global_step = 0
    history: list[dict] = []

    fp32_onnx_path = RUN_DIR / "waraqa-fp32.onnx"

    if saved is not None:
        restore_progress(saved, model=model, optimizer=optimizer, scaler=scaler, augmentation_rng=aug_rng)
        history = saved["history"]
        global_step = saved["step"]
        best_state = saved["best"]
        best_val_cer = history[-1]["best_val_strict_cer"]
        ema_state = {k: v.to(device) for k, v in saved["ema"].items()}
        del saved
        print(f"[resume] Completed epoch {history[-1]['epoch']}/10, optimizer step {global_step}", flush=True)

    for epoch in range(3 + len(history), 3 + epochs):
        ep_t0 = time.perf_counter()
        model.train()
        wait_seconds = 0.0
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
                wait_start = time.perf_counter()
                x, widths, targets, target_lengths = q.popleft().result()
                wait_seconds += time.perf_counter() - wait_start
                if next_submit < len(groups):
                    q.append(pool.submit(_prep_batch, next_submit))
                    next_submit += 1

                n_seen += x.shape[0]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    logprobs, lengths = model(x.to(device, non_blocking=True), widths.to(device, non_blocking=True))
                loss = F.ctc_loss(
                    logprobs.transpose(0, 1).float().to(ctc_device),
                    targets.to(ctc_device),
                    lengths.to(ctc_device),
                    target_lengths.to(ctc_device),
                    blank=0,
                    zero_infinity=True,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite CTC loss in batch {m_idx}")
                group_size = min(grad_accum, len(groups) - (m_idx // grad_accum) * grad_accum)
                scaler.scale(loss.to(device) / group_size).backward()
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
                    if global_step % 25 == 0 or global_step == 1:
                        print(f"[epoch {epoch}] step={global_step} rows={n_seen}/{len(train_lines)} "
                              f"loss={total_loss/n_micro:.4f} lr={cur_lr:.2e} wait={wait_seconds:.1f}s "
                              f"elapsed={time.perf_counter()-ep_t0:.1f}s "
                              f"peakMiB={torch.cuda.max_memory_allocated()//1048576}", flush=True)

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
        save_progress(progress, run=run, model=model, optimizer=optimizer, scaler=scaler,
                      ema=ema_state, best=best_state, history=history, step=global_step,
                      augmentation_rng=aug_rng, start_metrics=start_metrics)
        mark = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/10 ({ep_sec:.1f}s, loss={avg_loss:.4f}, lr={optimizer.param_groups[-1]['lr']:.2e}) -> "
            f"val_live={live_val['cer_strict_pct']:.2f}% | val_ema={ema_val['cer_strict_pct']:.2f}% ({chosen_tag}){mark}",
            flush=True,
        )

    # 3. Restore the best checkpoint and evaluate all five splits.
    model.load_state_dict(best_state)
    model.to(device)
    after_metrics = evaluate_all(model)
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
    export_path = RUN_DIR / "candidate-fp32.onnx"
    save_checkpoint(model, alphabet, line_height, max_width, export_path, "v1-shamela-3.2")
    export_path.replace(fp32_onnx_path)
    export_path.with_suffix(".safetensors").replace(resume_ckpt)
    fp16_onnx_path = RUN_DIR / "v1.onnx"
    export_fp16_weights(fp32_onnx_path, fp16_onnx_path, version="v1-shamela-3.2")
    import onnx
    onnx.checker.check_model(str(fp16_onnx_path))
    graph = onnx.load(str(fp16_onnx_path))
    dims = graph.graph.input[0].type.tensor_type.shape.dim
    meta = {e.key: e.value for e in graph.metadata_props}
    if (json.loads(meta["alphabet"]) != alphabet or len(alphabet) != 223
            or dims[2].dim_value != 64 or not dims[3].dim_param
            or not any(w.data_type == onnx.TensorProto.FLOAT16 for w in graph.graph.initializer)):
        raise ValueError("Invalid FP16 Waraqa metadata, input or weights")
    # Score the actual FP16 file, not just its FP32 source. Release sessions
    # before replacing the active model on Windows.
    def score_onnx(path):
        print(f"[onnx] {path.name}", flush=True)
        return benchmark_onnx(Waraqa(path, threads=4), labels, detailed=True)

    original = score_onnx(baseline)
    active = original if current_hash == fingerprint(baseline) else score_onnx(DEPLOY_ONNX)
    candidate = score_onnx(fp16_onnx_path)
    checks = {
        "pytorch": improves(before_metrics, after_metrics, WARAQA_SPLITS),
        "onnx_original": improves(original, candidate, WARAQA_SPLITS),
        "onnx_active": improves(active, candidate, WARAQA_SPLITS),
    }
    if fingerprint(DEPLOY_ONNX) != current_hash:
        raise RuntimeError("Active ONNX changed during training")
    deployed = all(checks.values())
    if deployed:
        atomic_copy(fp16_onnx_path, DEPLOY_ONNX)
        if fingerprint(DEPLOY_ONNX) != fingerprint(fp16_onnx_path):
            raise RuntimeError("Published file does not match candidate")

    report = {
        "version": "v1-shamela-3.2",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "deployed_onnx": str(DEPLOY_ONNX),
        "deployed_size_mb": round(DEPLOY_ONNX.stat().st_size / 1e6, 2),
        "deployed": deployed, "checks": checks, "ctc_device": ctc_device,
        "ctc_omitted": omitted, "labels": manifest, "epoch2": epoch2_metrics, "resume": start_metrics,
        "onnx_original": original, "onnx_active": active, "onnx_candidate": candidate,
        "before": before_metrics,
        "after": after_metrics,
        "training_rows": len(train_lines), "selection_rows": len(val_lines),
        "history": history,
    }
    (RUN_DIR / "metrics_waraqa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Waraqa] deployed={deployed} checks={checks}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
