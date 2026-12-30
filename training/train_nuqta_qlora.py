# -*- coding: utf-8 -*-
"""Step 4: QLoRA Fine-Tuning, BF16 Merge, GGUF Quantization & Vulkan0 Benchmark for Nuqta-Arabic-OCR-4B.

Pipeline:
1. Back up baseline `nuqta-ocr-4b-Q4_K_M.gguf` and benchmark it via `llama-server.exe` (Vulkan0 RTX 4050)
   on the cleaned 512-sample held-out test suite (real manuscripts, paleographic bands, kashida poetry,
   stacked diacritics, miniature honorific ligatures, shadda-kashida, and clean print).
2. Shut down `llama-server.exe`, load `SalahALHaismawi/Nuqta-Arabic-OCR-4B` (`Qwen3_5ForConditionalGeneration`)
   in 4-bit NF4 with frozen ViT/projector and attach Rank-24 LoRA adapters across all 34 hybrid Gated-DeltaNet
   & Full-Attention decoder layers (`q/k/v/o_proj`, `in_proj_qkv/z`, `out_proj`, `gate/up/down_proj`).
3. Train with assistant-only cross-entropy loss (ending strictly on `<|im_end|>` to eliminate runaway loops),
   8-bit PagedAdamW, cosine LR schedule, and validation checkpoint selection.
4. Merge best LoRA weights into BF16, convert to BF16 GGUF, and quantize to Q4_K_M.
   Evaluate the candidate before replacing the active file.
"""
from __future__ import annotations

import base64
import gc
import http.client
import io
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_pkg\extracted")
sys.path.insert(0, r"D:\shamela-3.2-training\waraqa_train_src")
from waraqa.alphabet import base_text
from model_checks import atomic_copy, fingerprint, require_dataset, nuqta_improves, completion
from rapidfuzz.distance import Levenshtein as Lev
from train_waraqa import extract_diacritic_sequence

TRAIN_ROOT = Path(r"D:\shamela-3.2-training")
HF_DIR = TRAIN_ROOT / "nuqta_4b_hf"
DATA_DIR = TRAIN_ROOT / "datasets" / "nuqta"
RUN_DIR = TRAIN_ROOT / "runs" / "nuqta_3.2"
BACKUP_DIR = TRAIN_ROOT / "backups"

CONVERTER_PY = TRAIN_ROOT / "llama_tools" / "convert_hf_to_gguf.py"
QUANTIZE_EXE = TRAIN_ROOT / "llama_tools" / "bin" / "llama-quantize.exe"

SHAMELA_32 = Path(r"D:\Shamela-Mutawwara-3.2")
LLAMA_SERVER_EXE = SHAMELA_32 / "ext_runtime" / "bin" / "llama" / "llama-server.exe"
DEPLOY_GGUF = SHAMELA_32 / "ext_runtime" / "ocr_core" / "models" / "nuqta" / "nuqta-ocr-4b-Q4_K_M.gguf"
MMPROJ_GGUF = SHAMELA_32 / "ext_runtime" / "ocr_core" / "models" / "nuqta" / "nuqta-ocr-4b-mmproj-f16.gguf"

MAX_TRAIN_IMAGE_PIXELS = 786_432  # ~768 visual tokens max -> fast & safe inside 6 GB VRAM


def cap_pil_image(im: Image.Image, max_pixels: int = MAX_TRAIN_IMAGE_PIXELS) -> Image.Image:
    rgb = im.convert("RGB")
    area = rgb.width * rgb.height
    if area <= max_pixels:
        return rgb
    scale = (max_pixels / float(area)) ** 0.5
    nw = max(32, int(rgb.width * scale))
    nh = max(32, int(rgb.height * scale))
    return rgb.resize((nw, nh), Image.LANCZOS)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def select_stratified(items: list[dict], total: int, rng: random.Random) -> list[dict]:
    by_cat: dict[str, list[dict]] = {}
    for it in items:
        by_cat.setdefault(it.get("category", "other"), []).append(it)
    for lst in by_cat.values():
        rng.shuffle(lst)
    cats = sorted(by_cat.keys())
    picked: list[dict] = []
    ptr = {c: 0 for c in cats}
    while len(picked) < total:
        progressed = False
        for c in cats:
            if ptr[c] < len(by_cat[c]):
                picked.append(by_cat[c][ptr[c]])
                ptr[c] += 1
                progressed = True
                if len(picked) >= total:
                    break
        if not progressed:
            break
    rng.shuffle(picked)
    return picked


# ---------------------------------------------------------------------------
# Live `llama-server.exe` Vulkan0 GGUF Benchmark Helper
# ---------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def benchmark_gguf_via_llama_server(gguf_path: Path, eval_items: list[dict], tag: str) -> dict:
    """Benchmark a `Nuqta-4B` GGUF checkpoint end-to-end using Shamela's actual `llama-server.exe` on Vulkan0."""
    if not eval_items:
        raise ValueError("Empty Nuqta benchmark")
    port = _free_port()
    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m", str(gguf_path),
        "--mmproj", str(MMPROJ_GGUF),
        "--device", "Vulkan0",
        "-ngl", "99",
        "-c", "6144",
        "-np", "1",
        "--cache-ram", "0",
        "--no-cache-prompt",
        "--offline",
        "-b", "1024",
        "-ub", "512",
        "--image-max-tokens", "2048",
        "--reasoning-budget", "0",
        "--temp", "0",
        "--top-k", "1",
        "-fa", "on",
        "--load-mode", "none",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        cwd=str(LLAMA_SERVER_EXE.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=cflags,
    )
    try:
        deadline = time.monotonic() + 50.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely ({proc.returncode}) while loading {gguf_path}")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.35)
        if not ready:
            raise RuntimeError(f"Timed out waiting for llama-server on {gguf_path}")

        strict_err = strict_tot = 0
        base_err = base_tot = 0
        der_err = der_tot = 0
        loops = 0
        by_cat: dict[str, list[float]] = {}

        t0 = time.perf_counter()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90.0)
        for idx, item in enumerate(eval_items):
            im = cap_pil_image(Image.open(item["image"]), max_pixels=1_600_000)
            buf = io.BytesIO()
            im.save(buf, format="PNG", compress_level=1)
            data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            truth = item["text"]
            max_tok = min(1024, max(192, int(len(truth) * 2.5) + 96))

            payload = json.dumps({
                "model": "nuqta-4b",
                "max_tokens": max_tok,
                "temperature": 0.0,
                "top_k": 1,
                "repeat_penalty": 1.0,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": item["prompt"]},
                    ],
                }],
            }).encode("utf-8")

            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw_body = resp.read()
            pred, truncated = completion(resp.status, raw_body)
            loops += int(truncated)
            if "</think>" in pred:
                pred = pred.split("</think>", 1)[-1].strip()

            s_e = Lev.distance(pred, truth)
            s_t = max(1, len(truth))
            strict_err += s_e
            strict_tot += s_t
            by_cat.setdefault(item.get("category", "other"), []).append(100.0 * s_e / s_t)

            pb, tb = base_text(pred), base_text(truth)
            base_err += Lev.distance(pb, tb)
            base_tot += max(1, len(tb))

            if sum(1 for c in truth if unicodedata.combining(c) > 0) >= 3:
                pd = [x for x in extract_diacritic_sequence(pred).split("|") if x]
                td = [x for x in extract_diacritic_sequence(truth).split("|") if x]
                der_err += Lev.distance(pd, td)
                der_tot += max(1, len(td))

        conn.close()
        dt = time.perf_counter() - t0
        summary = {
            "tag": tag,
            "samples": len(eval_items),
            "errors": strict_err,
            "characters": strict_tot,
            "seconds": round(dt, 1),
            "cer_strict_pct": round(100.0 * strict_err / max(1, strict_tot), 3),
            "cer_base_pct": round(100.0 * base_err / max(1, base_tot), 3),
            "der_pct": round(100.0 * der_err / max(1, der_tot), 3) if der_tot > 0 else 0.0,
            "length_loops": loops,
            "by_category_strict_cer_pct": {k: round(float(np.mean(v)), 2) for k, v in sorted(by_cat.items())},
        }
        print(f"[{tag} BENCHMARK]: {json.dumps(summary, ensure_ascii=False)}", flush=True)
        return summary
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        time.sleep(1.2)


# ---------------------------------------------------------------------------
# Tokenization & Assistant-Only Loss Masking for Qwen3.5 VLM
# ---------------------------------------------------------------------------

def prepare_vlm_sample(processor: AutoProcessor, item: dict, device: str) -> dict[str, torch.Tensor] | None:
    im = cap_pil_image(Image.open(item["image"]), max_pixels=MAX_TRAIN_IMAGE_PIXELS)
    user_msg = {
        "role": "user",
        "content": [
            {"type": "image", "image": im},
            {"type": "text", "text": item["prompt"]},
        ],
    }
    prompt_str = processor.apply_chat_template(
        [user_msg],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # Build the exact inference prefix once. A second chat-template pass can
    # change the thinking prefix and expose prompt tokens to the training loss.
    full_str = prompt_str + item["text"] + "<|im_end|>"

    prompt_inputs = processor(text=[prompt_str], images=[im], return_tensors="pt")
    full_inputs = processor(text=[full_str], images=[im], return_tensors="pt")

    p_ids = prompt_inputs["input_ids"]
    f_ids = full_inputs["input_ids"]
    p_len = p_ids.shape[1]
    f_len = f_ids.shape[1]
    if f_len <= p_len or f_len > 2048:
        return None
    # Verify prefix tokens match 100%
    if not torch.equal(p_ids[0], f_ids[0, :p_len]):
        raise ValueError("Assistant prefix does not match the inference template")
    end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if f_ids[0, -1].item() != end_id:
        raise ValueError("Missing assistant end token")

    labels = f_ids.clone()
    labels[:, :p_len] = -100
    batch = {k: v.to(device) for k, v in full_inputs.items()}
    batch["labels"] = labels.to(device)
    return batch


@torch.no_grad()
def evaluate_val_loss(model, processor: AutoProcessor, val_items: list[dict], device: str) -> float:
    model.eval()
    losses: list[float] = []
    for item in val_items:
        batch = prepare_vlm_sample(processor, item, device)
        if batch is None:
            continue
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        if not torch.isfinite(out.loss):
            raise FloatingPointError("Nonfinite validation loss")
        losses.append(float(out.loss.item()))
    model.train()
    if not losses:
        raise ValueError("No usable Nuqta validation samples")
    return float(np.mean(losses))


def main() -> int:
    t_start = time.perf_counter()
    seed = 20260402
    np.random.seed(seed)
    torch.manual_seed(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("Nuqta NF4 training requires CUDA")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    baseline_backup = BACKUP_DIR / "nuqta-ocr-4b-Q4_K_M_baseline.gguf"
    if DEPLOY_GGUF.is_file() and not baseline_backup.is_file():
        print(f"[backup] Backing up baseline Nuqta-4B GGUF to {baseline_backup}...", flush=True)
        atomic_copy(DEPLOY_GGUF, baseline_backup)
    current_hash = fingerprint(DEPLOY_GGUF)

    train_all = load_jsonl(DATA_DIR / "train.jsonl")
    val_all = load_jsonl(DATA_DIR / "val.jsonl")
    test_all = load_jsonl(DATA_DIR / "test.jsonl")

    require_dataset("nuqta", {"train": len(train_all), "val": len(val_all), "test": len(test_all)})
    eval_test_subset = test_all
    val_subset = select_stratified(val_all, 90, random.Random(seed + 2))
    train_subset = select_stratified(train_all, 2400, random.Random(seed + 3))
    print(
        f"[data] Nuqta-4B QLoRA splits -> train_selected={len(train_subset)} (from {len(train_all)}), "
        f"val={len(val_subset)}, test_bench={len(eval_test_subset)}",
        flush=True,
    )

    # 1. Benchmark Baseline GGUF via Vulkan0 `llama-server.exe` BEFORE Training
    before_bench = benchmark_gguf_via_llama_server(baseline_backup, eval_test_subset, "BEFORE_QLORA")

    active_bench = before_bench
    if current_hash != fingerprint(baseline_backup):
        active_bench = benchmark_gguf_via_llama_server(DEPLOY_GGUF, eval_test_subset, "ACTIVE")
    (RUN_DIR / "before_nuqta.json").write_text(json.dumps({
        "original": before_bench, "active": active_bench,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Load 4-Bit NF4 Base Model + Attach Rank-24 LoRA on All 34 Decoder Layers
    print("\n=== Loading Nuqta-Arabic-OCR-4B in 4-bit NF4 for QLoRA Fine-Tuning on RTX 4050 ===", flush=True)
    processor = AutoProcessor.from_pretrained(str(HF_DIR))
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(HF_DIR),
        quantization_config=bnb_cfg,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False

    # Freeze vision tower & multimodal merger so `nuqta-ocr-4b-mmproj-f16.gguf` stays 100% bit-exact compatible!
    for name, p in model.named_parameters():
        if "visual" in name:
            p.requires_grad_(False)

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_cfg = LoraConfig(
        r=24,
        lora_alpha=48,
        lora_dropout=0.05,
        bias="none",
        exclude_modules=r".*\.visual\..*",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    # Ensure zero LoRA adapters landed inside `visual`
    for name, p in model.named_parameters():
        if "visual" in name and p.requires_grad:
            p.requires_grad_(False)
    model.print_trainable_parameters()

    # Step-0 verification of assistant-only masking
    sample_check = prepare_vlm_sample(processor, train_subset[0], "cuda")
    if sample_check is None:
        raise ValueError("Step-0 sample encoding failed")
    n_sup = int((sample_check["labels"] != -100).sum().item())
    print(f"[verify] Step-0 sequence len={sample_check['input_ids'].shape[1]}, supervised assistant tokens={n_sup}", flush=True)
    del sample_check
    torch.cuda.empty_cache()

    import bitsandbytes as bnb
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    max_lr = 1.15e-4
    min_lr = 1.0e-5
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=max_lr, weight_decay=0.01)

    grad_accum = 8
    total_steps = math.ceil(len(train_subset) / grad_accum)
    warmup_steps = max(16, total_steps // 12)
    eval_every = max(60, total_steps // 3)

    best_adapter_dir = RUN_DIR / "best_lora_adapter"
    val_loss_0 = evaluate_val_loss(model, processor, val_subset, "cuda")
    print(f"[val] Initial validation loss (before QLoRA): {val_loss_0:.4f}", flush=True)
    best_val_loss = val_loss_0
    model.save_pretrained(str(best_adapter_dir))

    optimizer.zero_grad()
    running_loss = 0.0
    running_cnt = 0
    opt_step = 0
    t_train0 = time.perf_counter()
    history: list[dict] = [{"step": 0, "val_loss": round(val_loss_0, 4)}]

    pending = 0
    trained = 0
    for idx, item in enumerate(train_subset):
        batch = prepare_vlm_sample(processor, item, "cuda")
        if batch is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / grad_accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at sample {idx}")
            loss.backward()
            running_loss += float(out.loss.item())
            running_cnt += 1
            pending += 1
            trained += 1
            del batch, out, loss

        if pending and (pending == grad_accum or idx + 1 == len(train_subset)):
            if pending < grad_accum:
                for param in trainable_params:
                    if param.grad is not None:
                        param.grad.mul_(grad_accum / pending)
            pending = 0
            if opt_step < warmup_steps:
                lr = max_lr * (opt_step + 1) / warmup_steps
            else:
                prog = (opt_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for g in optimizer.param_groups:
                g["lr"] = lr

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            opt_step += 1

            if opt_step % 20 == 0 or (idx + 1) == len(train_subset):
                avg_l = running_loss / max(1, running_cnt)
                vram_mib = torch.cuda.max_memory_allocated() // (1024 * 1024)
                el = time.perf_counter() - t_train0
                print(
                    f"  step {opt_step:03d}/{total_steps} ({el:.0f}s, lr={lr:.2e}, peak_VRAM={vram_mib} MiB) -> train_loss={avg_l:.4f}",
                    flush=True,
                )
                running_loss = 0.0
                running_cnt = 0

            if opt_step % eval_every == 0 or (idx + 1) == len(train_subset):
                torch.cuda.empty_cache()
                v_loss = evaluate_val_loss(model, processor, val_subset, "cuda")
                improved = v_loss < best_val_loss
                if improved:
                    best_val_loss = v_loss
                    model.save_pretrained(str(best_adapter_dir))
                history.append({"step": opt_step, "val_loss": round(v_loss, 4), "best": improved})
                print(
                    f"  [VAL step {opt_step:03d}] val_loss={v_loss:.4f} (best={best_val_loss:.4f}){' *SAVED BEST*' if improved else ''}",
                    flush=True,
                )

    if not trained:
        raise ValueError("No usable Nuqta training samples")
    if history[-1]["step"] != opt_step:
        v_loss = evaluate_val_loss(model, processor, val_subset, "cuda")
        improved = v_loss < best_val_loss
        if improved:
            best_val_loss = v_loss
            model.save_pretrained(str(best_adapter_dir))
        history.append({"step": opt_step, "val_loss": round(v_loss, 4), "best": improved})

    # Free all GPU memory cleanly before CPU BF16 merge & GGUF quantization
    del model, optimizer, trainable_params
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Merge Best LoRA Adapter cleanly into BF16 Safetensors on CPU
    print("\n=== Merging Best LoRA Adapter into BF16 Safetensors ===", flush=True)
    merged_dir = RUN_DIR / "merged_hf"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    base_cpu = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(HF_DIR),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_cpu = PeftModel.from_pretrained(base_cpu, str(best_adapter_dir))
    merged_cpu = peft_cpu.merge_and_unload()
    merged_cpu.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="12GB")
    del merged_cpu, peft_cpu, base_cpu
    gc.collect()

    # Copy tokenizer/chat_template/processor configs so `convert_hf_to_gguf.py` sees complete metadata
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json", "generation_config.json"):
        src = HF_DIR / fn
        if src.is_file():
            shutil.copy2(src, merged_dir / fn)

    # 4. Convert Merged HF -> BF16 GGUF -> Quantize to Q4_K_M -> Clean Temporary Intermediates
    bf16_gguf = RUN_DIR / "nuqta-ocr-4b-bf16.gguf"
    q4_gguf = RUN_DIR / "nuqta-ocr-4b-Q4_K_M.gguf"
    print(f"\n=== Converting Merged HF to BF16 GGUF ({bf16_gguf}) ===", flush=True)
    subprocess.run(
        [sys.executable, str(CONVERTER_PY), str(merged_dir), "--outtype", "bf16", "--outfile", str(bf16_gguf)],
        check=True,
    )
    # Reclaim ~9.5 GB of merged_hf safetensors immediately now that bf16_gguf is written!
    shutil.rmtree(merged_dir, ignore_errors=True)

    print(f"\n=== Quantizing BF16 GGUF -> Q4_K_M ({q4_gguf}) via llama-quantize.exe ===", flush=True)
    subprocess.run(
        [str(QUANTIZE_EXE), str(bf16_gguf), str(q4_gguf), "Q4_K_M", "8"],
        check=True,
    )
    bf16_gguf.unlink(missing_ok=True)

    # Benchmark the exact quantized candidate while the installed file stays intact.
    after_bench = benchmark_gguf_via_llama_server(q4_gguf, eval_test_subset, "AFTER_QLORA")
    deployed = (nuqta_improves(before_bench, after_bench)
                and nuqta_improves(active_bench, after_bench))
    if fingerprint(DEPLOY_GGUF) != current_hash:
        raise RuntimeError("Active GGUF changed during training")
    if deployed:
        atomic_copy(q4_gguf, DEPLOY_GGUF)

    report = {
        "model": "Nuqta-Arabic-OCR-4B-Shamela-3.2-Q4_K_M",
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "deployed_gguf": str(DEPLOY_GGUF),
        "deployed_size_mb": round(DEPLOY_GGUF.stat().st_size / (1024 * 1024), 1),
        "val_loss_before": round(val_loss_0, 4),
        "val_loss_best": round(best_val_loss, 4),
        "deployed": deployed, "trained_samples": trained,
        "skipped_samples": len(train_subset) - trained,
        "active_benchmark": active_bench,
        "before_benchmark": before_bench,
        "after_benchmark": after_bench,
        "history": history,
    }
    (RUN_DIR / "metrics_nuqta.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    q4_gguf.unlink()
    print(f"[Nuqta] deployed={deployed}", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
