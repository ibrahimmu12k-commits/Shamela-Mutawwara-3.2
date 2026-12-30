# HANDOFF — المكتبة الشاملة المطورة 3.2

Base: Shamela-Mutawwara-3.1 (NEVER modify it). Target: `D:\Shamela-Mutawwara-3.2`. Training workspace: `D:\shamela-3.2-training` (venv, datasets, nuqta_4b_hf, llama_tools, fonts). This repo holds only the modified/new source files (same relative paths as the app root) plus `training/`.

## DONE — do NOT redo or overwrite
1. Environment: 3.2 cloned from 3.1; CUDA venv (torch 2.14.1+cu126, transformers 5.27.1, peft, bitsandbytes); Nuqta-4B HF weights; llama.cpp b13714 tools; Waraqa base; 50 fonts; Muharaf manuscripts. GPU: RTX 4050 6GB.
2. Datasets (`training/build_dataset.py`, `enrich_real_corpora.py`): 28,395 Waraqa lines + 7,220 Nuqta samples; test book 113353 (تواتر القرآن) excluded by 5-gram filter. Cached at `runs\waraqa_3.2\cached_waraqa_datasets.pt`.
3. Code upgrades (all py_compile-verified; `shamela_ext` must stay Python 3.7-compatible, `layers_store.py` identical in both copies): `manuscript_reader.py` (new), `turath.py`, `vlm_local.py`, `preprocess_heritage.py`, `ocr_tuning.json`, `shamela_ocr_worker.py`, `layers_store.py`, waraqa modules (`alphabet.py`, `book/*.py`), couplets.onnx/layout.onnx deployed.
4. 3.2 branding: bootstrap.py, ui_add_books.py, downloader_ui.py, Setup-And-Launch.cmd, README.md.
5. Waraqa: 2 of 10 epochs trained; val strict CER 12.66% -> 6.97%. Checkpoint: `training/waraqa-fp32-epoch2.safetensors` (copy to `D:\shamela-3.2-training\runs\waraqa_3.2\waraqa-fp32.safetensors` if missing). Baseline metrics: val 12.66, hard_turath 5.30, manuscript 32.25, print 2.78, patsocr 1.82 (strict CER %).

## REMAINING (in order)
1. **Finish Waraqa** (`train_waraqa.py`, resumes from checkpoint): bottleneck is CTC loss/collate speed (per-epoch collate+augment ≈ 20 min on CPU; CUDA ctc with zero_infinity falls back to slow kernel). Try `F.ctc_loss` on CPU, precompute augmentation, or run fewer epochs (e.g. 4 more). Evaluate all 5 benchmarks, export ONNX FP16-weights, deploy to `ext_runtime\ocr_core\models\turath\v1.onnx` only if better than baseline (backup: `backups\v1_baseline.onnx`).
2. **Nuqta-4B**: run `train_nuqta_qlora.py` (not yet executed): before-benchmark, 4-bit QLoRA r=24, merge BF16, `convert_hf_to_gguf.py`, `llama-quantize Q4_K_M`, deploy to `ext_runtime\ocr_core\models\nuqta\nuqta-ocr-4b-Q4_K_M.gguf`, after-benchmark. Keep baseline if no improvement.
3. **Verify**: `shamela_ocr_worker --command self-check --deep-vlm`; full `vlm_max` on 113353.pdf and the 128-page PDF; check cover, blank p.2, honorifics p.10, kashida poetry p.17, p.37, manuscripts pp.121–122 (42° marginalia).
4. **Finish**: Desktop shortcut `المكتبة الشاملة المطورة 3.2.lnk` -> `D:\Shamela-Mutawwara-3.2\shamela.exe`; SQLite `PRAGMA integrity_check`; delete temp caches; commit results to this repo.

## Rules
Accuracy over speed; Arabic replies; never touch 3.1; keep Layer 2 immutable; never delete `library.zip.orig`; no secrets in git; files <100MB (gguf ignored).
## Dataset audit (post-hoc, done after handoff v1)
Audit of all 9 splits: every image exists, UTF-8 text valid (no U+FFFD), Arabic ratio OK.
Found contamination: lines sharing >=8-gram (diacritics stripped) with تواتر القرآن.txt (e.g. 1193 train, 95 val). These were REMOVED (backups in datasets/_backup_pre_dedup). Final counts: Waraqa train 22243, val 1939, hard_turath 911, manuscript 699, print 684, patsocr 500; Nuqta train 5519, val 471, test 512 (see training/dataset_summary.json).
`cached_waraqa_datasets.pt` was deleted; train_waraqa.py rebuilds it (~minutes) from labels.tsv. The epoch-2 checkpoint was trained on the pre-dedup data (minor contamination): re-evaluate it, and keep leakage in mind when reporting 113353 results.
