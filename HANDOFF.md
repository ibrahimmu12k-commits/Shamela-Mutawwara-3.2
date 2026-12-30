# HANDOFF — المكتبة الشاملة المطورة 3.2 (اقرأ كاملًا قبل أي عمل)

## 0. طبيعة هذا المستودع
المستودع يحتوي الآن **المكتبة الشاملة المطورة 3.2 كاملة** (التطبيق، قواعد البيانات، ext_runtime مع بايثون، النماذج الصغيرة) بمساراتها الأصلية، إضافة إلى مجلد 	raining/ (سكربتات التدريب) وdocs/ وهذا الملف. **المستثنى فقط**: ملفات Nuqta بصيغة *.gguf (4GB، أكبر من حد GitHub)، وهي موجودة محليًا في D:\Shamela-Mutawwara-3.2\ext_runtime\ocr_core\models\nuqta\ ومصدرها 3.1 (راجع Assemble-Nuqta-Models.cmd)، وبيئة التدريب env وصور البيانات (أعد توليدها بسكربتات 	raining/). الملف layout.onnx (164MB) مخزّن عبر Git LFS (نفّذ git lfs install قبل الاستنساخ). النسخة العاملة المحلية: D:\Shamela-Mutawwara-3.2 وبيئة التدريب D:\shamela-3.2-training (venv، datasets، nuqta_4b_hf، llama_tools، heritage_fonts، runs، backups). الأصل للقراءة فقط (لا تعدّله): C:\Users\ibrah\OneDrive\Desktop\Shamela-Mutawwara-3.1 وD:\Shamela-Mutawwara-3.1. المجلد المحلي D:\Shamela-Mutawwara-3.2 هو نفسه مستودع git (origin جاهز)، فارفع منه مباشرة.

## 1. الصلاحيات
أنت مخوَّل بالكامل بتعديل الملفات في المسارين المحليين أعلاه (3.2 فقط) وبعمل `git commit` و`git push` إلى `main` في هذا المستودع: https://github.com/ibrahimmu12k-commits/Shamela-Mutawwara-3.2 . بيانات الدخول محفوظة في Windows Credential Manager (git credential manager)، فلا تطلب رمزًا ولا تكتب أسرارًا في أي ملف. هوية الالتزام: `ibrahimmu12k-commits <ibrahimmu12k-commits@users.noreply.github.com>`. ارفع كل ملف تعدّله أو تنشئه بعد كل مرحلة منجزة (commit صغير ورسالة واضحة)، وتأكد أن كل ملف أقل من 100MB (ملفات `*.gguf` وvenv مستثناة في `.gitignore`؛ لا ترفع onnx أكبر من 95MB). مستودع الرفع المحلي المجهّز: `D:\shamela-3.2-github-export` (فيه .git وorigin جاهز؛ انسخ ملفاتك المعدّلة إليه بمساراتها النسبية ثم ارفع).

## 2. هدف المشروع
ترقية «المكتبة الشاملة المطورة 3.1» إلى 3.2 بضبط (fine-tune) نموذجي OCR على التراث العربي (تشكيل مركّب، كشيدة، صيغ تعظيمية مخطوطة، مخطوطات قديمة): **Waraqa v1** (نموذج أسطر CTC بصيغة ONNX) و**Nuqta-Arabic-OCR-4B** (نموذج رؤية-لغة بصيغة GGUF، أعلى دقة). ثم اختبار شامل على كتاب «تواتر القرآن». المطلوب: نص بلا أخطاء إملائية ولا زيادة ولا نقص. الدقة مقدَّمة على السرعة.

## 3. ما أنجزه الذكاء الاصطناعي السابق — لا تُعده ولا تعدّله ولا تتراجع عنه
1. **التجهيز**: نُسخت 3.1 إلى 3.2. بيئة تدريب CUDA معزولة (torch 2.14.1+cu126، transformers 5.27.1، peft 0.22، bitsandbytes 0.51، onnx، onnxruntime، rapidfuzz...) على RTX 4050 بذاكرة 6GB. نُزّلت أوزان Nuqta-4B في `nuqta_4b_hf` (و`model.safetensors.index.json` نُقل عمدًا إلى `.bak_mtp`)، وأدوات llama.cpp الإصدار b13714 في `llama_tools` (المطابق لـ llama-server المرفق)، وأوزان Waraqa الأساس في `waraqa_base`، و50 خطًا عربيًا، ومجموعة Muharaf للمخطوطات. نُشر `couplets.onnx` و`layout.onnx` في `ext_runtime\ocr_core\models\turath\` وأُضيفت وحدات waraqa 0.1.2 الناقصة مع الإبقاء على ملفي DirectML المخصصين `_onnx.py` و`book\geometry.py`.
2. **البيانات** (`training/build_dataset.py` و`enrich_real_corpora.py`، التصيير بـ PyMuPDF insert_htmlbox لأن Pillow على ويندوز بلا libraqm): بيانات Waraqa وNuqta في `D:\shamela-3.2-training\datasets`. بعد فحص لاحق حُذفت كل الأسطر التي تشترك مع «تواتر القرآن.txt» بمقطع **8 كلمات متتالية فأكثر** (بعد تجريد التشكيل) وكذلك الأسطر غير العربية؛ النسخ الاحتياطية في `datasets\_backup_pre_dedup`. الأعداد النهائية (Waraqa: train 22243، val 1939، hard_turath 911، manuscript 699، print 684، patsocr 500. Nuqta: train 5519، val 471، test 512) في `training/dataset_summary.json`. لا تعد بناء البيانات إلا لعيب مؤكد؛ وإن أضفتَ بيانات فطبّق مرشح الـ8 كلمات نفسه. ملف `cached_waraqa_datasets.pt` حُذف عمدًا ويُعاد بناؤه تلقائيًا من `labels.tsv` عند تشغيل `train_waraqa.py`.
3. **الكود** (تم التحقق من الصياغة): 
   - `ext_runtime/ocr_core/manuscript_reader.py` (جديد): فصل العناوين والحواشي المطبوعة، تحييد بقع الميكروفيلم، عزل الحاشية المائلة (42° في ص121) وتعديل الميل، تقطيع الصفحة لأشرطة 4–5 أسطر بدقة 500 DPI، إزالة تكرار الدرزات.
   - `turath.py`: دمج قارئ المخطوطات وcouplets.onnx وlayout.onnx، وإجماع Waraqa مع VLM (`_refine_vlm_with_waraqa_consensus`) مع حماية الصيغ التعظيمية، وإصلاح `ValueError("no lines")`، الإصدار 3.2.0.
   - `vlm_local.py`: سقف رموز تكيفي. `preprocess_heritage.py`: إصلاح الصفحة الفارغة ذات الذرّة الواحدة وتوسيع جسر خط الحاشية المتقطع. `ocr_tuning.json`: الإصدار 3.2.0 و`vlm_max_target_dpi: 500`.
   - `shamela_ocr_worker.py` و`layers_store.py` (في `ext_runtime/src` وفي `app/win/64/112/lib/shamela_ext`، **النسختان متطابقتان**): إصلاح خطأ `[Errno 22] Invalid argument` في ويندوز (`emit` و`_safe_fsync`).
   - علامة 3.2 في `bootstrap.py` و`ui_add_books.py` و`abl_bridge/downloader_ui.py` و`Setup-And-Launch.cmd` و`README.md`.
4. **Waraqa (جزئي)**: أُكمل epochان من عشرة؛ خطأ التحقق CER الصارم انخفض من 12.66% إلى 6.97%. نقطة التدريب: `training/waraqa-fp32-epoch2.safetensors` (حجمها 47MB؛ دُرّبت قبل تنظيف التسرب فأعد تقييمها). خط الأساس (CER صارم %): val 12.66، hard_turath 5.30، manuscript 32.25، print 2.78، patsocr 1.82 (هذه الأرقام على بيانات التقييم القديمة قبل التنظيف، فأعد قياس الأساس على الأقسام الجديدة). النسخة الأصلية من النموذج: `D:\shamela-3.2-training\backups\v1_baseline.onnx`.
5. **Nuqta**: السكربت `train_nuqta_qlora.py` جاهز ولم يُشغَّل قط. نسخ GGUF الأصلية الأربع موجودة في `ext_runtime\ocr_core\models\nuqta\` (مصدرها 3.1).

## 4. المتبقي — بالترتيب
**(أ) Waraqa**: ضع نقطة epoch 2 في `D:\shamela-3.2-training\runs\waraqa_3.2\waraqa-fp32.safetensors` إن لم تكن موجودة. شغّل `D:\shamela-3.2-training\venv\Scripts\python.exe -u D:\shamela-3.2-training\train_waraqa.py` (يضبط `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)، وهو يستأنف من النقطة. عنق الزجاجة: التضخيم وتجهيز الدفعات (~20 دقيقة/epoch على CPU) وCTC على CUDA مع zero_infinity يرجع لنواة بطيئة؛ جرّب CTC على CPU أو احسب التضخيم مسبقًا. قيّم على الأقسام الخمسة قبل/بعد، وصدّر ONNX بأوزان FP16، وانشر في `ext_runtime\ocr_core\models\turath\v1.onnx` **فقط إن تحسّنت النتائج ولم تسُؤ أي مجموعة**. إن بقي الملف أقل من 95MB فيمكن رفعه.
**(ب) Nuqta-4B**: شغّل `train_nuqta_qlora.py` بنفس الـvenv: قياس قبل التدريب على Vulkan، QLoRA بدرجة 24 بتكميم NF4 مع تجميد `model.visual`، دمج BF16 على CPU، `convert_hf_to_gguf.py --outtype bf16`، `llama-quantize.exe Q4_K_M`، نشر في `ext_runtime\ocr_core\models\nuqta\nuqta-ocr-4b-Q4_K_M.gguf`، قياس بعد التدريب. أبقِ الملف الأصلي (النسخة الاحتياطية في `backups`) إن لم يتحسن.
**(ج) التحقق الشامل**: من `D:\Shamela-Mutawwara-3.2\ext_runtime`: 
`python\python.exe src\shamela_ocr_worker.py --command self-check --deep-vlm` ثم 
`python\python.exe src\shamela_ocr_worker.py --command extract-pages --pdf <PDF> --pages all --mode vlm_max --out-json <out.json>`. 
الملفات: `C:\Users\ibrah\OneDrive\Desktop\Shamela-Mutawwara-3.1\pdf\1104 الحر العاملي\تواتر القرآن\113353.pdf` (للقراءة فقط)، وملف الـ128 صفحة `C:\Users\ibrah\.gemini\antigravity\brain\6aaaa571-0708-4c9c-8684-e5215a897d7f\.user_uploaded\media_1798545472393_0d2cab00.pdf`، والنص المرجعي `C:\Users\ibrah\OneDrive\Documents\Skydive\تواتر القرآن.txt`. افحص: الغلاف، الصفحة 2 الفارغة، الصيغ التعظيمية ص10، الشعر بالكشيدة ص17، الشدة مع الكشيدة ص37، المخطوطتين ص121–122 (والحاشية المائلة 42° في ص121). احسب CER مقابل النص المرجعي وأصلح أي خطأ في الكود لا في بيانات الاختبار.
**(د) الإنهاء**: أنشئ اختصار سطح المكتب «المكتبة الشاملة المطورة 3.2.lnk» → `D:\Shamela-Mutawwara-3.2\shamela.exe`، شغّل `PRAGMA integrity_check` على قواعد SQLite، نظّف الملفات المؤقتة، وارفع النتائج والتعديلات إلى المستودع.

## 5. قيود صارمة
- لا تلمس نسخة 3.1 ولا 3.0 وما قبلها.
- مجلد `shamela_ext` يعمل على Python 3.7 مع PySide2: لا `:=` ولا `str | None`. أما `ext_runtime` فيعمل على Python 3.12. حافظ على تطابق `layers_store.py` في النسختين.
- لا تحذف `library.zip.orig`، ولا تعدّل الطبقة الثانية (Layer 2) في `layers_store` فهي غير قابلة للتعديل.
- لا تكتب أسرارًا في أي ملف. 
- أجب بالعربية، واذكر النتائج بأرقام صريحة، ولا تدّعِ نجاحًا لم تتحقق منه.

