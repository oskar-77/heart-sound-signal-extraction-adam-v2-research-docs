# Heart Sound Signal Extraction with Central Filters, Fingerprints, and Adam

[![Repository](https://img.shields.io/badge/repository-public-brightgreen)](https://github.com/oskar-77/heart-sound-signal-extraction-adam-v2-research-docs)
[![Documentation](https://img.shields.io/badge/documentation-Arabic%20research%20reports-blue)](docs/research_ar/00_index.md)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Dataset](https://img.shields.io/badge/dataset-1%2C000%20WAV%20recordings-6f42c1)](data/README.md)
[![Internal evaluation](https://img.shields.io/badge/v6.3%20internal%20accuracy-97.00%25-2ea44f)](docs/research_ar/03_experiments_and_results_ar.md)
[![External evaluation](https://img.shields.io/badge/PhysioNet%20zero--shot%20balanced%20accuracy-43.00%25-d73a49)](docs/research_ar/03_experiments_and_results_ar.md)


## البحث العلمي العربي الموحد

النسخة الأساسية للقراءة والمراجعة موجودة في صفحة واحدة: [فتح البحث العربي الموحد](docs/research_ar/unified_arabic_research_paper.md). تتضمن الصفحة الملخص، البيانات، المنهجية، المعادلات الرياضية بصيغة LaTeX، النتائج، المناقشة، القيود، والمراجع، مع الصور والمخططات المضمنة مباشرة.

![المخطط العام للمنهجية](docs/research_ar/figures/methodology_flow.png)

![مقارنة الأداء والمتانة للضوضاء](docs/research_ar/figures/fig_internal_comparison_noise.png)

## شرائح Jupyter عربية لخوارزمية v6.3

أضيف دفتر شرائح قابل للتنفيذ يشرح المسار الكامل من WAV إلى الميزات الإقليمية واختيار المصنف والنتائج الخارجية، مع معادلات LaTeX، شجرة ملفات نصية ومرئية، ورسوم جميع مراحل الخوارزمية. يعمل الدفتر في وضعين: إعادة التشغيل الكامل عند توفر `data/extracted/`، أو العرض من ملفات CSV/JSON/PNG المحفوظة عند غياب البيانات الخام.

- [دفتر الشرائح المصدر](notebooks/v6_3_algorithm_slides_ar.ipynb)
- [دفتر الشرائح المنفذ مع المخرجات](notebooks/v6_3_algorithm_slides_ar_executed.ipynb)
- [مخطط شجرة المشروع](docs/research_ar/figures/project_tree.png)

## Unified Benchmark مستقل لخوارزمية v6.3

أضيف مجلد Benchmark مستقل لا يكتب فوق نسخة v6.3 الأصلية أو نتائجها. يحتوي على نسخة مجمدة من الكود، إعدادات مركزية قابلة للقراءة الآلية، snapshot للنتائج الأصلية، تدقيق تسرب، وتشغيل Track A بعد استخراج ملفات WAV. لم تُنتج التجربة الجديدة أرقامًا بعد لأن الأرشيفات موجودة دون استخراج في checkout الحالي؛ كما أن معرفات المرضى غير متوفرة، لذلك لا يُدّعى patient-level validation.

- [README الخاص بالـ Benchmark](benchmarks/unified_benchmark_v6_3/README.md)
- [إعدادات Benchmark](benchmarks/unified_benchmark_v6_3/configs/benchmark_config.json)
- [MANIFEST التتبع](benchmarks/unified_benchmark_v6_3/MANIFEST.md)
- [قيود المقارنة](benchmarks/unified_benchmark_v6_3/limitations_and_non_comparability.md)

مشروع لمعالجة وتصنيف أصوات القلب الحقيقية باستخدام الفلاتر والبصمات المحلية، مع سجل مقارن للإصدارات التجريبية. تعتمد نسخ التطوير المبكرة على Adam المطبق يدويًا باستخدام NumPy، بينما تستخدم النسخة البحثية v6.3 قوالب إقليمية ومصحح Extra Trees دون Adam.

## البيانات والفئات

يستخدم المشروع 1,000 ملف WAV حقيقياً، بمعدل أخذ عينات أصلي 8 kHz، موزعة بالتساوي على خمس فئات:

- `AS`: Aortic Stenosis
- `MR`: Mitral Regurgitation
- `MS`: Mitral Stenosis
- `MVP`: Mitral Valve Prolapse
- `N`: Normal

## تجربة v4 التاريخية

يستخدم v4 تقسيمًا طبقيًا بنسبة 40% تدريب و60% اختبار، أي 80 ملف تدريب و120 ملف اختبار لكل فئة. لا تُستخدم ملفات الاختبار في بناء الفلاتر أو تدريب Adam.

| القياس | النتيجة |
|---|---:|
| 5-fold cross-validation على التدريب | 67.0% ± 4.9% |
| baseline للبصمات/الفواصل على الاختبار | 56.7% |
| Adam لأوزان المقاييس على الاختبار | **57.2%** |
| دقة التدريب النهائية | 68.5% |

### v5: Adaptive Local Signature Voting

أضيف في v5 بحث البصمة المحلية، نافذة بحث تتكيف مع الميل وتغير التردد وكثافة النشاط، تصويت موزون، تجميع تعاوني يحافظ على الاستمرارية، ودمج `Small + Medium + Large + Global`. في أول اختبار كامل كانت النتائج: baseline = 36.2%، وAdam fusion = 43.7%، و5-fold CV = 45.5% ± 8.3%. هذه النتيجة أقل من v4، ولذلك تُسجل v5 كإصدار تجريبي صريح لا كتحسين نهائي؛ السبب المرجح أن التطبيع الحالي لدرجات التصويت والبحث المحلي يضيف ضوضاء ويجعل بعض المستويات، خصوصاً global، مهيمنة على القرار. النتائج الكاملة موجودة في `results/v5/`.

### تجربة ثنائية: طبيعي مقابل غير طبيعي

جُرّبت فلاتر v6 على فئتين فقط (`N` مقابل `AS/MR/MS/MVP`) بتقسيم 70/30. ظهرت دقة Adam = 80.3% وCV = 80.6%، لكن هذا الرقم مضلل بسبب عدم توازن الاختبار: 240 غير طبيعي مقابل 60 طبيعي. صنف النموذج 240/240 من غير الطبيعي بشكل صحيح، لكنه صنف 1/60 فقط من الطبيعي بشكل صحيح. لذلك كانت `abnormal recall = 100%`، و`normal specificity = 1.7%`، و`Balanced Accuracy = 50.8%`. لا تعتبر التجربة نجاحًا؛ يجب استخدام class weights أو عينة متوازنة وعتبة قرار مضبوطة.

### v6: Density-Bounded Connected Filters

ينفذ v6 الوصف الجديد لبناء الفلتر: تمديد زمني محافظ، توحيد السرعة/التردد/السعة والزمن، قص الصمت، ثم 1,024 نقطة موحدة لكل التسجيلات. لكل فئة يحسب المركز، المجال الأدنى/الأعلى، كثافة النقاط، وثقة النقطة (high/medium/low) واتصالها بالنقاط المجاورة. بعد ذلك تطبق الفلاتر الخمسة على كل صوت، ويتعلم Adam بالدفعات الصغيرة أوزان المركز والمجال والكثافة والاستمرارية والشكل والطيف.

| قياس v6 | النتيجة |
|---|---:|
| v6 baseline | 46.7% |
| v6 Adam mini-batch | **60.3%** |
| v6 5-fold CV | 58.0% ± 7.5% |

حقق v6 تحسناً قدره 3.1 نقاط مئوية على v4 في الاختبار نفسه، مع 238 خطأ من 600. لا يزال الفرق بين CV والاختبار يتطلب مزيداً من التحقق، لذلك تم حفظ v6 كتجربة قابلة لإعادة التشغيل في `results/v6/`.

#### v6 بإعداد 70/30

أعيد تشغيل v6 نفسه بخلط مضبوط وتقسيم 70% تدريب و30% اختبار: 700 تدريب و300 اختبار، بواقع 140/60 لكل فئة. حقق baseline = 44.3%، وAdam mini-batch = **57.7%**، و5-fold CV = 61.1% ± 4.2%، مع 127 خطأ. دقة الفئات كانت AS = 73.3%، MR = 70.0%، MS = 31.7%، MVP = 13.3%، وN = 100%. هذه النتائج محفوظة مستقلة في `results/v6_70_30/`.

### v6.1: Alignment-Aware Multi-Prototype Signature Filter

تطبق v6.1 المتطلبات الموسعة: استخراج دورات منفصلة، محاذاة مقطعية بأربع مناطق، حتى ثلاثة نماذج أولية لكل فئة، Medoid حقيقي، median/MAD وq05/q95، درجات احتمالية robust، قياس الشكل والاستمرارية والطيف، ومعايرة درجات تعتمد على التدريب فقط. نجحت عملية استخراج دورة صالحة لكل الملفات الألف، بمتوسط 2.157 دورة وجودة 0.781. على اختبار ثابت 70/30 حقق baseline المعاير 74.0%، وAdam = 71.0%، مع Balanced Accuracy مساوية للدقة وMacro-F1 = 69.85%. حقق 5-fold CV على مستوى التسجيل 73.4% ± 2.4% وMacro-F1 متوسطه 72.88%. النتيجة تعني أن التحسن جاء أساسًا من التمثيل والمحاذاة والمعايرة؛ Adam الحالي لم يتفوق على baseline، ولذلك لا يُعرض كتحسين نهائي. التقرير الكامل في `results/v6_1_aligned_prototypes/v6_1_final_report.md`.

#### v6.1-final: مصنف على درجات البصمات المحلية

لأن الخطأ الخماسي تركز في MVP/MS/MR، حُفظت درجات كل مقياس لكل فئة في `detailed_metric_scores.csv`، ثم جُرّبت مصنفات متعددة فوق هذا التمثيل دون تغيير مبدأ الفلاتر والبصمات. تم اختيار الخوارزمية باستخدام 5-fold stratified CV داخل ملفات التدريب السبعمائة فقط، ثم أُعيد تدريبها على التدريب الكامل واختُبرت مرة واحدة على 300 ملف الاختبار.

| الخوارزمية | CV Macro-F1 | اختبار Accuracy | اختبار Balanced Accuracy | اختبار Macro-F1 |
|---|---:|---:|---:|---:|
| HistGradientBoosting **(المعتمدة)** | 93.94% ± 2.70% | **91.67%** | **91.67%** | **91.61%** |
| Extra Trees | 93.22% ± 1.09% | 92.33% | 92.33% | 92.29% |
| Random Forest | 93.05% ± 2.19% | 91.33% | 91.33% | 91.27% |
| RBF-SVM | 91.94% ± 1.71% | 91.33% | 91.33% | 91.29% |
| Logistic Regression | 87.44% ± 2.19% | 90.00% | 90.00% | 89.97% |
| Linear SVM | 86.66% ± 3.93% | 87.67% | 87.67% | 87.59% |

اعتمدت `HistGradientBoosting` لأن الاختيار تم مسبقًا وفق متوسط Macro-F1 في التحقق المتقاطع، لا وفق نتيجة الاختبار. تفوق Extra Trees على مجموعة الاختبار في هذه العينة، لكنه لم يكن الفائز في CV؛ لذلك لا يجوز استبدال المصنف المختار به دون تجربة تحقق جديدة. Recall للمصنف المعتمد: AS = 93.33%، MR = 93.33%، MS = 88.33%، MVP = 83.33%، N = 100%. هذه نتيجة بحثية على نفس مصدر البيانات وليست تحققًا سريريًا.

لتكرار المقارنة:

```bash
python scripts/compare_v61_classifiers.py
```

وتوجد النتائج في `results/v6_1_classifier_comparison/`، بما فيها `cross_validation_summary.csv` و`test_comparison.csv` و`test_recall_by_class.csv` و`comparison_summary.json`.

### v6.2 بدون Adam: تضييق التداخل وتقوية الاستمرارية

اختبرت v6.2 فرضية تقليل انتشار المناطق المتداخلة بين الفئات، مع تقوية ميزة استمرارية الشكل. أُلغي Adam بالكامل من هذه النسخة. جُربت ست تركيبات لعامل تضييق حدود `q05/q95` وعامل الاستمرارية، واختيرت التركيبة والمصنف بواسطة 5-fold CV داخل التدريب فقط.

| العنصر المختار | القيمة |
|---|---:|
| عامل تضييق المجال | 0.85 |
| عامل تقوية الاستمرارية | 1.25 |
| المصنف المختار حسب CV | HistGradientBoosting |
| CV Macro-F1 | **94.03% ± 1.62%** |
| اختبار Accuracy | **93.33%** |
| اختبار Balanced Accuracy | **93.33%** |
| اختبار Macro-F1 | **93.34%** |

ارتفع Recall لفئة MVP إلى 88.33%، مقارنة بـ83.33% في v6.1-final. حقق Extra Trees في الاختبار 93.67%، لكنه لم يكن الأفضل في CV، لذلك لم يُعتمد لتجنب اختيار المصنف بناءً على الاختبار. التفاصيل في `docs/v6_2_no_adam_report.md`، والتشغيل عبر:

```bash
python scripts/run_v6_2_no_adam.py
```

### v6.3: المصحح الإشرافي الإقليمي لمناطق الالتباس

تطور v6.3 الفكرة إلى معايرة محلية لكل منطقة زمنية. تقسم الدورة إلى `S1` و`Systole` و`S2` و`Diastole`، وتُحسب داخل كل منطقة المقاييس الخمسة للبصمة، ثم تُضاف فروق الاستمرارية بين المناطق. بعد ذلك يتعلم مصحح إشرافي من هذه الدرجات الإقليمية، دون استخدام Adam، وتُعاد معايرة prototypes والمجالات داخل كل طية تدريبية.

اختار 5-fold CV إعداد تضييق 30% للمجال مع تقوية الاستمرارية ×1.50 ومصنف Extra Trees:

| القياس | النتيجة |
|---|---:|
| CV Macro-F1 | **95.68% ± 0.94%** |
| اختبار Accuracy | **97.00%** |
| اختبار Balanced Accuracy | **97.00%** |
| اختبار Macro-F1 | **96.99%** |
| MS Recall | **96.67%** |
| MVP Recall | **95.00%** |

أصبحت الأخطاء المتبقية سبعة فقط، وأكبرها `MR→MVP = 3`، مع خطأ واحد فقط في كل اتجاه بين `MS` و`MVP`. التشغيل:

```bash
python scripts/run_v6_3_regionwise_corrector.py
```

التفاصيل والرسم في `docs/v6_3_regionwise_corrector_report.md` و`results/v6_3_regionwise_corrector/v6_3_confusion_matrix.png`.

قياس التشغيل الفعلي على بيئة CPU من 6 أنوية ARM Neoverse-N1: استخراج الدورات = 78.1 ثانية، و5-fold CV مع إعادة بناء prototypes والمعايرة = 281.3 ثانية، وتجهيز الميزات النهائية = 22.8 ثانية، وتدريب المصححات الثلاثة = 3.0 ثوانٍ، والاختبار = 0.15 ثانية، والزمن الكلي = 386.1 ثانية. ذروة ذاكرة عملية Python = 590.2 MB. لا توجد GPU؛ التشغيل CPU فقط. الحد الأدنى العملي المقترح 2 GB RAM و2 CPU cores. التفاصيل في `docs/v6_3_resource_profile.md` و`results/v6_3_regionwise_corrector/v6_3_resource_profile.json`.

### v7: Mixed 70/30 Sequential Acceptance

يستخدم v7 خلطًا مضبوطًا للبيانات وتقسيمًا بنسبة 70% تدريب و30% اختبار، أي 140 تدريبًا و60 اختبارًا لكل فئة. بدأ التدريب من أوزان v6، ثم عالج التسجيلات بالتتابع. لا يُقبل تحديث إلا إذا أصبح التسجيل الحالي صحيحًا ولم تنخفض دقة مجموعة التدريب الكاملة. النتيجة النهائية: دقة التدريب 62.1%، ودقة الاختبار 57.7%، وهي نفس دقة v6 mini-batch على هذا التقسيم؛ قُبل تحديث واحد فقط ورُفضت 699 محاولة حمايةً للدقة السابقة. هذه النتيجة تثبت عدم التراجع، لكنها تكشف أن بوابة القبول الصارمة تحتاج لاحقًا إلى قبول تحسن موزون مع سقف تراجع صغير، وإلا ستمنع التعلم تقريبًا. التفاصيل والـtrace في `results/v7/`.

### v7.1: Tolerant Acceptance Gate

أعيد تشغيل التدريب التسلسلي مع السماح بتراجع قدره 0.5 نقطة مئوية في دقة التدريب مقابل تصحيح الصوت الحالي. لم تتغير النتيجة: التدريب 62.1%، الاختبار 57.7%، تحديث مقبول واحد و699 مرفوضًا. هذا يوضح أن تحديثات Adam المرشحة لم تكن تصحح الصوت الحالي دون خسارة تتجاوز الهامش؛ المشكلة في اتجاه التحديث/تمثيل المقاييس وليست في قيمة البوابة وحدها. التفاصيل في `results/v7_1/`.

هذه النتيجة أكثر تحفظاً من تجربة الإصدار السابق ذات تقسيم 80/20، وتوضح أن خفض بيانات التدريب مع اختبار أكبر يقلل خطر إخفاء التعميم الضعيف. عدد أخطاء v4 هو 257 من أصل 600 ملف اختبار. لا تمثل النتائج تشخيصاً طبياً.

## ما الذي يفعله v4؟

1. يحول التسجيل إلى mono، يزيل الانحياز البطيء، يطبع السعة، يمرر band-pass تقريبيًا 25–1000 Hz، ويحسب غلاف Hilbert وغلاف الطاقة الناعم.
2. يحدد بداية النشاط الصوتي ويقص الصمت. يستخدم كاشف قمم مستوحى من عائلة Springer/Schmidt، مع fallback قائم على فترة غلاف الطاقة عند عدم كفاية القمم.
3. يقدّر الفترة وBPM ومدة ثلاث نبضات، ثم يعيد أخذ العينات إلى محور زمني موحد من 1024 نقطة.
4. يبني لكل فئة بصمة مركزية ونطاقات min/max وquantile من أصوات التدريب فقط.
5. يقيس البصمة بمقاييس متعددة: `local_shape`, `phase_axis`, `amplitude`, `derivative`, `interval`, `spectral`. كما يستخدم بصمات محلية متعددة المقاييس بأحجام `[7, 15, 31, 63, 127]` نقطة.
6. يدرّب أوزان المقاييس الخاصة بكل فئة باستخدام Adam، ثم يقارن baseline بالنتيجة المتعلمة ويصدر مصفوفة الالتباس وتحليل الملفات الملتبسة.

> تقسيم Springer/Schmidt في v4 هو تنفيذ Python مستوحى من العائلة المنهجية مع fallback عملي، وليس تشغيل MATLAB HSMM الأصلي حرفياً. الكود الأصلي محفوظ في `data/archives/Code.rar`.

## بنية المستودع

```text
notebooks/04_v4_fingerprint_springer_schmidt_cv.ipynb
notebooks/04_v4_fingerprint_springer_schmidt_cv_executed.ipynb
results/v4/                         # CSV وJSON للمعالجة وCV والأخطاء والأوزان
results/                             # نتائج الإصدارات السابقة
 data/archives/                       # أرشيفات البيانات والكود الأصلي
 docs/algorithm.md                    # الشرح الرياضي والتشغيلي
 scripts/                             # سكربتات الاستخراج والتشغيل
 requirements.txt
```

## التثبيت

```bash
git clone https://github.com/oskar-77/heart-sound-signal-extraction-adam.git
cd heart-sound-signal-extraction-adam
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name heart-sound-adam
```

استخرج الأرشيفات إلى `data/extracted/` عبر:

```bash
bash scripts/extract_dataset.sh
```

أو عيّن مسار البيانات:

```bash
export HEART_SOUND_DATA_ROOT="$PWD/data/extracted"
```

## التشغيل

```bash
jupyter lab
```

افتح دفتر v4 المنفذ أو أعد تشغيل `04_v4_fingerprint_springer_schmidt_cv.ipynb`. ينتج الدفتر الرسومات الأصلية الخاصة بالمقارنة، ورسومات المعالجة والبصمات، ومنحنى Adam، ومصفوفة الالتباس، وتحليل الأخطاء، والملفات التالية داخل `results/v4/`:

- `v4_preprocessing_metrics.csv`
- `v4_cross_validation.csv`
- `v4_learned_metric_weights.csv`
- `v4_error_analysis.csv`
- `v4_train_manifest.csv` و`v4_test_manifest.csv`
- `v4_adam_history.csv`
- `v4_summary.json`

## المصدر والتنبيه

المصدر الأصلي للبيانات والكود هو [المستودع الأصلي](https://github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features-) والبحث: Yaseen, Son, and Kwon, *Applied Sciences*, 2018, 8(12), 2344. يرجى احترام شروط النشر وإعادة التوزيع. المشروع بحثي وتعليمي فقط وليس جهازًا طبياً ولا يقدم تشخيصاً.

## التوثيق البحثي العربي

أُضيفت حزمة توثيق بحثي عربية مستقلة في [`docs/research_ar/00_index.md`](docs/research_ar/00_index.md). تفصل الحزمة بين استكشاف المستودع، وإعادة بناء المنهجية، وتدقيق التجارب، ومراجعة الأدبيات، ومسودة البحث، والتحكيم العلمي، وسجل التتبع. الحكم الأساسي فيها أن v6.3 مع Extra Trees حققت 97% داخل تقسيم Yaseen المسجل، بينما بلغ اختبار التعميم الخارجي الثنائي على PhysioNet 43% Balanced Accuracy.
