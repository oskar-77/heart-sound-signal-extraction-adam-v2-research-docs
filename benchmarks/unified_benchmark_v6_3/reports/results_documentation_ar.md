# توثيق نتائج Unified Benchmark للنسخة التطويرية v6.3

## 1. حالة التنفيذ

تم تنفيذ Unified Benchmark على بيانات Yaseen المستخرجة من أرشيفات RAR. النسخة المستخدمة مستقلة عن النسخة الأصلية من v6.3، والنتائج الجديدة محفوظة في مجلدات منفصلة.

- حالة Track A: مكتمل.
- عدد ملفات WAV: 1,000.
- الفئات: AS وMR وMS وMVP وN.
- عدد التسجيلات لكل فئة: 200.
- معدل العينة: 8 kHz.
- القنوات: Mono.
- seed: 42.
- التقسيم: 700 تدريب و300 اختبار.
- التحقق المتقاطع: 5-fold داخل بيانات التدريب فقط.
- أبعاد متجه ميزات v6.3: 135.
- معرفات المرضى: غير متوفرة في المستودع، لذلك لم ينفذ Track B patient-aware.

## 2. نتيجة v6.3 الجديدة

اختار التشغيل إعداد `tight070_cont150` وخوارزمية Extra Trees اعتمادًا على متوسط Macro-F1 في CV التدريبية فقط.

| المقياس | نتيجة CV | نتيجة الاختبار |
|---|---:|---:|
| Accuracy | 95.71% ± 0.87% | 97.00% |
| Balanced Accuracy | 95.71% ± 0.87% | 97.00% |
| Macro-F1 | 95.68% ± 0.94% | 96.99% |

مصفوفة الالتباس على الاختبار، بترتيب الفئات `AS, MR, MS, MVP, N`:

```text
[[60, 0, 0, 0, 0],
 [ 1,56, 0, 3, 0],
 [ 0, 1,58, 1, 0],
 [ 1, 1, 1,57, 0],
 [ 0, 0, 0, 0,60]]
```

## 3. نتائج الطرق المرجعية المعاد تنفيذها

تم تشغيل الطريقتين على نفس تقسيم التدريب والاختبار.

| الطريقة | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|
| MFCC + DWT-style + RBF-SVM | 94.67% | 94.67% | 94.65% |
| RQA + KNN | 84.00% | 84.00% | 83.31% |

نتائج CV للطرق المرجعية:

| الطريقة | متوسط Accuracy | متوسط Balanced Accuracy | متوسط Macro-F1 |
|---|---:|---:|---:|
| MFCC + DWT-style + RBF-SVM | 94.00% ± 1.93% | 94.00% ± 1.93% | 93.99% ± 1.94% |
| RQA + KNN | 82.71% ± 1.28% | 82.71% ± 1.28% | 82.34% ± 1.36% |

هذه الطرق هي إعادة تنفيذ داخل المشروع مستوحاة من الوصف المرجعي، وليست نسخًا من كود المؤلفين الأصليين.

## 4. الخوارزميات والإعدادات التي نُفذت فعليًا

### خط v6.3

1. قراءة WAV وتحويله إلى إشارة أحادية وتوحيد القياس.
2. ترشيح Band-pass واستخراج الغلاف باستخدام Hilbert.
3. اكتشاف الدورات القلبية وإعادة تشكيل كل دورة إلى 512 عينة.
4. تقسيم الدورة إلى أربع مناطق: S1 وSystole وS2 وDiastole.
5. حساب خمس عائلات تشابه لكل منطقة: robust probability وquantile inside وshape وcontinuity وspectral.
6. بناء نماذج prototypes من بيانات التدريب فقط.
7. إنشاء متجه v6.3 بطول 135 ميزة، يتضمن درجات المناطق وهوامش الاستمرارية والفروق الزمنية.
8. اختبار ثلاثة مصنفات: Extra Trees، وRBF-SVM، وHistGradientBoosting.
9. اختبار ثلاثة إعدادات للمعايرة:

| اسم الإعداد | tightening factor | continuity boost |
|---|---:|---:|
| `tight070_cont150` | 0.70 | 1.50 |
| `tight085_cont125` | 0.85 | 1.25 |
| `tight090_cont125` | 0.90 | 1.25 |

نتج عن ذلك تسع تجارب CV داخلية، وهي جميع التركيبات بين الإعدادات الثلاثة والمصنفات الثلاثة. تم اختيار الفائز من CV التدريبية فقط.

| الإعداد | المصنف | متوسط Macro-F1 في CV |
|---|---|---:|
| `tight070_cont150` | Extra Trees | 95.68% ± 0.94% |
| `tight090_cont125` | Extra Trees | 95.54% ± 1.10% |
| `tight085_cont125` | Extra Trees | 95.39% ± 0.85% |
| `tight090_cont125` | RBF-SVM | 94.83% ± 1.27% |
| `tight085_cont125` | RBF-SVM | 94.68% ± 1.19% |
| `tight070_cont150` | RBF-SVM | 94.53% ± 1.08% |
| `tight090_cont125` | HistGradientBoosting | 93.39% ± 1.84% |
| `tight085_cont125` | HistGradientBoosting | 93.38% ± 1.06% |
| `tight070_cont150` | HistGradientBoosting | 93.25% ± 1.36% |

### الطرق المرجعية

- **MFCC + Haar-DWT-style + RBF-SVM:** متجه من 88 ميزة، ثم StandardScaler وRBF-SVM.
- **RQA + KNN:** متجه من 20 إحصائية recurrence/RQA، ثم KNN بترجيح المسافة.

استخدمت الطريقتان نفس ملفات التدريب والاختبار ونفس seed=42 و5-fold CV داخل التدريب.

## 5. فصل النتائج الأصلية عن النتائج الجديدة

نتائج v6.3 الأصلية محفوظة في:

```text
benchmarks/unified_benchmark_v6_3/results/reference_v6_3_original/
```

نتائج التشغيل الجديد محفوظة في:

```text
benchmarks/unified_benchmark_v6_3/results/v6_3_regionwise_corrector/
benchmarks/unified_benchmark_v6_3/results/reference_methods_comparison/
benchmarks/unified_benchmark_v6_3/results/unified_benchmark_results.csv
```

النتيجة الأصلية المسجلة كانت 97.00% Accuracy و96.99% Macro-F1. حصل التشغيل الجديد على القيم نفسها في هذا التقسيم، مع بقاء مصدر كل نتيجة منفصلًا.

## 6. فحوصات صحة التنفيذ

تم اجتياز الفحوصات التالية:

- قراءة جميع ملفات WAV وعددها 1,000.
- توازن الفئات بواقع 200 ملف لكل فئة.
- معدل عينة 8 kHz وقناة واحدة لكل الملفات.
- إنشاء manifest يضم المسار والحجم وSHA-256.
- تقسيم 700/300.
- تنفيذ 5-fold CV على التدريب.
- اختيار الإعداد والمصنف باستخدام التدريب وCV فقط.
- إنتاج نتائج اختبار منفصلة بعد تثبيت الاختيار.
- وجود 135 ميزة في منطق v6.3.
- بقاء سكربت ونتائج v6.3 الأصلية دون تعديل.
- فحص syntax لجميع ملفات Python في النسخة التطويرية.

ملف التحقق الآلي هو:

```text
benchmarks/unified_benchmark_v6_3/results/audits/execution_validation.json
```

## 7. القياسات التشغيلية والمقارنة الزمنية

سجل تشغيل v6.3 الجديد ما يلي:

- استخراج الدورات: نحو 76.98 ثانية.
- التدريب والتقييم المتقاطع: نحو 283.69 ثانية.
- تجهيز الميزات النهائية: نحو 22.89 ثانية.
- الزمن الكلي لتشغيل v6.3: نحو 387.83 ثانية.
- Peak RSS: نحو 580.38 MB.

سجل تشغيل الطرق المرجعية:

| المرحلة | الزمن المقاس |
|---|---:|
| استخراج الدورات للطرق المرجعية | 85.07 ثانية |
| تشغيل الطرق المرجعية كاملًا | 85.25 ثانية |
| Peak RSS للطرق المرجعية | 253.66 MB |

وسجل المشغل الموحد 483.93 ثانية إجمالًا. يشمل هذا الزمن تشغيل v6.3 والطرق المرجعية وأعمال orchestration. الفرق بين مجموع الأزمنة المرحلية والزمن الكلي يعود إلى تشغيل العمليات الفرعية وكتابة الملفات.

لم تسجل النسخة الحالية زمنًا منفصلًا لكل مصنف من المصنفات الثلاثة داخل v6.3 أو لكل baseline. لذلك لا توجد أرقام مستقلة قابلة للإسناد إلى Extra Trees أو RBF-SVM أو HistGradientBoosting وحدها. كما لم تُقَس latency لكل تسجيل أو warm-up أو throughput بطريقة موحدة. هذه القيم مصنفة `Not measured` بدل تقديرها من الزمن الكلي.

## 8. حالة Tracks الأخرى

- Track A الداخلي: مكتمل.
- Track B patient-aware: غير متاح لأن معرفات المرضى غير موجودة.
- Track C الخارجي: منفصل عن نتيجة Yaseen ذات الفئات الخمس، ولا يدمج معها في جدول واحد.
- دفاتر Jupyter الأربعة عشر: محفوظة كمصادر، ولم تُستخدم لإثبات نتائج جديدة في هذه الجولة؛ الإثبات الحالي صادر من مشغل CLI والملفات الناتجة عنه.

## 9. إعادة التنفيذ

من جذر المستودع:

```bash
python3 benchmarks/unified_benchmark_v6_3/src/make_benchmark_manifest.py \
  --data-root benchmarks/unified_benchmark_v6_3/data/extracted \
  --output benchmarks/unified_benchmark_v6_3/data_manifest/yaseen_manifest.csv

python3 benchmarks/unified_benchmark_v6_3/src/leakage_audit.py

python3 benchmarks/unified_benchmark_v6_3/run_unified_benchmark.py \
  --data-root benchmarks/unified_benchmark_v6_3/data/extracted \
  --run-baselines
```

## 10. الملفات المرجعية للنتائج

- التقرير العام: `reports/final_benchmark_report.md`
- حالة التحقق: `results/audits/execution_validation.json`
- manifest: `data_manifest/yaseen_manifest.csv`
- ملخص v6.3: `results/v6_3_regionwise_corrector/v6_3_summary.json`
- اختبار v6.3: `results/v6_3_regionwise_corrector/test_comparison.csv`
- CV v6.3: `results/v6_3_regionwise_corrector/cross_validation_summary.csv`
- مقارنة الطرق المرجعية: `results/reference_methods_comparison/comparison_summary.json`
- الجدول الموحد: `results/unified_benchmark_results.csv`
