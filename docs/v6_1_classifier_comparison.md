# v6.1-final: مقارنة المصنفات فوق البصمات المحلية

## سبب الخطأ الخماسي

في v6.1 الأصلية لا تفشل قراءة WAV أو عملية استخراج الدورة: الملفات الألف كلها حصلت على دورات صالحة. الخطأ متركز في القرار بين الفئات المتداخلة، خصوصًا MVP وMS وMR. مصفوفة Adam الأصلية على اختبار 70/30 تُظهر Recall منخفضًا لـ MVP (40.0%) وMS (58.33%)، مع التباسات MVP→MS وMS→MR. السبب أن درجات البصمات المتعددة مفيدة، لكن تجميعها بوزن Adam واحد لكل فئة لا يفصل دائمًا الحالات الحدّية بين هذه الفئات.

## المعالجة

حُفظت الدرجات الخمس (`robust_probability`, `quantile_inside`, `shape`, `continuity`, `spectral`) لكل تسجيل مقابل كل فئة في `detailed_metric_scores.csv`. أصبح كل تسجيل ممثلًا بـ25 قيمة مشتقة من الفلاتر المبنية على التدريب فقط. لم تُستخدم مجموعة الاختبار في بناء الفلاتر أو معايرة الدرجات أو اختيار الخوارزمية.

جُرّبت ست خوارزميات فوق هذا التمثيل: Logistic Regression، Linear SVM، RBF-SVM، Random Forest، Extra Trees، وHistGradientBoosting. تم اختيار الخوارزمية حسب متوسط Macro-F1 في Stratified 5-fold CV داخل ملفات التدريب السبعمائة، مع استخدام Balanced Accuracy ثم Accuracy ككاسر تعادل. بعد الاختيار أُعيد تدريب المصنف على 700 ملف، ثم استُخدمت مجموعة الاختبار الثابتة (300 ملف) مرة واحدة.

## نتائج التحقق المتقاطع

| الخوارزمية | Accuracy mean ± SD | Balanced Accuracy mean ± SD | Macro-F1 mean ± SD |
|---|---:|---:|---:|
| HistGradientBoosting | 94.00% ± 2.65% | 94.00% ± 2.65% | **93.94% ± 2.70%** |
| Extra Trees | 93.29% ± 1.08% | 93.29% ± 1.08% | 93.22% ± 1.09% |
| Random Forest | 93.14% ± 2.12% | 93.14% ± 2.12% | 93.05% ± 2.19% |
| RBF-SVM | 92.00% ± 1.71% | 92.00% ± 1.71% | 91.94% ± 1.71% |
| Logistic Regression | 87.71% ± 1.98% | 87.71% ± 1.98% | 87.44% ± 2.19% |
| Linear SVM | 87.00% ± 3.73% | 87.00% ± 3.73% | 86.66% ± 3.93% |

بناءً على هذا الاختبار، تم اعتماد HistGradientBoosting، وليس Extra Trees، رغم أن Extra Trees حقق رقمًا أعلى قليلًا على مجموعة الاختبار. اختيار Extra Trees من نتيجة الاختبار سيكون تسربًا منهجيًا للبيانات.

## اختبار 300 ملف

المصنف المعتمد HistGradientBoosting حقق:

- Accuracy = 91.67%
- Balanced Accuracy = 91.67%
- Macro-F1 = 91.61%
- Recall: AS 93.33%، MR 93.33%، MS 88.33%، MVP 83.33%، N 100%

مقارنة Adam الرسمي في v6.1: Accuracy = 71.0%، Balanced Accuracy = 71.0%، Macro-F1 = 69.85%. لذلك التحسن المنسوب هنا إلى طبقة القرار الجديدة فوق درجات الفلاتر، وليس إلى ادعاء أن Adam نفسه تحسن. يحتفظ المشروع بنتائج Adam كمرجع قابل للمقارنة.

## تشغيل وإعادة إنتاج النتائج

```bash
python scripts/compare_v61_classifiers.py
```

المخرجات:

- `results/v6_1_classifier_comparison/cross_validation_comparison.csv`
- `results/v6_1_classifier_comparison/cross_validation_summary.csv`
- `results/v6_1_classifier_comparison/test_comparison.csv`
- `results/v6_1_classifier_comparison/test_recall_by_class.csv`
- `results/v6_1_classifier_comparison/winner_test_predictions.csv`
- `results/v6_1_classifier_comparison/comparison_summary.json`

## حدود النتيجة

البيانات متوازنة ومأخوذة من مصدر واحد، والتقسيم الحالي يحافظ على فصل التسجيلات لكنه لا يثبت الأداء على مستشفى أو جهاز أو مجموعة خارجية. النتيجة ليست تشخيصًا طبيًا ولا اعتمادًا سريريًا؛ يلزم اختبار خارجي مستقل وتحليل حساسية ونوعية وفواصل ثقة قبل أي استخدام طبي.
