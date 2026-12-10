# سجل تدقيق التجارب والإصدارات v1–v6.3

**الحكم:** النتيجة الأكثر قابلية للدفاع داخل ملفات المشروع هي v6.3-regionwise-corrector مع Extra Trees: تدريب 700 وتقييم نهائي على 300 تسجيل، و5-fold CV داخل التدريب فقط، وAccuracy = 97.00%، وBalanced Accuracy = 97.00%، وMacro-F1 = 96.99%. هذا دليل داخلي على تقسيم ثابت من قاعدة Yaseen، وليس تحققًا على مستوى المريض أو اختبارًا سريريًا أو تعميمًا خارجيًا.

## جرد البيانات والبروتوكولات

ملف التدقيق `results/data_audit/audit_summary.json` يحصي 1,000 ملف WAV صالحًا، بواقع 200 لكل فئة: AS وMR وMS وMVP وN. كل الملفات أحادية القناة وبمعدل 8 kHz. لا توجد في الملفات معرفات مرضى تثبت استقلال الأفراد بين التدريب والاختبار.

| الإصدار/المسار | التدريب / الاختبار | CV | الطريقة | القرار التدقيقي |
|---|---:|---:|---|---|
| v1–v2 | لا توجد في `docs/` أو `results/` أو `scripts/` أدلة رقمية مباشرة | — | — | لا يمكن تلخيصهما دون اختراع نتائج؛ لا توجد سجلات قابلة للمراجعة في هذا المستودع |
| v3 / Adam real audio | 800 / 200، 80/20 | لا يظهر CV موثق في الملخص | فلاتر/بصمات ثم Adam بطبقة مخفية tanh، 512 نقطة وثلاث نبضات | 78.5% اختبار، لكن الاختبار عُرض أثناء التدريب؛ النتيجة معرضة لاختيار ضمني على الاختبار |
| v4 | 400 / 600، 40/60، 80/120 لكل فئة | 67.00% ± 4.89% | بصمات متعددة المقاييس، Adam لأوزان المقاييس؛ fallback في 562 ملفًا وpeak-style في 438 | baseline 56.67%، Adam 57.17%؛ تحسن 0.50 نقطة فقط، لذا لم يحل مشكلة الفصل |
| v5 | 400 / 600، 40/60 | 45.50% ± 8.32% | Adaptive Local Signature Voting بأحجام small/medium/large/global، ثم Adam fusion | baseline 36.17%، Adam 43.67%؛ أسوأ من v4، فاستُبعد كتحسين |
| v6، تقسيم 40/60 | 400 / 600، 40/60 | 58.00% ± 7.48% | Density-Bounded Connected Filters، Adam mini-batch، batch=32، 1,024 نقطة | baseline 46.67%، Adam 60.33%؛ مسار تطويري غير قابل للمقارنة مباشرة مع v6.1–v6.3 بسبب اختلاف التقسيم |
| v6، تقسيم 70/30 | 700 / 300، 70/30 | 61.14% ± 4.24% | نفس عائلة الفلاتر وAdam mini-batch | Accuracy الاختبار 57.67%؛ هذا هو خط الأساس التاريخي الذي بقيت عليه v7/v7.1 |
| v6.1 Adam الرسمي | 700 / 300 | **CV الأصلي ملوث**؛ السكربت يطبق `StratifiedKFold` على `trr + ter` | محاذاة دورات، حتى 3 prototypes لكل فئة، 512 نقطة، Adam، 250 epoch | Accuracy الاختبار 71.00%، Macro-F1 69.85%؛ يحتفظ به كمرجع لا كأفضل نموذج |
| v6.1 مقارنة المصنفات | 700 / 300 | 5-fold على التدريب فقط | Logistic/Linear SVM/RBF-SVM/RF/Extra Trees/HistGradientBoosting فوق درجات v6.1 | اختير HistGradientBoosting لأن CV Macro-F1 = 93.94% ± 2.70%؛ الاختبار 91.67%. Extra Trees بلغ 92.33% على الاختبار لكنه استُبعد لأنه لم يفز في CV |
| v6.2 بدون Adam | 700 / 300 | 5-fold على التدريب فقط | تضييق prototype، continuity، ثم HGB/Extra Trees/RBF-SVM | اختير `tight085_cont125 + HistGradientBoosting`، CV Macro-F1 = 94.03% ± 1.62%؛ الاختبار 93.33%. Extra Trees بلغ 93.67% على الاختبار لكنه استُبعد وفق قاعدة الاختيار المسبقة |
| v6.3 region-wise | 700 / 300 | 5-fold على التدريب فقط | أربع مناطق S1/systole/S2/diastole، خمسة مقاييس محلية، فروق استمرارية، Extra Trees أو بدائل | اختير `tight070_cont150 + Extra Trees` من CV Macro-F1 = 95.68% ± 0.94%؛ الاختبار 97.00%، مع 9 أخطاء من 300 |

## ما تثبته v6.3 وما لا تثبته

تُظهر ملفات `results/v6_3_regionwise_corrector/` أن prototypes والمعايرة وإعداد التضييق والمصنف تُبنى أو تُختار من بيانات التدريب. إعادة الحساب المستقل من `winner_test_predictions.csv` أعطت 0.970 Accuracy و0.970 Balanced Accuracy و0.9699396 Macro-F1، وهو مطابق للملخص. مصفوفة الاختبار تحتوي 60 تسجيلًا لكل فئة، ولا توجد أخطاء للفئة N؛ معظم الأخطاء في MR وMS وMVP.

تجربة ablation أعادت إنتاج أرقام v6.3. حذف shape خفض الاختبار إلى 94.33%، وحذف quantile إلى 95.67%، وحذف continuity إلى 96.33%. حذف robust رفع الاختبار إلى 97.33%، لكنه خفض CV Macro-F1 من 95.68% إلى 95.26%. لذلك إبقاء robust قرار صحيح منهجيًا؛ اختيار نسخة الحذف من الاختبار وحده كان سيستخدم الاختبار في اختيار النموذج.

المقارنة المرجعية الموحدة استخدمت نفس 700/300 و5-fold على التدريب فقط. MFCC+DWT-style مع RBF-SVM حقق 94.67%، وRQA مع KNN حقق 84.00%. هذه إعادة تنفيذ داخلية لأفكار مرجعية وليست نسخًا حرفية لكل ورقة منشورة. تجربة HSMM-style لم تنتج ملخصًا نهائيًا، ولذلك لا تدخل في الترتيب.

اختبار PhysioNet الخارجي في `results/v6_3_external_physionet/` درّب على 700 تسجيل Yaseen ولم يدرّب على الهدف. على عينة متوازنة من 300 تسجيل PhysioNet، كانت المهمة ثنائية بعد إسقاط N إلى Normal وبقية مخرجات النموذج إلى Abnormal. النتيجة 43.00% Accuracy و43.00% Balanced Accuracy و35.38% Macro-F1. لا يجوز عرضها كدقة خماسية، ولا دمجها مع نتيجة Yaseen في متوسط واحد. هي دليل مباشر على ضعف التعميم عبر المصدر، مع بقاء اختلاف التسميات والتوزيع والتسجيلات عاملًا مؤثرًا.

اختبار الضوضاء لا يختبر ضوضاء بيئية حقيقية. على اختبار Yaseen نفسه كانت Accuracy: 97.00% نظيف، 95.33% عند 20 dB، 96.67% عند 10 dB، 75.33% عند 5 dB، و41.00% عند 0 dB. التدريب تم على الإشارة النظيفة فقط، لذلك هذه نتيجة متانة لضوضاء بيضاء غاوسية مضافة.

## التناقضات والمخاطر المنهجية

1. **غياب v1 وv2:** لم توجد ملفات أصلية أو ملخصات أو سكربتات تحمل نتائج مباشرة لهذين الإصدارين. أي أرقام لهما ستكون اختلاقًا.
2. **عدم قابلية مقارنة v4–v6 مباشرة:** v4 وv5 وv6 الأول استخدمت 40/60، بينما v6 70/30 ثم v6.1–v6.3 استخدمت 70/30. تغير حجم الاختبار وتكوينه يغير التباين وصعوبة القياس.
3. **مراقبة اختبار v3:** `docs/version3_analysis_and_recommendations.md` يذكر أن `test_acc` حُسب كل عشر دورات. إذا استُخدم المسار لاختيار epoch أو إعداد نهائي، فـ78.5% تقدير متفائل.
4. **تلوث CV الأصلي لـv6.1:** في `scripts/run_v6_1_aligned_prototypes.py` يُعرّف السكربت `all_records=trr+ter` قبل `StratifiedKFold`. لذلك CV الملخص الرسمي لـv6.1 ليس CV تدريب-only. لا تستخدم قيمة v6.1 CV الرسمية لمقارنة عامة. أما `compare_v61_classifiers.py` وv6.2 وv6.3 فتستخدم CV داخل التدريب وفق الملفات والسكربتات.
5. **اختيار النموذج من الاختبار:** سجلات v6.1 وv6.2 توثق صراحة أن Extra Trees كان أعلى على اختبار ثابت لكنه لم يُعتمد لأن الاختيار من الاختبار تسرب منهجي. يجب تطبيق القاعدة نفسها على أي ablation لاحق.
6. **استقلال المرضى غير مثبت:** التقسيم على مستوى التسجيل، وليس patient-level. وجود عدة تسجيلات أو مصادر لنفس الشخص غير قابل للاستبعاد من الملفات المتاحة.
7. **اختبار واحد وبذرة واحدة:** الاختبار النهائي ثابت و`seed=42`. CV الخماسي داخل التدريب لا يعوض repeated أو nested CV عند توسيع البحث في الإعدادات.
8. **تفسير المناطق:** مناطق v6.3 نسبية مرجعية وليست تنفيذًا حرفيًا لـSpringer/HSMM، ولا توجد علامات يدوية S1/S2 في المستودع.
9. **تناقضات المقارنة الأدبية:** الدراسات المرجعية لا تستخدم دائمًا نفس التسميات أو split أو تعريف المقياس. مثلًا توثق ملاحظات Yaseen فرقًا بين AS وAR في مصدرين، وتفصل بين Accuracy وAverage F1. لا تُقارن أرقام 99% المنشورة مباشرة مع v6.3.

## النتيجة القابلة للدفاع

الادعاء المناسب هو: **«على 1,000 تسجيل Yaseen مقسمة طبقيًا إلى 700 تدريب و300 اختبار ببذرة 42، اختيرت v6.3-regionwise مع Extra Trees من 5-fold CV داخل التدريب، ثم حققت 97.00% Accuracy و96.99% Macro-F1 على الاختبار الثابت.»**

يجب إرفاق هذا الادعاء بذكر أن التقييم record-level ومن مصدر واحد، وأن استقلال المرضى غير مثبت، وأن التعميم الخارجي على عينة PhysioNet الثنائية بلغ 43.00% Balanced Accuracy. لا يصح تقديم 97% كدقة سريرية أو subject-level، ولا كدليل على التفوق عبر قواعد البيانات.

## الملفات الأصلية التي بُني عليها التدقيق

- `results/data_audit/audit_summary.json`
- `results/v4/v4_summary.json`, `results/v5/v5_summary.json`, `results/v6/v6_summary.json`, `results/v6_70_30/v6_summary.json`
- `results/v6_1_aligned_prototypes/v6_1_summary.json`
- `results/v6_1_classifier_comparison/comparison_summary.json`
- `results/v6_2_no_adam/v6_2_summary.json`
- `results/v6_3_regionwise_corrector/v6_3_summary.json`
- `results/v6_3_ablation/v6_3_ablation_summary.json`
- `results/v6_3_external_physionet/v6_3_external_physionet_summary.json`
- `results/v6_3_noise_robustness/v6_3_noise_robustness_summary.json`
- `scripts/run_v6_1_aligned_prototypes.py`, `scripts/compare_v61_classifiers.py`, `scripts/run_v6_2_no_adam.py`, `scripts/run_v6_3_regionwise_corrector.py`, `scripts/run_v6_3_ablation.py`
- `docs/algorithm.md`, `docs/version3_analysis_and_recommendations.md`, `docs/v6_1_classifier_comparison.md`, `docs/v6_2_no_adam_report.md`, `docs/v6_3_full_experiment_report.md`, `docs/v6_3_ablation_report.md`, `docs/reference_methods_comparison_report.md`
