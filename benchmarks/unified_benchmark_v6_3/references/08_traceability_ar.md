# سجل تتبع الادعاءات والنتائج

| المعلومة أو الادعاء | المصدر | موضع الدليل | حالة التحقق |
|---|---|---|---|
| عدد التسجيلات 1,000 | `results/data_audit/audit_summary.json` | `files_found`, `files_read` | متحقق من ملف النتائج |
| الفئات AS/MR/MS/MVP/N | `data/README.md` وmanifest | توزيع labels | متحقق من ملف النتائج |
| 8 kHz وmono | `results/data_audit/audit_summary.json` | حقول sample rate/channels | متحقق من ملف النتائج |
| v6.3 تستخدم 700/300 | `results/v6_3_regionwise_corrector/v6_3_summary.json` | `n_train`, `n_test` | متحقق من ملف النتائج |
| التقسيم seed=42 | `scripts/run_v6_3_regionwise_corrector.py` | تعريف `SEED` و`train_test_split` | متحقق من التنفيذ |
| الفلترة وHilbert | `scripts/run_v6_1_aligned_prototypes.py` | `extract` | متحقق من التنفيذ |
| إعادة الدورة إلى 512 نقطة | `scripts/run_v6_1_aligned_prototypes.py` | `N=512`, piecewise resampling | متحقق من التنفيذ |
| أربع مناطق نسبية | `scripts/run_v6_3_regionwise_corrector.py` | `region_slices` | متحقق من التنفيذ |
| خمس درجات تشابه | `scripts/run_v6_1_aligned_prototypes.py` وv6.3 | `similarity`, `region_similarity` | متحقق من التنفيذ |
| المتجه طوله 135 | `scripts/run_v6_3_regionwise_corrector.py` وsummary | `make_features` وfeature layout | متحقق من التنفيذ |
| Extra Trees هو الفائز | `results/v6_3_regionwise_corrector/v6_3_summary.json` | `selected_algorithm` | متحقق من ملف النتائج |
| CV Macro-F1 = 95.68% ± 0.94% | `v6_3_summary.json` | `selected_cv_metrics` | متحقق من ملف النتائج |
| اختبار Accuracy = 97% | `winner_test_predictions.csv` | 291/300 صحيح | متحقق من التنفيذ والنتائج |
| Macro-F1 = 96.99% | `tables/recalculated_v63_metrics.csv` | إعادة حساب مستقلة | متحقق من ملف النتائج |
| مصفوفة الالتباس | `winner_test_predictions.csv` | أعيد توليدها إلى CSV | متحقق من ملف النتائج |
| shape مهم في الإعداد الحالي | `v6_3_ablation_summary.json` | انخفاض الاختبار بعد الحذف | استنتاج مدعوم، مع قيد خلل ablation |
| v6.3 لا تستخدم Adam | `v6_3_summary.json` | `adam_used=false` | متحقق من ملف النتائج والتنفيذ |
| التعميم الخارجي 43% Balanced Accuracy | `v6_3_external_physionet_summary.json` | `binary_metrics` | متحقق من ملف النتائج |
| الاختبار الخارجي ثنائي لا خماسي | سكربت التجربة وملخصها | `five_class_projection` | متحقق من التنفيذ |
| المتانة عند 0 dB = 41% | `results/v6_3_noise_robustness/noise_metrics.csv` | صف 0 dB | متحقق من ملف النتائج |
| الزمن الكلي 386.064 s | `v6_3_resource_profile.json` | `phase_seconds.total` | متحقق من ملف النتائج |
| الذاكرة 590.22 MB | `v6_3_resource_profile.json` | `resource_usage.max_rss_mb` | متحقق من ملف النتائج |
| استقلال المرضى غير مثبت | manifests وaudit | غياب patient/session IDs | استنتاج مدعوم |
| بعض المسارات تشير إلى checkout قديم | JSON وCSV | قيم `abs_path` | متحقق من ملف النتائج |
| v6.1 CV ملوث | `scripts/run_v6_1_aligned_prototypes.py` | KFold على `trr+ter` | متحقق من التنفيذ |
| ablation يحتفظ بالمقياس المحذوف داخل margin | `scripts/run_v6_3_ablation.py` | `np.delete(zz,3,axis=3)` دون keep | متحقق من التنفيذ |
| الدراسة الأصلية تستخدم 1,000 و8 kHz وخمس فئات | DOI 10.3390/app8122344 | قسم Experiments | متحقق من مصدر منشور |
| PhysioNet يضم 3,126 وتنوعًا سريريًا وغير سريري | صفحة PhysioNet الرسمية | Challenge Data | متحقق من مصدر منشور |
| Springer يستخدم أربع حالات HMM | صفحة PhysioNet الرسمية | Sample Submission | متحقق من مصدر منشور |

## قواعد استخدام السجل

المعلومات المستخرجة من المشروع تُذكر بصيغة نتيجة داخلية أو تنفيذ محفوظ. المعلومات المنشورة خارجيًا تُستخدم لتفسير المجال أو تصنيف المقارنة، لا لرفع نتيجة v6.3. التحليلات مثل خطر التسرب أو أثر اختلاف المصدر موسومة كاستنتاج مدعوم. المقترحات في تقرير التحكيم لا تُعرض كأنها نُفذت.

## مراجع خارجية

[1]: https://doi.org/10.3390/app8122344 "Classification of Heart Sound Signal Using Multiple Features"
[2]: https://physionet.org/content/challenge-2016/1.0.0/ "Classification of Heart Sound Recordings: PhysioNet/CinC Challenge 2016"
[3]: https://link.springer.com/article/10.1186/s13634-018-0545-9 "Localization and classification of heart beats in phonocardiography signals"
[4]: https://www.mdpi.com/2076-3417/11/2/651 "Research on Segmentation and Classification of Heart Sound Signals Based on a Deep Learning Method"
