# Unified Benchmark v6.3

هذا مجلد مستقل للـ Benchmark الموحد ويمثل النسخة التطويرية الجديدة من v6.3. لا يستبدل النسخة الأصلية من v6.3 ولا يكتب فوق نتائجها. مصدر المشروع المثبت هو commit `8a95f4f6a50567d7fc110691c8c03cf9ac887abd`.

## الحالة الحالية

تم إنشاء نسخة تطويرية تنفيذية، configuration مركزي، نسخة مجمدة من كود v6.3، مشغل موحد، أداة manifest بالـ SHA-256، سكربتات المقارنة، snapshot واضح للنتائج الأصلية، وتدقيق للتسرب. تم استخراج 1,000 ملف WAV وتشغيل Track A والـ baselines فعليًا؛ النتائج الجديدة منفصلة عن النتائج الأصلية.

## المسارات

- `configs/benchmark_config.json`: كل الإعدادات القابلة للقراءة الآلية.
- `configs/environment_snapshot.json`: إصدار Python وبيئة الحزم المرصودة.
- `src/v6_3_regionwise_corrector_frozen.py`: نسخة مجمدة من سكربت v6.3 الأصلي.
- `src/run_v6_1_aligned_prototypes_frozen.py`: تبعية الاستخراج والقوالب المجمدة.
- `src/reference_methods_comparison_frozen.py`: سكربت المقارنة المرجعية المجمد.
- `run_track_a.py`: تشغيل Track A بعد استخراج WAV.
- `run_unified_benchmark.py`: نقطة الدخول للنسخة التطويرية الجديدة.
- `src/v6_3_unified_benchmark_dev.py`: orchestration الفعلي لـ v6.3 والـ baselines.
- `src/make_benchmark_manifest.py`: إنشاء manifest للملفات والـ SHA-256.
- `src/leakage_audit.py`: تقرير فحوصات التسرب وحالة البيانات.
- `results/reference_v6_3_original/`: نتائج v6.3 المحفوظة قبل Benchmark.
- `results/audits/`: حالات التشغيل وتقارير التسرب.
- `results/audits/execution_validation.json`: سجل التحقق النهائي للتنفيذ.
- `data_manifest/yaseen_manifest.csv`: manifest للملفات المستخرجة مع SHA-256.

## تشغيل Track A

استخرج الأرشيفات الخمسة إلى: `benchmarks/unified_benchmark_v6_3/data/extracted/` ثم نفّذ:

```bash
python benchmarks/unified_benchmark_v6_3/src/make_benchmark_manifest.py --data-root benchmarks/unified_benchmark_v6_3/data/extracted --output benchmarks/unified_benchmark_v6_3/data_manifest/yaseen_manifest.csv
python benchmarks/unified_benchmark_v6_3/src/leakage_audit.py
python benchmarks/unified_benchmark_v6_3/run_unified_benchmark.py --data-root benchmarks/unified_benchmark_v6_3/data/extracted --run-baselines
```

Track A يستخدم 1,000 تسجيل، خمس فئات، تقسيمًا طبقيًا 70/30، seed=42، و5-fold CV داخل التدريب فقط. لا تُستخدم نتيجة الاختبار لاختيار الإعداد أو المصنف.

## ما لم يُنفذ

- Track B patient-aware: `Not available in the repository` لأن معرفات المرضى غير موجودة.
- إعادة تشغيل Benchmark على WAV: مكتملة؛ v6.3 وMFCC+DWT-style/RBF-SVM وRQA/KNN لها نتائج fresh منفصلة.
- قياس latency وwarm-up وthroughput لكل baseline: `Not measured`.
- مقارنات الأدبيات المنشورة: تحفظ في جدول منفصل ولا تعد Benchmark مباشرًا.
