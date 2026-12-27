# Benchmark manifest

| العنصر | المصدر/الحالة |
|---|---|
| Source commit | `8a95f4f6a50567d7fc110691c8c03cf9ac887abd` |
| Original v6.3 | `scripts/run_v6_3_regionwise_corrector.py`، محفوظة دون تعديل |
| Frozen v6.3 | `src/v6_3_regionwise_corrector_frozen.py` |
| Frozen extraction dependency | `src/run_v6_1_aligned_prototypes_frozen.py` |
| Config | `configs/benchmark_config.json` |
| Original stored results | `results/reference_v6_3_original/` |
| Leakage audit | `src/leakage_audit.py` and `results/audits/leakage_audit_report.json` |
| Track A runner | `run_track_a.py` |
| WAV availability at creation | `Not available in the repository checkout; archives exist but are not extracted` |
| Patient IDs | `Not available in the repository` |
| Fresh benchmark metrics | `Not run` |
