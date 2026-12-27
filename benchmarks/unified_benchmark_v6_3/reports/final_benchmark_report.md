# Unified Benchmark for v6.3 and Reproducible Classical Baselines

## Status

This report documents the completed reproducibility-oriented execution of the independent Benchmark. The original v6.3 result files are preserved under `results/reference_v6_3_original/`; fresh results are under `results/v6_3_regionwise_corrector/` and `results/reference_methods_comparison/`.

## Dataset and availability

The target dataset is the Yaseen heart-sound collection with five classes: AS, MR, MS, MVP, and N. The expected protocol is 1,000 recordings, 200 per class, 8 kHz mono, stratified 70/30 split, seed 42, and five-fold CV on training data only. Patient identifiers are **Not available in the repository**.

## Benchmark tracks

- Track A: internal record-level benchmark — completed on 1,000 extracted WAV files.
- Track B: repeated patient-aware benchmark — **Not available in the repository** because patient IDs are absent.
- Track C: external benchmark — existing PhysioNet experiment is binary zero-shot and is reported separately; it is not a five-class unified result.

## v6.3 implementation

v6.3 uses training-only class prototypes, four normalized operational regions, five regional similarity families, a 135-dimensional feature vector, and Extra Trees under the stored setting `tight070_cont150`. The frozen implementation is in `src/v6_3_regionwise_corrector_frozen.py`.

## Stored original result

The stored original result reports 97.00% Accuracy, 97.00% Balanced Accuracy, and 96.99% Macro-F1 on the fixed 300-record test set. The fresh v6.3 run selected `tight070_cont150` + Extra Trees by training-only CV and obtained 97.00% Accuracy, 97.00% Balanced Accuracy, and 96.99% Macro-F1 on the 300-record test set. The values are numerically equal here but remain distinct evidence sources.

## Baselines and fair comparison

MFCC+DWT-style + RBF-SVM and RQA+KNN are project reimplementations inspired by literature. They must be labelled as reproduced project baselines, not as the original authors’ implementations. Published literature results remain in a separate table and are not merged with common-benchmark results without protocol equivalence.

## Leakage and validation

The fresh manifest contains 1,000 SHA-256 entries with 200 files per class. The run records 700 training and 300 test records, five-fold training-only CV, and training-only selection. Patient IDs are absent, so patient-overlap auditing is not available.

## Runtime and robustness

Fresh per-record latency, warm-up repetitions, throughput, and cross-method runtime fairness are **Not measured**. Aggregate phase time and peak RSS are recorded in the fresh summaries; existing stored v6.3 resource values remain historical.

## Limitations

The current evidence supports an internal record-level result on Yaseen. It does not support a patient-independent or clinical-generalization claim.

## Reproducibility command

```bash
python benchmarks/unified_benchmark_v6_3/src/make_benchmark_manifest.py --data-root benchmarks/unified_benchmark_v6_3/data/extracted --output benchmarks/unified_benchmark_v6_3/data_manifest/yaseen_manifest.csv
python benchmarks/unified_benchmark_v6_3/src/leakage_audit.py
python benchmarks/unified_benchmark_v6_3/run_unified_benchmark.py --data-root benchmarks/unified_benchmark_v6_3/data/extracted --run-baselines
```
