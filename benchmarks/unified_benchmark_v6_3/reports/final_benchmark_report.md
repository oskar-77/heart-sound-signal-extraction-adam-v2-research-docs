# Unified Benchmark for v6.3 and Reproducible Classical Baselines

## Status

This report is the reproducibility-oriented report scaffold for the independent Benchmark. The original v6.3 result files are preserved under `results/reference_v6_3_original/`. A fresh Track A execution is **Not run** because the RAR archives are present but the WAV files are not extracted into `data/extracted/`.

## Dataset and availability

The target dataset is the Yaseen heart-sound collection with five classes: AS, MR, MS, MVP, and N. The expected protocol is 1,000 recordings, 200 per class, 8 kHz mono, stratified 70/30 split, seed 42, and five-fold CV on training data only. Patient identifiers are **Not available in the repository**.

## Benchmark tracks

- Track A: internal record-level benchmark — configured, fresh run pending extracted WAV files.
- Track B: repeated patient-aware benchmark — **Not available in the repository** because patient IDs are absent.
- Track C: external benchmark — existing PhysioNet experiment is binary zero-shot and is reported separately; it is not a five-class unified result.

## v6.3 implementation

v6.3 uses training-only class prototypes, four normalized operational regions, five regional similarity families, a 135-dimensional feature vector, and Extra Trees under the stored setting `tight070_cont150`. The frozen implementation is in `src/v6_3_regionwise_corrector_frozen.py`.

## Stored original result

The stored original result reports 97.00% Accuracy, 97.00% Balanced Accuracy, and 96.99% Macro-F1 on the fixed 300-record test set. These are preserved project results, not fresh measurements from this Benchmark run.

## Baselines and fair comparison

MFCC+DWT-style + RBF-SVM and RQA+KNN are project reimplementations inspired by literature. They must be labelled as reproduced project baselines, not as the original authors’ implementations. Published literature results remain in a separate table and are not merged with common-benchmark results without protocol equivalence.

## Leakage and validation

The audit records that no fresh train/test manifest exists in the current checkout, patient IDs are absent, and fresh prototype/calibration/model-selection checks are pending Track A execution.

## Runtime and robustness

Fresh per-record latency, warm-up repetitions, throughput, and cross-method runtime fairness are **Not measured**. Existing stored v6.3 resource values are historical project measurements and must not be presented as a fresh unified comparison.

## Limitations

The current evidence supports an internal record-level result on Yaseen. It does not support a patient-independent or clinical-generalization claim.

## Reproducibility command

```bash
python benchmarks/unified_benchmark_v6_3/src/leakage_audit.py
python benchmarks/unified_benchmark_v6_3/run_track_a.py
```
