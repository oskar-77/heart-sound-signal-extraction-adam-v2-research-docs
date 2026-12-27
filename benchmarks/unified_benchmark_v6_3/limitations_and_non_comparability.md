# Limitations and non-comparability

- The stored 97% result is an original project result, not a newly executed result in this Benchmark directory.
- A fresh Track A run is blocked until the five audio archives are extracted.
- Patient-aware validation is unavailable because patient or subject IDs are not present.
- Published literature results are not direct Benchmark results unless the method is reimplemented on the same files, labels, split, and metrics.
- The existing MFCC+DWT-style and RQA+KNN scripts are project reimplementations inspired by literature, not guaranteed copies of the original authors' code.
- Runtime and latency values must be measured for every method on the same machine; otherwise report `Not measured`.
- The existing external PhysioNet experiment is binary zero-shot and must remain separate from the five-class internal Track A.
- The existing ablation result requires a code review before being treated as a causal component study.
