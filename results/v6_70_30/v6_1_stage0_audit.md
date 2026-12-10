# v6.1 — Stage 0: Data audit and reproducible baseline

## Status

This stage was completed before changing the v6 classifier. The real WAV archives were restored from the public repository and extracted locally.

## Dataset audit

- Files discovered: **1,000**
- Files successfully read: **1,000**
- Read failures: **0**
- Classes: AS, MR, MS, MVP, N
- Files per class: **200 each**
- Sample rate: **8,000 Hz for every file**
- Channels: **mono for every file**
- Duration: 1.156–3.993 s; median 2.427 s
- Data are not identical in duration, amplitude, silence fraction, or spectrum.

The audit shows that N has substantially higher median RMS and near-silence fraction than most disease classes. MVP has comparatively high dispersion in duration, RMS, zero-crossing rate, and spectral centroid. These observations motivate amplitude-invariant matching, robust envelopes, per-cycle alignment, and multiple prototypes rather than a single arithmetic mean.

## Reproduced v6 baseline

The existing `06_v6_70_30_density_filters.ipynb` was executed after restoring the dataset and setting `HEART_SOUND_DATA_ROOT` to `data/extracted`.

- Train/test split: 70% / 30%, stratified and shuffled
- Points: 1,024
- Mini-batch size: 32
- Baseline test accuracy: **44.33%**
- Adam mini-batch test accuracy: **57.67%**
- 5-fold CV: **61.14% ± 4.24%**
- Test errors: **127 / 300**

This is a reproducibility checkpoint, not the final v6.1 result. No improvement claim is made until the enhanced method is executed under the same split and evaluated with accuracy, balanced accuracy, macro-F1, per-class recall, confusion matrix, and confidence intervals.

## Execution environment

- Python: 3.12.3
- Platform: Linux 6.18.38+, aarch64
- CPU reported by Python: 6 logical CPUs
- Required scientific packages installed from `requirements.txt`
- Audit runtime: approximately 2.6 s
- Baseline notebook execution: completed successfully; exact notebook execution time is recorded by the execution log and will be added to the final v6.1 report.

## Files

- `results/data_audit/audio_manifest.csv`
- `results/data_audit/audit_summary.json`
- `scripts/audit_real_audio.py`
- `results/v6_70_30/v6_summary.json`
