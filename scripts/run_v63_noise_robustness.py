#!/usr/bin/env python3
"""Noise robustness test for v6.3 on the original Yaseen hold-out split.

Clean training records build prototypes and the Extra Trees corrector. The fixed
300-record test hold-out is evaluated clean and after deterministic additive
white Gaussian noise at several SNR levels. No noisy test record is used for
fitting or calibration.
"""
from pathlib import Path
import os, sys, json, time, platform, resource, shutil, tempfile
import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'extracted'
OUT = ROOT / 'results' / 'v6_3_noise_robustness'
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']
C2I = {c: i for i, c in enumerate(CLASSES)}
SEED = 42
SNR_LEVELS = ['clean', 20, 10, 5, 0]

sys.path.insert(0, str(ROOT / 'scripts'))
from run_v6_1_aligned_prototypes import label, extract, build_models, read_wav
from run_v6_3_regionwise_corrector import region_scores, make_features, tighten_models, calibrate


def add_white_noise(path, out_path, snr_db, rng):
    fs, x = wavfile.read(path)
    orig_dtype = x.dtype
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x.astype(np.float64)
    scale = max(float(np.max(np.abs(x))), 1.0)
    x = x / scale
    if snr_db != 'clean':
        sig_rms = float(np.sqrt(np.mean(x * x)))
        noise_rms = sig_rms / (10.0 ** (float(snr_db) / 20.0))
        noise = rng.normal(0.0, noise_rms, size=x.shape)
        x = x + noise
    peak = max(float(np.max(np.abs(x))), 1e-12)
    x = np.clip(x / max(peak, 1.0), -1.0, 1.0)
    # float32 avoids integer clipping and is read by scipy consistently.
    wavfile.write(out_path, fs, x.astype(np.float32))
    return {'sample_rate': int(fs), 'signal_rms': float(np.sqrt(np.mean((x if snr_db == 'clean' else x) ** 2))), 'source_dtype': str(orig_dtype)}


def calculate_metrics(y_true, y_pred):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro')),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        'classification_report': classification_report(y_true, y_pred, labels=list(range(len(CLASSES))), target_names=CLASSES, output_dict=True, zero_division=0),
    }


def main():
    t0 = time.perf_counter()
    paths = sorted(DATA.rglob('*.wav'))
    manifest = pd.DataFrame({'path': [str(p) for p in paths], 'label': [label(p) for p in paths]})
    if len(manifest) != 1000 or manifest.label.nunique() != 5:
        raise RuntimeError(f'Expected 1000 balanced Yaseen records, got {len(manifest)} records and {manifest.label.nunique()} labels')
    train, test = train_test_split(manifest, train_size=.70, stratify=manifest.label, random_state=SEED)
    train = train.sample(frac=1, random_state=SEED).reset_index(drop=True)
    test = test.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)

    cache = {}
    for p in train.path:
        cache[p] = extract(Path(p))
    train_records = [dict(path=p, label=lab, **cache[p]) for p, lab in zip(train.path, train.label)]
    valid_train = [r for r in train_records if r['cycles']]
    if len(valid_train) != 700:
        raise RuntimeError(f'Expected 700 valid clean training records, got {len(valid_train)}')

    # Fixed clean model, trained once only.
    models = tighten_models(build_models(valid_train), .70)
    raw_train = region_scores(valid_train, models)
    raw_train, _, mu, sd = calibrate(raw_train, raw_train)
    X_train = make_features(raw_train, 1.50)
    y_train = np.array([C2I[r['label']] for r in valid_train])
    clf = ExtraTreesClassifier(n_estimators=500, max_features='sqrt', min_samples_leaf=2,
                               class_weight='balanced', random_state=SEED, n_jobs=-1)
    clf.fit(X_train, y_train)

    pred_rows = []
    metric_rows = []
    confusion_rows = []
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory(prefix='v63_noise_') as tmp:
        tmp = Path(tmp)
        for snr in SNR_LEVELS:
            snr_name = str(snr)
            noisy_dir = tmp / snr_name
            noisy_dir.mkdir()
            test_records = []
            for idx, (p, lab) in enumerate(zip(test.path, test.label)):
                dst = noisy_dir / f'{idx:04d}_{Path(p).name}'
                add_white_noise(Path(p), dst, snr, rng)
                d = extract(dst)
                test_records.append(dict(path=p, noisy_path=str(dst), label=lab, **d))
            valid_test = [r for r in test_records if r['cycles']]
            if len(valid_test) != 300:
                raise RuntimeError(f'{snr_name}: expected 300 valid test records, got {len(valid_test)}')
            raw_test = region_scores(valid_test, models)
            raw_test = (raw_test - mu) / sd
            X_test = make_features(raw_test, 1.50)
            y_test = np.array([C2I[r['label']] for r in valid_test])
            pred = clf.predict(X_test)
            met = calculate_metrics(y_test, pred)
            metric_rows.append({'snr_db': snr_name, 'n_test': len(valid_test), 'accuracy': met['accuracy'],
                                'balanced_accuracy': met['balanced_accuracy'], 'macro_f1': met['macro_f1']})
            cm = np.asarray(met['confusion_matrix'])
            for i, true_class in enumerate(CLASSES):
                for j, pred_class in enumerate(CLASSES):
                    confusion_rows.append({'snr_db': snr_name, 'true': true_class, 'predicted': pred_class, 'count': int(cm[i, j])})
            for r, pidx in zip(valid_test, pred):
                pred_rows.append({'snr_db': snr_name, 'path': r['path'], 'true': r['label'],
                                  'predicted': CLASSES[int(pidx)], 'correct': bool(C2I[r['label']] == pidx),
                                  'n_cycles': len(r['cycles']), 'mean_quality': float(np.mean(r['quality'])) if r['quality'] else 0.0})
            print(f'{snr_name}: accuracy={met["accuracy"]:.4f}, macro_f1={met["macro_f1"]:.4f}', flush=True)
            with open(OUT / f'classification_report_{snr_name}.json', 'w') as f:
                json.dump(met, f, indent=2, ensure_ascii=False)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT / 'noise_metrics.csv', index=False)
    pd.DataFrame(confusion_rows).to_csv(OUT / 'noise_confusion_matrices.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(OUT / 'noise_predictions.csv', index=False)
    summary = {
        'version': 'v6.3-noise-robustness',
        'protocol': 'Train once on clean 700-record Yaseen training split; evaluate fixed 300-record Yaseen hold-out clean and with deterministic additive white Gaussian noise.',
        'n_train': 700, 'n_test': 300, 'seed': SEED, 'snr_levels_db': SNR_LEVELS,
        'noise_type': 'additive white Gaussian noise',
        'model_setting': {'tightening_factor': .70, 'continuity_boost': 1.50, 'classifier': 'ExtraTrees-500'},
        'noisy_test_used_for_training': False,
        'metrics': metrics_df.to_dict('records'),
        'phase_seconds': {'total': round(time.perf_counter() - t0, 3)},
        'resource_usage': {'max_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
                           'user_cpu_seconds': round(resource.getrusage(resource.RUSAGE_SELF).ru_utime, 3),
                           'system_cpu_seconds': round(resource.getrusage(resource.RUSAGE_SELF).ru_stime, 3)},
        'software': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': __import__('sklearn').__version__},
        'platform': platform.platform(), 'processor': platform.processor(), 'cpu_count': os.cpu_count(),
        'interpretation': 'SNR is defined relative to each clean recording RMS. SNR decreases as synthetic noise increases. Results measure robustness to white noise only and do not represent robustness to real environmental noise.'
    }
    with open(OUT / 'v6_3_noise_robustness_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
