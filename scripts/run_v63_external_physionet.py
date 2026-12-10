#!/usr/bin/env python3
"""External generalization test for v6.3 on PhysioNet/CinC 2016.

Protocol:
- Build v6.3 prototypes from the original Yaseen data only.
- Keep the original 5-class v6.3 representation and Extra Trees corrector.
- Apply the trained model to PhysioNet/CinC 2016 without fitting on target data.
- Report both raw five-class predictions and the fair binary projection:
  N -> Normal, AS/MR/MS/MVP -> Abnormal.

PhysioNet/CinC 2016 does not provide the same five disease labels as Yaseen;
therefore the binary result is an external Normal-vs-Abnormal generalization
result, not a five-class disease-classification result.
"""
from pathlib import Path
import os, sys, json, time, platform, resource, re, csv
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
YASEEN = ROOT / 'data' / 'extracted'
PHYSIO = Path(os.environ.get('PHYSIONET_EXTERNAL_ROOT', ROOT / 'data' / 'external' / 'physionet_challenge_2016'))
OUT = ROOT / 'results' / 'v6_3_external_physionet'
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']
C2I = {c: i for i, c in enumerate(CLASSES)}
SEED = 42

sys.path.insert(0, str(ROOT / 'scripts'))
from run_v6_1_aligned_prototypes import label, extract, build_models
from run_v6_3_regionwise_corrector import region_scores, make_features, tighten_models, calibrate, candidates, metrics


def find_reference_files(root):
    names = {'reference.csv', 'reference.txt', 'references.csv', 'references.txt'}
    return [p for p in root.rglob('*') if p.is_file() and p.name.lower() in names]


def normalize_target_label(value):
    s = str(value).strip().lower()
    # PhysioNet/CinC 2016 REFERENCE.csv convention: 1 = normal, -1 = abnormal.
    if s in {'1', 'normal', 'normal\n', 'false', 'no'}:
        return 'Normal'
    if s in {'-1', '0', 'abnormal', 'abnormal\n', 'true', 'yes'}:
        return 'Abnormal'
    if s.startswith('abnormal'):
        return 'Abnormal'
    if s.startswith('normal'):
        return 'Normal'
    return None


def load_physionet_labels(root):
    refs = find_reference_files(root)
    labels = {}
    for ref in refs:
        try:
            text = ref.read_text(errors='ignore').splitlines()
        except Exception:
            continue
        for line in text:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [x.strip() for x in re.split(r'[,;\t ]+', line) if x.strip()]
            if len(parts) < 2:
                continue
            rid = Path(parts[0]).stem
            lab = normalize_target_label(parts[1])
            if lab:
                labels[rid] = lab
    return labels, [str(x) for x in refs]


def record(path, lab, cache):
    d = cache.get(str(path))
    if d is None:
        d = extract(path)
    return {'path': str(path), 'label': lab, **d}


def summarize_binary(y_true, y_pred):
    order = ['Normal', 'Abnormal']
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro')),
        'confusion_matrix_order_Normal_Abnormal': confusion_matrix(y_true, y_pred, labels=order).tolist(),
        'classification_report': classification_report(y_true, y_pred, labels=order, output_dict=True, zero_division=0),
    }


def main():
    t0 = time.perf_counter()
    yaseen_paths = sorted(YASEEN.rglob('*.wav'))
    if len(yaseen_paths) != 1000:
        raise RuntimeError(f'Expected 1000 Yaseen WAV files, found {len(yaseen_paths)}')
    physio_paths = sorted(PHYSIO.rglob('*.wav'))
    labels, ref_files = load_physionet_labels(PHYSIO)
    rows = []
    for p in physio_paths:
        if p.stem in labels:
            rows.append({'path': str(p), 'label': labels[p.stem]})
    physio_manifest = pd.DataFrame(rows)
    if physio_manifest.empty:
        raise RuntimeError(f'No PhysioNet labels matched WAV files. Reference files: {ref_files}')
    if len(physio_manifest.label.unique()) < 2:
        raise RuntimeError('PhysioNet manifest has fewer than two target classes')
    # User-requested bounded external evaluation: 300 records, balanced by label.
    # This is a reproducible evaluation subset, not the full PhysioNet prevalence.
    per_class = 150
    selected = []
    for lab in ['Normal', 'Abnormal']:
        part = physio_manifest[physio_manifest.label == lab]
        if len(part) < per_class:
            raise RuntimeError(f'Not enough PhysioNet records for {lab}: {len(part)}')
        selected.append(part.sample(n=per_class, random_state=SEED).sort_values('path'))
    physio_manifest = pd.concat(selected, ignore_index=True).sort_values('path').reset_index(drop=True)

    # Preserve the original v6.3 70/30 training philosophy: only 700 Yaseen files
    # build the external model; the 300 Yaseen files remain an unused hold-out.
    y_manifest = pd.DataFrame({'path': [str(p) for p in yaseen_paths], 'label': [label(p) for p in yaseen_paths]})
    ytr, yhold = train_test_split(y_manifest, train_size=.70, stratify=y_manifest.label, random_state=SEED)
    ytr = ytr.sample(frac=1, random_state=SEED).reset_index(drop=True)
    yhold = yhold.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)

    cache = {}
    quality_rows = []
    t_extract = time.perf_counter()
    all_paths = list(ytr.path) + list(physio_manifest.path)
    for idx, pstr in enumerate(all_paths, 1):
        try:
            d = extract(Path(pstr))
            cache[pstr] = d
            quality_rows.append({'path': pstr, 'dataset': 'Yaseen_train' if pstr in set(ytr.path) else 'PhysioNet',
                                 'n_cycles': len(d['cycles']),
                                 'mean_quality': float(np.mean(d['quality'])) if d['quality'] else 0.0,
                                 'bpm': float(d.get('bpm', 0.0)), 'method': d.get('method', '')})
        except Exception as exc:
            cache[pstr] = {'cycles': [], 'quality': [], 'method': 'failed', 'error': repr(exc), 'bpm': 0.0}
            quality_rows.append({'path': pstr, 'dataset': 'Yaseen_train' if pstr in set(ytr.path) else 'PhysioNet',
                                 'n_cycles': 0, 'mean_quality': 0.0, 'bpm': 0.0, 'method': 'failed', 'error': repr(exc)})
        if idx % 250 == 0:
            print(f'processed {idx}/{len(all_paths)} recordings', flush=True)
    extract_seconds = time.perf_counter() - t_extract
    pd.DataFrame(quality_rows).to_csv(OUT / 'external_cycle_quality.csv', index=False)

    train_records = [record(p, lab, cache) for p, lab in zip(ytr.path, ytr.label)]
    target_records = [record(p, lab, cache) for p, lab in zip(physio_manifest.path, physio_manifest.label)]
    valid_train = [r for r in train_records if r['cycles']]
    valid_target = [r for r in target_records if r['cycles']]
    if len(valid_train) < 600 or len(valid_target) < 100:
        raise RuntimeError(f'Too few valid records: train={len(valid_train)}, target={len(valid_target)}')

    # Exact selected v6.3 setting from the recorded internal experiment.
    tight, boost = .70, 1.50
    t_model = time.perf_counter()
    models = tighten_models(build_models(valid_train), tight)
    raw_train = region_scores(valid_train, models)
    raw_target = region_scores(valid_target, models)
    raw_train, raw_target, mu, sd = calibrate(raw_train, raw_target)
    X_train = make_features(raw_train, boost)
    X_target = make_features(raw_target, boost)
    y_train = np.array([C2I[r['label']] for r in valid_train])
    y_target_5 = np.array([C2I.get(r['label'], -1) for r in valid_target])
    y_target_bin = np.array(['Normal' if r['label'] == 'Normal' else 'Abnormal' for r in valid_target])
    model = ExtraTreesClassifier(n_estimators=500, max_features='sqrt', min_samples_leaf=2,
                                 class_weight='balanced', random_state=SEED, n_jobs=-1)
    model.fit(X_train, y_train)
    pred_5 = model.predict(X_target)
    pred_5_names = np.array([CLASSES[i] for i in pred_5])
    pred_bin = np.where(pred_5_names == 'N', 'Normal', 'Abnormal')
    model_seconds = time.perf_counter() - t_model

    metrics_bin = summarize_binary(y_target_bin, pred_bin)
    metrics_by_source = {}
    for source in sorted(set(Path(x).parent.name for x in physio_manifest.path)):
        ids = np.array([Path(r['path']).parent.name == source for r in valid_target])
        metrics_by_source[source] = {'n': int(ids.sum()), **summarize_binary(y_target_bin[ids], pred_bin[ids])} if ids.sum() else {'n': 0}
    pred_df = pd.DataFrame({'path': [r['path'] for r in valid_target], 'true_binary': y_target_bin,
                            'predicted_5class': pred_5_names, 'predicted_binary': pred_bin,
                            'correct_binary': pred_bin == y_target_bin,
                            'n_cycles': [len(r['cycles']) for r in valid_target],
                            'mean_quality': [float(np.mean(r['quality'])) for r in valid_target]})
    pred_df.to_csv(OUT / 'external_predictions.csv', index=False)
    pd.DataFrame({'dataset': ['Yaseen_train', 'PhysioNet_target'],
                  'n_total': [len(train_records), len(target_records)],
                  'n_valid_cycles': [len(valid_train), len(valid_target)],
                  'n_failed_cycles': [len(train_records)-len(valid_train), len(target_records)-len(valid_target)]}).to_csv(OUT / 'external_counts.csv', index=False)

    usage = resource.getrusage(resource.RUSAGE_SELF)
    summary = {
        'version': 'v6.3-external-physionet',
        'protocol': 'Train v6.3 five-class prototypes/corrector on 700 Yaseen recordings; no fitting on PhysioNet; project five-class prediction projected to Normal vs Abnormal.',
        'source_dataset': 'Yaseen 2018', 'target_dataset': 'PhysioNet/CinC Challenge 2016 training set',
        'yaseen_train_total': int(len(train_records)), 'yaseen_train_valid': int(len(valid_train)),
        'yaseen_holdout_unused': int(len(yhold)), 'physionet_target_total_labeled': int(len(target_records)),
        'physionet_target_valid': int(len(valid_target)),
        'physionet_selection': {'n_total_requested': 300, 'per_class_requested': 150, 'seed': SEED, 'sampling': 'stratified balanced subset from labeled training records'},
        'physionet_reference_files': ref_files,
        'selected_setting': {'tightening_factor': tight, 'continuity_boost': boost},
        'five_class_projection': 'N -> Normal; AS/MR/MS/MVP -> Abnormal',
        'binary_metrics': metrics_bin,
        'metrics_by_physionet_source_folder': metrics_by_source,
        'raw_five_class_prediction_counts': pd.Series(pred_5_names).value_counts().to_dict(),
        'phase_seconds': {'feature_extraction': round(extract_seconds, 3), 'model_and_scoring': round(model_seconds, 3), 'total': round(time.perf_counter()-t0, 3)},
        'resource_usage': {'max_rss_mb': round(usage.ru_maxrss/1024, 2), 'user_cpu_seconds': round(usage.ru_utime, 3), 'system_cpu_seconds': round(usage.ru_stime, 3)},
        'software': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': __import__('sklearn').__version__},
        'platform': platform.platform(), 'processor': platform.processor(), 'cpu_count': os.cpu_count(),
        'interpretation': 'This is an external binary domain-generalization result. PhysioNet does not provide the five Yaseen disease labels, so raw five-class predictions are diagnostic only and must not be reported as five-class ground-truth accuracy.'
    }
    with open(OUT / 'v6_3_external_physionet_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
