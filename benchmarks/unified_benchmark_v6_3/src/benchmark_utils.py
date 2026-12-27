"""Shared utilities for the independent unified v6.3 benchmark."""
from pathlib import Path
import json, hashlib, platform, subprocess, sys, time
import numpy as np
import pandas as pd

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARK_ROOT.parents[1]
DATA_ROOT = BENCHMARK_ROOT / "data" / "extracted"
RESULTS_ROOT = BENCHMARK_ROOT / "results"
ORIGINAL_RESULTS = RESULTS_ROOT / "reference_v6_3_original"
CLASSES = ["AS", "MR", "MS", "MVP", "N"]

def load_json(path):
    path=Path(path)
    return json.loads(path.read_text()) if path.exists() else None

def load_config():
    return load_json(BENCHMARK_ROOT/"configs/benchmark_config.json")

def wav_files():
    return sorted(p for p in DATA_ROOT.rglob("*") if p.is_file() and p.suffix.lower()==".wav") if DATA_ROOT.exists() else []

def availability():
    files=wav_files()
    return {"data_root":str(DATA_ROOT),"wav_count":len(files),"status":"available" if files else "Not available in the repository"}

def label_from_path(path):
    parts={p.upper() for p in Path(path).parts}
    for c in CLASSES:
        if c in parts or Path(path).stem.upper().startswith(c+"_"):
            return c
    return "UNKNOWN"

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def source_status():
    return {"fresh_benchmark_metrics":"Not run" if not wav_files() else "available to run",
            "stored_original_results":str(ORIGINAL_RESULTS),
            "patient_ids":"Not available in the repository"}

def unavailable(message):
    print(message)
    return pd.DataFrame()

def read_original_csv(name):
    p=ORIGINAL_RESULTS/name
    return pd.read_csv(p) if p.exists() else unavailable(f"Not available: {p}")

def read_original_summary():
    return load_json(ORIGINAL_RESULTS/"v6_3_summary.json")

def stored_predictions():
    return read_original_csv("winner_test_predictions.csv")

def metric_dict(y_true,y_pred):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, cohen_kappa_score
    return {"accuracy":float(accuracy_score(y_true,y_pred)),"balanced_accuracy":float(balanced_accuracy_score(y_true,y_pred)),"macro_f1":float(f1_score(y_true,y_pred,average="macro")),"weighted_f1":float(f1_score(y_true,y_pred,average="weighted")),"macro_precision":float(precision_score(y_true,y_pred,average="macro",zero_division=0)),"macro_recall":float(recall_score(y_true,y_pred,average="macro",zero_division=0)),"cohen_kappa":float(cohen_kappa_score(y_true,y_pred))}

def bootstrap_ci(y_true,y_pred,metric="accuracy",n=1000,seed=42):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    rng=np.random.default_rng(seed); y_true=np.asarray(y_true); y_pred=np.asarray(y_pred); vals=[]
    fn={"accuracy":accuracy_score,"balanced_accuracy":balanced_accuracy_score,"macro_f1":lambda a,b:f1_score(a,b,average="macro")}[metric]
    for _ in range(n):
        idx=rng.integers(0,len(y_true),len(y_true)); vals.append(fn(y_true[idx],y_pred[idx]))
    return {"metric":metric,"estimate":float(fn(y_true,y_pred)),"lower_95":float(np.percentile(vals,2.5)),"upper_95":float(np.percentile(vals,97.5)),"n_bootstrap":n,"seed":seed}

def environment():
    return {"python":sys.version,"platform":platform.platform(),"processor":platform.processor(),"cpu_count":__import__('os').cpu_count()}
