#!/usr/bin/env python3
"""Development implementation/orchestrator for the unified v6.3 benchmark.

This file is intentionally separate from scripts/run_v6_3_regionwise_corrector.py.
It never changes the original implementation or its stored results.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json, os, subprocess, sys, time
import pandas as pd

HERE=Path(__file__).resolve()
BENCHMARK=HERE.parents[1]
REPO=BENCHMARK.parents[1]
DEFAULT_DATA=BENCHMARK/'data'/'extracted'
RESULTS=BENCHMARK/'results'
AUDIT=RESULTS/'audits'
CONFIG=BENCHMARK/'configs'/'benchmark_config.json'


def wavs(data_root: Path):
    return sorted(p for p in data_root.rglob('*.wav')) if data_root.exists() else []


def write_status(name, payload):
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT/name).write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')


def run_child(script: Path, data_root: Path):
    env=os.environ.copy(); env['HEART_SOUND_DATA_ROOT']=str(data_root)
    return subprocess.run([sys.executable, str(script)], cwd=BENCHMARK, env=env, check=True)


def build_unified_table():
    rows=[]
    v63=RESULTS/'v6_3_regionwise_corrector'/'test_comparison.csv'
    if v63.exists():
        df=pd.read_csv(v63)
        for _,r in df.iterrows():
            rows.append({'method':'v6.3/'+str(r['algorithm']),'source':'fresh_benchmark','task':'5-class','dataset':'Yaseen','accuracy':r['accuracy'],'balanced_accuracy':r['balanced_accuracy'],'macro_f1':r['macro_f1'],'training_time':'see v6_3_summary.json','inference_latency':'measured by runner only if added','peak_ram':'see v6_3_summary.json'})
    ref=REPO/'results'/'reference_methods_comparison'/'test_comparison.csv'
    if ref.exists():
        df=pd.read_csv(ref)
        for _,r in df.iterrows():
            rows.append({'method':str(r.get('method','reference_method')),'source':'stored_project_reproduction','task':'5-class','dataset':'Yaseen','accuracy':r.get('accuracy'),'balanced_accuracy':r.get('balanced_accuracy'),'macro_f1':r.get('macro_f1'),'training_time':'Not measured in this unified run','inference_latency':'Not measured in this unified run','peak_ram':'Not measured in this unified run'})
    out=RESULTS/'unified_benchmark_results.csv'; pd.DataFrame(rows).to_csv(out,index=False); return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--run-baselines', action='store_true')
    args=ap.parse_args(); data_root=args.data_root.resolve(); files=wavs(data_root)
    status={'version':'v6.3-unified-benchmark-dev','benchmark_root':str(BENCHMARK),'data_root':str(data_root),'wav_count':len(files),'config':str(CONFIG),'original_v63_untouched':True,'status':'ready' if len(files)==1000 else 'blocked'}
    if len(files)!=1000:
        status['reason']='Expected 1000 WAV files; extracted data is unavailable or incomplete.'
        write_status('dev_benchmark_status.json',status)
        print(json.dumps(status, ensure_ascii=False, indent=2)); return 2
    if args.dry_run:
        status['status']='dry_run_ready'; write_status('dev_benchmark_status.json',status); print(json.dumps(status,ensure_ascii=False,indent=2)); return 0
    t0=time.perf_counter()
    run_child(BENCHMARK/'src'/'v6_3_regionwise_corrector_frozen.py', data_root)
    if args.run_baselines:
        run_child(BENCHMARK/'src'/'reference_methods_comparison_frozen.py', data_root)
    table=build_unified_table()
    status.update({'status':'completed','elapsed_seconds':round(time.perf_counter()-t0,3),'unified_table':str(table)})
    write_status('dev_benchmark_status.json',status)
    print(json.dumps(status,ensure_ascii=False,indent=2)); return 0

if __name__=='__main__': raise SystemExit(main())
