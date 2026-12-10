#!/usr/bin/env python3
import json, platform, sys, time, os, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import welch

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('HEART_SOUND_DATA_ROOT', ROOT/'data/extracted'))
OUT=ROOT/'results'/'data_audit'; OUT.mkdir(parents=True, exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']

def label(p):
    for c in CLASSES:
        if p.parent.name.startswith(c+'_') or p.name.startswith('New_'+c+'_'):
            return c
    return 'UNKNOWN'

def read(path):
    fs,x=wavfile.read(path); x=np.asarray(x)
    orig_dtype=str(x.dtype); channels=1 if x.ndim==1 else x.shape[1]
    x=x.astype(np.float64)
    if x.ndim==2: x=x.mean(axis=1)
    scale=max(abs(np.iinfo(np.int16).min),np.iinfo(np.int16).max) if np.issubdtype(np.asarray(wavfile.read(path)[1]).dtype,np.integer) else 1.0
    if scale>1: x=x/scale
    x=x-np.median(x)
    rms=float(np.sqrt(np.mean(x*x))) if len(x) else 0
    peak=float(np.max(np.abs(x))) if len(x) else 0
    zcr=float(np.mean(np.diff(np.signbit(x))!=0)) if len(x)>1 else 0
    silent=float(np.mean(np.abs(x)<max(1e-8,0.01*peak))) if len(x) else 1
    f,p=welch(x,fs=fs,nperseg=min(len(x),2048)) if len(x)>8 else (np.array([]),np.array([]))
    centroid=float(np.sum(f*p)/np.sum(p)) if len(p) and np.sum(p)>0 else 0
    return dict(fs=int(fs), samples=len(x), duration_s=len(x)/fs if fs else 0, channels=channels, dtype=orig_dtype, rms=rms, peak=peak, zero_crossing_rate=zcr, near_silence_fraction=silent, spectral_centroid_hz=centroid)

def main():
    t0=time.perf_counter(); paths=sorted(DATA.rglob('*.wav'))
    rows=[]; failures=[]
    for i,p in enumerate(paths,1):
        try: rows.append({'path':str(p.relative_to(ROOT)),'class':label(p),**read(p)})
        except Exception as e: failures.append({'path':str(p),'error':repr(e)})
    df=pd.DataFrame(rows); df.to_csv(OUT/'audio_manifest.csv',index=False)
    numeric=['fs','samples','duration_s','channels','rms','peak','zero_crossing_rate','near_silence_fraction','spectral_centroid_hz']
    grouped=df.groupby('class')[numeric].agg(['count','mean','std','min','median','max']) if len(df) else pd.DataFrame()
    grouped_dict={}
    for cls, values in grouped.round(6).to_dict(orient='index').items():
        grouped_dict[str(cls)]={str(k[0])+'__'+str(k[1]): (None if pd.isna(v) else float(v)) for k,v in values.items()}
    summary={
      'created_utc':pd.Timestamp.utcnow().isoformat(), 'root':str(DATA), 'files_found':len(paths), 'files_read':len(df), 'failures':failures,
      'classes':df['class'].value_counts().sort_index().to_dict() if len(df) else {},
      'unique_sample_rates':sorted(df.fs.unique().tolist()) if len(df) else [], 'unique_channels':sorted(df.channels.unique().tolist()) if len(df) else [],
      'numeric_summary':grouped_dict,
      'overall_summary':df[numeric].agg(['count','mean','std','min','median','max']).round(6).to_dict() if len(df) else {},
      'runtime_seconds':round(time.perf_counter()-t0,3), 'python':sys.version, 'platform':platform.platform(), 'processor':platform.processor(), 'cpu_count':os.cpu_count(),
    }
    with open(OUT/'audit_summary.json','w') as f: json.dump(summary,f,indent=2,ensure_ascii=False)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
