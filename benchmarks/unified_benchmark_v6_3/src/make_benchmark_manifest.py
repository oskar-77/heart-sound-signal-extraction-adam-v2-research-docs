#!/usr/bin/env python3
"""Create a hash-based data manifest without reading labels from model outputs."""
from pathlib import Path
import argparse, csv, hashlib, json
CLASSES={'AS','MR','MS','MVP','N'}
def infer_label(p):
    for part in (p.parent.name, p.name):
        u=part.upper()
        for c in sorted(CLASSES, key=len, reverse=True):
            if u == c or u.startswith(c+'_') or u.startswith('NEW_'+c+'_'):
                return c
    return 'UNKNOWN'
def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-root',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    files=sorted(a.data_root.rglob('*.wav')); rows=[]
    for p in files:
        rows.append({'path':str(p),'label':infer_label(p),'size_bytes':p.stat().st_size,'sha256':sha256(p)})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','label','size_bytes','sha256']); w.writeheader(); w.writerows(rows)
    print(json.dumps({'files':len(rows),'labels':{c:sum(r['label']==c for r in rows) for c in sorted(CLASSES)},'output':str(a.output)},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
