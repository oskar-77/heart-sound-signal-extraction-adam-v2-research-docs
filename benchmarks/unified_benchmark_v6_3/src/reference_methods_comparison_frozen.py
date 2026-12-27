#!/usr/bin/env python3
"""Fair comparison of reference-inspired classical methods on the fixed Yaseen split.

Methods implemented here:
- MFCC + Haar-DWT style features + RBF-SVM (Yaseen 2018-inspired)
- Recurrence/RQA features + KNN (Almosained et al.-inspired)

The v6.3 and HSMM-style results are produced by their own scripts and aggregated
separately. All methods use the same 70/30 seed-42 split and training-only CV.
"""
from pathlib import Path
import json, time, resource, platform, sys, os
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.signal import stft
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('HEART_SOUND_DATA_ROOT', ROOT/'data/extracted'))
OUT=ROOT/'results'/'reference_methods_comparison'; OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']; C2I={c:i for i,c in enumerate(CLASSES)}; SEED=42
sys.path.insert(0,str(ROOT/'src'))
import run_v6_1_aligned_prototypes_frozen as v61


def metrics(y,p):
    return {'accuracy':float(accuracy_score(y,p)), 'balanced_accuracy':float(balanced_accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,average='macro'))}


def haar_energy(x, levels=5):
    """Energy of simple orthogonal Haar detail bands; no external wavelet package."""
    x=np.asarray(x,float); out=[]
    for _ in range(levels):
        if len(x)%2: x=x[:-1]
        a=(x[::2]+x[1::2])/np.sqrt(2.0)
        d=(x[::2]-x[1::2])/np.sqrt(2.0)
        out += [float(np.mean(d*d)), float(np.std(d)), float(np.mean(np.abs(d)))]
        x=a
    out += [float(np.mean(x*x)), float(np.std(x)), float(np.mean(np.abs(x)))]
    return out


def mfcc_features(x, sr=8000, n_mels=20, n_coeff=13):
    """Compact MFCC implementation on an already normalized 512-sample cycle."""
    x=np.asarray(x,float); x=x/(np.std(x)+1e-6)
    nperseg=min(128,len(x)); noverlap=nperseg//2
    _,_,z=stft(x,fs=sr,nperseg=nperseg,noverlap=noverlap,nfft=256,boundary=None)
    power=np.abs(z)**2 + 1e-10
    freqs=np.linspace(0,sr/2,power.shape[0])
    mel=lambda f:2595*np.log10(1+f/700)
    inv=lambda m:700*(10**(m/2595)-1)
    lo,hi=mel(20),mel(sr/2)
    edges=inv(np.linspace(lo,hi,n_mels+2))
    fb=np.zeros((n_mels,len(freqs)))
    for i in range(n_mels):
        left,center,right=edges[i:i+3]
        fb[i]=np.maximum(0,np.minimum((freqs-left)/(center-left+1e-9),(right-freqs)/(right-center+1e-9)))
    logmel=np.log(fb@power+1e-9)
    c=dct(logmel,type=2,axis=0,norm='ortho')[:n_coeff]
    return list(np.mean(c,axis=1))+list(np.std(c,axis=1))


def cycle_reference_features(cy):
    y,en,der=cy
    y=np.asarray(y,float)
    # MFCC+DWT representation inspired by the original Yaseen feature-fusion work.
    return np.asarray(mfcc_features(y)+haar_energy(y),float)


def rqa_features(cy):
    """Recurrence plot statistics plus simple signal dynamics."""
    y=np.asarray(cy[0],float); y=(y-np.mean(y))/(np.std(y)+1e-6)
    # Downsample for bounded O(n^2) recurrence computation.
    z=y[::4][:128]; dist=np.abs(z[:,None]-z[None,:]); eps=max(0.10,0.20*np.std(z))
    R=(dist<=eps); n=len(z); eye=np.eye(n,dtype=bool); off=R & ~eye
    rr=float(np.mean(off)); diag=[]; vert=[]
    for k in range(1,n):
        d=np.diag(R,k)
        if len(d): diag.append(float(np.mean(d)))
        v=R[:,k]
        if len(v): vert.append(float(np.mean(v)))
    # Laminarity and determinism proxies from diagonal/vertical recurrence density.
    vals=[rr, float(np.mean(diag)), float(np.std(diag)), float(np.mean(vert)), float(np.std(vert)),
          float(np.mean(np.abs(np.diff(y)))), float(np.std(np.diff(y))), float(np.max(y)-np.min(y)),
          float(np.mean(y*y)), float(np.percentile(y,90)-np.percentile(y,10))]
    return np.asarray(vals,float)


def record_features(rec, fn):
    rows=[fn(c) for c in rec['cycles']]
    if not rows: return np.zeros(len(fn((np.zeros(512),np.zeros(512),np.zeros(512)))))
    a=np.asarray(rows,float)
    return np.concatenate([np.mean(a,axis=0),np.std(a,axis=0)])


def records_from(paths,cache):
    return [dict(path=str(p),label=v61.label(Path(p)),**cache[str(p)]) for p in paths]


def evaluate(name, X, y, Xt, yt, model):
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    rows=[]
    for fold,(tr,va) in enumerate(skf.split(X,y),1):
        model.fit(X[tr],y[tr]); p=model.predict(X[va]); rows.append({'method':name,'fold':fold,**metrics(y[va],p)})
    cv=pd.DataFrame(rows)
    model.fit(X,y); p=model.predict(Xt)
    test=metrics(yt,p)
    test.update({'method':name,'n_test':len(yt),'confusion_matrix':json.dumps(confusion_matrix(yt,p,labels=range(5)).tolist())})
    rec=recall_score(yt,p,labels=range(5),average=None,zero_division=0)
    return cv,test,p,[{'method':name,'class':c,'recall':float(r)} for c,r in zip(CLASSES,rec)]


def main():
    t0=time.perf_counter(); paths=sorted(DATA.rglob('*.wav'))
    manifest=pd.DataFrame({'path':[str(p) for p in paths],'label':[v61.label(p) for p in paths]})
    tr,te=train_test_split(manifest,train_size=.70,stratify=manifest.label,random_state=SEED)
    tr=tr.sample(frac=1,random_state=SEED).reset_index(drop=True); te=te.sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    cache={}; q=[]; t_extract=time.perf_counter()
    for p in paths:
        d=v61.extract(p); cache[str(p)]=d
        q.append({'path':str(p.relative_to(ROOT)),'label':v61.label(p),'n_cycles':len(d['cycles']),'mean_quality':float(np.mean(d['quality'])) if d['quality'] else 0})
    pd.DataFrame(q).to_csv(OUT/'cycle_quality.csv',index=False)
    trr=records_from(tr.path.tolist(),cache); ter=records_from(te.path.tolist(),cache)
    y=np.array([C2I[r['label']] for r in trr]); yt=np.array([C2I[r['label']] for r in ter])
    methods={
      'mfcc_dwt_rbf_svm':(cycle_reference_features,make_pipeline(StandardScaler(),SVC(C=2.0,gamma='scale',class_weight='balanced',random_state=SEED))),
      'rqa_knn':(rqa_features,make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7,weights='distance',p=2)))
    }
    cv_all=[]; tests=[]; recalls=[]; pred_rows=[]; feature_info={}
    for name,(fn,model) in methods.items():
        X=np.asarray([record_features(r,fn) for r in trr]); Xt=np.asarray([record_features(r,fn) for r in ter])
        feature_info[name]=int(X.shape[1]); cv,test,p,rec=evaluate(name,X,y,Xt,yt,model)
        cv_all.append(cv); tests.append(test); recalls.extend(rec)
        pred_rows.extend([{'method':name,'path':r['path'],'true':r['label'],'predicted':CLASSES[int(pi)],'correct':bool(pi==yt[i])} for i,(r,pi) in enumerate(zip(ter,p))])
    cvdf=pd.concat(cv_all,ignore_index=True); cvdf.to_csv(OUT/'cross_validation.csv',index=False)
    cvs=cvdf.groupby('method')[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std']).reset_index(); cvs.columns=['method']+[f'{a}_{b}' for a,b in cvs.columns.tolist()[1:]]; cvs.to_csv(OUT/'cross_validation_summary.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'test_comparison.csv',index=False); pd.DataFrame(recalls).to_csv(OUT/'test_recall_by_class.csv',index=False); pd.DataFrame(pred_rows).to_csv(OUT/'test_predictions.csv',index=False)
    usage=resource.getrusage(resource.RUSAGE_SELF)
    report={'version':'reference-methods-comparison','protocol':'same fixed stratified 70/30 Yaseen split, seed=42; 5-fold CV on training only; fixed test evaluated once','n_total':len(manifest),'n_train':len(tr),'n_test':len(te),'classes':CLASSES,'methods':{'mfcc_dwt_rbf_svm':'MFCC plus Haar-DWT-style band energies with RBF-SVM, inspired by Yaseen/Son/Kwon 2018','rqa_knn':'Recurrence/RQA statistics with distance-weighted KNN, inspired by Almosained et al. 2026'},'feature_counts':feature_info,'cv_summary':cvs.to_dict('records'),'test_results':tests,'phase_seconds':{'cycle_extraction':round(time.perf_counter()-t_extract,3),'total':round(time.perf_counter()-t0,3)},'resource_usage':{'max_rss_mb':round(usage.ru_maxrss/1024,2),'user_cpu_seconds':round(usage.ru_utime,3)},'software':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':__import__('sklearn').__version__,'scipy':__import__('scipy').__version__},'platform':platform.platform(),'processor':platform.processor(),'cpu_count':os.cpu_count()}
    (OUT/'comparison_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
