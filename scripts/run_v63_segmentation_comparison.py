#!/usr/bin/env python3
"""Compare v6.3 fixed-ratio regions with a training-only 4-state HSMM-style splitter.

This is a duration-constrained HSMM-inspired segmentation, not a literal Springer
implementation: the repository has no Springer package or manual boundary labels.
The classifier, prototype logic, calibration and fixed split are kept unchanged.
"""
from pathlib import Path
import copy, json, time, resource, sys, platform
import numpy as np
import pandas as pd
from scipy.signal import resample
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(__import__('os').environ.get('HEART_SOUND_DATA_ROOT', ROOT/'data/extracted'))
OUT=ROOT/'results'/'v6_3_segmentation_comparison'; OUT.mkdir(parents=True, exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']; C2I={c:i for i,c in enumerate(CLASSES)}; SEED=42
TIGHT=.70; BOOST=1.50; N=512; ALLOC=[128,179,102,103]

sys.path.insert(0,str(ROOT/'scripts'))
import run_v6_1_aligned_prototypes as v61
import run_v6_3_regionwise_corrector as v63


def metric(y,p):
    return {'accuracy':float(accuracy_score(y,p)), 'balanced_accuracy':float(balanced_accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,average='macro')), 'confusion_matrix':confusion_matrix(y,p,labels=range(5)).tolist(),
            'recall_by_class':dict(zip(CLASSES, recall_score(y,p,labels=range(5),average=None,zero_division=0).tolist()))}

# ---------- HSMM-style segmentation ----------
TARGET=np.array([.25,.35,.20,.20])
MINF=np.array([.12,.20,.10,.12]); MAXF=np.array([.40,.55,.35,.45])

def emission_features(cy):
    y,en,d=cy[:3]
    q=np.column_stack([np.asarray(en,float), np.abs(np.asarray(d,float))])
    med=np.median(q,axis=0); scale=np.percentile(q,75,axis=0)-np.percentile(q,25,axis=0)
    return (q-med)/(scale+1e-6)

def fit_hsmm(records):
    chunks=[[] for _ in range(4)]
    base=[0,.25,.60,.80,1.0]
    for r in records:
        for cy in r['cycles']:
            q=emission_features(cy)
            for s,(a,b) in enumerate(zip(base[:-1],base[1:])):
                ia,ib=round(a*N),round(b*N); chunks[s].append(q[ia:ib])
    means=np.array([np.median(np.concatenate(x,axis=0),axis=0) for x in chunks])
    scales=np.array([np.percentile(np.concatenate(x,axis=0),75,axis=0)-np.percentile(np.concatenate(x,axis=0),25,axis=0) for x in chunks])
    scales=np.maximum(scales,.25)
    return {'means':means,'scales':scales,'n_train_cycles':sum(len(r['cycles']) for r in records)}

def hsmm_bounds(cy, params):
    q=emission_features(cy); T=len(q); S=4
    cost=np.empty((S,T))
    for s in range(S):
        z=((q-params['means'][s])/(params['scales'][s]+1e-6))**2
        cost[s]=np.sum(z,axis=1)
    pref=np.concatenate([np.zeros((S,1)),np.cumsum(cost,axis=1)],axis=1)
    dp=np.full((S,T+1),np.inf); prev=np.full((S,T+1),-1,dtype=int)
    # dynamic program over ordered states and physiological duration ranges
    for s in range(S):
        lo=max(1,round(MINF[s]*T)); hi=min(T,round(MAXF[s]*T))
        for end in range(lo,T+1):
            start_min=max(0,end-hi); start_max=end-lo
            if s==0:
                starts=[0] if start_min<=0<=start_max else []
                for st in starts:
                    dur=(end-st)/T; val=pref[s,end]-pref[s,st] + 3.0*((dur-TARGET[s])/.15)**2
                    dp[s,end]=val; prev[s,end]=st
            else:
                for st in range(start_min,start_max+1):
                    if not np.isfinite(dp[s-1,st]): continue
                    dur=(end-st)/T; val=dp[s-1,st]+pref[s,end]-pref[s,st]+3.0*((dur-TARGET[s])/.15)**2
                    if val<dp[s,end]: dp[s,end]=val; prev[s,end]=st
    if not np.isfinite(dp[-1,T]): return np.array([0,round(.25*T),round(.60*T),round(.80*T),T])
    b=[T]
    end=T
    for s in range(S-1,-1,-1):
        st=prev[s,end]; b.append(int(st)); end=int(st)
    return np.array(sorted(b),dtype=int)

def alt_feature(cy):
    """Build the same six channels as v6.1 after HSMM-defined regions."""
    y,en,d,bounds=cy
    rows=[]
    for (u,v),n in zip(zip(bounds[:-1],bounds[1:]),ALLOC):
        yy=resample(y[u:v],n) if v-u>3 else np.zeros(n)
        ee=resample(en[u:v],n) if v-u>3 else np.zeros(n)
        dd=resample(d[u:v],n) if v-u>3 else np.zeros(n)
        rows.append(np.vstack([yy,ee,dd,np.abs(dd),np.gradient(ee),np.full(n,0.0)]))
    z=np.concatenate(rows,axis=1)
    f=np.fft.rfft(y); power=np.abs(f); spectral=float(np.sum(np.arange(len(power))*power)/(np.sum(power)+1e-9)/len(power))
    z[5,:]=spectral
    return z

def transform_records(records, params):
    out=[]; bounds_rows=[]
    for r in records:
        rr=copy.copy(r); cycles=[]; qs=[]
        for idx,cy in enumerate(r['cycles']):
            b=hsmm_bounds(cy,params); cycles.append((cy[0],cy[1],cy[2],b)); qs.append(r['quality'][idx])
            bounds_rows.append({'path':r['path'],'cycle':idx,'S1_end':b[1]/N,'systole_end':b[2]/N,'S2_end':b[3]/N,'method':'hsmm_style'})
        rr['cycles']=cycles; rr['quality']=qs; out.append(rr)
    return out, bounds_rows

# ---------- data/protocol ----------
def records_from(paths,cache):
    return [dict(path=str(p),label=v61.label(Path(p)),**cache[str(p)]) for p in paths]

def prepare(records_a, records_b, segmentation):
    if segmentation=='current':
        aa,bb=records_a,records_b
    else:
        params=fit_hsmm(records_a)
        aa,_=transform_records(records_a,params); bb,_=transform_records(records_b,params)
    models=v63.tighten_models(v61.build_models(aa),TIGHT)
    ra=v63.region_scores(aa,models); rb=v63.region_scores(bb,models)
    ra,rb,mu,sd=v63.calibrate(ra,rb)
    return v63.make_features(ra,BOOST), v63.make_features(rb,BOOST)

def evaluate_variant(trr, ter, ytr, yte, segmentation):
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    cv=[]
    for fold,(ia,ib) in enumerate(skf.split(np.zeros(len(trr)),ytr),1):
        xa,xb=prepare([trr[i] for i in ia],[trr[i] for i in ib],segmentation)
        clf=ExtraTreesClassifier(n_estimators=500,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1)
        clf.fit(xa,ytr[ia]); p=clf.predict(xb); cv.append({'fold':fold,**metric(ytr[ib],p)})
    Xtr,Xte=prepare(trr,ter,segmentation)
    clf=ExtraTreesClassifier(n_estimators=500,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1)
    t=time.perf_counter(); clf.fit(Xtr,ytr); fit_s=time.perf_counter()-t
    t=time.perf_counter(); p=clf.predict(Xte); pred_s=time.perf_counter()-t
    return pd.DataFrame(cv), metric(yte,p), fit_s, pred_s, p

def main():
    t0=time.perf_counter(); paths=sorted(DATA.rglob('*.wav'))
    manifest=pd.DataFrame({'path':[str(p) for p in paths],'label':[v61.label(p) for p in paths]})
    tr,te=train_test_split(manifest,train_size=.70,stratify=manifest.label,random_state=SEED)
    tr=tr.sample(frac=1,random_state=SEED).reset_index(drop=True); te=te.sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    cache={}; q=[]
    for p in paths:
        d=v61.extract(p); cache[str(p)]=d; q.append({'path':str(p.relative_to(ROOT)),'label':v61.label(p),'n_cycles':len(d['cycles']),'mean_quality':float(np.mean(d['quality'])) if d['quality'] else 0})
    pd.DataFrame(q).to_csv(OUT/'cycle_quality.csv',index=False)
    trr=records_from(tr.path.tolist(),cache); ter=records_from(te.path.tolist(),cache); ytr=np.array([C2I[r['label']] for r in trr]); yte=np.array([C2I[r['label']] for r in ter])
    variants=[]; cv_all=[]; test_preds={}
    for seg in ['current','hsmm_style']:
        cv,test,fit_s,pred_s,p=evaluate_variant(trr,ter,ytr,yte,seg)
        cv['segmentation']=seg; cv_all.append(cv); test_preds[seg]=p
        variants.append({'segmentation':seg,'accuracy':test['accuracy'],'balanced_accuracy':test['balanced_accuracy'],'macro_f1':test['macro_f1'],'confusion_matrix':json.dumps(test['confusion_matrix']),'fit_seconds':fit_s,'prediction_seconds':pred_s,'cv_accuracy_mean':cv.accuracy.mean(),'cv_accuracy_std':cv.accuracy.std(),'cv_macro_f1_mean':cv.macro_f1.mean(),'cv_macro_f1_std':cv.macro_f1.std(),'cv_balanced_accuracy_mean':cv.balanced_accuracy.mean(),'cv_balanced_accuracy_std':cv.balanced_accuracy.std()})
        pd.DataFrame([{'segmentation':seg,'true':r['label'],'predicted':CLASSES[int(p[i])],'correct':bool(p[i]==yte[i]),'path':r['path']} for i,r in enumerate(ter)]).to_csv(OUT/f'{seg}_predictions.csv',index=False)
    comp=pd.DataFrame(variants); comp.to_csv(OUT/'segmentation_comparison.csv',index=False); pd.concat(cv_all,ignore_index=True).to_csv(OUT/'cross_validation_by_segmentation.csv',index=False)
    hsmm_params=fit_hsmm(trr); _,bounds=transform_records(trr,hsmm_params); pd.DataFrame(bounds).to_csv(OUT/'hsmm_training_boundaries.csv',index=False)
    # same test records, segmentation fitted on all training only
    _,test_bounds=transform_records(ter,hsmm_params); pd.DataFrame(test_bounds).to_csv(OUT/'hsmm_test_boundaries.csv',index=False)
    report={'version':'v6.3-segmentation-comparison','protocol':'same fixed 70/30 split, same v6.3 features, tight070_cont150, continuity_boost=1.5, Extra Trees baseline; 5-fold CV on training only','baseline':'current v6.3 autocorrelation + landmark anchors + fixed region allocation','alternative':'training-only duration-constrained 4-state HSMM-style segmentation using envelope and absolute derivative emissions','springer_literal_implementation':False,'reason':'no Springer package or manual S1/S2 boundary annotations were present in the repository','n_train':len(tr),'n_test':len(te),'classes':CLASSES,'results':variants,'hsmm_duration_targets':TARGET.tolist(),'hsmm_duration_min':MINF.tolist(),'hsmm_duration_max':MAXF.tolist(),'n_train_cycles_for_hsmm':hsmm_params['n_train_cycles'],'runtime_seconds':round(time.perf_counter()-t0,3),'resources':{'max_rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'cpu_count':__import__('os').cpu_count()},'software':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':__import__('sklearn').__version__,'scipy':__import__('scipy').__version__},'platform':platform.platform()}
    (OUT/'segmentation_comparison_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
