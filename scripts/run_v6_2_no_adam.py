#!/usr/bin/env python3
"""v6.2 experiment: local signatures with overlap tightening and continuity emphasis.

Adam is intentionally removed. Prototype construction and score calibration are
fit only on the training files in every CV fold. A final model is selected by
5-fold training CV and evaluated once on the fixed 30% test split.
"""
from pathlib import Path
import os, json, time, platform, sys, copy, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[1]; DATA=Path(os.environ.get('HEART_SOUND_DATA_ROOT',ROOT/'data/extracted'))
OUT=ROOT/'results'/'v6_2_no_adam'; OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']; C2I={c:i for i,c in enumerate(CLASSES)}; K=5; SEED=42
METRICS=['robust_probability','quantile_inside','shape','continuity','spectral']; N=512
sys.path.insert(0,str(ROOT/'scripts'))
from run_v6_1_aligned_prototypes import label, extract, build_models, record_scores, calibrate_scores

def records_from(paths, cache):
    return [dict(path=str(p),label=label(Path(p)),**cache[str(p)]) for p in paths]

def tighten_models(models, factor):
    mm=copy.deepcopy(models)
    if factor >= .999: return mm
    for c in CLASSES:
        for m in mm[c]:
            center=m['med']
            m['q05']=center+factor*(m['q05']-center)
            m['q95']=center+factor*(m['q95']-center)
            # MAD is a local spread estimate used by robust_probability too.
            m['mad']=np.maximum(.03,center*0 + factor*m['mad'])
    return mm

def score_features(raw, mu=None, sd=None, continuity_boost=1.0):
    if mu is None: mu=raw.mean(axis=0)
    if sd is None: sd=raw.std(axis=0)+.05
    z=(raw-mu)/sd
    z[:,:,3]*=continuity_boost
    # Add explicit local continuity evidence and its signed margin over other metrics.
    cont=z[:,:,3]
    other=np.delete(z,[3],axis=2).mean(axis=2)
    extra=np.concatenate([z.reshape(len(z),-1),cont, (cont-other)],axis=1)
    return extra,mu,sd

def metrics(y,p):
    return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro'))}

def candidates():
    return {
      'hist_gradient_boosting':HistGradientBoostingClassifier(max_iter=250,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1.0,random_state=SEED),
      'extra_trees':ExtraTreesClassifier(n_estimators=500,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1),
      'rbf_svm':make_pipeline(StandardScaler(),SVC(C=2.0,gamma='scale',class_weight='balanced',random_state=SEED))
    }

def fit_score(records_fit, records_eval, variant):
    models=build_models(records_fit); models=tighten_models(models,variant['tightening_factor'])
    raw_fit=record_scores(records_fit,models); raw_eval=record_scores(records_eval,models)
    Xfit,mu,sd=score_features(raw_fit,continuity_boost=variant['continuity_boost'])
    Xeval,_,_=score_features(raw_eval,mu,sd,variant['continuity_boost'])
    return Xfit,Xeval

def main():
    t0=time.perf_counter(); paths=sorted(DATA.rglob('*.wav')); manifest=pd.DataFrame({'path':[str(p) for p in paths],'label':[label(p) for p in paths]})
    tr,te=train_test_split(manifest,train_size=.70,stratify=manifest.label,random_state=SEED); tr=tr.sample(frac=1,random_state=SEED).reset_index(drop=True); te=te.sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    cache={}; qrows=[]
    for p in paths:
        d=extract(p); cache[str(p)]=d; qrows.append({'path':str(p.relative_to(ROOT)),'label':label(p),'n_cycles':len(d['cycles']),'mean_quality':float(np.mean(d['quality'])) if d['quality'] else 0,'bpm':d['bpm']})
    pd.DataFrame(qrows).to_csv(OUT/'cycle_quality.csv',index=False)
    trr=records_from(tr.path.tolist(),cache); ter=records_from(te.path.tolist(),cache); ytr=np.array([C2I[r['label']] for r in trr]); yte=np.array([C2I[r['label']] for r in ter])
    variants={
      'standard':{'tightening_factor':1.00,'continuity_boost':1.00},
      'tight_085':{'tightening_factor':.85,'continuity_boost':1.00},
      'tight_070':{'tightening_factor':.70,'continuity_boost':1.00},
      'continuity_125':{'tightening_factor':1.00,'continuity_boost':1.25},
      'tight085_cont125':{'tightening_factor':.85,'continuity_boost':1.25},
      'tight070_cont150':{'tightening_factor':.70,'continuity_boost':1.50}
    }
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED); cvrows=[]
    for variant_name,variant in variants.items():
        for fold, (ia,ib) in enumerate(skf.split(np.zeros(len(trr)),ytr),1):
            a=[trr[i] for i in ia]; b=[trr[i] for i in ib]
            Xa,Xb=fit_score(a,b,variant); ya=ytr[ia]; yb=ytr[ib]
            for alg,model in candidates().items():
                model.fit(Xa,ya); p=model.predict(Xb); cvrows.append({'variant':variant_name,'algorithm':alg,'fold':fold,**metrics(yb,p)})
    cv=pd.DataFrame(cvrows); cv.to_csv(OUT/'cross_validation.csv',index=False)
    cvs=cv.groupby(['variant','algorithm'])[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std']).reset_index(); cvs.columns=['variant','algorithm']+[f'{a}_{b}' for a,b in cvs.columns.tolist()[2:]]; cvs=cvs.sort_values(['macro_f1_mean','balanced_accuracy_mean','accuracy_mean'],ascending=False).reset_index(drop=True); cvs.to_csv(OUT/'cross_validation_summary.csv',index=False)
    selected_variant=str(cvs.iloc[0].variant); selected_algorithm=str(cvs.iloc[0].algorithm); variant=variants[selected_variant]
    Xtr,Xte=fit_score(trr,ter,variant); final=[]; recalls=[]; fitted={}
    for alg,model in candidates().items():
        model.fit(Xtr,ytr); fitted[alg]=model; p=model.predict(Xte); final.append({'variant':selected_variant,'algorithm':alg,'split':'test',**metrics(yte,p),'confusion_matrix':json.dumps(confusion_matrix(yte,p,labels=range(K)).tolist())})
        for c,r in zip(CLASSES,recall_score(yte,p,labels=range(K),average=None,zero_division=0)): recalls.append({'variant':selected_variant,'algorithm':alg,'class':c,'recall':float(r)})
    finaldf=pd.DataFrame(final); finaldf.to_csv(OUT/'test_comparison.csv',index=False); pd.DataFrame(recalls).to_csv(OUT/'test_recall_by_class.csv',index=False)
    model=fitted[selected_algorithm]; pred=model.predict(Xte); pd.DataFrame({'path':te.path,'true':te.label,'predicted':[CLASSES[i] for i in pred],'correct':pred==yte}).to_csv(OUT/'winner_test_predictions.csv',index=False)
    report={'version':'v6.2-no-adam','adam_used':False,'selection_rule':'highest 5-fold training-CV macro_f1 mean, then balanced_accuracy and accuracy','n_files':len(manifest),'n_train':len(tr),'n_test':len(te),'variants':variants,'selected_variant':selected_variant,'selected_algorithm':selected_algorithm,'selected_cv_metrics':cvs.iloc[0].to_dict(),'cv_summary':cvs.to_dict('records'),'selected_test_metrics':finaldf[finaldf.algorithm==selected_algorithm].iloc[0].to_dict(),'all_test_results':finaldf.to_dict('records'),'runtime_seconds':round(time.perf_counter()-t0,3),'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'cpu_count':os.cpu_count()}
    with open(OUT/'v6_2_summary.json','w') as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
