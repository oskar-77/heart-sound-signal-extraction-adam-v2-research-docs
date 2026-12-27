#!/usr/bin/env python3
"""v6.3: region-wise adaptive overlap calibration and supervised correction.

No Adam is used. Each cardiac cycle is scored independently in four temporal
regions. Prototype ranges are tightened per region, then a supervised boosting
corrector learns which regional metric patterns resolve class overlap.
All prototype fitting, calibration and model selection are training-only.
"""
from pathlib import Path
import os, json, time, platform, sys, copy, warnings, resource
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[1]; DATA=Path(os.environ.get('HEART_SOUND_DATA_ROOT',ROOT/'data/extracted'))
OUT=ROOT/'results'/'v6_3_regionwise_corrector'; OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']; C2I={c:i for i,c in enumerate(CLASSES)}; K=5; SEED=42
METRICS=['robust_probability','quantile_inside','shape','continuity','spectral']; REGIONS=['S1','systole','S2','diastole']; R=4
sys.path.insert(0,str(ROOT/'src'))
from run_v6_1_aligned_prototypes_frozen import label, extract, build_models, feature, record_scores

def records_from(paths,cache): return [dict(path=str(p),label=label(Path(p)),**cache[str(p)]) for p in paths]
def tighten_models(models,factor):
    mm=copy.deepcopy(models)
    for c in CLASSES:
        for m in mm[c]:
            center=m['med']; m['q05']=center+factor*(m['q05']-center); m['q95']=center+factor*(m['q95']-center); m['mad']=np.maximum(.03,factor*m['mad'])
    return mm

def region_slices(n=512):
    # Same piecewise allocation used by v6.1: 25%, 35%, 20%, 20%.
    return [(0,round(n*.25)),(round(n*.25),round(n*.60)),(round(n*.60),round(n*.80)),(round(n*.80),n)]

def region_similarity(cy,m):
    z=feature(cy); out=[]
    for a,b in region_slices(z.shape[1]):
        zz=z[:,a:b]; mm=m['med'][:,a:b]; mad=m['mad'][:,a:b]; q05=m['q05'][:,a:b]; q95=m['q95'][:,a:b]
        rz=np.abs(zz-mm)/(1.4826*mad+1e-6); robust=float(np.mean(np.exp(-np.clip(rz,0,20))))
        outside=np.maximum(q05-zz,0)+np.maximum(zz-q95,0); width=np.maximum(q95-q05,.05); inside=float(np.mean(np.exp(-outside/(width+.02))))
        shape=float(np.exp(-np.sqrt(np.mean((zz[0]-mm[0])**2))))
        continuity=float(np.mean(np.exp(-np.abs(np.diff(zz[0])-np.diff(mm[0]))/(np.std(np.diff(mm[0]))+.03))))
        spectral=float(np.exp(-abs(zz[5,0]-mm[5,0])*20)); out.append([robust,inside,shape,continuity,spectral])
    return np.asarray(out)

def region_scores(records,models):
    allrows=[]
    for rec in records:
        class_rows=[]
        for c in CLASSES:
            proto=[]
            for m in models[c]:
                ss=[region_similarity(cy,m) for cy in rec['cycles']]
                proto.append(np.average(ss,axis=0,weights=rec['quality']) if ss else np.zeros((R,5)))
            class_rows.append(np.max(proto,axis=0) if proto else np.zeros((R,5)))
        allrows.append(class_rows)
    return np.asarray(allrows,float) # n x class x region x metric

def calibrate(a,b):
    mu=a.mean(axis=0); sd=a.std(axis=0)+.05; return (a-mu)/sd,(b-mu)/sd,mu,sd

def make_features(z, continuity_boost=1.25):
    z=z.copy(); z[:,:,:,3]*=continuity_boost
    # Keep region scores, plus class-level regional continuity margins and compactness cues.
    cont=z[:,:,:,3]; others=np.delete(z,3,axis=3).mean(axis=3)
    margin=cont-others
    # Region-to-region continuity pattern helps distinguish equal global scores.
    temporal=np.diff(cont,axis=2).reshape(len(z),-1)
    return np.concatenate([z.reshape(len(z),-1),margin.reshape(len(z),-1),temporal],axis=1)

def metrics(y,p): return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro'))}
def candidates():
    return {'hist_gradient_boosting':HistGradientBoostingClassifier(max_iter=250,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1.0,random_state=SEED),'extra_trees':ExtraTreesClassifier(n_estimators=500,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1),'rbf_svm':make_pipeline(StandardScaler(),SVC(C=2.0,gamma='scale',class_weight='balanced',random_state=SEED))}
def prepare(a,b,tight=.85,boost=1.25):
    m=tighten_models(build_models(a),tight); ra=region_scores(a,m); rb=region_scores(b,m); ra,rb,mu,sd=calibrate(ra,rb); return make_features(ra,boost),make_features(rb,boost)

def main():
    t0=time.perf_counter(); paths=sorted(DATA.rglob('*.wav')); manifest=pd.DataFrame({'path':[str(p) for p in paths],'label':[label(p) for p in paths]}); tr,te=train_test_split(manifest,train_size=.70,stratify=manifest.label,random_state=SEED); tr=tr.sample(frac=1,random_state=SEED).reset_index(drop=True); te=te.sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    t_extract=time.perf_counter(); cache={}; qr=[]
    for p in paths:
        d=extract(p); cache[str(p)]=d; qr.append({'path':str(p.relative_to(ROOT)),'label':label(p),'n_cycles':len(d['cycles']),'mean_quality':float(np.mean(d['quality'])) if d['quality'] else 0,'bpm':d['bpm']})
    extract_seconds=time.perf_counter()-t_extract; pd.DataFrame(qr).to_csv(OUT/'cycle_quality.csv',index=False); trr=records_from(tr.path.tolist(),cache); ter=records_from(te.path.tolist(),cache); ytr=np.array([C2I[x['label']] for x in trr]); yte=np.array([C2I[x['label']] for x in ter])
    settings=[('tight085_cont125',.85,1.25),('tight070_cont150',.70,1.50),('tight090_cont125',.90,1.25)]
    t_cv=time.perf_counter(); skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED); rows=[]
    for name,tight,boost in settings:
        for fold,(ia,ib) in enumerate(skf.split(np.zeros(len(trr)),ytr),1):
            Xa,Xb=prepare([trr[i] for i in ia],[trr[i] for i in ib],tight,boost)
            for alg,model in candidates().items():
                model.fit(Xa,ytr[ia]); p=model.predict(Xb); rows.append({'setting':name,'algorithm':alg,'fold':fold,**metrics(ytr[ib],p)})
    cv_seconds=time.perf_counter()-t_cv; cv=pd.DataFrame(rows); cv.to_csv(OUT/'cross_validation.csv',index=False); cvs=cv.groupby(['setting','algorithm'])[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std']).reset_index(); cvs.columns=['setting','algorithm']+[f'{a}_{b}' for a,b in cvs.columns.tolist()[2:]]; cvs=cvs.sort_values(['macro_f1_mean','balanced_accuracy_mean','accuracy_mean'],ascending=False).reset_index(drop=True); cvs.to_csv(OUT/'cross_validation_summary.csv',index=False); chosen=cvs.iloc[0]; setting=str(chosen.setting); algname=str(chosen.algorithm); settingmap={x[0]:(x[1],x[2]) for x in settings}; tight,boost=settingmap[setting]
    t_prepare=time.perf_counter(); Xtr,Xte=prepare(trr,ter,tight,boost); prepare_seconds=time.perf_counter()-t_prepare; final=[]; rec=[]; fitted={}; fit_seconds=0.0; test_seconds=0.0
    for alg,model in candidates().items():
        t_fit=time.perf_counter(); model.fit(Xtr,ytr); fit_seconds+=time.perf_counter()-t_fit; t_test=time.perf_counter(); p=model.predict(Xte); test_seconds+=time.perf_counter()-t_test; fitted[alg]=model; final.append({'setting':setting,'algorithm':alg,'split':'test',**metrics(yte,p),'confusion_matrix':json.dumps(confusion_matrix(yte,p,labels=range(K)).tolist())}); rec += [{'setting':setting,'algorithm':alg,'class':c,'recall':float(r)} for c,r in zip(CLASSES,recall_score(yte,p,labels=range(K),average=None,zero_division=0))]
    finaldf=pd.DataFrame(final); finaldf.to_csv(OUT/'test_comparison.csv',index=False); pd.DataFrame(rec).to_csv(OUT/'test_recall_by_class.csv',index=False); p=fitted[algname].predict(Xte); pd.DataFrame({'path':te.path,'true':te.label,'predicted':[CLASSES[i] for i in p],'correct':p==yte}).to_csv(OUT/'winner_test_predictions.csv',index=False)
    usage=resource.getrusage(resource.RUSAGE_SELF); report={'version':'v6.3-regionwise-corrector','adam_used':False,'correction_type':'supervised region-wise boosting corrector','regions':REGIONS,'feature_layout':'class x 4 temporal regions x 5 local metrics + continuity margins + temporal continuity differences','selection_rule':'highest 5-fold training-CV macro_f1 mean, then balanced_accuracy and accuracy','n_train':len(tr),'n_test':len(te),'settings':{n:{'tightening_factor':t,'continuity_boost':b} for n,t,b in settings},'selected_setting':setting,'selected_algorithm':algname,'selected_cv_metrics':chosen.to_dict(),'cv_summary':cvs.to_dict('records'),'selected_test_metrics':finaldf[finaldf.algorithm==algname].iloc[0].to_dict(),'all_test_results':finaldf.to_dict('records'),'phase_seconds':{'cycle_extraction':round(extract_seconds,3),'cross_validation_training_and_scoring':round(cv_seconds,3),'final_feature_preparation':round(prepare_seconds,3),'final_model_fitting_all_three':round(fit_seconds,3),'final_prediction_all_three':round(test_seconds,3),'total':round(time.perf_counter()-t0,3)},'resource_usage':{'max_rss_mb':round(usage.ru_maxrss/1024,2),'user_cpu_seconds':round(usage.ru_utime,3),'system_cpu_seconds':round(usage.ru_stime,3)},'software':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':__import__('sklearn').__version__,'scipy':__import__('scipy').__version__},'platform':platform.platform(),'processor':platform.processor(),'cpu_count':os.cpu_count()}
    with open(OUT/'v6_3_summary.json','w') as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
