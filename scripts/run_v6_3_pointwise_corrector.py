#!/usr/bin/env python3
"""Development v6.3: point-wise adaptive prototype tightening.

The tightening factor is computed independently for every waveform point and
class from training-only prototype overlap and class-center separation. No test
sample is used to estimate the point-wise map, select the setting, or fit the
final corrector.
"""
from pathlib import Path
import os, json, time, platform, sys, copy, warnings, resource
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('HEART_SOUND_DATA_ROOT',ROOT/'data/extracted'))
OUT=ROOT/'results'/'v6_3_pointwise_corrector'; OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']; C2I={c:i for i,c in enumerate(CLASSES)}; K=5; SEED=42
REGIONS=['S1','systole','S2','diastole']; R=4
sys.path.insert(0,str(ROOT/'scripts'))
from run_v6_1_aligned_prototypes import label, extract, build_models, feature

def records_from(paths,cache):
    return [dict(path=str(p),label=label(Path(p)),**cache[str(p)]) for p in paths]

def region_slices(n=512):
    return [(0,round(n*.25)),(round(n*.25),round(n*.60)),(round(n*.60),round(n*.80)),(round(n*.80),n)]

def pointwise_alpha(models, strength='full'):
    """Return class x point tightening factors using training prototypes only."""
    # Use prototype overlap and center separation, then normalize each class
    # across points so the map remains genuinely point-wise instead of
    # collapsing to the clipping boundary when intervals are broad.
    alpha_by_class=[]
    for ci,c in enumerate(CLASSES):
        per_proto=[]
        for m in models[c]:
            center=np.asarray(m['med'])[0]
            lo=np.asarray(m['q05'])[0]
            hi=np.asarray(m['q95'])[0]
            width=np.maximum(hi-lo,.05)
            overlaps=[]; separations=[]
            for d in CLASSES:
                if d==c: continue
                md=models[d][0]
                dc=np.asarray(md['med'])[0]; dl=np.asarray(md['q05'])[0]; dh=np.asarray(md['q95'])[0]
                inter=np.maximum(0,np.minimum(hi,dh)-np.maximum(lo,dl))
                overlaps.append(inter/np.minimum(width,np.maximum(dh-dl,.05)))
                separations.append(np.abs(center-dc)/(0.5*(width+np.maximum(dh-dl,.05))+.03))
            overlap=np.clip(np.max(np.asarray(overlaps),axis=0),0,1)
            separation=np.min(np.asarray(separations),axis=0)
            # More overlap and smaller center separation produce stronger tightening.
            lo_o,hi_o=np.quantile(overlap,[.10,.90]); lo_s,hi_s=np.quantile(separation,[.10,.90])
            overlap_n=(overlap-lo_o)/(hi_o-lo_o+1e-6)
            separation_n=(separation-lo_s)/(hi_s-lo_s+1e-6)
            a=.82-.16*np.clip(overlap_n,0,1)-.10*(1-np.clip(separation_n,0,1))
            per_proto.append(np.clip(a,.55,.92))
        alpha_by_class.append(np.mean(np.asarray(per_proto),axis=0) if per_proto else np.ones(512)*.75)
    alpha=np.asarray(alpha_by_class)
    if strength=='conservative': alpha=.5+.5*alpha
    elif strength=='strong': alpha=.90*alpha
    return np.clip(alpha,.45,.98)

def tighten_models_pointwise(models,alpha):
    mm=copy.deepcopy(models)
    for ci,c in enumerate(CLASSES):
        for m in mm[c]:
            a=alpha[ci][None,:]
            center=np.asarray(m['med'])
            m['q05']=center+a*(np.asarray(m['q05'])-center)
            m['q95']=center+a*(np.asarray(m['q95'])-center)
            m['mad']=np.maximum(.03,a*np.asarray(m['mad']))
    return mm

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
    rows=[]
    for rec in records:
        class_rows=[]
        for c in CLASSES:
            proto=[]
            for m in models[c]:
                ss=[region_similarity(cy,m) for cy in rec['cycles']]
                proto.append(np.average(ss,axis=0,weights=rec['quality']) if ss else np.zeros((R,5)))
            class_rows.append(np.max(proto,axis=0) if proto else np.zeros((R,5)))
        rows.append(class_rows)
    return np.asarray(rows,float)

def calibrate(a,b):
    mu=a.mean(axis=0); sd=a.std(axis=0)+.05
    return (a-mu)/sd,(b-mu)/sd

def make_features(z,continuity_boost=1.5):
    z=z.copy(); z[:,:,:,3]*=continuity_boost
    cont=z[:,:,:,3]; others=np.delete(z,3,axis=3).mean(axis=3)
    margin=cont-others; temporal=np.diff(cont,axis=2).reshape(len(z),-1)
    return np.concatenate([z.reshape(len(z),-1),margin.reshape(len(z),-1),temporal],axis=1)

def candidates():
    return {'hist_gradient_boosting':HistGradientBoostingClassifier(max_iter=250,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1.0,random_state=SEED),'extra_trees':ExtraTreesClassifier(n_estimators=500,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1),'rbf_svm':make_pipeline(StandardScaler(),SVC(C=2.0,gamma='scale',class_weight='balanced',random_state=SEED))}

def metrics(y,p):
    return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro'))}

def prepare(a,b,strength):
    base=build_models(a); alpha=pointwise_alpha(base,strength); m=tighten_models_pointwise(base,alpha)
    ra=region_scores(a,m); rb=region_scores(b,m); ra,rb=calibrate(ra,rb)
    return make_features(ra),make_features(rb),alpha

def main():
    t0=time.perf_counter(); paths=sorted(DATA.rglob('*.wav'))
    manifest=pd.DataFrame({'path':[str(p) for p in paths],'label':[label(p) for p in paths]})
    tr,te=train_test_split(manifest,train_size=.70,stratify=manifest.label,random_state=SEED)
    tr=tr.sample(frac=1,random_state=SEED).reset_index(drop=True); te=te.sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    cache={}; quality=[]; t_extract=time.perf_counter()
    for p in paths:
        d=extract(p); cache[str(p)]=d; quality.append({'path':str(p.relative_to(ROOT)),'label':label(p),'n_cycles':len(d['cycles']),'mean_quality':float(np.mean(d['quality'])) if d['quality'] else 0,'bpm':d['bpm']})
    extract_seconds=time.perf_counter()-t_extract; pd.DataFrame(quality).to_csv(OUT/'cycle_quality.csv',index=False)
    trr=records_from(tr.path.tolist(),cache); ter=records_from(te.path.tolist(),cache); ytr=np.array([C2I[r['label']] for r in trr]); yte=np.array([C2I[r['label']] for r in ter])
    strengths=['conservative','full','strong']; t_cv=time.perf_counter(); rows=[]
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    for strength in strengths:
        for fold,(ia,ib) in enumerate(skf.split(np.zeros(len(trr)),ytr),1):
            Xa,Xb,_=prepare([trr[i] for i in ia],[trr[i] for i in ib],strength)
            for alg,model in candidates().items():
                model.fit(Xa,ytr[ia]); p=model.predict(Xb); rows.append({'setting':f'pointwise_{strength}_cont150','algorithm':alg,'fold':fold,**metrics(ytr[ib],p)})
    cv_seconds=time.perf_counter()-t_cv; cv=pd.DataFrame(rows); cv.to_csv(OUT/'cross_validation.csv',index=False)
    cvs=cv.groupby(['setting','algorithm'])[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std']).reset_index(); cvs.columns=['setting','algorithm']+[f'{a}_{b}' for a,b in cvs.columns.tolist()[2:]]; cvs=cvs.sort_values(['macro_f1_mean','balanced_accuracy_mean','accuracy_mean'],ascending=False).reset_index(drop=True); cvs.to_csv(OUT/'cross_validation_summary.csv',index=False)
    chosen=cvs.iloc[0]; setting=str(chosen.setting); algname=str(chosen.algorithm); strength=setting.replace('pointwise_','').replace('_cont150','')
    t_prepare=time.perf_counter(); Xtr,Xte,alpha=prepare(trr,ter,strength); prepare_seconds=time.perf_counter()-t_prepare
    alpha_summary=[]
    for ci,c in enumerate(CLASSES):
        for a,b in region_slices(alpha.shape[1]): alpha_summary.append({'class':c,'region':REGIONS[len(alpha_summary)%4],'alpha_mean':float(alpha[ci,a:b].mean()),'alpha_min':float(alpha[ci,a:b].min()),'alpha_max':float(alpha[ci,a:b].max())})
    pd.DataFrame(alpha_summary).to_csv(OUT/'pointwise_alpha_summary.csv',index=False)
    plt.figure(figsize=(10,4));
    for ci,c in enumerate(CLASSES): plt.plot(alpha[ci],label=c,alpha=.8)
    for x in [128,307,410]: plt.axvline(x,color='gray',lw=.6)
    plt.ylim(.4,1.0); plt.xlabel('normalized cycle point (0-511)'); plt.ylabel('point-wise tightening factor'); plt.title('Training-derived point-wise tightening maps'); plt.legend(ncol=5); plt.tight_layout(); plt.savefig(OUT/'pointwise_alpha_map.png',dpi=160); plt.close()
    final=[]; recalls=[]; fitted={}; fit_seconds=0; test_seconds=0
    for alg,model in candidates().items():
        a=time.perf_counter(); model.fit(Xtr,ytr); fit_seconds+=time.perf_counter()-a; a=time.perf_counter(); p=model.predict(Xte); test_seconds+=time.perf_counter()-a; fitted[alg]=model
        final.append({'setting':setting,'algorithm':alg,'split':'test',**metrics(yte,p),'confusion_matrix':json.dumps(confusion_matrix(yte,p,labels=range(K)).tolist())})
        recalls += [{'setting':setting,'algorithm':alg,'class':c,'recall':float(r)} for c,r in zip(CLASSES,recall_score(yte,p,labels=range(K),average=None,zero_division=0))]
    finaldf=pd.DataFrame(final); finaldf.to_csv(OUT/'test_comparison.csv',index=False); pd.DataFrame(recalls).to_csv(OUT/'test_recall_by_class.csv',index=False)
    p=fitted[algname].predict(Xte); pd.DataFrame({'path':te.path,'true':te.label,'predicted':[CLASSES[i] for i in p],'correct':p==yte}).to_csv(OUT/'winner_test_predictions.csv',index=False)
    baseline=json.load(open(ROOT/'results/v6_3_regionwise_corrector/v6_3_summary.json'))
    comp=pd.DataFrame([{'version':'v6.3_fixed','accuracy':baseline['selected_test_metrics']['accuracy'],'balanced_accuracy':baseline['selected_test_metrics']['balanced_accuracy'],'macro_f1':baseline['selected_test_metrics']['macro_f1']},{'version':'v6.3_pointwise','accuracy':float(finaldf[finaldf.algorithm==algname].iloc[0].accuracy),'balanced_accuracy':float(finaldf[finaldf.algorithm==algname].iloc[0].balanced_accuracy),'macro_f1':float(finaldf[finaldf.algorithm==algname].iloc[0].macro_f1)}]); comp.to_csv(OUT/'fixed_vs_pointwise.csv',index=False)
    ax=comp.set_index('version').mul(100).plot.bar(figsize=(9,4),color=['#4472C4','#70AD47','#ED7D31']); ax.set_ylim(85,100); ax.set_ylabel('percentage'); ax.set_title('Fixed versus point-wise adaptive tightening'); ax.tick_params(axis='x',rotation=0); plt.tight_layout(); plt.savefig(OUT/'fixed_vs_pointwise.png',dpi=160); plt.close()
    usage=resource.getrusage(resource.RUSAGE_SELF)
    report={'version':'v6.3-pointwise-corrector-dev','adam_used':False,'correction_type':'training-derived point-wise adaptive tightening plus supervised region-wise corrector','pointwise_rule':'alpha decreases with prototype interval overlap and small nearest-class center separation; alpha is clipped to [0.45,0.98]','strengths':strengths,'regions':REGIONS,'n_train':len(tr),'n_test':len(te),'selected_setting':setting,'selected_algorithm':algname,'selected_strength':strength,'selected_cv_metrics':chosen.to_dict(),'cv_summary':cvs.to_dict('records'),'selected_test_metrics':finaldf[finaldf.algorithm==algname].iloc[0].to_dict(),'all_test_results':finaldf.to_dict('records'),'fixed_v63_reference':baseline['selected_test_metrics'],'phase_seconds':{'cycle_extraction':round(extract_seconds,3),'cross_validation_training_and_scoring':round(cv_seconds,3),'final_feature_preparation':round(prepare_seconds,3),'final_model_fitting_all_three':round(fit_seconds,3),'final_prediction_all_three':round(test_seconds,3),'total':round(time.perf_counter()-t0,3)},'resource_usage':{'max_rss_mb':round(usage.ru_maxrss/1024,2),'user_cpu_seconds':round(usage.ru_utime,3),'system_cpu_seconds':round(usage.ru_stime,3)},'software':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':__import__('sklearn').__version__,'scipy':__import__('scipy').__version__},'platform':platform.platform(),'processor':platform.processor(),'cpu_count':os.cpu_count()}
    with open(OUT/'v6_3_pointwise_summary.json','w') as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
