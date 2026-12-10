#!/usr/bin/env python3
"""Controlled ablation study for v6.3.

The split, prototype tightening, continuity boost, classifier and random seed
are fixed. Each run removes exactly one feature block from the v6.3 feature
vector. The continuity ablation removes continuity itself plus its derived
margins and temporal differences; the transition ablation removes only the
between-region continuity differences.
"""
from pathlib import Path
import json, time, resource, sys, warnings, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.ensemble import ExtraTreesClassifier
warnings.filterwarnings('ignore')

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(__import__('os').environ.get('HEART_SOUND_DATA_ROOT',ROOT/'data/extracted'))
OUT=ROOT/'results'/'v6_3_ablation'; OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']; C2I={c:i for i,c in enumerate(CLASSES)}; K=5; SEED=42
METRICS=['robust_probability','quantile_inside','shape','continuity','spectral']; REGIONS=['S1','systole','S2','diastole']
sys.path.insert(0,str(ROOT/'scripts'))
import run_v6_3_regionwise_corrector as base
from run_v6_1_aligned_prototypes import label, extract, build_models

ABLATIONS=[
    ('full','all feature blocks retained'),
    ('drop_robust_probability','remove robust probability'),
    ('drop_quantile_inside','remove outside-distance/quantile'),
    ('drop_shape','remove shape similarity'),
    ('drop_continuity','remove continuity, continuity margins and continuity transitions'),
    ('drop_spectral','remove spectral similarity'),
    ('drop_transition_differences','remove only temporal continuity differences'),
]

def records_from(paths,cache): return [dict(path=str(p),label=label(Path(p)),**cache[str(p)]) for p in paths]
def metrics(y,p): return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro'))}

def make_features_ablation(z,ablation,continuity_boost=1.50):
    """Build v6.3 features after removing one named block."""
    keep=np.ones(5,dtype=bool)
    if ablation.startswith('drop_') and ablation not in ('drop_transition_differences','drop_continuity'):
        keep[METRICS.index(ablation.replace('drop_',''))]=False
    zz=z.copy()
    zz[:,:,:,3]*=continuity_boost
    cont=zz[:,:,:,3]
    if ablation=='drop_continuity':
        keep[3]=False
    # Preserve the original v6.3 ordering: region-major, then metric-major.
    # Concatenating one metric at a time would change Extra Trees' feature
    # layout even when the full information content stayed the same.
    blocks=[zz[:,:,:,keep].reshape(len(z),-1)]
    if ablation!='drop_continuity':
        others=np.delete(zz,3,axis=3).mean(axis=3)
        margin=cont-others
        blocks.append(margin.reshape(len(z),-1))
        if ablation!='drop_transition_differences':
            blocks.append(np.diff(cont,axis=2).reshape(len(z),-1))
    return np.concatenate(blocks,axis=1)

def prepare(a,b,ablation):
    models=base.tighten_models(build_models(a),.70)
    ra=base.region_scores(a,models); rb=base.region_scores(b,models)
    ra,rb,_,_=base.calibrate(ra,rb)
    return make_features_ablation(ra,ablation),make_features_ablation(rb,ablation)

def clf():
    return ExtraTreesClassifier(n_estimators=500,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1)

def main():
    t0=time.perf_counter(); paths=sorted(DATA.rglob('*.wav'))
    manifest=pd.DataFrame({'path':[str(p) for p in paths],'label':[label(p) for p in paths]})
    tr,te=train_test_split(manifest,train_size=.70,stratify=manifest.label,random_state=SEED)
    tr=tr.sample(frac=1,random_state=SEED).reset_index(drop=True); te=te.sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    cache={}; q=[]; t_extract=time.perf_counter()
    for p in paths:
        d=extract(p); cache[str(p)]=d; q.append({'path':str(p.relative_to(ROOT)),'label':label(p),'n_cycles':len(d['cycles']),'mean_quality':float(np.mean(d['quality'])) if d['quality'] else 0,'bpm':d['bpm']})
    extract_seconds=time.perf_counter()-t_extract; pd.DataFrame(q).to_csv(OUT/'cycle_quality.csv',index=False)
    trr=records_from(tr.path.tolist(),cache); ter=records_from(te.path.tolist(),cache); ytr=np.array([C2I[r['label']] for r in trr]); yte=np.array([C2I[r['label']] for r in ter])
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED); cv_rows=[]; t_cv=time.perf_counter()
    for ablation,description in ABLATIONS:
        for fold,(ia,ib) in enumerate(skf.split(np.zeros(len(trr)),ytr),1):
            Xa,Xb=prepare([trr[i] for i in ia],[trr[i] for i in ib],ablation)
            model=clf(); model.fit(Xa,ytr[ia]); p=model.predict(Xb)
            cv_rows.append({'ablation':ablation,'description':description,'fold':fold,'n_features':Xa.shape[1],**metrics(ytr[ib],p)})
    cv_seconds=time.perf_counter()-t_cv; cv=pd.DataFrame(cv_rows); cv.to_csv(OUT/'cross_validation.csv',index=False)
    cvs=cv.groupby(['ablation','description','n_features'])[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std']).reset_index(); cvs.columns=['ablation','description','n_features']+[f'{a}_{b}' for a,b in cvs.columns.tolist()[3:]]; cvs['delta_macro_f1_vs_full']=cvs.macro_f1_mean-cvs.loc[cvs.ablation=='full','macro_f1_mean'].iloc[0]; cvs['delta_accuracy_vs_full']=cvs.accuracy_mean-cvs.loc[cvs.ablation=='full','accuracy_mean'].iloc[0]; cvs=cvs.sort_values('macro_f1_mean',ascending=False).reset_index(drop=True); cvs.to_csv(OUT/'cross_validation_summary.csv',index=False)
    final_rows=[]; recall_rows=[]; predictions=[]; t_prepare=time.perf_counter()
    for ablation,_ in ABLATIONS:
        Xtr,Xte=prepare(trr,ter,ablation)
        model=clf(); model.fit(Xtr,ytr); p=model.predict(Xte); m=metrics(yte,p)
        final_rows.append({'ablation':ablation,'n_features':Xtr.shape[1],'split':'test',**m,'confusion_matrix':json.dumps(confusion_matrix(yte,p,labels=range(K)).tolist())})
        recall_rows += [{'ablation':ablation,'class':c,'recall':float(r)} for c,r in zip(CLASSES,recall_score(yte,p,labels=range(K),average=None,zero_division=0))]
        predictions.append(pd.DataFrame({'ablation':ablation,'path':te.path,'true':te.label,'predicted':[CLASSES[i] for i in p],'correct':p==yte}))
    prepare_seconds=time.perf_counter()-t_prepare; finaldf=pd.DataFrame(final_rows); finaldf.to_csv(OUT/'test_comparison.csv',index=False); pd.DataFrame(recall_rows).to_csv(OUT/'test_recall_by_class.csv',index=False); pd.concat(predictions,ignore_index=True).to_csv(OUT/'all_test_predictions.csv',index=False)
    plotdf=finaldf.set_index('ablation').loc[[x[0] for x in ABLATIONS]].reset_index()
    ax=plotdf.set_index('ablation')[['accuracy','balanced_accuracy','macro_f1']].mul(100).plot.bar(figsize=(12,5),color=['#4472C4','#70AD47','#ED7D31']); ax.set_ylim(88,100); ax.set_ylabel('percentage'); ax.set_title('v6.3 one-block-at-a-time ablation on fixed test set'); ax.tick_params(axis='x',rotation=35); plt.tight_layout(); plt.savefig(OUT/'ablation_test_metrics.png',dpi=160); plt.close()
    cvplot=cvs.set_index('ablation').loc[[x[0] for x in ABLATIONS]]; ax=cvplot[['macro_f1_mean']].mul(100).plot.bar(figsize=(12,4),legend=False,color='#5B9BD5'); ax.errorbar(range(len(cvplot)),cvplot.macro_f1_mean.mul(100),yerr=cvplot.macro_f1_std.mul(100),fmt='none',ecolor='black',capsize=4); ax.set_ylim(88,99); ax.set_ylabel('5-fold CV Macro-F1 (%)'); ax.set_title('v6.3 ablation CV Macro-F1'); ax.tick_params(axis='x',rotation=35); plt.tight_layout(); plt.savefig(OUT/'ablation_cv_macro_f1.png',dpi=160); plt.close()
    usage=resource.getrusage(resource.RUSAGE_SELF); full_test=finaldf[finaldf.ablation=='full'].iloc[0].to_dict()
    report={'version':'v6.3-ablation','baseline':'v6.3-regionwise-corrector','fixed_setting':'tight070_cont150','fixed_algorithm':'extra_trees','continuity_boost':1.50,'protocol':'70/30 stratified split, prototypes and calibration built inside each training fold, 5-fold CV on training only, fixed test set','ablations':[{'name':a,'description':d} for a,d in ABLATIONS],'n_train':len(tr),'n_test':len(te),'cv_summary':cvs.to_dict('records'),'test_results':finaldf.to_dict('records'),'full_test_result':full_test,'phase_seconds':{'cycle_extraction':round(extract_seconds,3),'cross_validation':round(cv_seconds,3),'final_preparation_and_training':round(prepare_seconds,3),'total':round(time.perf_counter()-t0,3)},'resource_usage':{'max_rss_mb':round(usage.ru_maxrss/1024,2),'user_cpu_seconds':round(usage.ru_utime,3),'system_cpu_seconds':round(usage.ru_stime,3)},'software':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':__import__('sklearn').__version__,'scipy':__import__('scipy').__version__},'platform':platform.platform(),'processor':platform.processor(),'cpu_count':__import__('os').cpu_count()}
    with open(OUT/'v6_3_ablation_summary.json','w') as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
