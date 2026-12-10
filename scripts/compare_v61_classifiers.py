#!/usr/bin/env python3
"""Compare classifiers on v6.1 exported local-signature metric scores.

The 70/30 file split is preserved. Algorithm selection is performed only by
5-fold stratified CV inside the 70% training files; the 30% test is evaluated
once after selection. No test result is used for tuning.
"""
from pathlib import Path
import json, time, platform, sys, os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'/'v6_1_classifier_comparison'; OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']; C2I={c:i for i,c in enumerate(CLASSES)}; SEED=42
METRICS=['robust_probability','quantile_inside','shape','continuity','spectral']

def load_scores():
    d=pd.read_csv(ROOT/'results/v6_1_aligned_prototypes/detailed_metric_scores.csv')
    X=d.pivot_table(index=['split','path','true'],columns=['scored_class'],values=METRICS)
    X.columns=[f'{metric}__{klass}' for metric,klass in X.columns]
    X=X.reset_index()
    cols=[f'{m}__{c}' for m in METRICS for c in CLASSES]
    return X,cols

def metrics(y,p):
    return {'accuracy':float(accuracy_score(y,p)),
            'balanced_accuracy':float(balanced_accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,average='macro'))}

def make_candidates():
    return {
      'logistic_regression':make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=3000,class_weight='balanced',random_state=SEED)),
      'linear_svm':make_pipeline(StandardScaler(),LinearSVC(C=0.5,class_weight='balanced',max_iter=5000,random_state=SEED)),
      'rbf_svm':make_pipeline(StandardScaler(),SVC(C=2.0,gamma='scale',class_weight='balanced',random_state=SEED)),
      'random_forest':RandomForestClassifier(n_estimators=500,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1),
      'extra_trees':ExtraTreesClassifier(n_estimators=500,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1),
      'hist_gradient_boosting':HistGradientBoostingClassifier(max_iter=250,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1.0,random_state=SEED)
    }

def main():
    t0=time.perf_counter(); df,cols=load_scores()
    train=df[df.split=='train'].reset_index(drop=True); test=df[df.split=='test'].reset_index(drop=True)
    X=train[cols].to_numpy(float); y=train.true.map(C2I).to_numpy(); Xt=test[cols].to_numpy(float); yt=test.true.map(C2I).to_numpy()
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    cv_rows=[]; candidates=make_candidates()
    for fold,(tr,va) in enumerate(skf.split(X,y),1):
        for name,model in candidates.items():
            model.fit(X[tr],y[tr]); pred=model.predict(X[va]); cv_rows.append({'algorithm':name,'fold':fold,'n':len(va),**metrics(y[va],pred)})
    cv=pd.DataFrame(cv_rows); cv.to_csv(OUT/'cross_validation_comparison.csv',index=False)
    cv_summary=cv.groupby('algorithm')[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std']).reset_index()
    cv_summary.columns=['algorithm']+[f'{a}_{b}' for a,b in cv_summary.columns.tolist()[1:]]
    cv_summary=cv_summary.sort_values(['macro_f1_mean','balanced_accuracy_mean','accuracy_mean'],ascending=False).reset_index(drop=True)
    cv_summary.to_csv(OUT/'cross_validation_summary.csv',index=False)
    selected=str(cv_summary.iloc[0].algorithm)
    # Fit every candidate once on all 700 training files for a transparent held-out test comparison.
    final_rows=[]; per_class=[]; fitted={}
    for name,model in make_candidates().items():
        model.fit(X,y); fitted[name]=model; pred=model.predict(Xt); m=metrics(yt,pred)
        final_rows.append({'algorithm':name,'split':'test','n':len(yt),**m,'confusion_matrix':json.dumps(confusion_matrix(yt,pred,labels=range(len(CLASSES))).tolist())})
        recalls=recall_score(yt,pred,labels=range(len(CLASSES)),average=None,zero_division=0)
        for c,r in zip(CLASSES,recalls): per_class.append({'algorithm':name,'class':c,'recall':float(r)})
    final=pd.DataFrame(final_rows); final.to_csv(OUT/'test_comparison.csv',index=False)
    pd.DataFrame(per_class).to_csv(OUT/'test_recall_by_class.csv',index=False)
    winner=fitted[selected]; winner_pred=winner.predict(Xt)
    pd.DataFrame({'path':test.path,'true':test.true,'predicted':[CLASSES[i] for i in winner_pred],'correct':winner_pred==yt}).to_csv(OUT/'winner_test_predictions.csv',index=False)
    winner_test=final[final.algorithm==selected].iloc[0].to_dict()
    # Adam's official v6.1 result remains the reference in v6_1_summary.json (71.0% test,
    # 5-fold CV 73.4%); a direct re-fit on exported scores is intentionally not treated as equivalent.
    official=json.load(open(ROOT/'results/v6_1_aligned_prototypes/v6_1_summary.json'))
    report={
      'selection_rule':'highest 5-fold training-CV macro_f1 mean, then balanced_accuracy mean, then accuracy mean',
      'training_files':len(train),'test_files':len(test),'selected_algorithm':selected,
      'cross_validation_selected_metrics':cv_summary.iloc[0].to_dict(),
      'cross_validation_summary':cv_summary.to_dict('records'),
      'selected_test_metrics':winner_test,
      'all_test_results':final.to_dict('records'),
      'official_adam_reference':{'test_metrics':official['metrics'],'cv':official['cv']},
      'runtime_seconds':round(time.perf_counter()-t0,3),'python':sys.version,
      'platform':platform.platform(),'processor':platform.processor(),'cpu_count':os.cpu_count()
    }
    with open(OUT/'comparison_summary.json','w') as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
