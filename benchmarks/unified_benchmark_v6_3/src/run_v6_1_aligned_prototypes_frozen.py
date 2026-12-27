#!/usr/bin/env python3
"""v6.1 Alignment-Aware Multi-Prototype Signature Filter.

File-level split first; no test file contributes cycles or prototypes.
Outputs audit, cycle quality, prototypes, scores, metrics, plots and environment timing.
"""
from pathlib import Path
import os, json, time, platform, sys, warnings
import numpy as np, pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks, resample
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

ROOT=Path(__file__).resolve().parents[1]; DATA=Path(os.environ.get('HEART_SOUND_DATA_ROOT',ROOT/'data/extracted'))
OUT=ROOT/'results'/'v6_1_aligned_prototypes'; FIG=OUT/'figures'; OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(exist_ok=True)
CLASSES=['AS','MR','MS','MVP','N']; C2I={c:i for i,c in enumerate(CLASSES)}; K=len(CLASSES)
N=512; TRAIN=.70; SEED=42; MAX_PROTOTYPES=3; TARGET_CYCLES=3

def label(p):
    for c in CLASSES:
        if p.parent.name.startswith(c+'_') or p.name.startswith('New_'+c+'_'): return c
    return 'UNKNOWN'

def read_wav(p):
    fs,x=wavfile.read(p); x=np.asarray(x)
    if x.ndim==2: x=x.mean(1)
    x=x.astype(float); scale=float(max(abs(x.min()),abs(x.max()),1.0)); x=x/scale; x=x-np.median(x)
    return int(fs),x

def robust_scale(x):
    q=np.percentile(x,[1,99]); return np.clip((x-q[0])/(q[1]-q[0]+1e-9),0,1)

def extract(p):
    fs,raw=read_wav(p); hi=min(1000,fs*.45); lo=max(20,min(25,hi*.2))
    sos=butter(4,[lo/(fs/2),hi/(fs/2)],btype='bandpass',output='sos'); filt=sosfiltfilt(sos,raw) if len(raw)>50 else raw
    env=np.abs(hilbert(filt)); win=max(3,int(.025*fs)); smooth=np.convolve(env,np.ones(win)/win,mode='same')
    active=smooth>max(np.percentile(smooth,30)*.5,smooth.max()*.05)
    ids=np.where(active)[0]; onset=int(ids[0]) if len(ids) else 0; end=int(ids[-1]+1) if len(ids) else len(raw)
    end=max(end,onset+fs//2); x=filt[onset:end]; e=smooth[onset:end]
    # cardiac period from envelope autocorrelation, constrained to plausible range
    z=e-e.mean(); ac=np.correlate(z,z,mode='full')[len(z)-1:]; lo_lag=max(1,int(.30*fs)); hi_lag=min(len(ac)-1,int(1.50*fs))
    lag=lo_lag+int(np.argmax(ac[lo_lag:hi_lag+1])) if hi_lag>lo_lag else max(1,len(x)//3); period=lag/fs
    # landmarks: energy peaks separated by at least 0.20 s; choose strongest local anchors per cycle
    peaks,_=find_peaks(e,distance=max(1,int(.20*fs)),prominence=max(e.std()*.20,e.max()*.02))
    starts=[]
    for q in peaks:
        if q+lag<=len(x) and (not starts or q-starts[-1] >= .55*lag): starts.append(int(q))
    if not starts and len(x)>=lag: starts=list(range(0,max(1,len(x)-lag+1),lag))
    cycles=[]; qualities=[]; anchors=[]
    for s in starts[:max(TARGET_CYCLES,len(starts))]:
        b=min(len(x),s+lag); seg=x[s:b]; en=e[s:b]
        if len(seg)<.65*lag: continue
        # robust per-cycle normalization, then four anchor-defined regions
        seg=seg-np.median(seg); q=np.percentile(np.abs(seg),95); seg=seg/(q+1e-9)
        # local landmarks inside cycle: strongest two envelope peaks; fall back to fixed quartiles
        pp,_=find_peaks(en,distance=max(1,int(.12*fs)))
        pp=pp[(pp>0)&(pp<len(en)-1)]
        if len(pp)>=2:
            pp=pp[np.argsort(en[pp])[-2:]]; pp=np.sort(pp)
            a,b=int(pp[0]),int(pp[1])
            if not (0.12*len(seg)<a<b<.88*len(seg)): a,b=int(.25*len(seg)),int(.60*len(seg))
        else: a,b=int(.25*len(seg)),int(.60*len(seg))
        cuts=[0,a,b,len(seg)]; parts=[]; ener=[]
        for u,v in zip(cuts[:-1],cuts[1:]):
            part=seg[u:v]; parts.append(resample(part,max(8,round(N*np.diff(cuts)[len(parts)]/max(1,len(seg))))) if len(part)>3 else np.zeros(8)); ener.append(float(np.mean(en[u:v])))
        # exact piecewise allocation preserves relative segment duration and avoids global distortion
        alloc=[round(N*.25),round(N*.35),round(N*.20),N-round(N*.25)-round(N*.35)-round(N*.20)]
        y=np.concatenate([resample(seg[u:v],n) if len(seg[u:v])>3 else np.zeros(n) for (u,v),n in zip(zip(cuts[:-1],cuts[1:]),alloc)])
        if len(y)!=N: y=resample(y,N)
        y=y[:N]; der=np.gradient(y); envelope=np.abs(hilbert(y))
        snr=float(np.mean(en)/(np.std(y)+1e-9)); complete=float(len(seg)/lag); anchor_conf=float(min(1,len(pp)/2))
        quality=float(np.clip(.45*min(1,complete)+.30*anchor_conf+.25*np.clip(snr/2,0,1),0,1))
        cycles.append((y,envelope,der)); qualities.append(quality); anchors.append((s/fs,a/len(seg),b/len(seg)))
    if not cycles:
        return {'cycles':[],'quality':[],'period_s':period,'bpm':60/period,'method':'failed','onset_s':onset/fs,'n_peaks':len(peaks)}
    # retain best up to 3 cycles, while retaining temporal order for traceability
    order=np.argsort(qualities)[::-1][:TARGET_CYCLES]; order=np.sort(order)
    return {'cycles':[cycles[i] for i in order],'quality':[qualities[i] for i in order],'period_s':period,'bpm':60/period,'method':'autocorr_landmark_piecewise','onset_s':onset/fs,'n_peaks':len(peaks),'anchors':[anchors[i] for i in order]}

def feature(c):
    y,en,d=c
    if len(y)!=N: y=resample(y,N); en=np.abs(hilbert(y)); d=np.gradient(y)
    f=np.fft.rfft(y); power=np.abs(f); spectral=float(np.sum(np.arange(len(power))*power)/(np.sum(power)+1e-9)/len(power));
    return np.array([y,en,d, np.abs(d), np.gradient(en), np.full(N,spectral)],float)

def medoid(X):
    if len(X)==1:return 0
    # subsampled pairwise distance is adequate for 140 files x <=3 cycles
    D=np.mean((X[:,None,:]-X[None,:,:])**2,axis=2); return int(np.argmin(D.sum(1)))

def build_models(train_records):
    models={}; proto_rows=[]
    for c in CLASSES:
        cycles=[feature(cy) for r in train_records if r['label']==c for cy in r['cycles']]
        X=np.array([z[0].ravel() for z in cycles]); m=min(MAX_PROTOTYPES,max(1,len(X)//45))
        km=KMeans(n_clusters=m,random_state=SEED,n_init=10).fit(X)
        models[c]=[]
        for j in range(m):
            ids=np.where(km.labels_==j)[0]; sub=np.array([cycles[i] for i in ids]); flat=sub[:,0].reshape(len(sub),-1)
            mi=medoid(flat); center=sub[mi]; med=np.median(sub,axis=0); mad=np.median(np.abs(sub-med),axis=0)+.03; q05=np.percentile(sub,5,axis=0); q95=np.percentile(sub,95,axis=0)
            models[c].append({'class':c,'prototype':j,'n_cycles':len(sub),'medoid_cycle_index':int(ids[mi]),'med':med,'mad':mad,'q05':q05,'q95':q95,'density':1/(mad.mean()+1e-6)})
            proto_rows.append({'class':c,'prototype':j,'n_cycles':len(sub),'mad_mean':float(mad.mean()),'q05_q95_width':float((q95-q05).mean())})
    pd.DataFrame(proto_rows).to_csv(OUT/'prototype_summary.csv',index=False); return models

def similarity(cy,m):
    z=feature(cy); rz=np.abs(z-m['med'])/(1.4826*m['mad']+1e-6); robust=float(np.mean(np.exp(-np.clip(rz,0,20))))
    if z.shape != m['med'].shape: raise ValueError(f'feature shape mismatch: {z.shape} vs {m["med"].shape}')
    # Do not reward a wide envelope merely because many values fall inside it.
    # Use a bounded outside-distance score, normalized by the local robust width.
    outside=np.maximum(m['q05']-z,0)+np.maximum(z-m['q95'],0)
    width=np.maximum(m['q95']-m['q05'],.05)
    inside=float(np.mean(np.exp(-outside/(width+.02))))
    shape=float(np.exp(-np.sqrt(np.mean((z[0]-m['med'][0])**2))))
    continuity=float(np.mean(np.exp(-np.abs(np.diff(z[0])-np.diff(m['med'][0]))/(np.std(np.diff(m['med'][0]))+.03))))
    spectral=float(np.exp(-abs(z[5,0]-m['med'][5,0])*20)); return np.array([robust,inside,shape,continuity,spectral],float)

def record_scores(records,models):
    rows=[]
    for r in records:
        vals=[]
        for c in CLASSES:
            ps=[]
            for m in models[c]:
                ss=[similarity(cy,m) for cy in r['cycles']]
                ps.append(np.average(ss,axis=0,weights=r['quality']))
            vals.append(np.max(ps,axis=0) if ps else np.zeros(5))
        rows.append(np.array(vals))
    return np.array(rows)

def record_score_details(records,models):
    """Return one auditable vector per file/class and the selected prototype."""
    rows=[]; selected=[]
    for r in records:
        vals=[]; choices=[]
        for c in CLASSES:
            ps=[]
            for m in models[c]:
                ss=[similarity(cy,m) for cy in r['cycles']]
                ps.append(np.average(ss,axis=0,weights=r['quality']) if ss else np.zeros(5))
            ps=np.asarray(ps); j=int(np.argmax(ps.mean(axis=1))) if len(ps) else -1
            vals.append(ps[j] if j>=0 else np.zeros(5)); choices.append(j)
        rows.append(np.asarray(vals)); selected.append(choices)
    return np.asarray(rows),np.asarray(selected)

def calibrate_scores(Xtr,Xte):
    """Calibrate each class/metric using training scores only.

    This removes the systematic advantage of a class whose prototype envelope is
    wider or whose raw score scale differs from another class.
    """
    mu=Xtr.mean(axis=0); sd=Xtr.std(axis=0)+.05
    return (Xtr-mu)/sd, (Xte-mu)/sd

def adam_train(X,y,epochs=250,lr=.025):
    # X: files x classes x metrics. Class-specific metric weights, initialized uniformly.
    W=np.ones((K,5))/5; m=np.zeros_like(W); v=np.zeros_like(W); cw=np.bincount(y,minlength=K); cw=len(y)/(K*np.maximum(cw,1)); hist=[]
    for ep in range(epochs):
        logits=np.einsum('nkm,km->nk',X,W); logits-=logits.max(1,keepdims=True); P=np.exp(logits); P/=P.sum(1,keepdims=True)
        grad=np.zeros_like(W); loss=0
        for n in range(len(y)):
            loss-=cw[y[n]]*np.log(max(P[n,y[n]],1e-12)); grad[y[n]]+=cw[y[n]]*(P[n,y[n]]-1)*X[n,y[n]]
            for c in range(K):
                if c!=y[n]: grad[c]+=cw[y[n]]*P[n,c]*X[n,c]
        grad/=len(y); grad+=.01*W; m=.9*m+.1*grad; v=.999*v+.001*grad*grad; W-=lr*m/(np.sqrt(v)+1e-8); W=np.maximum(W,0); W/=np.maximum(W.sum(1,keepdims=True),1e-9)
        if ep%10==0: hist.append({'epoch':ep,'loss':float(loss/len(y)),'train_accuracy':float(np.mean(logits.argmax(1)==y))})
    return W,pd.DataFrame(hist)

def evaluate(X,y,W):
    logits=np.einsum('nkm,km->nk',X,W); pred=logits.argmax(1); return pred,{'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro')),'confusion_matrix':confusion_matrix(y,pred,labels=range(K)).tolist(),'report':classification_report(y,pred,target_names=CLASSES,output_dict=True,zero_division=0)}

def run_pairwise(Xtr,ytr,Xte,yte,records_te):
    pairs=[('MVP','MS'),('MS','MR'),('MVP','AS')]; rows=[]; coef_rows=[]; metric_names=['robust_probability','quantile_inside','shape','continuity','spectral']
    for a,b in pairs:
        ia,ib=C2I[a],C2I[b]; ma=ytr==ia; mb=ytr==ib; mt=(yte==ia)|(yte==ib)
        X=np.vstack([Xtr[ma,ia,:]-Xtr[ma,ib,:],Xtr[mb,ia,:]-Xtr[mb,ib,:]]); y=np.r_[np.zeros(ma.sum(),dtype=int),np.ones(mb.sum(),dtype=int)]
        Xt=Xte[mt,ia,:]-Xte[mt,ib,:]; yt=(yte[mt]==ib).astype(int)
        clf=LogisticRegression(class_weight='balanced',max_iter=1000,random_state=SEED).fit(X,y); pred=clf.predict(Xt); cm=confusion_matrix(yt,pred,labels=[0,1])
        rows.append({'pair':f'{a}_vs_{b}','train_n':len(y),'test_n':len(yt),'accuracy':float(accuracy_score(yt,pred)),'balanced_accuracy':float(balanced_accuracy_score(yt,pred)),'macro_f1':float(f1_score(yt,pred,average='macro')),'confusion_matrix':json.dumps(cm.tolist())})
        for m,v in zip(metric_names,clf.coef_[0]): coef_rows.append({'pair':f'{a}_vs_{b}','metric':m,'coefficient':float(v)})
    return pd.DataFrame(rows),pd.DataFrame(coef_rows)

def main():
    t0=time.perf_counter(); paths=sorted(DATA.rglob('*.wav')); manifest=pd.DataFrame({'path':[str(p) for p in paths],'label':[label(p) for p in paths]})
    tr,te=train_test_split(manifest,train_size=TRAIN,stratify=manifest.label,random_state=SEED); tr=tr.sample(frac=1,random_state=SEED).reset_index(drop=True); te=te.sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    cache={}; rows=[]; failed=[]
    for p in paths:
        try:
            d=extract(p); cache[str(p)]=d; rows.append({'path':str(p.relative_to(ROOT)),'label':label(p),'n_cycles':len(d['cycles']),'mean_quality':float(np.mean(d['quality'])) if d['quality'] else 0,'period_s':d['period_s'],'bpm':d['bpm'],'method':d['method'],'n_peaks':d['n_peaks']})
            if not d['cycles']: failed.append(str(p))
        except Exception as e: failed.append(str(p)+':'+repr(e))
    qdf=pd.DataFrame(rows); qdf.to_csv(OUT/'cycle_quality.csv',index=False); qdf[qdf.n_cycles>0].to_csv(OUT/'cycle_quality_valid.csv',index=False)
    trr=[dict(path=x.path,label=x.label,**cache[x.path]) for _,x in tr.iterrows()]; ter=[dict(path=x.path,label=x.label,**cache[x.path]) for _,x in te.iterrows()]
    t_train=time.perf_counter(); models=build_models(trr); Xtr_raw=record_scores(trr,models); Xte_raw=record_scores(ter,models); Xtr,Xte=calibrate_scores(Xtr_raw,Xte_raw); ytr=np.array([C2I[r['label']] for r in trr]); yte=np.array([C2I[r['label']] for r in ter])
    detail_tr,proto_tr=record_score_details(trr,models); detail_te,proto_te=record_score_details(ter,models); mu=Xtr_raw.mean(axis=0); sd=Xtr_raw.std(axis=0)+.05; detail_tr=(detail_tr-mu)/sd; detail_te=(detail_te-mu)/sd
    detail_rows=[]
    for records,details,protos,split in [(trr,detail_tr,proto_tr,'train'),(ter,detail_te,proto_te,'test')]:
        for n,r in enumerate(records):
            for ci,c in enumerate(CLASSES):
                detail_rows.append({'split':split,'path':str(Path(r['path']).relative_to(ROOT)) if str(r['path']).startswith(str(ROOT)) else str(r['path']),'true':r['label'],'scored_class':c,'best_prototype':int(protos[n,ci]),'robust_probability':details[n,ci,0],'quantile_inside':details[n,ci,1],'shape':details[n,ci,2],'continuity':details[n,ci,3],'spectral':details[n,ci,4]})
    pd.DataFrame(detail_rows).to_csv(OUT/'detailed_metric_scores.csv',index=False)
    np.savez(OUT/'calibrated_scores.npz',Xtr=Xtr,Xte=Xte,ytr=ytr,yte=yte)
    W,hist=adam_train(Xtr,ytr); training_seconds=time.perf_counter()-t_train
    t_test=time.perf_counter(); pred,metrics=evaluate(Xte,yte,W); testing_seconds=time.perf_counter()-t_test; hist.to_csv(OUT/'adam_history.csv',index=False); pd.DataFrame(W,index=CLASSES,columns=['robust_probability','quantile_inside','shape','continuity','spectral']).to_csv(OUT/'learned_metric_weights.csv')
    pair_summary,pair_coeff=run_pairwise(Xtr,ytr,Xte,yte,ter); pair_summary.to_csv(OUT/'pairwise_summary.csv',index=False); pair_coeff.to_csv(OUT/'pairwise_coefficients.csv',index=False)
    baseline_pred=np.mean(Xte,axis=2).argmax(1); baseline_metrics={'accuracy':float(accuracy_score(yte,baseline_pred)),'balanced_accuracy':float(balanced_accuracy_score(yte,baseline_pred)),'macro_f1':float(f1_score(yte,baseline_pred,average='macro'))}
    cv_start=time.perf_counter(); cv_rows=[]; all_records=trr+ter; all_y=np.array([C2I[r['label']] for r in all_records]); skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    for fold,(ia,ib) in enumerate(skf.split(np.zeros(len(all_records)),all_y),1):
        a=[all_records[i] for i in ia]; b=[all_records[i] for i in ib]; mm=build_models(a); xa0=record_scores(a,mm); xb0=record_scores(b,mm); xa,xb=calibrate_scores(xa0,xb0); ww,_=adam_train(xa,all_y[ia],epochs=160); _,met=evaluate(xb,all_y[ib],ww); cv_rows.append({'fold':fold,'accuracy':met['accuracy'],'balanced_accuracy':met['balanced_accuracy'],'macro_f1':met['macro_f1']})
    cv_df=pd.DataFrame(cv_rows); cv_df.to_csv(OUT/'cross_validation.csv',index=False); cv_seconds=time.perf_counter()-cv_start
    err=pd.DataFrame({'path':[r['path'] for r in ter],'true':[r['label'] for r in ter],'predicted':[CLASSES[i] for i in pred],'correct':pred==yte,'mean_quality':[np.mean(r['quality']) for r in ter],'n_cycles':[len(r['cycles']) for r in ter]}); err.to_csv(OUT/'error_analysis.csv',index=False)
    pd.DataFrame({'true':yte,'pred':pred}).to_csv(OUT/'predictions.csv',index=False)
    fig,ax=plt.subplots(2,2,figsize=(14,10)); ax[0,0].bar(['baseline mean','v6.1 Adam'],[baseline_metrics['accuracy'],metrics['accuracy']]); ax[0,0].set_ylim(0,1); ax[0,0].set_title('v6.1 test accuracy'); ax[0,1].imshow(np.array(metrics['confusion_matrix']),cmap='Blues'); ax[0,1].set_xticks(range(K),CLASSES); ax[0,1].set_yticks(range(K),CLASSES); ax[0,1].set_title('v6.1 confusion matrix');
    for i in range(K):
      for j in range(K): ax[0,1].text(j,i,metrics['confusion_matrix'][i][j],ha='center',va='center')
    ax[1,0].plot(hist.epoch,hist.loss); ax[1,0].set_title('Adam loss'); ax[1,0].set_xlabel('epoch'); ax[1,1].bar(['balanced accuracy','macro-F1'],[metrics['balanced_accuracy'],metrics['macro_f1']]); ax[1,1].set_ylim(0,1); plt.tight_layout(); plt.savefig(FIG/'v6_1_evaluation.png',dpi=160); plt.close()
    summary={'version':'v6.1','method':'Alignment-Aware Multi-Prototype Signature Filter','train_fraction':TRAIN,'test_fraction':1-TRAIN,'n_files':len(manifest),'n_train':len(tr),'n_test':len(te),'classes':CLASSES,'files_with_valid_cycles':int((qdf.n_cycles>0).sum()),'files_without_valid_cycles':len(failed),'cycle_success_rate':float((qdf.n_cycles>0).mean()),'mean_cycles':float(qdf.n_cycles.mean()),'mean_cycle_quality':float(qdf.mean_quality.mean()),'prototype_cap':MAX_PROTOTYPES,'points_per_cycle':N,'adam_epochs':250,'baseline_metrics':baseline_metrics,'metrics':metrics,'cv':{'mean_accuracy':float(cv_df.accuracy.mean()),'std_accuracy':float(cv_df.accuracy.std()),'mean_balanced_accuracy':float(cv_df.balanced_accuracy.mean()),'mean_macro_f1':float(cv_df.macro_f1.mean()),'runtime_seconds':round(cv_seconds,3)},'training_seconds':round(training_seconds,3),'testing_seconds':round(testing_seconds,3),'runtime_seconds':round(time.perf_counter()-t0,3),'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'cpu_count':os.cpu_count(),'numpy':np.__version__}
    with open(OUT/'v6_1_summary.json','w') as f: json.dump(summary,f,indent=2,ensure_ascii=False)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
