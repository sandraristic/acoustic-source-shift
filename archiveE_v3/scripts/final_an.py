import pandas as pd,numpy as np,json
from protocols import *
r=pd.read_csv('res/runs.csv');dd=d.merge(r,on='filename');assert (dd.filename==d.filename).all()
P=pd.read_csv('res/protocol_preds.csv',keep_default_na=False)
out={}
# audio -> block identity (grouped by uuid)
t=dd.run.astype(str).values;p=np.empty(len(dd),dtype=object);X=dd[FS['F14']].values
for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,t,dd.uuid): p[te]=RandomForestClassifier(300,random_state=0,n_jobs=2).fit(X[tr],t[tr]).predict(X[te])
out['audio_to_block']=dict(acc=float(np.mean(p==t)),bacc=float(balanced_accuracy_score(t,p)),majority=float(pd.Series(t).value_counts(normalize=True).iloc[0]),nblocks=9)
# paired gaps with uuid-cluster bootstrap
u=d.uuid.values;idx=np.arange(len(d));ug=[list(v) for v in pd.Series(idx).groupby(u).apply(list).values];rng=np.random.default_rng(5)
def gapci(a,b,B=2000):
    ca=(P[a].values==y).astype(float);cb=(P[b].values==y).astype(float);g=[]
    for _ in range(B):
        s=np.concatenate([ug[i] for i in rng.integers(0,len(ug),len(ug))]);g.append(100*(ca[s].mean()-cb[s].mean()))
    return [100*(ca.mean()-cb.mean()),float(np.percentile(g,2.5)),float(np.percentile(g,97.5))]
for fs in ['F15','F14','F12']:
    out[f'gap_random_grouped_{fs}']=gapci(f'random5|{fs}|RF',f'grouped5|{fs}|RF')
out['gap_grouped_LODO_F14']=gapci('grouped5|F14|RF','LODO|F14|RF');out['gap_grouped_LOMicO_F14']=gapci('grouped5|F14|RF','LOMicO|F14|RF')
out['stack_minus_rf_grouped_F14']=gapci('grouped5|F14|Stack','grouped5|F14|RF');out['stack_minus_rf_grouped_F15']=gapci('grouped5|F15|Stack','grouped5|F15|RF')
out['f15_minus_f14_random']=gapci('random5|F15|RF','random5|F14|RF');out['f15_minus_f14_grouped']=gapci('grouped5|F15|RF','grouped5|F14|RF')
# confusion matrices
from sklearn.metrics import confusion_matrix
for k in ['random5|F14|RF','grouped5|F14|RF','LODO|F14|RF','LOMicO|F14|RF']:
    m=P[k].values!='';out['cm_'+k]=confusion_matrix(y[m],P[k].values[m],labels=CL).tolist()
# per-device LODO accuracy
dv=dd.device_name.str.strip();pl=P['LODO|F14|RF'].values;out['lodo_per_device']={k:[int((dv==k).sum()),float(np.mean(pl[dv==k]==y[dv==k]))] for k in sorted(dv.unique())}
mc=dd.microphone;pm=P['LOMicO|F14|RF'].values;out['lomic_per_mic']={k:[int((mc==k).sum()),float(np.mean(pm[mc==k]==y[mc==k]))] for k in sorted(mc.unique())}
json.dump(out,open('res/final_an.json','w'),indent=1)
for k,v in out.items():
    if not k.startswith('cm_') and not k.startswith('lo'): print(k,v)
print(out['lomic_per_mic']);print(out['cm_grouped5|F14|RF'])
