import pandas as pd,numpy as np,json
from protocols import *
from sklearn.model_selection import cross_val_predict
out={}
dd=d.copy();dd['device_name']=dd.device_name.str.strip()
# 1 metadata-only shortcut (grouped by uuid)
def gcv(X,t,seed=0):
    p=np.empty(len(dd),dtype=object)
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,t,dd.uuid):
        p[te]=RandomForestClassifier(300,random_state=0,n_jobs=2).fit(X[tr],t[tr]).predict(X[te])
    return p
oh=lambda cols:pd.get_dummies(dd[cols].astype(str)).values.astype(float)
for nm,cols in {'session':['recording_session'],'mic':['microphone'],'device':['device_name'],'session+device+mic':['recording_session','device_name','microphone']}.items():
    p=gcv(oh(cols),y);out['meta_'+nm]=dict(acc=float(np.mean(p==y)),bacc=float(balanced_accuracy_score(y,p)))
Xl=dd[['latitude','longitude']].values;p=gcv(Xl,y);out['meta_latlon']=dict(acc=float(np.mean(p==y)),bacc=float(balanced_accuracy_score(y,p)))
Xt=np.c_[(pd.to_datetime(dd.timestamp,utc=True).astype('int64')//10**9).values];p=gcv(Xt,y);out['meta_timestamp']=dict(acc=float(np.mean(p==y)),bacc=float(balanced_accuracy_score(y,p)))
# 2 audio -> device/mic/session identification (grouped)
for tg in ['microphone','recording_session','device_class']:
    t=dd[tg].astype(str).values;p=gcv(dd[FS['F14']].values,t);maj=pd.Series(t).value_counts(normalize=True).iloc[0]
    out['audio_to_'+tg]=dict(acc=float(np.mean(p==t)),bacc=float(balanced_accuracy_score(t,p)),majority=float(maj))
# 3 within-condition grouped5
for nm,mk in {'pi':dd.device_manufacturer=='Raspberry Pi','phone':dd.device_manufacturer=='Samsung','session1':dd.recording_session==1,'session2':dd.recording_session==2}.items():
    s=dd[mk].reset_index(drop=True);X=s[FS['F14']].values;t=s['class'].values;p=np.empty(len(s),dtype=object)
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,t,s.uuid):
        p[te]=rf().fit(X[tr],t[tr]).predict(X[te])
    out['within_'+nm]=dict(acc=float(np.mean(p==t)),bacc=float(balanced_accuracy_score(t,p)),n=int(len(s)),majority=float(pd.Series(t).value_counts(normalize=True).iloc[0]))
# 4 duplicates/leak: leave-uuid-in -> within-uuid nearest-neighbour similarity
X=StandardScaler().fit_transform(dd[FS['F14']].values);from sklearn.neighbors import NearestNeighbors
nn=NearestNeighbors(n_neighbors=2).fit(X);_,ix=nn.kneighbors(X);nb=ix[:,1]
out['nn_same_uuid']=float(np.mean(dd.uuid.values[nb]==dd.uuid.values));out['nn_same_class']=float(np.mean(y[nb]==y))
# 5 feature-level shortcut: duration vs clip length
out['corr_duration_cliplen']=float(np.corrcoef(dd.signal_duration,dd.clip_duration_s)[0,1])
cl=dd.clip_duration_s.values.reshape(-1,1);p=gcv(cl,y);out['cliplen_only']=dict(acc=float(np.mean(p==y)),bacc=float(balanced_accuracy_score(y,p)))
# per-feature grouped single-feature RF
sf={}
for f in F15:
    p=gcv(dd[[f]].values,y);sf[f]=float(np.mean(p==y))
out['single_feature_acc']=sf
json.dump(out,open('res/probes.json','w'),indent=1);print(json.dumps(out,indent=1))
