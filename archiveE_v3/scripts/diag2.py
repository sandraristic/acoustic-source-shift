import json,numpy as np,pandas as pd
from protocols2 import *
sf=pd.read_csv('res/shot_features.csv');bg=pd.read_csv('res/background_features.csv')
U=d.groupby('uuid').agg(y=('y','first'),ts=('ts','min'),session=('session','first'),mic=('microphone','first'),dev=('device_name','first'),ev5=('ev5','first'),block=('block','first')).reset_index()
U['t']=(U.ts.astype('int64')//10**9).astype(float)
def cv(X,t,g,seed=0):
    p=np.empty(len(t),dtype=object);t=np.asarray(t)
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,t,g): p[te]=RandomForestClassifier(300,random_state=0,n_jobs=2).fit(X[tr],t[tr]).predict(X[te])
    return p
def bb(t,p):
    t=np.asarray(t);c=[np.mean(p[t==k]==k) for k in np.unique(t)];return float(np.mean(c))
res={}
for nm,col in [('uuid','uuid'),('ev5','ev5')]:
    p=cv(U[['t']].values,U.y.values,U[col]);res[f'time_only|{nm}']=dict(acc=float(np.mean(p==U.y.values)),bacc=bb(U.y.values,p))
    p=cv(pd.get_dummies(U[['session']].astype(str)).values.astype(float),U.y.values,U[col]);res[f'session_only|{nm}']=dict(acc=float(np.mean(p==U.y.values)),bacc=bb(U.y.values,p))
# audio -> conditions at recording level (mean of per-shot features), grouped by event
A=sf.merge(d[['filename','uuid']],on='filename').groupby('uuid')[F14].mean().reset_index().merge(U,on='uuid')
Bk=bg.merge(d[['filename','uuid']],on='filename').groupby('uuid')[F14].mean().reset_index().merge(U,on='uuid')
for nm,Z in [('shot',A),('background',Bk)]:
    for tg in ['session','mic','block','y']:
        t=Z[tg].astype(str).values;p=cv(Z[F14].values,t,Z.ev5);maj=pd.Series(t).value_counts(normalize=True).iloc[0]
        res[f'{nm}->{tg}|ev5']=dict(acc=float(np.mean(p==t)),bacc=bb(t,p),majority=float(maj),n=int(len(t)),k=int(len(set(t))))
        print(nm,tg,res[f'{nm}->{tg}|ev5'])
print(res['time_only|uuid'],res['time_only|ev5'],res['session_only|ev5'])
json.dump(res,open('res/v2_diag.json','w'),indent=1)
