import pandas as pd,numpy as np,json,sys,time,warnings
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier,StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
warnings.filterwarnings('ignore')
d=pd.read_csv('res/dataset_full.csv')
F15=["spectral_centroid","bandwidth","rolloff","mfcc1","mfcc2","mfcc3","mfcc4","mfcc5","mfcc6","signal_duration","attack_time","decay_time","peak_amplitude","signal_energy","zero_crossing_rate"]
FS={'F15':F15,'F14':[f for f in F15 if f!='signal_duration'],'F12':[f for f in F15 if f not in('signal_duration','peak_amplitude','signal_energy')]}
y=d['class'].values; CL=['Pistol','Revolver','Rifle','Shotgun']
def rf(): return RandomForestClassifier(300,random_state=0,n_jobs=2,class_weight='balanced')
def stack():
    return StackingClassifier([('svm',make_pipeline(StandardScaler(),SVC(C=3,probability=True,random_state=0))),('rf',RandomForestClassifier(300,random_state=0,n_jobs=2)),('knn',make_pipeline(StandardScaler(),KNeighborsClassifier(5))),('gb',GradientBoostingClassifier(random_state=0))],final_estimator=LogisticRegression(max_iter=1000),cv=5,n_jobs=1)
MOD={'RF':rf,'Stack':stack}
def splits(name,seed=0):
    if name=='random5': return list(StratifiedKFold(5,shuffle=True,random_state=seed).split(d,y))
    if name=='grouped5': return list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(d,y,d.uuid))
    if name in('LODO','LOMicO'):
        g=d.device_name.str.strip() if name=='LODO' else d.microphone
        return [(np.where(g!=k)[0],np.where(g==k)[0]) for k in sorted(g.unique())]
    if name=='S1to2': return [(np.where(d.session==1)[0],np.where(d.session==2)[0])]
    if name=='S2to1': return [(np.where(d.session==2)[0],np.where(d.session==1)[0])]
def run(proto,fs,model,seed=0):
    X=d[FS[fs]].values;p=np.empty(len(d),dtype=object);m=np.zeros(len(d),bool)
    for tr,te in splits(proto,seed):
        if len(set(y[tr]))<4: continue
        c=MOD[model]().fit(X[tr],y[tr]);p[te]=c.predict(X[te]);m[te]=True
    return p,m
def met(p,m):
    return dict(acc=accuracy_score(y[m],p[m]),bacc=balanced_accuracy_score(y[m],p[m]),f1=f1_score(y[m],p[m],average='macro'),n=int(m.sum()),
      recall={c:float(np.mean(p[m&(y==c)]==c)) for c in CL})
def boot(p,m,B=2000,seed=1):
    rng=np.random.default_rng(seed);u=d.uuid.values;idx=np.where(m)[0];ug=pd.Series(idx).groupby(u[idx]).apply(list);ug=list(ug.values)
    a=[];b=[]
    for _ in range(B):
        s=np.concatenate([ug[i] for i in rng.integers(0,len(ug),len(ug))])
        a.append(np.mean(p[s]==y[s]));b.append(balanced_accuracy_score(y[s],p[s]))
    return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))],[float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
if __name__=='__main__':
    out={};P={}
    jobs=[(pr,fs,mo) for pr in ['random5','grouped5','LODO','LOMicO','S1to2','S2to1'] for fs in ['F15','F14','F12'] for mo in ['RF','Stack'] if not(mo=='Stack' and fs!='F14' and pr in('random5','LODO'))]
    for pr,fs,mo in jobs:
        t=time.time();seeds=[0,1,2] if pr in('random5','grouped5') else [0]
        rs=[]
        for s in seeds:
            p,m=run(pr,fs,mo,s);r=met(p,m);rs.append((p,m,r))
        r=rs[0][2];r['acc_seeds']=[x[2]['acc'] for x in rs];ci=boot(rs[0][0],rs[0][1]);r['acc_ci']=ci[0];r['bacc_ci']=ci[1]
        out[f'{pr}|{fs}|{mo}']=r;P[f'{pr}|{fs}|{mo}']=np.where(rs[0][1],rs[0][0],'')
        print(pr,fs,mo,round(r['acc'],3),round(r['bacc'],3),r['n'],round(time.time()-t),'s',flush=True)
        json.dump(out,open('res/protocols.json','w'),indent=1);pd.DataFrame(P).to_csv('res/protocol_preds.csv',index=False)
