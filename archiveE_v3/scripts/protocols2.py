import pandas as pd,numpy as np,json,sys,time,warnings
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier,StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
warnings.filterwarnings('ignore')
CL=['Pistol','Revolver','Rifle','Shotgun'];CI={c:i for i,c in enumerate(CL)}
F15=["spectral_centroid","bandwidth","rolloff","mfcc1","mfcc2","mfcc3","mfcc4","mfcc5","mfcc6","signal_duration","attack_time","decay_time","peak_amplitude","signal_energy","zero_crossing_rate"]
F14=[f for f in F15 if f!='signal_duration']
d=pd.read_csv('res/gunshot_features_dataset.csv');d['device_name']=d.device_name.str.strip();d['ts']=pd.to_datetime(d.timestamp)
blk=pd.read_csv('res/runs.csv');d=d.merge(blk[['filename','run']].rename(columns={'run':'block'}),on='filename')
def events(gap):
    u=d.groupby('uuid').ts.min().sort_values();return d.uuid.map((u.diff().dt.total_seconds().fillna(0)>gap).cumsum())
d['ev5']=events(5);d['ev2']=events(2);d['ev30']=events(30)
d['y']=d['firearm_class'].map(CI);d['session']=d.recording_session
def rf(cw='balanced'): return RandomForestClassifier(300,random_state=0,n_jobs=2,class_weight=cw)
def stack(bal=True):
    cw='balanced' if bal else None
    return StackingClassifier([('svm',make_pipeline(StandardScaler(),SVC(C=3,probability=True,random_state=0,class_weight=cw))),('rf',RandomForestClassifier(300,random_state=0,class_weight=cw)),('knn',make_pipeline(StandardScaler(),KNeighborsClassifier(5))),('gb',GradientBoostingClassifier(random_state=0))],final_estimator=LogisticRegression(max_iter=1000,class_weight=cw),cv=5,n_jobs=1)
class SWStack:
    """Stacking with balanced sample weights for learners that accept them (GB), others use class_weight."""
    def __init__(s,bal=True): s.m=stack(bal);s.bal=bal
    def fit(s,X,y):
        if s.bal:
            w=len(y)/(4*np.bincount(y,minlength=4));sw=w[y]
            try: s.m.fit(X,y,sample_weight=sw)
            except Exception: s.m.fit(X,y)
        else: s.m.fit(X,y)
        return s
    def predict_proba(s,X): return s.m.predict_proba(X)
def make(name):
    return {'RF':lambda:rf(),'RFnw':lambda:rf(None),'Stack':lambda:SWStack(True),'Stacknw':lambda:SWStack(False)}[name]()
def splits(S,proto):
    n=len(S);y=S.y.values
    if proto=='random': return list(StratifiedKFold(5,shuffle=True,random_state=0).split(S,y))
    if proto=='uuid': return list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(S,y,S.uuid))
    if proto in('ev2','ev5','ev30'): return list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(S,y,S['ev'+proto[2:]]))
    if proto in('dev_purged','mic_purged','dev','mic'):
        col='device_name' if proto.startswith('dev') else 'microphone';out=[]
        for k in sorted(S[col].unique()):
            te=np.where(S[col]==k)[0]
            if proto.endswith('purged'): evs=set(S.ev5.iloc[te]);tr=np.where((S[col]!=k)&(~S.ev5.isin(evs)))[0]
            else: tr=np.where(S[col]!=k)[0]
            out.append((tr,te))
        return out
    if proto=='s1to2': return [(np.where(S.session==1)[0],np.where(S.session==2)[0])]
    if proto=='s2to1': return [(np.where(S.session==2)[0],np.where(S.session==1)[0])]
    if proto=='block': return [(np.where(S.block!=k)[0],np.where(S.block==k)[0]) for k in sorted(S.block.unique())]
def oof(S,feats,proto,model):
    X=S[feats].values;y=S.y.values;P=np.full((len(S),4),np.nan)
    for tr,te in splits(S,proto):
        if len(np.unique(y[tr]))<4 or len(tr)<50: continue
        m=make(model).fit(X[tr],y[tr]);pp=m.predict_proba(X[te]);cls=list(m.classes_) if hasattr(m,'classes_') else list(m.m.classes_)
        for j,c in enumerate(cls): P[te,c]=pp[:,j]
    return P
def agg(S,P,key):
    """mean probability per key (filename or uuid) over tested samples"""
    df=pd.DataFrame(P,columns=CL);df[key]=S[key].values;df['y']=S.y.values;m=df.dropna(subset=CL)
    g=m.groupby(key).agg({**{c:'mean' for c in CL},'y':'first'});return g
def bacc(y,p):
    cm=np.bincount(y*4+p,minlength=16).reshape(4,4);r=np.diag(cm)/np.maximum(cm.sum(1),1);return r[cm.sum(1)>0].mean()
def metrics(y,p): return dict(acc=float(np.mean(y==p)),bacc=float(bacc(y,p)),recall=[float(np.mean(p[y==c]==c)) if (y==c).any() else None for c in range(4)],n=int(len(y)))
def boot(S,g,key,B=1000,seed=1):
    # cluster bootstrap over events (ev5) of aggregated units
    ev=S.groupby(key).ev5.first().reindex(g.index).values;y=g.y.values.astype(int);p=g[CL].values.argmax(1)
    idx=pd.Series(np.arange(len(g))).groupby(ev).apply(list).values;rng=np.random.default_rng(seed);a=[];b=[]
    for _ in range(B):
        s=np.concatenate([idx[i] for i in rng.integers(0,len(idx),len(idx))]);a.append(np.mean(y[s]==p[s]));b.append(bacc(y[s],p[s]))
    return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))],[float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
def evaluate(S,feats,proto,model,levels=('filename','uuid'),ci=True):
    P=oof(S,feats,proto,model);out={}
    for key in levels:
        g=agg(S,P,key);y=g.y.values.astype(int);p=g[CL].values.argmax(1);r=metrics(y,p)
        if ci and proto not in('block',): r['acc_ci'],r['bacc_ci']=boot(S,g,key)
        out[key]=r
    return out,P
