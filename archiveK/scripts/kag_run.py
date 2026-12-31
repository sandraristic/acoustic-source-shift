import sys,os,json,time,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/claude/work2');sys.path.insert(0,'/home/claude/work/scripts')
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from npcnn import CNN
FE=['spectral_centroid','bandwidth','rolloff','mfcc1','mfcc2','mfcc3','mfcc4','mfcc5','mfcc6','attack_time','decay_time','peak_amplitude','signal_energy','zero_crossing_rate']
K5=['Assault Rifle','Pistol','Revolver','Shotgun','Sniper Rifle'];K4=['Pistol','Revolver','Rifle','Shotgun']
m4={'Assault Rifle':2,'Sniper Rifle':2,'Pistol':0,'Revolver':1,'Shotgun':3}
# Kaggle (dedup, without Kabealo-derived K files)
km=pd.read_csv('res/kag_meta.csv');KM=np.load('res/kag_mel.npy')
keep=(~km.md5.duplicated())&(km.coll!='K');kall=km[keep].reset_index(drop=True);KMk=KM[keep.values]
kall['y5']=kall.cls.map({c:i for i,c in enumerate(K5)});kall['y4']=kall.cls.map(m4)
# Kabealo shots
sf=pd.read_csv('/home/claude/work2/res/shot_features.csv');dd=pd.read_csv('/home/claude/work2/res/dataset_full.csv')
LAB={'9mm':0,'38cal':1,'AR15':2,'12gauge':3}
meta=dd[['filename','uuid','label']].drop_duplicates('filename');B=sf.merge(meta,on='filename',how='left');B['y4']=B.label.map(LAB)
BM=np.load('/home/claude/work2/res/mel_shot.npy')
def ms(M): return np.concatenate([M.mean(2),M.std(2)],1)
class CW:
    def __init__(s,nc,seed=0): s.nc=nc;s.m=CNN(ncls=nc,seed=seed)
    def fit(s,X,y):
        s.mu=X.mean();s.sd=X.std();s.m.fit((X-s.mu)/s.sd,y,epochs=int(os.environ.get('EP',8)));return s
    def predict_proba(s,X):
        o=[]
        for i in range(0,len(X),256):
            lg=s.m.fwd((X[i:i+256]-s.mu)/s.sd)[0];e=np.exp(lg-lg.max(1,keepdims=True));o.append(e/e.sum(1,keepdims=True))
        return np.concatenate(o)
def feats(which,df,M):
    return df[FE].values if which=='RF' else (M if which=='CNN' else ms(M))
def fitpred(which,Xtr,ytr,Xte,nc):
    if which=='RF' or which=='MelRF': m=RandomForestClassifier(300,random_state=0,n_jobs=2,class_weight='balanced')
    elif which=='MelSVM': m=make_pipeline(StandardScaler(),SVC(C=3,probability=True,random_state=0,class_weight='balanced'))
    else: m=CW(nc)
    if which=='RF': 
        pass
    m.fit(Xtr,ytr);pp=m.predict_proba(Xte);cl=np.array(getattr(m,'classes_',np.arange(nc)));P=np.zeros((len(Xte),nc));P[:,cl]=pp;return P
def bacc(y,p,nc): r=[np.mean(p[y==c]==c) for c in range(nc) if (y==c).any()];return float(np.mean(r))
def boot(y,p,g,nc,Bn=1000,seed=1):
    ug=np.unique(g);idx=[np.where(g==u)[0] for u in ug];rng=np.random.default_rng(seed);a=[];b=[]
    for _ in range(Bn):
        s=np.concatenate([idx[i] for i in rng.integers(0,len(ug),len(ug))]);a.append(np.mean(y[s]==p[s]));b.append(bacc(y[s],p[s],nc))
    return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))],[float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
from sklearn.metrics import roc_auc_score
def macro_auc(y,P):
    a=[]
    for c in range(P.shape[1]):
        yy=(y==c)
        if yy.any() and (~yy).any(): a.append(roc_auc_score(yy,P[:,c]))
    return float(np.mean(a)),[float(x) if True else 0 for x in a]
def boot_auc(y,P,g,Bn=500,seed=2):
    ug=np.unique(g);idx=[np.where(g==u)[0] for u in ug];rng=np.random.default_rng(seed);r=[]
    for _ in range(Bn):
        s=np.concatenate([idx[i] for i in rng.integers(0,len(ug),len(ug))])
        try: r.append(macro_auc(y[s],P[s])[0])
        except Exception: pass
    return [float(np.percentile(r,2.5)),float(np.percentile(r,97.5))] if len(r)>20 else None
def summ(y,p,g,nc,P=None):
    a,b=boot(y,p,g,nc);ex={}
    if P is not None:
        ex['auc'],pc=macro_auc(y,P);ex['auc_by_class']=pc;ex['auc_ci']=boot_auc(y,P,g)
    return dict(**ex,acc=float(np.mean(y==p)),bacc=bacc(y,p,nc),acc_ci=a,bacc_ci=b,n=int(len(y)),recall=[float(np.mean(p[y==c]==c)) if (y==c).any() else None for c in range(nc)])
def kfolds(proto):
    d=kall;y=d.y5.values
    if proto=='random': 
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(d,y): yield tr,te
    elif proto=='lomo':
        for m in d.model.unique(): yield np.where(d.model!=m)[0],np.where(d.model==m)[0]
    elif proto=='loco':
        for c in ['D','S','O']: yield np.where(d.coll!=c)[0],np.where(d.coll==c)[0]
    elif proto=='dist':
        te=np.where((d.coll=='D')&(d.dist>0))[0];yield np.setdiff1d(np.arange(len(d)),te),te
if __name__=='__main__':
    which=sys.argv[1];protos=sys.argv[2].split(',');OUT=f'res/kag_{which}.json';R=json.load(open(OUT)) if os.path.exists(OUT) else {}
    Xk=feats(which,kall,KMk);Xb=feats(which,B,BM)
    for p in protos:
        if p in R: continue
        t=time.time()
        if p in('random','lomo','loco','dist'):
            P=np.full((len(kall),5),np.nan)
            for tr,te in kfolds(p):
                P[te]=fitpred(which,Xk[tr],kall.y5.values[tr],Xk[te],5)
            ok=~np.isnan(P[:,0]);y5=kall.y5.values[ok];P=P[ok];pr5=P.argmax(1);g=kall.model.values[ok]
            if p=='loco': g=kall.coll.values[ok]
            o={'k5':summ(y5,pr5,g,5,P)}
            P4=np.stack([P[:,1],P[:,2],P[:,0]+P[:,4],P[:,3]],1);y4=kall.y4.values[ok];o['k4']=summ(y4,P4.argmax(1),g,4,P4);np.savez_compressed(f'res/probs_{which}_{p}.npz',P=P,ok=ok)
            if p=='loco':
                for c in ['D','S','O']:
                    mk=kall.coll.values[ok]==c;o['k5_'+c]=dict(acc=float(np.mean(y5[mk]==pr5[mk])),n=int(mk.sum()),bacc=bacc(y5[mk],pr5[mk],5))
            if p=='dist':
                dd2=kall.dist.values[ok]
                for dv in (50,100,200):mk=dd2==dv;o[f'd{dv}']=dict(acc=float(np.mean(y5[mk]==pr5[mk])),n=int(mk.sum()))
            if p=='lomo':
                o['per_class_by_model']={m:float(np.mean(pr5[g==m]==y5[g==m])) for m in np.unique(g)}
        elif p=='b2k':   # Kabealo -> Kaggle 4-class
            P=fitpred(which,Xb,B.y4.values,Xk,4);o={'k4':summ(kall.y4.values,P.argmax(1),kall.model.values,4,P)}
            for c in 'DSO':mk=(kall.coll==c).values;o['k4_'+c]=dict(acc=float(np.mean(kall.y4.values[mk]==P.argmax(1)[mk])),n=int(mk.sum()))
        elif p=='k2b':   # Kaggle -> Kabealo
            P=fitpred(which,Xk,kall.y4.values,Xb,4);o={'b4':summ(B.y4.values,P.argmax(1),B.uuid.values,4,P)}
        elif p=='lomo_plusB': # Kaggle LOMO, Kabealo added to training
            P=np.zeros((len(kall),4))
            for m in kall.model.unique():
                tr=np.where(kall.model!=m)[0];te=np.where(kall.model==m)[0]
                P[te]=fitpred(which,np.vstack([Xk[tr],Xb]),np.concatenate([kall.y4.values[tr],B.y4.values]),Xk[te],4)
            o={'k4':summ(kall.y4.values,P.argmax(1),kall.model.values,4,P)}
        elif p=='loso': # pooled sources: Kabealo, D, S, O ; 4 classes; hold out one source
            XA=np.vstack([Xb,Xk]);yA=np.concatenate([B.y4.values,kall.y4.values]);sA=np.array(['B']*len(B)+kall.coll.tolist());o={}
            Pa=np.zeros((len(yA),4))
            for c in ['B','D','S','O']:
                te=np.where(sA==c)[0];tr=np.where(sA!=c)[0];Pa[te]=fitpred(which,XA[tr],yA[tr],XA[te],4)
                o[c]=dict(acc=float(np.mean(yA[te]==Pa[te].argmax(1))),bacc=bacc(yA[te],Pa[te].argmax(1),4),n=int(len(te)),recall=[float(np.mean(Pa[te].argmax(1)[yA[te]==k]==k)) if (yA[te]==k).any() else None for k in range(4)])
            g=np.concatenate([B.uuid.values,kall.model.values]);o['pooled']=summ(yA,Pa.argmax(1),g,4,Pa)
            for c in ['B','D','S','O']:
                te=np.where(sA==c)[0];o[c]['auc']=macro_auc(yA[te],Pa[te])[0]
        elif p=='lomo4': # Kaggle LOMO 4-class trained without Kabealo (paired baseline)
            P=np.zeros((len(kall),4))
            for m in kall.model.unique():
                tr=np.where(kall.model!=m)[0];te=np.where(kall.model==m)[0]
                P[te]=fitpred(which,Xk[tr],kall.y4.values[tr],Xk[te],4)
            o={'k4':summ(kall.y4.values,P.argmax(1),kall.model.values,4,P)}
        R[p]=o;json.dump(R,open(OUT,'w'),indent=1)
        print(which,p,{k:(round(v['acc'],3),round(v.get('bacc',0),3)) for k,v in o.items() if isinstance(v,dict) and 'acc' in v and 'bacc' in v},round(time.time()-t),'s',flush=True)
