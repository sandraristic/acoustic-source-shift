import sys,os,json,time
os.chdir('/home/claude/work2');sys.path.insert(0,'/home/claude/work2');sys.path.insert(0,'/home/claude/work/scripts');sys.path.insert(0,'/home/claude/work3')
from protocols2 import *
from auclib import auc_ovr,boot_auc,auc_per_class
which=sys.argv[1];protos=sys.argv[2].split(',')
sf=pd.read_csv('res/shot_features.csv');M=np.load('res/mel_shot.npy')
meta=d[['filename','uuid','y','session','device_name','microphone','ts','block','ev2','ev5','ev30','channel_type']]
S=sf.merge(meta,on='filename',how='left')
OUT=f'/home/claude/work3/res/E_auc_{which}.json';R=json.load(open(OUT)) if os.path.exists(OUT) else {}
def result(P,p):
    g=agg(S,P,'uuid');y=g.y.values.astype(int);Pm=g[CL].values;pr=Pm.argmax(1);ev=S.groupby('uuid').ev5.first().reindex(g.index).values
    o=dict(acc=float(np.mean(y==pr)),bacc=float(bacc(y,pr)),auc=auc_ovr(y,Pm),auc_cls=auc_per_class(y,Pm),n=int(len(y)))
    o['auc_ci']=boot_auc(y,Pm,ev) if p!='block' else None
    return o
if which=='RF':
    for p in ['random','uuid','ev5','dev_purged','mic_purged','s1to2','s2to1','block']:
        P=np.load(f'res/v2p_rf_shot_{p}_RF.npy');R[p]=result(P,p);print(which,p,R[p]['auc'],R[p]['bacc'],flush=True)
else:
    from run3_lib import mk,feats_for
    X=feats_for(which,S,M);y=S.y.values
    for p in protos:
        if p in R: continue
        t=time.time();P=np.full((len(S),4),np.nan)
        for tr,te in splits(S,p):
            if len(np.unique(y[tr]))<4 or len(tr)<50: continue
            m=mk(which).fit(X[tr],y[tr]);pp=m.predict_proba(X[te])
            for j,c in enumerate(m.classes_): P[te,c]=pp[:,j]
        np.save(f'/home/claude/work3/res/Ep_{which}_{p}.npy',P);R[p]=result(P,p);json.dump(R,open(OUT,'w'),indent=1)
        print(which,p,round(R[p]['auc'],3),round(R[p]['bacc'],3),round(time.time()-t),'s',flush=True)
json.dump(R,open(OUT,'w'),indent=1)
