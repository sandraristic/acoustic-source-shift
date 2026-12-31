import sys;sys.argv=['x']
exec(open('kag_run.py').read().split("if __name__")[0])
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
def mauc(y,P): return float(np.mean([roc_auc_score(y==c,P[:,c]) for c in range(P.shape[1])]))
rng=np.random.default_rng(0)
# source identification: B (subsample 838 shots grouped by uuid), D, S, O ; features: handcrafted and mel
Bs=B.sample(838,random_state=0).reset_index(drop=True);Bm=BM[Bs.index.values] if False else None
idx=B.sample(838,random_state=0).index.values;Bs=B.loc[idx];BMs=BM[idx]
out={}
for which in ('RF','MelRF'):
    XA=np.vstack([feats(which,Bs,BMs),feats(which,kall,KMk)]);sA=np.array(['B']*len(Bs)+kall.coll.tolist());yc=pd.Series(sA).map({'B':0,'D':1,'S':2,'O':3}).values
    gr=np.concatenate([Bs.uuid.values,kall.model.values]);cls4=np.concatenate([Bs.y4.values,kall.y4.values])
    for nm,cv in (('random',StratifiedKFold(5,shuffle=True,random_state=0).split(XA,yc)),('grouped',StratifiedGroupKFold(5,shuffle=True,random_state=0).split(XA,yc,gr))):
        PP=np.zeros((len(yc),4))
        for tr,te in cv: PP[te]=fitpred(which,XA[tr],yc[tr],XA[te],4)
        P=PP.argmax(1)
        out[f'{which}|{nm}']=dict(acc=float(np.mean(P==yc)),bacc=bacc(yc,P,4),auc=mauc(yc,PP),n=int(len(yc)))
        print(which,nm,out[f'{which}|{nm}'],flush=True)
    # class prediction in pooled sources with same folds (grouped) for comparison
    PP=np.zeros((len(yc),4))
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(XA,cls4,gr): PP[te]=fitpred(which,XA[tr],cls4[tr],XA[te],4)
    P=PP.argmax(1);out[f'{which}|class_pooled_grouped']=dict(acc=float(np.mean(P==cls4)),bacc=bacc(cls4,P,4),auc=mauc(cls4,PP),n=int(len(yc)));print(which,'class',out[f'{which}|class_pooled_grouped'],flush=True)
json.dump(out,open('res/kag_src2.json','w'),indent=1)
