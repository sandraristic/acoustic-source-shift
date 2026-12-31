import numpy as np
from scipy.stats import rankdata
def auc_bin(y,s):
    n1=y.sum();n0=len(y)-n1
    if n1==0 or n0==0: return np.nan
    r=rankdata(s);return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def auc_ovr(y,P):
    """macro one-vs-rest ROC AUC over classes that have positives and negatives in y"""
    a=[auc_bin((y==c).astype(int),P[:,c]) for c in range(P.shape[1])];a=[x for x in a if not np.isnan(x)]
    return float(np.mean(a)) if a else float('nan')
def auc_per_class(y,P): return [auc_bin((y==c).astype(int),P[:,c]) for c in range(P.shape[1])]
def boot_auc(y,P,g,Bn=1000,seed=1):
    ug=np.unique(g);idx=[np.where(g==u)[0] for u in ug];rng=np.random.default_rng(seed);a=[]
    for _ in range(Bn):
        s=np.concatenate([idx[i] for i in rng.integers(0,len(ug),len(ug))]);v=auc_ovr(y[s],P[s])
        if not np.isnan(v): a.append(v)
    return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))] if len(a)>20 else None
