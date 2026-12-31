import os,numpy as np
from protocols2 import rf,make_pipeline,StandardScaler,SVC
from npcnn import CNN
class CW:
    def __init__(s): s.m=CNN(ncls=4,seed=int(os.environ.get('SEED',0)));s.classes_=np.arange(4)
    def fit(s,X,y):
        s.mu=X.mean();s.sd=X.std();s.m.fit((X-s.mu)/s.sd,y,epochs=int(os.environ.get('EP',8)));return s
    def predict_proba(s,X):
        out=[]
        for i in range(0,len(X),256):
            lg=s.m.fwd((X[i:i+256]-s.mu)/s.sd)[0];e=np.exp(lg-lg.max(1,keepdims=True));out.append(e/e.sum(1,keepdims=True))
        return np.concatenate(out)
def mk(name):
    if name=='MelRF': return rf()
    if name=='MelSVM': return make_pipeline(StandardScaler(),SVC(C=3,probability=True,random_state=0,class_weight='balanced'))
    if name=='CNN': return CW()
def feats_for(which,S,M):
    return M if which=='CNN' else np.concatenate([M.mean(2),M.std(2)],1)
