import sys,numpy as np,pandas as pd
sys.path.insert(0,'/home/claude/work2')
from feature_extraction import read_wav_mono
km=pd.read_csv('res/kag_meta.csv');keep=(~km.md5.duplicated())&(km.coll!='K');k=km[keep].reset_index(drop=True)
W=[]
for r in k.itertuples():
    y,sr=read_wav_mono(f'{r.dirpath}/{r.file}');y=y-y.mean();y=y/(np.abs(y).max()+1e-12);W.append(y[:22050] if len(y)>=22050 else np.pad(y,(0,22050-len(y))))
W=np.array(W);N=len(W);F=np.fft.rfft(W,n=2*22050,axis=1);nr=np.sqrt((W**2).sum(1))
# screen: cosine of log-mel summary
M=np.load('res/kag_mel.npy')[keep.values];Z=np.concatenate([M.mean(2),M.std(2)],1);Z=(Z-Z.mean(0))/(Z.std(0)+1e-9);Zn=Z/np.linalg.norm(Z,axis=1,keepdims=True);C=Zn@Zn.T;np.fill_diagonal(C,-1)
res=[]
iu=np.where(np.triu(C>0.97,1))
for i,j in zip(*iu):
    cc=np.fft.irfft(F[i]*np.conj(F[j]))/(nr[i]*nr[j]+1e-12);res.append((i,j,float(np.abs(cc).max()),k.model[i]==k.model[j],k.cls[i]==k.cls[j]))
res=pd.DataFrame(res,columns=['i','j','xcorr','same_model','same_class']);print(len(res))
# also within-model all pairs
wm=[]
for m,g in k.groupby('model'):
    ix=g.index.values
    for a in range(len(ix)):
        for b in range(a+1,len(ix)):
            i,j=ix[a],ix[b];cc=np.fft.irfft(F[i]*np.conj(F[j]))/(nr[i]*nr[j]+1e-12);wm.append(float(np.abs(cc).max()))
wm=np.array(wm);print('within-model pairs',len(wm),'xcorr>0.99',(wm>0.99).sum(),'>0.95',(wm>0.95).sum(),'>0.9',(wm>0.9).sum(),'max',wm.max())
print(res.sort_values('xcorr',ascending=False).head(10));print('screened pairs xcorr>0.95',(res.xcorr>0.95).sum(),'>0.99',(res.xcorr>0.99).sum())
res.to_csv('res/neardup_screen.csv',index=False)
pairs=[]
for m,g in k.groupby('model'):
    ix=g.index.values
    for a in range(len(ix)):
        for b in range(a+1,len(ix)):
            i,j=ix[a],ix[b];cc=np.fft.irfft(F[i]*np.conj(F[j]))/(nr[i]*nr[j]+1e-12)
            if np.abs(cc).max()>0.95: pairs.append((i,j,float(np.abs(cc).max())))
drop=set(j for i,j,_ in pairs);print('pairs>0.95',len(pairs),'clips dropped',len(drop))
import json;json.dump({'pairs':[(int(a),int(b),c) for a,b,c in pairs],'drop':sorted(int(x) for x in drop),'n_gt99':int((wm>0.99).sum()),'n_gt95':int((wm>0.95).sum()),'n_pairs':int(len(wm))},open('res/neardup.json','w'))
# sensitivity
sys.argv=['x'];exec(open('kag_run.py').read().split("if __name__")[0])
for dropflag in (False,True):
    sub=kall.copy();mask=np.ones(len(sub),bool)
    if dropflag: mask[sorted(drop)]=False
    X=kall[FE].values;y5=kall.y5.values
    # random 5-fold on masked set
    idx=np.where(mask)[0];P=np.zeros((len(idx),5))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(idx,y5[idx]): P[te]=fitpred('RF',X[idx][tr],y5[idx][tr],X[idx][te],5)
    ra=bacc(y5[idx],P.argmax(1),5)
    # LOMO on masked set
    P2=np.zeros((len(idx),5));md=kall.model.values[idx]
    for m in np.unique(md):
        tr=np.where(md!=m)[0];te=np.where(md==m)[0];P2[te]=fitpred('RF',X[idx][tr],y5[idx][tr],X[idx][te],5)
    print('drop' if dropflag else 'all',len(idx),'random bacc5',round(100*ra,1),'LOMO bacc5',round(100*bacc(y5[idx],P2.argmax(1),5),1))
