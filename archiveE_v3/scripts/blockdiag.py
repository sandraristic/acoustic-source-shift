import json,numpy as np,pandas as pd
from protocols2 import *
sf=pd.read_csv('res/shot_features.csv');S=sf.merge(d[['filename','uuid','y','block','session','channel_type']],on='filename',how='left')
def rows(X,P):
    df=pd.DataFrame(P,columns=CL);df['uuid']=X.uuid.values;df['y']=X.y.values;df['block']=X.block.values;df['session']=X.session.values
    g=df.dropna(subset=CL).groupby('uuid').agg({**{c:'mean' for c in CL},'y':'first','block':'first','session':'first'});g['p']=g[CL].values.argmax(1);out=[]
    for b,x in g.groupby('block'):
        out.append(dict(block=int(b),cls=CL[int(x.y.iloc[0])],session=int(x.session.iloc[0]),n_rec=int(len(x)),acc=float(np.mean(x.p==x.y)),pred_dist=[float(np.mean(x.p==c)) for c in range(4)]))
    return out
res={'shot':rows(S,np.load('res/v2p_rf_shot_block_RF.npy')),'clip':rows(d,np.load('res/v2p_rf_clip_block_RF.npy'))}
old=json.load(open('res/v2_blockdiag.json'))
print('match shot',all(abs(a['acc']-b['acc'])<1e-9 for a,b in zip(res['shot'],old['shot'])),'clip',all(abs(a['acc']-b['acc'])<1e-9 for a,b in zip(res['clip'],old['clip'])))
json.dump(res,open('res/v2_blockdiag_check.json','w'),indent=1)
