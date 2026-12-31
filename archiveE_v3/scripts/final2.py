import json,numpy as np,pandas as pd,os
from protocols2 import *
sf=pd.read_csv('res/shot_features.csv');bgf=pd.read_csv('res/background_features.csv')
meta=d[['filename','uuid','y','ev5','channel_type']]
S=sf.merge(d[['filename','uuid','y','ev5','session','block','channel_type']],on='filename',how='left')
def recpred(rows,P):
    df=pd.DataFrame(P,columns=CL);df['uuid']=rows.uuid.values;df['y']=rows.y.values;g=df.dropna(subset=CL).groupby('uuid').agg({**{c:'mean' for c in CL},'y':'first'});return g
EV=d.groupby('uuid').ev5.first()
def pair(PA,PB,B=2000,seed=3):
    a=recpred(*PA);b=recpred(*PB);idx=a.index.intersection(b.index);a=a.loc[idx];b=b.loc[idx];y=a.y.values.astype(int)
    pa=a[CL].values.argmax(1);pb=b[CL].values.argmax(1);ev=EV.reindex(idx).values;grp=pd.Series(np.arange(len(idx))).groupby(ev).apply(list).values;rng=np.random.default_rng(seed);ds=[]
    for _ in range(B):
        s=np.concatenate([grp[i] for i in rng.integers(0,len(grp),len(grp))]);ds.append(100*(bacc(y[s],pa[s])-bacc(y[s],pb[s])))
    return [float(100*(bacc(y,pa)-bacc(y,pb))),float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))]
L=lambda f:np.load(f'res/{f}.npy')
out={}
def have(f): return os.path.exists(f'res/{f}.npy')
cl=(d,None)
for p in ['uuid','ev5','random']:
    out[f'shot_minus_clip|{p}']=pair((S,L(f'v2p_rf_shot_{p}_RF')),(d,L(f'v2p_rf_clip_{p}_RF')))
for a,b in [('random','uuid'),('uuid','ev5')]:
    out[f'shot|{a}_minus_{b}']=pair((S,L(f'v2p_rf_shot_{a}_RF')),(S,L(f'v2p_rf_shot_{b}_RF')))
    out[f'clip|{a}_minus_{b}']=pair((d,L(f'v2p_rf_clip_{a}_RF')),(d,L(f'v2p_rf_clip_{b}_RF')))
out['shot_ev5_minus_devpurged']=pair((S,L('v2p_rf_shot_ev5_RF')),(S,L('v2p_rf_shot_dev_purged_RF')))
out['shot_ev5_minus_micpurged']=pair((S,L('v2p_rf_shot_ev5_RF')),(S,L('v2p_rf_shot_mic_purged_RF')))
D1=d[d.channel_type!='chan'].reset_index(drop=True);S1=S[S.channel_type!='chan'].reset_index(drop=True)
out['onefile_shot|random_minus_uuid']=pair((S1,L('v2p_rf_shot1_random_RF')),(S1,L('v2p_rf_shot1_uuid_RF')))
out['onefile_clip|random_minus_uuid']=pair((D1,L('v2p_rf_clip1_random_RF')),(D1,L('v2p_rf_clip1_uuid_RF')))
out['rf_minus_rfnw|uuid']=pair((S,L('v2p_rf_shot_uuid_RF')),(S,L('v2p_rf_shotnw_uuid_RFnw')))
out['rf_minus_rfnw|ev5']=pair((S,L('v2p_rf_shot_ev5_RF')),(S,L('v2p_rf_shotnw_ev5_RFnw')))
if have('v2p_stack_shot_ev5_Stack'):
    out['stack_minus_rf|ev5']=pair((S,L('v2p_stack_shot_ev5_Stack')),(S,L('v2p_rf_shot_ev5_RF')))
    out['stacknw_minus_rfnw|ev5']=pair((S,L('v2p_stack_shot_ev5_Stacknw')),(S,L('v2p_rf_shotnw_ev5_RFnw')))
    out['stack_minus_stacknw|ev5']=pair((S,L('v2p_stack_shot_ev5_Stack')),(S,L('v2p_stack_shot_ev5_Stacknw')))
json.dump(out,open('res/v2_pairs.json','w'),indent=1)
for k,v in out.items(): print(k,[round(x,1) for x in v])
