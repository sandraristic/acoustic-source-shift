import sys,json,time,os
from protocols2 import *
which=sys.argv[1]
sf=pd.read_csv('res/shot_features.csv');bg=pd.read_csv('res/background_features.csv')
meta=d[['filename','uuid','y','session','device_name','microphone','ts','block','ev2','ev5','ev30','channel_type']]
S=sf.merge(meta,on='filename',how='left');B=bg.merge(meta,on='filename',how='left')
D=d.copy()  # whole-clip file-level rows
D1=D[D.channel_type!='chan'].reset_index(drop=True)   # one file per clip (single or channel-mean)
FS14=F14
OUT=f'res/v2_{which}.json';R=json.load(open(OUT)) if os.path.exists(OUT) else {}
def go(name,Sx,proto,model,feats=FS14,levels=('filename','uuid')):
    if name in R: return
    t=time.time();o,P=evaluate(Sx,feats,proto,model,levels);R[name]=o;json.dump(R,open(OUT,'w'),indent=1)
    np.save(f'res/v2p_{which}_{name.replace("|","_")}.npy',P)
    print(name,{k:(round(v['acc'],3),round(v['bacc'],3)) for k,v in o.items()},round(time.time()-t),'s',flush=True)
PR=['random','uuid','ev5','dev_purged','mic_purged','s1to2','s2to1','block']
if which=='rf':
    for p in PR: go(f'shot|{p}|RF',S,p,'RF')
    for p in PR: go(f'clip|{p}|RF',D,p,'RF')
    for p in ['ev2','ev30','dev','mic']: go(f'shot|{p}|RF',S,p,'RF')
    for p in ['random','uuid','ev5','block']: go(f'clip1|{p}|RF',D1,p,'RF')   # one file per clip
    for p in ['random','uuid','ev5','block']: go(f'shot1|{p}|RF',S[S.channel_type!='chan'].reset_index(drop=True),p,'RF')
    for p in ['uuid','ev5','block']: go(f'shotnw|{p}|RFnw',S,p,'RFnw')
if which=='bg':   # M2: background-only vs shot-only on identical files
    fb=set(B.filename);Sb=S[S.filename.isin(fb)].reset_index(drop=True)
    for p in ['random','uuid','ev5','s1to2','s2to1','block']:
        go(f'bg|{p}|RF',B,p,'RF',levels=('filename','uuid'));go(f'shotsame|{p}|RF',Sb,p,'RF')
    # level-free background features (spectral/ZCR only): remove amplitude/energy
    lv=[f for f in FS14 if f not in('peak_amplitude','signal_energy')]
    for p in ['uuid','ev5','block']: go(f'bg_nolevel|{p}|RF',B,p,'RF',feats=lv)
if which=='stack':
    for p in ['ev5']:
        for m in ['Stack','Stacknw']: go(f'shot|{p}|{m}',S,p,m)
