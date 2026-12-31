import sys,json,time,os

from protocols2 import *
from npcnn import CNN
from sklearn.svm import SVC
which=sys.argv[1];protos=sys.argv[2].split(',')
sf=pd.read_csv('res/shot_features.csv');M=np.load('res/mel_shot.npy')
meta=d[['filename','uuid','y','session','device_name','microphone','ts','block','ev2','ev5','ev30','channel_type']]
S=sf.merge(meta,on='filename',how='left')
MS=np.concatenate([M.mean(2),M.std(2)],1);mu=M.reshape(len(M),-1).mean();sd=M.reshape(len(M),-1).std()
class CW:
    def __init__(s): s.m=CNN(ncls=4,seed=int(os.environ.get('SEED',0)));s.classes_=np.arange(4)
    def fit(s,X,y):
        s.mu=X.mean();s.sd=X.std();s.m.fit((X-s.mu)/s.sd,y,epochs=int(os.environ.get('EP',10)));return s
    def predict_proba(s,X):
        out=[]
        for i in range(0,len(X),256):
            lg=s.m.fwd((X[i:i+256]-s.mu)/s.sd)[0];e=np.exp(lg-lg.max(1,keepdims=True));out.append(e/e.sum(1,keepdims=True))
        return np.concatenate(out)
def mk(name):
    if name=='MelRF': return rf()
    if name=='MelSVM': return make_pipeline(StandardScaler(),SVC(C=3,probability=True,random_state=0,class_weight='balanced'))
    if name=='CNN': return CW()
SD=int(os.environ.get('SEED',0));OUT=f'res/v2_{which}'+(f"_s{os.environ['SEED']}" if os.environ.get('SEED','0')!='0' else '')+'.json' if SD==0 else f'res/v2_{which}_s{SD}.json';R=json.load(open(OUT)) if os.path.exists(OUT) else {}
for p in protos:
    nm=f'{which}|{p}'
    if nm in R: continue
    X=M if which=='CNN' else MS;y=S.y.values;P=np.full((len(S),4),np.nan);t=time.time()
    for tr,te in splits(S,p):
        if len(np.unique(y[tr]))<4 or len(tr)<50: continue
        m=mk({'CNN':'CNN','MelRF':'MelRF','MelSVM':'MelSVM'}[which]).fit(X[tr],y[tr]);pp=m.predict_proba(X[te])
        for j,c in enumerate(m.classes_): P[te,c]=pp[:,j]
    o={}
    for key in ('filename','uuid'):
        g=agg(S,P,key);yy=g.y.values.astype(int);pr=g[CL].values.argmax(1);r=metrics(yy,pr)
        if p!='block': r['acc_ci'],r['bacc_ci']=boot(S,g,key)
        o[key]=r
    R[nm]=o;json.dump(R,open(OUT,'w'),indent=1);print(nm,{k:(round(v['acc'],3),round(v['bacc'],3)) for k,v in o.items()},round(time.time()-t),'s',flush=True)
