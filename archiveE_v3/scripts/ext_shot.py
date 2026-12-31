"""Per-shot window features and background-segment features.
Windows: [onset-0.05 s, onset+0.50 s] around each annotated gunshot, waveform divided by the file's peak (per-file normalization).
Background: [0, first_onset-0.15 s] (>=0.4 s), un-normalized, so level features reflect the noise floor/gain (diagnostic only)."""
import sys,os,numpy as np,pandas as pd,csv
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from feature_extraction import read_wav_mono,extract_features_arr
from locs import load
ROOT=os.environ.get('DATA_ROOT','data')+'/edge-collected-gunshot-audio'
FOLD={'9mm':'glock_17_9mm_caliber','AR15':'ruger_ar_556_dot223_caliber','38cal':'38s&ws_dot38_caliber','12gauge':'remington_870_12_gauge'}
def job(a):
    fn,label,locs=a;p=f'{ROOT}/{FOLD[label]}/{fn}.wav';y,sr=read_wav_mono(p);y=y-y.mean();rows=[];bg=None
    pk=float(np.max(np.abs(y)))+1e-12;yn=y/pk
    for i,t in enumerate(sorted(locs)):
        s=max(0,int((t-0.05)*sr));e=min(len(y),int((t+0.5)*sr))
        if e-s<int(0.3*sr): continue
        f,_,_=extract_features_arr(yn[s:e],sr);f.pop('signal_duration');f['filename']=fn;f['shot_idx']=i;f['onset_s']=t;rows.append(f)
    if locs:
        e=int((min(locs)-0.15)*sr)
        if e>=int(0.4*sr):
            f,_,_=extract_features_arr(y[:e],sr);f.pop('signal_duration');f['filename']=fn;f['bg_len_s']=e/sr;bg=f
    return rows,bg
if __name__=='__main__':
    m=load();args=[(r.filename,r.label,r.locs) for r in m.itertuples()]
    S=[];B=[]
    with Pool(2) as pool:
        for i,(r,b) in enumerate(pool.imap(job,args,chunksize=8),1):
            S+=r;B+=[b] if b else []
            if i%500==0:print(i,flush=True)
    pd.DataFrame(S).to_csv('res/shot_features.csv',index=False);pd.DataFrame(B).to_csv('res/background_features.csv',index=False);print(len(S),len(B))
