import sys,os,numpy as np,pandas as pd
from multiprocessing import Pool

from feature_extraction import read_wav_mono,mel_filterbank
ROOT=os.environ.get('DATA_ROOT','data')+'/edge-collected-gunshot-audio'
FOLD={'9mm':'glock_17_9mm_caliber','AR15':'ruger_ar_556_dot223_caliber','38cal':'38s&ws_dot38_caliber','12gauge':'remington_870_12_gauge'}
sf=pd.read_csv('res/shot_features.csv');m=pd.read_csv('res/dataset_full.csv')[['filename','label']];sf=sf.merge(m,on='filename',how='left')
NF=1024;HOP=576;FB=mel_filterbank(64,NF,44100,fmin=20)
def job(g):
    fn,sub=g;p=f"{ROOT}/{FOLD[sub.label.iloc[0]]}/{fn}.wav";y,sr=read_wav_mono(p);y=y-y.mean();yn=y/(np.max(np.abs(y))+1e-12);out=[]
    for r in sub.itertuples():
        s=max(0,int((r.onset_s-0.05)*sr));e=min(len(y),int((r.onset_s+0.5)*sr));w=yn[s:e];n=(len(w)-NF)//HOP+1;fr=[]
        for i in range(42):
            seg=w[i*HOP:i*HOP+NF] if i<n else np.zeros(NF)
            if len(seg)<NF: seg=np.pad(seg,(0,NF-len(seg)))
            fr.append(np.abs(np.fft.rfft(seg*np.hanning(NF)))**2)
        out.append((r.Index,np.log(FB@np.array(fr).T+1e-8).astype(np.float32)))
    return out
if __name__=='__main__':
    groups=[(fn,sub) for fn,sub in sf.groupby('filename')];M=np.zeros((len(sf),64,42),np.float32)
    with Pool(2) as pool:
        for res in pool.imap(job,groups,chunksize=16):
            for i,a in res: M[i]=a
    np.save('res/mel_shot.npy',M);print(M.shape,M.mean(),M.std())
