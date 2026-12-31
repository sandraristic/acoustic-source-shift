import sys,numpy as np,pandas as pd
sys.path.insert(0,'/home/claude/work2')
from feature_extraction import read_wav_mono,mel_filterbank
d=pd.read_csv('res/kaggle_raw_features.csv');d=d[d.cls.notna()].reset_index(drop=True)
NF=1024;HOP=576;FB=mel_filterbank(64,NF,44100,fmin=20);M=np.zeros((len(d),64,42),np.float32)
for i,r in enumerate(d.itertuples()):
    y,sr=read_wav_mono(f'{r.dirpath}/{r.file}');y=y-y.mean();w=y/(np.max(np.abs(y))+1e-12);n=(len(w)-NF)//HOP+1;fr=[]
    for k in range(42):
        seg=w[k*HOP:k*HOP+NF] if k<n else np.zeros(NF)
        if len(seg)<NF: seg=np.pad(seg,(0,NF-len(seg)))
        fr.append(np.abs(np.fft.rfft(seg*np.hanning(NF)))**2)
    M[i]=np.log(FB@np.array(fr).T+1e-8)
np.save('res/kag_mel.npy',M);d.to_csv('res/kag_meta.csv',index=False);print(M.shape,M.mean(),M.std())
