import sys,os,re,glob,hashlib,json,numpy as np,pandas as pd
sys.path.insert(0,'/home/claude/work2')
from feature_extraction import read_wav_mono,extract_features_arr
from multiprocessing import Pool
cm=json.load(open('/home/claude/work/repro_package/data/class_mapping.json'))['CLASS']
m2c={m:c for c,ms in cm.items() for m in ms}
def coll(rest):
    if re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-',rest): return 'K'
    if re.match(r'^SA_',rest): return 'S'
    if re.match(r'^\w+?_\d+m_',rest): return 'D'
    return 'O'
def job(p):
    fn=os.path.basename(p);model=fn.split('_')[0];rest=fn[len(model)+1:];rest=re.sub(r'^\d+_','',rest)
    y,sr=read_wav_mono(p);raw=y.copy();y=y-y.mean();pk=float(np.max(np.abs(y)))+1e-12
    f,_,_=extract_features_arr(y/pk,sr);f.pop('signal_duration')
    mm=re.search(r'^\w+?_(\d+)m_(\w+?)_',rest);c=coll(rest)
    f.update(file=fn,model=model,cls=m2c.get(model),coll=c,dist=int(mm.group(1)) if mm else -1,orient=mm.group(2) if mm else '',
      md5=hashlib.md5(np.round(raw*32767).astype(np.int16).tobytes()).hexdigest(),dirpath=os.path.dirname(p),sr=sr,n=len(y),pk=pk)
    f['uuid']=re.search(r'([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})',rest).group(1) if c=='K' else ''
    return f
if __name__=='__main__':
    fs=sorted(glob.glob('/home/claude/work/raw/z*/*/*/*.wav'))
    with Pool(3) as P: R=P.map(job,fs,chunksize=10)
    d=pd.DataFrame(R);d.to_csv('res/kaggle_raw_features.csv',index=False);print(d.shape,d.cls.isna().sum());print(d.coll.value_counts());print(d.md5.nunique())
