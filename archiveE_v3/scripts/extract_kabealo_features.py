#!/usr/bin/env python3
"""Extract the 15 handcrafted features from the Kabealo et al. gunshot dataset.
Usage:  python3 extract_kabealo_features.py /path/to/edge-collected-gunshot-audio features_kabealo.csv [--workers 4]
Expected layout: <root>/<firearm-type-folder>/<uuid>[_chanN]_vK.wav
Output columns: path, firearm_folder, uuid, channel (blank = single-channel/mean), clip, sr, n_samples, n_channels, rms, + 15 features.
Resumable: rows already present in the output CSV are skipped. Needs only numpy and scipy (feature_extraction.py must sit next to this script).
"""
import sys,os,re,csv,argparse,time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from feature_extraction import extract_features
PAT=re.compile(r'^(?P<uuid>[0-9a-fA-F\-]{36})(?:_(?:chan(?P<chan>\d+)|(?P<mean>mean)))?_v(?P<clip>\d+)\.wav$')
FEAT=["spectral_centroid","bandwidth","rolloff","mfcc1","mfcc2","mfcc3","mfcc4","mfcc5","mfcc6","signal_duration","attack_time","decay_time","peak_amplitude","signal_energy","zero_crossing_rate"]
META=["path","firearm_folder","uuid","channel","clip","sr","n_samples","rms"]
def job(a):
    root,p=a; rel=os.path.relpath(p,root); folder=rel.split(os.sep)[0]; m=PAT.match(os.path.basename(p))
    r=dict(path=rel,firearm_folder=folder,uuid=m.group('uuid') if m else os.path.basename(p),channel=(m.group('chan') or '') if m else '',clip=m.group('clip') if m else '')
    try:
        f,y,sr=extract_features(p); r.update(sr=sr,n_samples=len(y),rms=float(np.sqrt(np.mean(y**2)))); r.update(f)
    except Exception as e: r['error']=str(e)[:80]
    return r
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('out'); ap.add_argument('--workers',type=int,default=max(1,(os.cpu_count() or 2)-1)); a=ap.parse_args()
    files=sorted(os.path.join(dp,f) for dp,_,fs in os.walk(a.root) for f in fs if f.lower().endswith('.wav'))
    done=set()
    if os.path.exists(a.out):
        with open(a.out,newline='') as fh: done={r['path'] for r in csv.DictReader(fh)}
    todo=[(a.root,p) for p in files if os.path.relpath(p,a.root) not in done]
    print(f'{len(files)} wav files, {len(done)} already done, {len(todo)} to process',flush=True)
    cols=META+FEAT+['error']; new=not os.path.exists(a.out); t0=time.time()
    with open(a.out,'a',newline='') as fh, Pool(a.workers) as pool:
        w=csv.DictWriter(fh,fieldnames=cols,extrasaction='ignore')
        if new: w.writeheader()
        for i,r in enumerate(pool.imap_unordered(job,todo,chunksize=8),1):
            w.writerow(r)
            if i%500==0: fh.flush(); print(i,len(todo),round(time.time()-t0),'s',flush=True)
    print('done',a.out)
