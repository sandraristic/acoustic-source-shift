#!/usr/bin/env python3
"""Re-train the handcrafted Random Forest from the feature tables of this package and compare
with the saved results. Needs NO raw audio (the 14 handcrafted features are in the CSV files).
Runs in about 3 minutes on 2 cores.     Usage:  python3 reproduce_rf_from_csv.py

Archive K (838 clips): random 5-fold and leave-one-model-out, compared with the saved
out-of-fold probabilities (archiveK/probabilities/kagP_RF_*.npy).
Archive E (6,202 shots, recording-level metrics): random, event-grouped, device- and
microphone-held-out (purged) and block hold-out, compared with archiveE_v3/results/v2_rf.json.
Settings are those of the manuscript: 300 trees, balanced class weights, random_state=0.
The log-mel models and the CNN need the raw audio (log-mel arrays) and are not re-trained here."""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
warnings.filterwarnings('ignore')
H = Path(__file__).resolve().parent
FE = ['spectral_centroid', 'bandwidth', 'rolloff', 'mfcc1', 'mfcc2', 'mfcc3', 'mfcc4', 'mfcc5', 'mfcc6',
      'attack_time', 'decay_time', 'peak_amplitude', 'signal_energy', 'zero_crossing_rate']
BAD = []
def rf(): return RandomForestClassifier(300, random_state=0, n_jobs=2, class_weight='balanced')
def bacc(y, p, nc):
    cm = np.bincount(y * nc + p, minlength=nc * nc).reshape(nc, nc); r = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return float(r[cm.sum(1) > 0].mean()) * 100
def report(name, got, want, extra=''):
    ok = abs(got - want) < 0.051; print(f"{'OK  ' if ok else 'FAIL'} {name:<46} retrained {got:6.2f}   saved {want:6.2f} {extra}", flush=True)
    if not ok: BAD.append(name)

# ---------------- Archive K ----------------
u = pd.read_csv(H / 'archiveK/data/kaggle_clips_v4.csv'); u = u[u.used_in_analysis].reset_index(drop=True)
K5 = ['Assault Rifle', 'Pistol', 'Revolver', 'Shotgun', 'Sniper Rifle']
y = u['class'].map({c: i for i, c in enumerate(K5)}).values; X = u[FE].values
def kfit(splits):
    P = np.zeros((len(u), 5))
    for tr, te in splits:
        m = rf().fit(X[tr], y[tr]); P[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
    return P
sp_rand = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
sp_lomo = [(np.where(u.model != m)[0], np.where(u.model == m)[0]) for m in u.model.unique()]
for name, sp, f in (('Archive K, random 5-fold', sp_rand, 'kagP_RF_random'), ('Archive K, leave-one-model-out', sp_lomo, 'kagP_RF_lomo')):
    P = kfit(sp); S = np.load(H / f'archiveK/probabilities/{f}.npy', allow_pickle=True).item()['P']
    report(name, bacc(y, P.argmax(1), 5), bacc(y, S.argmax(1), 5), f'max|dP|={np.abs(P - S).max():.1e}')

# ---------------- Archive E ----------------
CL = ['Pistol', 'Revolver', 'Rifle', 'Shotgun']; D = H / 'archiveE_v3'
S = pd.read_csv(D / 'data/shot_features_annotated.csv'); S['device_name'] = S.device_name.str.strip()
d = pd.read_csv(D / 'data/gunshot_features_dataset_v2.csv'); runs = pd.read_csv(D / 'data/runs.csv')
S = S.drop(columns=['event_id']).merge(d[['filename', 'event_id']].rename(columns={'event_id': 'ev5'}), on='filename', how='left')
S = S.merge(runs[['filename', 'run']].rename(columns={'run': 'block'}), on='filename', how='left')
yE = S.firearm_class.map({c: i for i, c in enumerate(CL)}).values; XE = S[FE].values
def esplits(proto):
    if proto == 'random': return list(StratifiedKFold(5, shuffle=True, random_state=0).split(S, yE))
    if proto == 'ev5': return list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(S, yE, S.ev5))
    if proto in ('dev_purged', 'mic_purged'):
        col = 'device_name' if proto.startswith('dev') else 'microphone'; out = []
        for k in sorted(S[col].unique()):
            te = np.where(S[col] == k)[0]; evs = set(S.ev5.iloc[te]); out.append((np.where((S[col] != k) & (~S.ev5.isin(evs)))[0], te))
        return out
    return [(np.where(S.block != k)[0], np.where(S.block == k)[0]) for k in sorted(S.block.unique())]
ref = json.load(open(D / 'results/v2_rf.json'))
for proto in ('random', 'ev5', 'dev_purged', 'mic_purged', 'block'):
    t = time.time(); P = np.full((len(S), 4), np.nan)
    for tr, te in esplits(proto):
        if len(np.unique(yE[tr])) < 4 or len(tr) < 50: continue
        m = rf().fit(XE[tr], yE[tr]); pp = m.predict_proba(XE[te])
        for j, c in enumerate(m.classes_): P[te, c] = pp[:, j]
    g = pd.DataFrame(P, columns=CL); g['uuid'] = S.uuid.values; g['y'] = yE
    g = g.dropna(subset=CL).groupby('uuid').agg({**{c: 'mean' for c in CL}, 'y': 'first'})
    report(f'Archive E, {proto} (recording level)', bacc(g.y.values.astype(int), g[CL].values.argmax(1), 4), ref[f'shot|{proto}|RF']['uuid']['bacc'] * 100, f'{time.time() - t:.0f} s')
print('\nAll retrained results match the saved ones.' if not BAD else f'\nMismatch: {BAD}')
sys.exit(1 if BAD else 0)
