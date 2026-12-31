#!/usr/bin/env python3
"""Recompute the headline numbers of the manuscript from the files in this package
(clip tables, saved out-of-fold probabilities and result JSONs). No raw audio and no
model training is needed; runs in seconds.   Usage:  python3 verify_results.py

Exit code 0 = every check passed, 1 = at least one mismatch.
NOTE: the probability files are NumPy pickles (np.load(..., allow_pickle=True)); load them
only from a package you trust."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
H = Path(__file__).resolve().parent
K, E = H / 'archiveK', H / 'archiveE_v3'
FAIL = []
def chk(name, got, want, tol=0.051):
    ok = abs(got - want) <= tol
    print(f"{'OK  ' if ok else 'FAIL'} {name:<58} recomputed {got:8.2f}   manuscript {want:8.2f}")
    if not ok: FAIL.append(name)
def bacc(y, p, nc):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(nc) if (y == c).any()])) * 100
def P(name): return np.load(K / 'probabilities' / f'{name}.npy', allow_pickle=True).item()['P']
def merge4(P5): return np.stack([P5[:, 1], P5[:, 2], P5[:, 0] + P5[:, 4], P5[:, 3]], 1)

# ---- Archive K: clip table and accounting --------------------------------------------------
clips = pd.read_csv(K / 'data' / 'kaggle_clips_v4.csv'); used = clips[clips.used_in_analysis]
chk('Archive K clips used', len(used), 838, 0); chk('Archive K gun models used', used.model.nunique(), 41, 0)
chk('exact duplicate clips removed', int(clips.duplicate_of_earlier_clip.sum()), 165, 0)
chk('files shared with Archive E removed', int(clips.in_archiveE.sum()), 97, 0)
for c, n in (('Pistol', 254), ('Revolver', 103), ('Assault Rifle', 248), ('Sniper Rifle', 179), ('Shotgun', 54)):
    chk(f'class count {c}', int((used['class'] == c).sum()), n, 0)
nd = json.load(open(K / 'results' / 'neardup.json'))
chk('same-model pairs with cross-correlation > 0.95', nd['n_gt95'], 49, 0); chk('pairs > 0.99', nd['n_gt99'], 7, 0)
chk('clips dropped in the near-duplicate sensitivity run', len(nd['drop']), 28, 0); chk('same-model pairs screened', nd['n_pairs'], 8463, 0)

# ---- Archive K: labels in the order used by the saved probabilities ------------------------
km = pd.read_csv(K / 'data' / 'kag_meta.csv'); k = km[(~km.md5.duplicated()) & (km.coll != 'K')].reset_index(drop=True)
K5 = ['Assault Rifle', 'Pistol', 'Revolver', 'Shotgun', 'Sniper Rifle']; m4 = {'Assault Rifle': 2, 'Sniper Rifle': 2, 'Pistol': 0, 'Revolver': 1, 'Shotgun': 3}
y5 = k.cls.map({c: i for i, c in enumerate(K5)}).values; y4 = k.cls.map(m4).values
assert len(k) == 838
for w, nm in (('RF', 'handcrafted RF'),):
    p = P(f'kagP_{w}_random'); chk(f'{nm}, K random, 5 classes', bacc(y5, p.argmax(1), 5), 70.0); chk(f'{nm}, K random, 4 classes', bacc(y4, merge4(p).argmax(1), 4), 69.9)
    p = P(f'kagP_{w}_lomo');   chk(f'{nm}, K leave-one-model-out, 5 classes', bacc(y5, p.argmax(1), 5), 33.6); chk(f'{nm}, K leave-one-model-out, 4 classes', bacc(y4, merge4(p).argmax(1), 4), 39.6)
    p = P(f'kagP_{w}_loco');   chk(f'{nm}, K leave-one-collection-out, 5 classes', bacc(y5, p.argmax(1), 5), 18.9)
    for c, v in (('D', 40.0), ('S', 10.0), ('O', 15.0)):
        mk = (k.coll == c).values; chk(f'{nm}, LOCO accuracy on collection {c} (rounded in text)', float(np.mean(y5[mk] == p.argmax(1)[mk])) * 100, v, 0.51)
for w, want in (('MelRF', 35.3), ('MelSVM', 41.6), ('CNN', 34.5)):
    chk(f'{w}, K leave-one-model-out, 5 classes', bacc(y5, P(f'kagP_{w}_lomo').argmax(1), 5), want)
chk('handcrafted RF, E -> K (four classes)', bacc(y4, P('kagP_RF_b2k').argmax(1), 4), 29.9)
for w, a, b in (('RF', 40.1, 42.3), ('MelSVM', 44.1, 43.5)):
    chk(f'{w}, K LOMO 4 classes, without Archive E', bacc(y4, P(f'kagP_{w}_lomo4').argmax(1), 4), a)
    chk(f'{w}, K LOMO 4 classes, Archive E added to training', bacc(y4, P(f'kagP_{w}_lomo_plusB').argmax(1), 4), b)

# ---- Archive E labels (source "B" in the code and JSON keys = Archive E in the manuscript) --
s = pd.read_csv(E / 'data' / 'shot_features_annotated.csv'); yE = s.firearm_class.map({'Pistol': 0, 'Revolver': 1, 'Rifle': 2, 'Shotgun': 3}).values
chk('Archive E shots', len(s), 6202, 0); chk('Archive E recordings', s.uuid.nunique(), 549, 0); chk('Archive E shot events', s.event_id.nunique(), 73, 0)
for w, want in (('RF', 29.8), ('MelRF', 24.3), ('MelSVM', 25.1), ('CNN', 28.4)):
    chk(f'{w}, K -> E (shot level, four classes)', bacc(yE, P(f'kagP_{w}_k2b').argmax(1), 4), want)
yA = np.concatenate([yE, y4]); sA = np.array(['B'] * len(yE) + k.coll.tolist())
for w, want in (('RF', 29.5), ('MelRF', 23.3), ('MelSVM', 26.1)):
    chk(f'{w}, leave-one-source-out, pooled', bacc(yA, P(f'kagP_{w}_loso').argmax(1), 4), want)

# ---- Archive E, recording level ------------------------------------------------------------
def rec_bacc(name):
    a = np.load(K / 'probabilities' / f'{name}.npy'); g = pd.DataFrame(a); g['uuid'] = s.uuid.values; g['y'] = yE
    r = g.groupby('uuid').agg({0: 'mean', 1: 'mean', 2: 'mean', 3: 'mean', 'y': 'first'})
    return bacc(r.y.values.astype(int), r[[0, 1, 2, 3]].values.argmax(1), 4)
for name, want in (('Ep_CNN_dev_purged', 60.1), ('Ep_CNN_mic_purged', 54.5), ('Ep_CNN_ev5', 87.9), ('Ep_MelRF_dev_purged', 41.1), ('Ep_MelSVM_dev_purged', 49.5)):
    chk(f'{name} (recording level)', rec_bacc(name), want)
rf = json.load(open(E / 'results' / 'v2_rf.json'))
for proto, want in (('random', 91.5), ('ev5', 70.5), ('dev_purged', 36.2), ('mic_purged', 31.0), ('block', 23.2)):
    chk(f'handcrafted RF, Archive E, {proto} (results JSON)', rf[f'shot|{proto}|RF']['uuid']['bacc'] * 100, want)

# ---- source-identification probe -----------------------------------------------------------
sp = json.load(open(K / 'results' / 'kag_src2.json'))
for key, want in (('RF|grouped', 76.3), ('MelRF|grouped', 99.0), ('RF|class_pooled_grouped', 48.4), ('MelRF|class_pooled_grouped', 52.5)):
    chk(f'source probe {key}', sp[key]['bacc'] * 100, want)
print(f"\n{len(FAIL)} mismatch(es)" if FAIL else "\nAll checks passed.")
sys.exit(1 if FAIL else 0)
