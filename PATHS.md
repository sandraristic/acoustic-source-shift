# Paths and file names to adjust before re-running the original scripts

The scripts were written in the authors' working directories (`/home/claude/work`, `work2`, `work3`). Before re-running them, replace these prefixes, or create the same directories.

## 1. Hard-coded absolute paths
| File | Line | Path |
|---|---|---|
| `archiveE_v3/scripts/build_ds.py` | 2 | `/tmp/claude-0/data/` |
| `archiveE_v3/scripts/chain2.sh` | 1 | `/home/claude/work2` |
| `archiveE_v3/scripts/chain3.sh` | 1 | `/home/claude/work2` |
| `archiveE_v3/scripts/chain4.sh` | 1 | `/home/claude/work2` |
| `archiveK/scripts/auc_E.py` | 2 | `/home/claude/work/scripts` |
| `archiveK/scripts/auc_E.py` | 2 | `/home/claude/work2` |
| `archiveK/scripts/auc_E.py` | 2 | `/home/claude/work3` |
| `archiveK/scripts/auc_E.py` | 9 | `/home/claude/work3/res/E_auc_{which}.json` |
| `archiveK/scripts/auc_E.py` | 28 | `/home/claude/work3/res/Ep_{which}_{p}.npy` |
| `archiveK/scripts/auc_figs.py` | 2 | `/home/claude/work3` |
| `archiveK/scripts/auc_figs.py` | 29 | `/home/claude/work2` |
| `archiveK/scripts/auc_figs.py` | 32 | `/home/claude/work3` |
| `archiveK/scripts/auc_figs.py` | 35 | `/home/claude/work2/res/v2p_rf_shot_{p}_RF.npy` |
| `archiveK/scripts/kag_feat.py` | 2 | `/home/claude/work2` |
| `archiveK/scripts/kag_feat.py` | 5 | `/home/claude/work/repro_package/data/class_mapping.json` |
| `archiveK/scripts/kag_feat.py` | 22 | `/home/claude/work/raw/z*/*/*/*.wav` |
| `archiveK/scripts/kag_figs.py` | 3 | `/home/claude/work2/res/v2_rf.json` |
| `archiveK/scripts/kag_mel.py` | 2 | `/home/claude/work2` |
| `archiveK/scripts/kag_run.py` | 2 | `/home/claude/work/scripts` |
| `archiveK/scripts/kag_run.py` | 2 | `/home/claude/work2` |
| `archiveK/scripts/kag_run.py` | 18 | `/home/claude/work2/res/dataset_full.csv` |
| `archiveK/scripts/kag_run.py` | 18 | `/home/claude/work2/res/shot_features.csv` |
| `archiveK/scripts/kag_run.py` | 21 | `/home/claude/work2/res/mel_shot.npy` |
| `archiveK/scripts/kag_run2.py` | 2 | `/home/claude/work/scripts` |
| `archiveK/scripts/kag_run2.py` | 2 | `/home/claude/work2` |
| `archiveK/scripts/kag_run2.py` | 19 | `/home/claude/work2/res/dataset_full.csv` |
| `archiveK/scripts/kag_run2.py` | 19 | `/home/claude/work2/res/shot_features.csv` |
| `archiveK/scripts/kag_run2.py` | 22 | `/home/claude/work2/res/mel_shot.npy` |
| `archiveK/scripts/neardup.py` | 2 | `/home/claude/work2` |
## 2. Expected input names versus files in this package
The scripts read their inputs from a `res/` directory next to them. The package ships the same tables under other names and, for some, with extra columns:

| Expected by the scripts | Package file | Note |
|---|---|---|
| `res/gunshot_features_dataset.csv` | `archiveE_v3/data/gunshot_features_dataset_v2.csv` | file-level table (2,148 rows); the scripts re-derive 5-s events from `timestamp` |
| `res/shot_features.csv` | `archiveE_v3/data/shot_features_annotated.csv` | the scripts expect only the 14 features plus `filename`, `shot_idx`, `onset_s`; drop the annotation columns (`uuid`, `event_id`, `firearm_class`, ...) or the merges with the file table will create `_x` / `_y` columns |
| `res/background_features.csv` | `archiveE_v3/data/background_features_annotated.csv` | same remark |
| `res/runs.csv` | `archiveE_v3/data/runs.csv` | firing blocks |
| `res/dataset_full.csv` (with a `label` column) | `archiveE_v3/data/gunshot_features_dataset_v2.csv` | `label` = 9mm / 38cal / AR15 / 12gauge for Pistol / Revolver / Rifle / Shotgun |
| `res/kag_meta.csv` | `archiveK/data/kag_meta.csv` | 1,100 clips, includes the absolute `dirpath` of the authors' machine (informational only) |
| `res/kag_mel.npy`, `res/mel_shot.npy` | not included | regenerate from the raw audio with `kag_mel.py` and `mel_shot.py` |
| `v2p_rf_shot_*_RF.npy` | not included | regenerate with `run2.py rf` |

`verify_results.py` and `reproduce_rf_from_csv.py` do not use any of these paths: they read the package files directly.
