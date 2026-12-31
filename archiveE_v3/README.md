> **Note (current package v4).** This folder is the earlier package for the edge-collected archive. The current manuscript, "Acoustic Firearm-Type Classification under Source Shift: A Two-Archive Study", calls this archive *Archive E* (it is source `B` in the code and JSON keys of `../archiveK`). The text below describes the earlier manuscript and is otherwise unchanged. See `../README.md` for the quick check and `../PATHS.md` for file names.

# Reproducibility package v3: hold-out protocol study on the edge-collected gunshot archive

Companion to the manuscript "Evaluating Acoustic Gunshot-Type Classification Under Device, Microphone and Session Shift" (revised version).

## Source data (not included, 1.5 GB)
Kabealo & Wyatt, Gunshot/Gunfire Audio Dataset V1.0.1, Zenodo doi:10.5281/zenodo.7004819: `edge-collected-gunshot-audio.zip` (2,148 WAV files) and its metadata `gunshot-audio-all-metadata.csv`. Check the Zenodo licence before redistributing derived tables. Set `DATA_ROOT` to the folder holding both (unzipped).

## What changed in v2 (response to the reviewer report)
1. Grouping by shot event (recordings < 5 s apart, i.e. the same gunshot on several devices); device and microphone hold-outs are purged of the test device's events (`protocols2.py`).
2. Direct shortcut controls: time-only model, pre-shot background-only model, audio-to-condition identification (`run2.py bg`, `diag2.py`).
3. Per-shot features in a window [-50, +500] ms around annotated onsets, per-file peak normalization (`ext_shot.py`); whole-clip features kept for comparison.
4. Metrics at recording level (mean probability over a recording's observations), bootstrap over events; one-file-per-clip control.
5. P6 (sessions) and P7 (blocks) are descriptive; per-fold block results in `results/v2_blockdiag.json`.
6. Claims revised; title changed.
7. Baselines: log-mel RF/SVM, small NumPy CNN (`run3.py`, `npcnn.py`), stacking with and without class weights (`run2.py stack`).

## Contents
- `data/gunshot_features_dataset_v2.csv`: file level (2,148 rows), whole-clip features, event_id (5 s) plus 2 s and 30 s versions, firing_block, metadata.
- `data/shot_features_annotated.csv` (6,202 shot windows), `data/background_features_annotated.csv` (2,049 pre-shot segments), `data/runs.csv` (block assignment), `data/gunshot_edge_dataset_features_v2.xlsx` (all tables plus results).
- `scripts/`: extraction (`extract_kabealo_features.py`, `feature_extraction.py`, `ext_shot.py`, `mel_shot.py`), v1 analyses (`protocols.py`, `probes.py`, `runs.py`, `final_an.py`), v2 analyses (`protocols2.py`, `run2.py`, `run3.py`, `diag2.py`, `final2.py`), figures and xlsx (`figs*.py`, `make_xlsx2.py`), `chain*.sh` (run order).
- `results/`: JSON results of v1 and v2 runs (per-observation probability arrays are not included).
- `figures/`.

## Run order (outline)
```
python3 extract_kabealo_features.py <root>/edge-collected-gunshot-audio res/features_raw.csv
python3 build_ds.py; python3 runs.py          # file table, firing blocks
python3 ext_shot.py; python3 mel_shot.py      # per-shot, background and log-mel tables
python3 run2.py rf; python3 run2.py bg; python3 run2.py stack
python3 run3.py MelRF uuid,ev5,dev_purged,mic_purged,block,s1to2,s2to1   # same for MelSVM; EP=8 python3 run3.py CNN ...
python3 blockdiag.py; python3 diag2.py; python3 final2.py; python3 figs2.py; python3 make_xlsx2.py
```
Scripts expect a `res/` directory next to them. Environment: Python 3.13, scikit-learn 1.9, NumPy 2.5, pandas 3.0, SciPy, openpyxl, matplotlib. Seeds fixed; full runs take several hours on 2 cores (stacking and the CNN dominate).

## Notes
- Use `event_id`, not `uuid`, as the group in cross-validation.
- `signal_duration` equals clip length in whole-clip data and is excluded; the per-shot tables omit it.
- `firing_block` and `event_id` are derived by us (label-dependent for blocks).
- The two small metadata CSVs supplied separately with the upload were templates and were not used.
- Audio files are not redistributed.

## v3 addition
CNN runs for leave-one-device-out (P4) and three seeds for P3 to P5: `chain4.sh` (`EP=8 SEED=s python3 run3.py CNN dev_purged,mic_purged,ev5`); results in `results/v2_CNN.json` (seed 0), `v2_CNN_s1.json`, `v2_CNN_s2.json`. P6 and P7 CNN results are seed 0 only. A P4 CNN run takes about 50 min on 2 cores.
