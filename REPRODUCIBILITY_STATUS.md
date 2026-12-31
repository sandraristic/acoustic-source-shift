# Reproducibility status — experiments only

## Saved-results validation

`verify_results.py` validates 53 saved-data/accounting/performance values from bundled CSV/JSON/prediction files. The saved console record is `VERIFICATION_SAVED_RESULTS.txt`, reporting all checks passed. This is verification against saved results, not a fresh end-to-end rerun of every model.

## Handcrafted Random Forest retraining

`reproduce_rf_from_csv.py` supports RF retraining from the packaged feature tables. A controlled, version-matched rerun using Python 3.13.5, NumPy 2.5.3, pandas 3.0.5 and scikit-learn 1.9.1 was previously reported to match all seven available RF checks (7/7; Archive K out-of-fold probabilities matched exactly and Archive E recording-level scores matched). The log of that controlled run is **not** included in this ZIP; independently rerun the script in the declared environment for local confirmation.

An earlier packaging-environment attempt with NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0 encountered mismatches and did not finish Archive E within its time limit. `PACKAGING_ENVIRONMENT.txt` records this mismatched setup; it should not be confused with the later successful, version-matched run.

## Scope and limitations

- Archive E and K derived feature tables, experimental scripts, saved result files and NumPy prediction files are included.
- Raw WAV files and some intermediate log-mel arrays are not included; full raw-audio regeneration requires downloading the source archives and adjusting legacy paths described in `PATHS.md`.
- Log-mel RF, SVM and CNN results are provided as saved outputs; this ZIP does not demonstrate full retraining of those models from raw audio.
- Figure 4 can be regenerated at 600 dpi using `archiveK/scripts/auc_figs.py`. Archive K AUC labels are rounded values as published, not freshly computed AUC scores.
- The final manuscript is distributed separately and is not contained in this experimental package.
