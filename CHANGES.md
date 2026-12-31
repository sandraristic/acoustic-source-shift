# Changes to the experiment-only reproducibility package

- Removed earlier manuscript DOCX versions, manuscript-table CSV exports, manuscript audit and reference-review utilities, obsolete manuscript-builder scripts and manuscript-specific submission instructions. The final manuscript is distributed separately.
- Preserved the Archive E / Archive K experimental datasets, saved predictions, results, model scripts, and figures.
- Fixed `archiveK/scripts/auc_figs.py`: uses package-relative paths and exports Figure 4 (`archiveK/figures/fig_auc_ladder_600dpi.png`) at 600 dpi; the original generator is retained as `auc_figs_legacy.py`.
- The Figure 4 generator uses saved balanced-accuracy results and manuscript-rounded Archive K AUC labels; it does not recompute Archive K AUC from an unavailable results JSON.
- Updated `README.md` and `REPRODUCIBILITY_STATUS.md` and regenerated `SHA256SUMS.txt` for this package. No experimental data, saved probabilities, or model result files were intentionally modified.
