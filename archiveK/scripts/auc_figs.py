"""Regenerate manuscript Figure 4 (balanced accuracy and AUC) at 600 dpi.

Balanced accuracy is loaded from original archiveK/results/*.json.
The package's kag_RF.json does NOT include AUC. The 2-decimal AUC values
below are transcribed from the manuscript (Tables 6, 8 and 10) and checked
against the original fig_auc_ladder.png. Thus displayed AUC precision is
limited to 2 decimals; this does NOT recompute AUC or change any model.

Usage from package root:
    python3 archiveK/scripts/auc_figs_fixed.py
Dependencies: numpy, matplotlib.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "figures" / "fig_auc_ladder_600dpi.png"

# Source: original manuscript Tables 8 and 10 (macro OvR AUC, handcrafted RF).
# The JSON of Archive E holds its own AUC; Archive K JSON holds BAcc only.
K_AUC_FROM_MANUSCRIPT = {
    "K random": 0.93,   # Table 8: four classes
    "K LOMO": 0.74,     # Table 8: four classes
    "K LOCO": 0.40,     # Table 8: four classes
    "K→E": 0.55,        # Table 10: Archive K -> Archive E
    "E→K": 0.64,        # Table 10: Archive E -> Archive K
    "LOSO": 0.55,       # Table 10: pooled LOSO
}

def load_json(name):
    path = RESULTS / name
    with path.open(encoding="utf-8") as f:
        return json.load(f)

def main():
    e = load_json("E_auc_RF.json")
    k = load_json("kag_RF.json")
    data = [
        ("E random", e["random"]["bacc"], e["random"]["auc"]),
        ("E event", e["ev5"]["bacc"], e["ev5"]["auc"]),
        ("E device", e["dev_purged"]["bacc"], e["dev_purged"]["auc"]),
        ("E block", e["block"]["bacc"], e["block"]["auc"]),
        ("K random", k["random"]["k4"]["bacc"], K_AUC_FROM_MANUSCRIPT["K random"]),
        ("K LOMO", k["lomo"]["k4"]["bacc"], K_AUC_FROM_MANUSCRIPT["K LOMO"]),
        ("K LOCO", k["loco"]["k4"]["bacc"], K_AUC_FROM_MANUSCRIPT["K LOCO"]),
        ("K→E", k["k2b"]["b4"]["bacc"], K_AUC_FROM_MANUSCRIPT["K→E"]),
        ("E→K", k["b2k"]["k4"]["bacc"], K_AUC_FROM_MANUSCRIPT["E→K"]),
        ("LOSO", k["loso"]["pooled"]["bacc"], K_AUC_FROM_MANUSCRIPT["LOSO"]),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    labels = [row[0] for row in data]
    x = np.arange(len(data))
    colors = ["#2b6cb0"] * 4 + ["#c05621"] * 3 + ["#4a5568"] * 3
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharex=True)
    panels = [
        (axes[0], [100 * row[1] for row in data], "Balanced accuracy (%)", 100, 25, "{:.0f}", 1.5),
        (axes[1], [row[2] for row in data], "Macro one-vs-rest AUC", 1, 0.5, "{:.2f}", .015),
    ]
    for ax, values, ylabel, upper, chance, fmt, offset in panels:
        ax.bar(x, values, color=colors, width=.7)
        ax.axhline(chance, color="black", ls="--", lw=.8)
        ax.set_ylim(0, upper)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        for i, value in enumerate(values):
            ax.text(i, value + offset, fmt.format(value), ha="center", fontsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUTPUT}")
    print("Note: Archive K AUC labels are rounded manuscript values (two decimals).")

if __name__ == "__main__":
    main()
