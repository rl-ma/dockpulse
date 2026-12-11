#!/usr/bin/env python3
"""
Generate additional high-value MGSC 661 figures for the Final Report & Appendix:
  - fig10_dispatch_threshold_and_roi.png (Precision/Recall vs t + Net Savings by Cost Ratio)
  - fig11_ols_h2_error_audit.png (H2 Error Audit: MAE by Season & by Archetype)
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
TAB_DIR = os.path.join(ROOT, "outputs", "tables")

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def main():
    preds = pd.read_csv(os.path.join(PROC_DIR, "test_full_predictions.csv.gz"))
    y = preds["actual_high_loss"].values
    p = preds["prob_high_loss_l2"].values

    ts = np.round(np.arange(0.05, 0.85, 0.01), 2)
    precs, recs, f1s = [], [], []
    tps, fps = [], []
    for t in ts:
        fl = p >= t
        tp = int((fl & (y == 1)).sum())
        fp = int((fl & (y == 0)).sum())
        fn = int((~fl & (y == 1)).sum())
        pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
        precs.append(pr * 100)
        recs.append(rc * 100)
        f1s.append(f1 * 100)
        tps.append(tp)
        fps.append(fp)

    # Fig 10: Precision/Recall vs Threshold + Illustrative Net Savings Curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    axes[0].plot(ts, precs, lw=2.2, color="#1d4ed8", label="Precision (Truck Hit Rate %)")
    axes[0].plot(ts, recs, lw=2.2, color="#059669", label="Recall (Shortages Caught %)")
    axes[0].plot(ts, f1s, lw=1.6, ls="--", color="#d97706", label="F1 Score (%)")
    for xval, lbl, col in [(0.11, "Peak (0.11)", "#059669"), (0.54, "Crew-Eff (0.54)", "#1d4ed8")]:
        axes[0].axvline(xval, color=col, ls=":", lw=1.2)
        axes[0].text(xval + 0.015, 78 if xval < 0.3 else 68, lbl, fontsize=8, color=col, fontweight="bold")
    axes[0].set(
        title="(a) Precision–Recall Trade-Off Across Thresholds (Test Set)",
        xlabel="Probability Cutoff t", ylabel="Percentage (%)", xlim=(0.05, 0.84), ylim=(0, 90),
    )
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")

    c_truck = 12.0
    tps_arr, fps_arr = np.array(tps), np.array(fps)
    for ratio, col in [(1.5, "#64748b"), (2.0, "#2563eb"), (3.0, "#d97706"), (4.0, "#059669")]:
        c_short = c_truck * ratio
        sav = (tps_arr * (c_short - c_truck) - fps_arr * c_truck) / 1000.0
        axes[1].plot(ts, sav, lw=2.0, color=col, label=f"Ratio {ratio:.1f}x (${int(c_short)}/shortage)")
    axes[1].axhline(0, color="black", lw=0.9, ls="--")
    axes[1].set(
        title="(b) Illustrative Net Savings vs. Cutoff ($12/Truck Stop, 24 Test Days)",
        xlabel="Probability Cutoff t", ylabel="Illustrative Net Savings ($ Thousands)", xlim=(0.05, 0.84),
    )
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig10_dispatch_threshold_and_roi.png"))
    plt.close(fig)

    # Fig 11: H2 Error Audit — MAE by Season & by Station Archetype
    by_s = pd.read_csv(os.path.join(TAB_DIR, "02_error_by_season.csv"))
    by_s["season"] = pd.Categorical(by_s["season"], categories=["winter", "spring", "summer", "fall"], ordered=True)
    by_s = by_s.sort_values("season")
    by_a = pd.read_csv(os.path.join(TAB_DIR, "02_error_by_archetype.csv")).sort_values("abs_err_m0", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x1 = np.arange(len(by_s))
    axes[0].bar(x1 - 0.18, by_s["abs_err_m0"], width=0.36, color="#94a3b8", label="M0: Historical Average")
    axes[0].bar(x1 + 0.18, by_s["abs_err_m3"], width=0.36, color="#1d4ed8", label="M3: Reduced Interaction OLS")
    for i, row in enumerate(by_s.itertuples()):
        lbl = f"{row.pct_improvement:+.1f}%"
        axes[0].text(i + 0.18, row.abs_err_m3 + 0.04, lbl, ha="center", va="bottom", fontsize=8.5,
                     fontweight="bold" if row.pct_improvement > 5 else "normal",
                     color="#059669" if row.pct_improvement > 0 else "#64748b")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels([s.title() for s in by_s["season"]])
    axes[0].set(title="(a) Test MAE by Season (H2: −16.6% Winter Error Drop)", ylabel="Mean Absolute Error (Bikes / Hr)", ylim=(0, 2.15))
    axes[0].legend(frameon=False, fontsize=8.5)

    x2 = np.arange(len(by_a))
    axes[1].bar(x2 - 0.18, by_a["abs_err_m0"], width=0.36, color="#94a3b8", label="M0: Historical Average")
    axes[1].bar(x2 + 0.18, by_a["abs_err_m3"], width=0.36, color="#0f766e", label="M3: Reduced Interaction OLS")
    for i, row in enumerate(by_a.itertuples()):
        axes[1].text(i + 0.18, row.abs_err_m3 + 0.04, f"{row.pct_improvement:+.1f}%", ha="center", va="bottom", fontsize=8.5, color="#059669", fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([a.replace("_", "\n") for a in by_a["archetype"]], fontsize=8.5)
    axes[1].set(title="(b) Test MAE by Station Archetype (All 4 Improved)", ylabel="Mean Absolute Error (Bikes / Hr)", ylim=(0, 2.25))
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig11_ols_h2_error_audit.png"))
    plt.close(fig)

    print("Generated fig10 and fig11 successfully!", flush=True)


if __name__ == "__main__":
    main()
