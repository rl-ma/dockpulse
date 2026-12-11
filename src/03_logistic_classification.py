#!/usr/bin/env python3
"""
Step 3: MLE Logistic Regression (statsmodels GLM), Odds Ratios, Normalized Sensitivity Weights,
        ROC/AUC, Validation-Tuned Dispatch Thresholds & Unit-Economics Sensitivity + RF Benchmark.
MGSC 661 Group 12 — DockPulse
"""

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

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

TARGET = "target_next_net_loss"


def eval_threshold(y_true, probs, t):
    pred = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / (tp + tn + fp + fn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    spec = tn / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "threshold": round(t, 2),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "flags": int(tp + fp),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall_TPR": round(rec, 4),
        "FNR": round(fnr, 4),
        "FPR": round(fpr, 4),
        "specificity": round(spec, 4),
        "F1": round(f1, 4),
    }


def main():
    print("Loading enriched splits...", flush=True)
    train = pd.read_csv(os.path.join(PROC_DIR, "station_hour_train_enriched.csv.gz"), parse_dates=["hour", "target_hour"])
    val = pd.read_csv(os.path.join(PROC_DIR, "station_hour_val_enriched.csv.gz"), parse_dates=["hour", "target_hour"])
    test = pd.read_csv(os.path.join(PROC_DIR, "station_hour_test_enriched.csv.gz"), parse_dates=["hour", "target_hour"])

    # Freeze 90th-percentile high-loss cutoff strictly on training data
    cutoff_bikes = float(train[TARGET].quantile(0.90))
    print(f"Frozen training 90th-percentile cutoff: >= {cutoff_bikes:.1f} bikes/hr", flush=True)
    for df in (train, val, test):
        df["high_loss"] = (df[TARGET] >= cutoff_bikes).astype(int)

    print(
        f"High-loss base rates — Train: {train['high_loss'].mean():.2%}, "
        f"Val: {val['high_loss'].mean():.2%}, Test: {test['high_loss'].mean():.2%}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 1. Fit Unweighted MLE Logistic Regressions via statsmodels GLM (Module 3)
    # -----------------------------------------------------------------------
    print("Fitting MLE Logistic Regression models (L1 Baseline vs L2 Full Context)...", flush=True)
    formula_l1 = "high_loss ~ baseline_hist_avg"
    formula_l2 = (
        "high_loss ~ baseline_hist_avg + net_lag0 + net_lag1 + net_lag2 + net_lag3 "
        "+ net_lag_1w + dep_lag_1w + departures + casual_share + ebike_share "
        "+ temp_c + temp_c_sq + is_raining + wind_kmh + is_day + is_holiday + is_weekend "
        "+ capacity + dist_downtown_km + nearby_stations_500m "
        "+ dist_nearest_metro_km + near_metro_300m + elevation_m "
        "+ is_morning_rush + is_evening_rush "
        "+ elevation_m:is_morning_rush + near_metro_300m:is_morning_rush "
        "+ C(season, Treatment(reference='winter')) "
        "+ C(archetype, Treatment(reference='Balanced_Core'))"
    )

    t0 = time.perf_counter()
    l1 = smf.glm(formula_l1, data=train, family=sm.families.Binomial()).fit()
    l2 = smf.glm(formula_l2, data=train, family=sm.families.Binomial()).fit()
    t_l2 = time.perf_counter() - t0

    # Likelihood Ratio Test (L1 vs L2 — mirrors Assignment 2!)
    lr_stat = float(l1.deviance - l2.deviance)
    lr_df = int(l2.df_model - l1.df_model)
    lr_p = float(chi2.sf(lr_stat, lr_df))
    print(f"Likelihood Ratio Test (L2 vs L1): LR={lr_stat:.1f}, df={lr_df}, p={lr_p:.2e}", flush=True)

    # Export full MLE table with Odds Ratios and 95% OR Confidence Intervals
    ci = l2.conf_int()
    mle_df = pd.DataFrame({
        "term": l2.params.index,
        "coef_log_odds": l2.params.values,
        "std_err": l2.bse.values,
        "z_stat": l2.tvalues.values,
        "p_value": l2.pvalues.values,
        "odds_ratio": np.exp(l2.params.values),
        "or_ci_low": np.exp(ci[0].values),
        "or_ci_high": np.exp(ci[1].values),
        "pct_odds_change": (np.exp(l2.params.values) - 1.0) * 100.0,
    })
    mle_df.round(4).to_csv(os.path.join(TAB_DIR, "03_logit_mle_table.csv"), index=False)

    # -----------------------------------------------------------------------
    # 2. Normalized Sensitivity Weights w_j = |beta_j| / sum(|beta_k|) (Module 3 §6)
    #    Fit on standardized continuous/binary drivers for direct comparability
    # -----------------------------------------------------------------------
    driver_cols = [
        "baseline_hist_avg", "net_lag0", "net_lag_1w", "departures",
        "temp_c", "is_raining", "is_weekend", "is_day",
        "elevation_m", "near_metro_300m", "dist_downtown_km", "capacity",
    ]
    X_std = train[driver_cols].copy()
    for c in driver_cols:
        X_std[c] = (X_std[c] - X_std[c].mean()) / X_std[c].std()
    X_std = sm.add_constant(X_std)
    l_std = sm.GLM(train["high_loss"], X_std, family=sm.families.Binomial()).fit()
    b_std = l_std.params.drop("const")
    w_df = pd.DataFrame({
        "driver": b_std.index,
        "std_coef": b_std.values,
        "abs_std_coef": np.abs(b_std.values),
        "norm_weight_pct": (np.abs(b_std.values) / np.abs(b_std.values).sum() * 100.0),
    }).sort_values("norm_weight_pct", ascending=False)
    w_df.round(3).to_csv(os.path.join(TAB_DIR, "03_logit_sensitivity_weights.csv"), index=False)
    print("\n=== Top Normalized Shortage Drivers (w_j) ===", flush=True)
    print(w_df.head(8).round(2).to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # 3. Controlled Random Forest Classifier Benchmark (Appendix A6)
    # -----------------------------------------------------------------------
    print("Fitting controlled Random Forest classifier benchmark...", flush=True)
    rf_num = [
        "baseline_hist_avg", "departures", "net_lag0", "net_lag1", "net_lag2", "net_lag3",
        "net_lag_1w", "dep_lag_1w", "casual_share", "ebike_share", "is_holiday", "is_weekend",
        "capacity", "dist_downtown_km", "nearby_stations_500m", "dist_nearest_metro_km",
        "near_metro_300m", "elevation_m", "temp_c", "precip_mm", "wind_kmh", "is_day", "is_raining",
        "hour_of_day", "day_of_week",
    ]
    X_tr_rf = pd.get_dummies(train[rf_num + ["season", "archetype"]], drop_first=True)
    X_va_rf = pd.get_dummies(val[rf_num + ["season", "archetype"]], drop_first=True).reindex(columns=X_tr_rf.columns, fill_value=0)
    X_te_rf = pd.get_dummies(test[rf_num + ["season", "archetype"]], drop_first=True).reindex(columns=X_tr_rf.columns, fill_value=0)

    t0 = time.perf_counter()
    rf_clf = RandomForestClassifier(
        n_estimators=100, max_depth=14, min_samples_leaf=10,
        n_jobs=-1, random_state=42,
    )
    rf_clf.fit(X_tr_rf, train["high_loss"])
    t_rf = time.perf_counter() - t0

    p_val_l1 = l1.predict(val).values
    p_val_l2 = l2.predict(val).values
    p_val_rf = rf_clf.predict_proba(X_va_rf)[:, 1]

    p_te_l1 = l1.predict(test).values
    p_te_l2 = l2.predict(test).values
    p_te_rf = rf_clf.predict_proba(X_te_rf)[:, 1]

    auc_rows = [
        {"model": "L1: Baseline-Only Logit (MLE)", "val_AUC": round(roc_auc_score(val["high_loss"], p_val_l1), 4), "test_AUC": round(roc_auc_score(test["high_loss"], p_te_l1), 4), "fit_sec": 0.1},
        {"model": "L2: Full Context + Spatial Logit (MLE)", "val_AUC": round(roc_auc_score(val["high_loss"], p_val_l2), 4), "test_AUC": round(roc_auc_score(test["high_loss"], p_te_l2), 4), "fit_sec": round(t_l2, 2)},
        {"model": "RF Classifier Benchmark (Excluded)", "val_AUC": round(roc_auc_score(val["high_loss"], p_val_rf), 4), "test_AUC": round(roc_auc_score(test["high_loss"], p_te_rf), 4), "fit_sec": round(t_rf, 2)},
    ]
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(os.path.join(TAB_DIR, "03_logit_auc_summary.csv"), index=False)
    print("\n=== Classification ROC-AUC Summary ===", flush=True)
    print(auc_df.to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # 4. Validation-Tuned Dispatch Thresholds & Illustrative Unit Economics
    # -----------------------------------------------------------------------
    grid_t = np.round(np.arange(0.05, 0.85, 0.01), 2)
    val_grid = pd.DataFrame([eval_threshold(val["high_loss"].values, p_val_l2, t) for t in grid_t])

    # Mode A: Default t = 0.50
    t_default = 0.50
    # Mode B: Crew-Efficiency (Val Precision >= 0.50, max Recall)
    cand_prec = val_grid[val_grid["precision"] >= 0.50]
    t_eff = float(cand_prec.sort_values(["recall_TPR", "precision"], ascending=False).iloc[0]["threshold"]) if len(cand_prec) else 0.50
    # Mode C: Peak-Protection (Val Recall >= 0.60, max Precision)
    cand_rec = val_grid[val_grid["recall_TPR"] >= 0.60]
    t_peak = float(cand_rec.sort_values(["precision", "recall_TPR"], ascending=False).iloc[0]["threshold"]) if len(cand_rec) else 0.20

    # Evaluate frozen thresholds on TEST set
    modes = [
        ("Peak-Protection (Val Recall >= 60%)", t_peak),
        ("Crew-Efficiency (Val Precision >= 50%)", t_eff),
        ("Default Classifier Cutoff (t = 0.50)", t_default),
    ]
    mode_rows = []
    for label, t in modes:
        m_te = eval_threshold(test["high_loss"].values, p_te_l2, t)
        m_te["policy"] = label
        mode_rows.append(m_te)
    # Also RF at its val-tuned Precision >= 50% cutoff for Appendix A6
    rf_val_grid = pd.DataFrame([eval_threshold(val["high_loss"].values, p_val_rf, t) for t in grid_t])
    cand_rf = rf_val_grid[rf_val_grid["precision"] >= 0.50]
    t_rf_eff = float(cand_rf.sort_values(["recall_TPR", "precision"], ascending=False).iloc[0]["threshold"]) if len(cand_rf) else 0.50
    rf_te = eval_threshold(test["high_loss"].values, p_te_rf, t_rf_eff)
    rf_te["policy"] = "RF Benchmark (Val Precision >= 50%)"
    mode_rows.append(rf_te)

    modes_df = pd.DataFrame(mode_rows)[
        ["policy", "threshold", "flags", "TP", "FP", "FN", "TN", "accuracy", "precision", "recall_TPR", "FNR", "FPR", "specificity", "F1"]
    ]
    modes_df.to_csv(os.path.join(TAB_DIR, "03_dispatch_threshold_modes.csv"), index=False)
    print("\n=== Frozen Test Dispatch Modes ===", flush=True)
    print(modes_df[["policy", "threshold", "precision", "recall_TPR", "F1", "flags"]].to_string(index=False), flush=True)

    # Illustrative Unit Economics Sensitivity Table (clearly labeled as assumptions)
    # Cost of wasted truck dispatch (FP) = c_fp ($12 illustrative)
    # Value of prevented shortage (TP) vs missed shortage (FN) = c_fn (cost ratio R = c_fn / c_fp in {1.5, 2.0, 3.0, 4.0})
    # Net operational savings vs "do nothing" (all actual positives are FN) = TP * c_fn - (TP + FP) * c_fp_dispatch?
    # Clean standard decision-theory formulation:
    #   Cost(No Dispatch) = (TP + FN) * C_shortage
    #   Cost(Policy)      = (TP + FP) * C_truck + FN * C_shortage
    #   Net Savings       = TP * (C_shortage - C_truck) - FP * C_truck
    # Optimal Bayes threshold = C_truck / C_shortage = 1 / R !
    c_truck = 12.0  # Illustrative $12 marginal rebalancing stop cost
    sens_rows = []
    for ratio in [1.5, 2.0, 3.0, 4.0]:
        c_short = c_truck * ratio
        # Choose threshold on VAL maximizing net savings
        best_t, best_val_sav = 0.50, -1e18
        for row in val_grid.itertuples():
            sav = row.TP * (c_short - c_truck) - row.FP * c_truck
            if sav > best_val_sav:
                best_val_sav = sav
                best_t = row.threshold
        te_res = eval_threshold(test["high_loss"].values, p_te_l2, best_t)
        te_sav = te_res["TP"] * (c_short - c_truck) - te_res["FP"] * c_truck
        te_no_model = (te_res["TP"] + te_res["FN"]) * c_short
        sens_rows.append({
            "cost_ratio_Cshort_to_Ctruck": ratio,
            "illustrative_Ctruck_usd": c_truck,
            "illustrative_Cshortage_usd": c_short,
            "bayes_theoretical_t": round(1.0 / ratio, 2),
            "val_optimal_t": best_t,
            "test_precision": te_res["precision"],
            "test_recall": te_res["recall_TPR"],
            "test_dispatches": te_res["flags"],
            "test_net_savings_usd": round(te_sav, 0),
            "pct_shortage_cost_saved": round(te_sav / te_no_model * 100, 1),
        })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(TAB_DIR, "03_unit_economics_sensitivity.csv"), index=False)
    print("\n=== Illustrative Unit Economics Sensitivity (Test: 24 days) ===", flush=True)
    print(sens_df.to_string(index=False), flush=True)

    # Attach L2 predicted probabilities to test predictions file for Step 5 dashboard
    test_ols = pd.read_csv(os.path.join(PROC_DIR, "test_ols_predictions.csv.gz"), parse_dates=["target_hour"])
    test_ols["prob_high_loss_l2"] = p_te_l2
    test_ols["actual_high_loss"] = test["high_loss"].values
    test_ols.to_csv(os.path.join(PROC_DIR, "test_full_predictions.csv.gz"), index=False)

    # -----------------------------------------------------------------------
    # 5. Figure 6: ROC Curve + Threshold Trade-off & Normalized Driver Weights
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for nm, pr, col, ls in [
        ("L1: Baseline-Only Logit", p_te_l1, "#64748b", "--"),
        ("L2: Full Context + Spatial Logit", p_te_l2, "#1d4ed8", "-"),
        ("RF Benchmark (Excluded)", p_te_rf, "#d97706", ":"),
    ]:
        fpr, tpr, _ = roc_curve(test["high_loss"], pr)
        auc_v = roc_auc_score(test["high_loss"], pr)
        axes[0].plot(fpr, tpr, color=col, ls=ls, lw=2.0, label=f"{nm} (AUC = {auc_v:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", ls="-.", lw=1.0, label="Random Guess (AUC = 0.500)")
    axes[0].set(
        title="(a) Out-of-Sample ROC Curves (Test Set)",
        xlabel="False Positive Rate (FPR)", ylabel="True Positive Rate (Recall / TPR)",
    )
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

    top_w = w_df.head(8).iloc[::-1]
    bar_cols = ["#c0392b" if v > 0 else "#2563eb" for v in top_w["std_coef"]]
    axes[1].barh(top_w["driver"], top_w["norm_weight_pct"], color=bar_cols, alpha=0.85)
    axes[1].set(
        title="(b) Normalized Driver Sensitivity Weights $w_j$ (Red = +, Blue = −)",
        xlabel="Relative Sensitivity Weight (%)",
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig06_logit_roc_and_weights.png"))
    plt.close(fig)

    print("Step 3 completed successfully!", flush=True)


if __name__ == "__main__":
    main()
