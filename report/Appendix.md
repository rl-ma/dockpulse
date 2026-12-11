# Appendix — DockPulse (MGSC 661 Group 12)

*Companion Technical Appendix to `Final_Report.md` ($\le 6$ pages). Every reported statistic traces directly to `outputs/tables/`.*

---

## A1. Data Cleaning Audit, Splits & Built-Environment EDA

| Cleaning Step | Rows | Share of Raw (%) |
| --- | ---: | ---: |
| Raw Capital Bikeshare trips (Jan, May, Aug, Oct 2026) | 2,176,592 | 100.00% |
| Excluded: Missing start or end station (99.8% dockless e-bikes) | 529,525 | 24.33% |
| Excluded: Zero or negative trip duration | 0 | 0.00% |
| Excluded: Duration $> 24$ hours (unreturned / clock errors) | 1,276 | 0.06% |
| Excluded: Started outside the 4 target calendar months | 275 | 0.01% |
| **Final cleaned docked trips** | **1,646,866** | **75.66%** |

**Chronological Panel Splits (Top-100 Training-Day Stations = 46.0% of System Volume):**
- **Train (Days 8–21/mo):** `134,400` rows (`1,344` hours), mean `−0.0008`, SD `2.6321`, 90th percentile = `3.0` bikes/hr, `34.64%` exact zeros.
- **Validation (Days 22–25/mo):** `38,400` rows (`384` hours), mean `−0.0026`, SD `2.4413`, `38.29%` zeros.
- **Test (Days 26–end/mo):** `57,600` rows (`576` hours), mean `−0.0032`, SD `2.5375`, `42.74%` zeros.

![Elevation and Metro Proximity EDA](../outputs/figures/fig02_eda_elevation_and_metro.png)
*Figure A1: (a) Downhill asymmetry—higher-elevation stations lose significantly more bikes during 7–9am weekday rush hours; (b) Rush-hour absolute imbalance intensity by WMATA Metrorail proximity ($\le 300$m).*

![Weather and Seasonality EDA](../outputs/figures/fig03_eda_weather_and_season.png)
*Figure A2: (a) Non-linear temperature curve and rain suppression across top-100 stations; (b) Winter daily volume is ~40% of peak summer/fall demand.*

---

## A2. Reproducible Code & End-to-End Analytical Workflow

```mermaid
flowchart LR
    S1["01_data_prep_and_eda.py<br/>6 Data Sources → Clean Panel<br/>+ Oct 744h Continuous TS"] --> S2["02_unsupervised_and_ols.py<br/>k-Means (k=4) + M0/M1/M2/M3<br/>+ 4-Assumption Suite + RF"]
    S2 --> S3["03_logistic_classification.py<br/>MLE GLM, ORs, ROC/AUC,<br/>Unit-Cost Sensitivity + RF"]
    S1 --> S4["04_time_series_arimax.R<br/>Decomp, ACF/PACF, ETS,<br/>SARIMA, ARIMAX vs lm()"]
    S3 --> S5["05_build_dispatch_demo.py<br/>Interactive HTML Console"]
    S4 --> S5
```

All scripts run deterministically from the repository root (`README.md`) and are mirrored in the executable master notebook `notebooks/MGSC661_Group12_Master.ipynb`.

---

## A3. Multiple OLS (M3) HC3 Coefficient Summary & 4-Assumption Diagnostics

| Key Term (M3 Reduced Interaction OLS; $n=134{,}400$, $R^2=0.3766$) | Coef ($\hat{\beta}$) | OLS SE | HC3 Robust SE | $t_{\text{HC3}}$ | $p_{\text{HC3}}$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline_hist_avg` (Winter reference) | 0.8051 | 0.0082 | 0.0122 | 66.01 | <0.0001 |
| `baseline_hist_avg × Fall` | 0.3299 | 0.0151 | 0.0245 | 13.47 | <0.0001 |
| `baseline_hist_avg × Summer` | 0.2323 | 0.0205 | 0.0325 | 7.14 | <0.0001 |
| `baseline_hist_avg × Spring` | 0.1928 | 0.0170 | 0.0263 | 7.32 | <0.0001 |
| `baseline_hist_avg × is_raining` | −0.1706 | 0.0118 | 0.0183 | −9.33 | <0.0001 |
| `baseline_hist_avg × is_holiday` | −0.3647 | 0.0224 | 0.0320 | −11.40 | <0.0001 |
| `baseline_hist_avg × temp_c` | 0.0045 | 0.0007 | 0.0012 | 3.79 | 0.0001 |
| `net_lag0` / `net_lag1` / `net_lag2` / `net_lag3` | −0.096 / −0.055 / −0.032 / −0.019 | — | 0.003–0.004 | −23.8 to −7.5 | <0.0001 |
| `departures` / `dep_lag_1w` | +0.0234 / −0.0222 | 0.0029 | 0.0043 | +5.38 / −5.12 | <0.0001 |
| `elevation_m` (meters) | +0.0008 | 0.0004 | 0.0004 | 2.16 | 0.0310 |
| `ebike_share` (0 to 1) | +0.0366 | 0.0160 | 0.0152 | 2.41 | 0.0158 |
| `near_metro_300m × is_morning_rush` | −0.1698 | 0.0483 | 0.0571 | −2.97 | 0.0029 |

*Nested $F$-test (M3 vs. M2, 10 dropped terms): $F = 0.881, p = 0.5498$. Full 120-row table in `outputs/tables/02_ols_m3_hc3_coefs_full.csv`.*

![OLS 4-Assumption Diagnostics](../outputs/figures/fig05_ols_diagnostics.png)
*Figure A3: M3 OLS diagnostic suite — (a) Residuals vs. Fitted showing funnel variance (remedied via HC3 robust SEs); (b) Normal Q–Q plot ($W = 0.949$); (c) Top-500 Cook's Distances (zero observations exceed $D > 1$; max = `0.016`).*

![H2 Error Audit by Season and Archetype](../outputs/figures/fig11_ols_h2_error_audit.png)
*Figure A4: Hypothesis 2 error audit — M3 Interaction OLS cuts Winter MAE by 16.6% and outperforms the Historical Average across all four station archetypes.*

---

## A4. Classification Dispatch Policies & Confusion Matrix Summary

| Frozen Dispatch Policy (Test Set, $n=57{,}600$; 5,755 true shortages) | Cutoff $t$ | Flags | TP | FP | FN | TN | Accuracy | Precision | Recall (TPR) | FPR | F1 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **Peak-Protection (L2 MLE, Val Recall $\ge 60\%$)** | 0.11 | 15,130 | 3,852 | 11,278 | 1,903 | 40,567 | 77.1% | 25.5% | **66.9%** | 21.8% | **0.369** |
| **Default Cutoff (L2 MLE, $t = 0.50$)** | 0.50 | 2,581 | 1,312 | 1,269 | 4,443 | 50,576 | 90.1% | 50.8% | 22.8% | 2.4% | 0.315 |
| **Crew-Efficiency (L2 MLE, Val Prec $\ge 50\%$)** | 0.54 | 2,280 | 1,200 | 1,080 | 4,555 | 50,765 | **90.2%** | **52.6%** | 20.8% | **2.1%** | 0.299 |
| *RF Benchmark (Excluded, Val Prec $\ge 50\%$)* | *0.45* | *2,503* | *1,358* | *1,145* | *4,397* | *50,700* | *90.4%* | *54.3%* | *23.6%* | *2.2%* | *0.329* |

![Dispatch Threshold Trade-off and Unit-Economics ROI](../outputs/figures/fig10_dispatch_threshold_and_roi.png)
*Figure A5: (a) Precision–Recall trade-off across probability cutoffs $t$ (Lecture 8); (b) Illustrative net savings curve across shortage-to-truck cost ratios ($1.5\times$–$4.0\times$), highlighting the break-even floor near $1.6\times$.*

---

## A5. R Time Series Decomposition, ACF/PACF & ARIMAX Residual Diagnostics

| Training Series ($n=576$\,h; 95\% bound $\pm 0.082$) | $r_1$ | $r_{12}$ | $r_{24}$ | $r_{48}$ | $r_{168}$ | PACF L1 | PACF L2 | PACF L3 | PACF L24 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A: System Departures** | +0.839 | −0.420 | +0.791 | +0.644 | +0.639 | +0.839 | −0.433 | +0.064 | +0.082 |
| **Track B: `11th & Kenyon` Net Loss** | +0.367 | −0.300 | +0.387 | +0.289 | +0.296 | +0.367 | +0.026 | +0.059 | +0.177 |

![Classical Additive Decomposition](../outputs/figures/fig07a_ts_decomposition.png)
*Figure A4: Classical additive decomposition (`decompose(..., "additive")`) of October 2026 hourly system departures (`freq = 24`).*

![ACF and PACF](../outputs/figures/fig07b_ts_acf_pacf.png)
*Figure A5: 2×2 ACF & PACF panel — (a–b) Track A System Departures confirming 24h/168h seasonality and an AR(2) PACF cutoff; (c–d) Track B `11th & Kenyon` Net Loss confirming 12h morning-vs.-evening reversal and lag-1/lag-24 PACF spikes.*

![ARIMAX Residual Check](../outputs/figures/fig09_arimax_residuals.png)
*Figure A8: `checkresiduals(fit_dlr)` output for Track A Dynamic Linear Regression (`ARIMA(2,0,4)` errors), reducing Ljung–Box $Q^*$ tenfold compared to standard `lm()` ($1{,}032.4 \rightarrow 100.6$).*

![Track B ARIMAX White-Noise Residual Check](../outputs/figures/fig12_trackb_arimax_residuals.png)
*Figure A9: `checkresiduals(r_dlr_fit)` for Track B (`11th & Kenyon St NW` Net Loss, `ARIMA(0,0,1)` errors) — the ONLY model passing the Ljung–Box white-noise test ($Q^* = 33.16, p = 0.101$ at 24 lags; $Q^* = 58.18, p = 0.127$ across 48 lags).*

---

## A6. Controlled Random Forest Exclusion Benchmark & Teamwork Log

### Why Random Forest Is Excluded (Lecture 1, Figure 2.7: Flexibility vs. Interpretability)

| Dimension | Course-Aligned Stack (M3 OLS + L2 MLE Logit) | Controlled RF Benchmark (Excluded) | Startup Decision Verdict |
| --- | --- | --- | --- |
| **Test RMSE / MASE (Regression)** | `2.3482` / `0.6677` | `2.3375` / `0.6524` | Only `0.011` bikes/hr RMSE difference (**0.45%**). |
| **Rush-Hour Precision@10** | **`31.83%`** | `31.51%` | **M3 OLS beats Random Forest** on the primary operational ranking metric! |
| **Test ROC-AUC (Classification)** | `0.8073` | `0.8285` | Marginal `+0.021` AUC lift does not outweigh opacity. |
| **Statistical Inference & Auditability** | Exact HC3 SEs, $p$-values, 95% OR CIs, Ljung–Box tests | None (black-box tree splits) | Transit agencies & city partners require auditable drivers (rain, Metro, elevation). |
| **Training Speed** | `4.86s` (OLS) / `0.78s` (Logit) | `8.08s` (RF Reg) / `1.45s` (RF Clf) | Faster retraining for live hourly updates. |

### Teamwork & AI Verification Log (Group 12)
- **Coordinated Contributions:** Ayman Bohsali (data pipeline architecture, GBFS/Open-Meteo ingestion, cleaning audit); Justin Brown (k-Means archetypes, OLS interaction design & diagnostics); Ajevan Nadarajah (MLE Logistic Regression, ROC/AUC & unit-economics threshold tuning); Ruilei Ma (native R Time Series/ARIMAX track, Dispatch Console prototype, final report synthesis & LaTeX compilation).
- **AI Supervision & Verification (MGSC 661 Principle: *AI Capacity + Statistical Judgment*):** AI coding assistants accelerated script scaffolding and HTML/LaTeX formatting; the team independently caught and corrected three statistical defects during review: (i) removing collinear rush-hour indicators in OLS (`SingularMatrixWarning`), (ii) removing `is_day` collinearity with October hour-of-day dummies in R ARIMAX, and (iii) aligning `lm()` and ARIMAX to the exact same `xreg` matrix for a valid Lecture 11 comparison. Every number in this report was programmatically cross-checked against `outputs/tables/`.
