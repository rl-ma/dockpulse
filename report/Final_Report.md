# DockPulse: Next-Hour Bike-Share Shortage & Rebalancing Intelligence

**MGSC 661 — Statistical Foundations of Data Analytics | Final Project Report (Group 12)**  
**Team:** Ayman Bohsali, Justin Brown, Ajevan Nadarajah, Ruilei Ma  
**Instructor:** Prof. Alys Liang, Desautels Faculty of Management, McGill University

---

## 1. Executive Summary & Startup Value Proposition

Urban bike-share networks suffer from severe directional commuter imbalance: residential neighborhoods drain rapidly during the morning rush while downtown hubs overflow, reversing each evening. Operators spend heavily on truck rebalancing, yet crews typically react *after* docks are already empty. **DockPulse** is a B2B SaaS rebalancing intelligence engine designed for bike-share operators (demonstrated on **Capital Bikeshare** in Washington, DC).

Rather than engaging in a black-box machine-learning arms race, DockPulse translates the operator's rebalancing problem into a **3-Layer Statistical Stack** grounded strictly in MGSC 661 methods:

1. **Layer 1 — Shift-Level Crew Sizing (R Time Series & Dynamic Linear Regression / ARIMAX):** Forecasts 24-hour-ahead hourly system demand and flagship hub flows with 80%/95% prediction intervals (`+40.2%` Forecast Value Added over Seasonal Naïve; MASE = `0.914`).
2. **Layer 2 — Network-Wide Top-10 Ranking & Elasticities (k-Means + Interaction OLS):** Discovers 4 physical station archetypes via train-only k-Means, then fits a full-rank Multiple OLS model with seasonal/weather scaling and archetype-by-hour interactions (`−2,408` AIC drop over additive OLS; `−16.6%` Winter MAE; `31.8%` Rush-Hour Precision@10, 3.2× random).
3. **Layer 3 — Cost-Tuned Truck Dispatch Alerts (MLE Logistic Regression):** Produces calibrated shortage probabilities $P(\text{net\_loss}_{t+1} \ge 3)$ (`0.807` Test ROC-AUC vs. `0.683` baseline-only; LRT = `6,345.5`, $p < 0.001$) paired with a unit-economics threshold policy saving up to **\$16,020–\$37,476** over 24 test days under illustrative cost ratios ($3\times$–$4\times$).

Following our Proof-of-Concept (PoC) pitch, we preserve the core Capital Bikeshare backbone and test two refined hypotheses:
- **H1 (Recent Activity):** Lagged station net-loss and departure signals improve next-hour predictions over a station × weekday × hour historical average (`baseline_hist_avg`).
- **H2 (Context & Built Environment):** Weather, daylight, seasonality, station archetypes, elevation (*downhill asymmetry*), and WMATA Metrorail proximity systematically govern directional imbalance, so models without context misjudge winter, rainy, and transit-hub hours.

---

## 2. Multi-Source Data Construction, Leakage Audit & Station Archetypes

### 2.1 Phase 2 Data Enrichment & Cleaning
Building on our PoC backbone (four seasonal months of **Capital Bikeshare** logs: **Jan, May, Aug, Oct 2026**), we engineered a six-source analytical panel integrating **non-riding, non-weather built-environment datasets**:

| Source | Raw Scope & Engineered Variables | Operational Hypothesis |
| --- | --- | --- |
| **Capital Bikeshare Trips** (S3) | `2,176,592` raw trips → `1,646,866` docked trips (`75.7%`). Target `target_next_net_loss` = departures − arrivals next hour; lags (`net_lag0..3`, `net_lag_1w`, `dep_lag_1w`). | Short-term momentum/depletion & weekly commute recurrence (H1). |
| **GBFS Station Feed** (Lyft) | All ~800+ stations: `capacity`, `dist_downtown_km` (to Farragut Sq), `nearby_stations_500m`, `nearby_docks_500m`. | Employment-core pull & local spillover dock redundancy (H2). |
| **WMATA Metrorail** (Open Data DC) | `98` regional Metro stations: `dist_nearest_metro_km`, `near_metro_300m`, `metro_count_500m`. | First-mile/last-mile rail-to-bike transfer surges (H2). |
| **Station Elevation** (Open-Meteo DEM) | `elevation_m` (`6.0m–67.0m`, median `30.0m`), `rel_elevation_m`. | *Downhill asymmetry*: riders coast downhill to downtown and return by transit (H2). |
| **Weather & Daylight** (Open-Meteo) | Hourly `temp_c`, `temp_c²`, `precip_mm`, `is_raining`, `wind_kmh`, `snowfall_cm`, `is_day`. | Non-linear thermal comfort, rain shocks, winter evening darkness (H2). |
| **US Federal Holidays** | `is_holiday`, `is_weekend`, `hour_of_day`, `day_of_week`, `season`. | Separates commuter tides from leisure/holiday regimes (H2). |

**Cleaning & Leakage Control:** We removed `529,525` (`24.33%`) dockless trips missing a start/end station (`99.8%` electric bikes parked outside docks), `1,276` (`0.06%`) trips exceeding 24 hours, and `275` boundary trips. To prevent temporal leakage, every month is split chronologically by day with **zero shuffling**: Days 1–7 (1-week lag warmup, dropped), Days 8–21 (**Train**, `134,400` rows), Days 22–25 (**Validation**, `38,400` rows), and Days 26–end (**Test**, `57,600` rows). The top-100 busiest stations (`46.0%` of training activity), `baseline_hist_avg`, k-Means archetypes, and the 90th-percentile high-loss cutoff (`>= 3` bikes/hr) are all frozen strictly on **training days**.

![Commute Profile and Residential vs Downtown Reversal](../outputs/figures/fig01_eda_commute_and_reversal.png)
*Figure 1: (a) System-wide weekday commuter peaks (8am/5pm) vs. weekend midday curve; (b) Opposite directional tides at flagship residential (`11th & Kenyon St NW`) vs. downtown (`17th & K St NW / Farragut Sq`) stations.*

### 2.2 Unsupervised Learning: Discovering 4 Station Archetypes (Lecture 1)
Following the course's two-stage unsupervised → supervised workflow, we ran **k-Means clustering** on a standardized $100 \times 24$ matrix of training-only weekday hourly net-loss profiles ($k = 2 \dots 6$; silhouette drops sharply from `0.164` at $k=4$ to `0.104` at $k=5$). Four physically distinct archetypes emerge without manual labeling:

| Discovered Archetype | Stations | Mean Elev. (m) | Near Metro ($\le$300m) | Dist. Downtown (km) | Mean Cap. (docks) | AM Net Loss (7–9am) | PM Net Loss (4–6pm) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Residential Outflow** | 47 | **35.79** | **10.64%** | 2.40 | 22.89 | **+2.66** | −1.47 |
| **Downtown Inflow** | 9 | 32.44 | **66.67%** | **1.63** | **36.89** | **−5.15** | **+3.68** |
| **Mixed / Secondary** | 18 | 32.00 | 33.33% | 2.04 | 24.39 | +1.08 | −1.94 |
| **Balanced / Core** | 26 | **27.62** | 38.46% | 2.19 | 22.35 | −0.58 | +0.39 |

The external datasets validate the clusters organically: **Residential Outflow** stations sit on the highest hills (`35.8m`) farthest from Metro (`10.6%`), losing `+2.66` bikes/hr every morning, whereas **Downtown Inflow** hubs sit directly on Metrorail (`66.7%` within 300m) with large dock banks (`36.9`), absorbing morning bikes (`−5.15`/hr) and draining each evening (`+3.68`/hr).

![k-Means Station Archetypes](../outputs/figures/fig04_kmeans_archetypes.png)
*Figure 2: (a) Weekday 24-hour net-loss profiles of the 4 k-Means archetypes; (b) Spatial distribution across Washington, DC (marker size proportional to dock capacity).*

---

## 3. Layer 2: Multiple OLS with Interactions, Diagnostics & Model Selection

### 3.1 Why Additive OLS Fails—and Interaction Terms Win (Lectures 2–3)
A naive additive linear model (`M1`) cannot beat the Historical Average (`M0`: Test MAE `1.6025` vs. `1.5904`) because global rain or season intercepts shift all stations identically—averaging out to zero across residential and downtown stations with opposite signs. Guided by the **Hierarchical Principle** and $K-1$ dummy coding, `M2` introduces **seasonal and weather scaling interactions** (`baseline_hist_avg × season`, `× is_raining`, `× is_holiday`, `× temp_c`), `archetype × hour_of_day`, `is_weekend × hour_of_day`, and `near_metro_300m × rush`. Screening insignificant blocks ($p \ge 0.05$) yields parsimonious **`M3` (Reduced Interaction OLS)**, confirmed by a **Nested $F$-test** dropping 10 terms with zero loss of fit ($F = 0.881, p = 0.5498$).

| Model | Train $R^2$ | AIC | Test MAE | Test RMSE | Test MASE | All-Hr P@10 | Rush MAE | Rush P@10 | Fit (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0: Historical Average** | — | — | 1.5904 | 2.4010 | 0.6836 | 0.2401 | 2.4682 | 0.3190 | 0.05 |
| **M1: Additive OLS** | 0.3644 | 580,741.1 | 1.6025 | 2.4114 | 0.6888 | 0.2372 | 2.4928 | 0.3222 | 0.70 |
| **M3: Reduced Interaction OLS** | **0.3766** | **578,333.1** | **1.5534** | **2.3482** | **0.6677** | 0.2380 | **2.3568** | **0.3183** | 4.86 |
| *RF Benchmark (Excluded)* | — | — | *1.5177* | *2.3375* | *0.6524* | *0.2411* | *2.2837* | *0.3151* | *8.08* |

*Note: MASE denominator = in-sample station Naïve MAE (`2.3265` bikes/hr); MASE $< 1$ beats Naïve. Random top-10 P@10 = `0.100`.*

**Key Substantive Findings (HC3 Robust SEs, holding other predictors constant):**
- **Directional Tide Scaling (H2):** Relative to Winter (`baseline_hist_avg` slope = `0.8051`, $t = 66.0, p < 0.001$), commuter tides amplify by `+0.3299` in Fall, `+0.2323` in Summer, and `+0.1928` in Spring (all $p < 0.001$). Rain dampens the tide by `−0.1706` ($t = -9.33$) and federal holidays cut it by `−0.3647` ($t = -11.40$). Consequently, **M3 cuts Winter MAE by 16.58%** (`1.0816 → 0.9023`) and improves every station archetype (`+2.2%` to `+3.1%`).
- **Short-Term Depletion Feedback (H1):** `net_lag0` (`−0.0958`, $t = -23.8$), `net_lag1` (`−0.0547`), `net_lag2` (`−0.0320`), and `net_lag3` (`−0.0194`) are all negative and highly significant: conditional on normal hourly demand, a station that just lost bikes has fewer remaining docks to drain, creating mean-reverting depletion feedback.
- **Built-Environment Drivers (H2):** `elevation_m` carries a statistically significant positive slope (`+0.0008` bikes/hr per meter, $p = 0.031$) even after controlling for historical averages, confirming downhill asymmetry; `near_metro_300m × morning_rush` is `−0.1698` ($p = 0.0029$), confirming Metro hubs act as morning bike sinks. *(All estimates represent conditional associations, not causal effects.)*

### 3.2 Classical 4-Assumption Diagnostic Suite & Why We Exclude Random Forest
- **Linearity:** Interactions and seasonal scaling reduce AIC by `2,408` points, though shrinkage persists at extreme rush-hour spikes (Appendix A3).
- **Independence (Durbin–Watson):** Within-station chronological DW spans `1.699` to `2.358` (median `2.060`), indicating station-level serial correlation that directly motivates **Layer 1 Dynamic Linear Regression (Section 5)**.
- **Homoskedasticity (White's Test):** `LM = 17,324.96` ($p < 0.001$) rejects constant variance because rush-hour residuals fan out relative to quiet overnight hours. We remedy inference using **White's HC3 robust standard errors** (keeping OLS unbiased while correcting $t$-stats and CIs).
- **Normality & Influence:** Shapiro–Wilk (`W = 0.9485`, $n=5,000$ subsample) detects heavy rush-hour tails, though the Central Limit Theorem safeguards coefficient inference at $n = 134,400$. Crucially, **zero observations exceed Cook's $D > 1$** (max `0.016`), confirming no single outlier distorts the fit.
- **Why Random Forest Is Excluded from Production (Lecture 1, Figure 2.7):** While an excluded Random Forest achieves marginally lower global RMSE (`2.3375` vs. `2.3482` — a `0.011` bike/hr difference), **M3 OLS actually outperforms Random Forest on Rush-Hour Precision@10 (`31.83%` vs. `31.51%`)**, fits faster, and provides auditable elasticities and HC3 confidence intervals required by transit agencies and dispatch managers. Full benchmark details appear in Appendix A6.

---

## 4. Layer 3: MLE Logistic Regression & Cost-Tuned Dispatch Alerts

To trigger truck dispatches rather than merely forecast averages, we define a binary **Severe Shortage** label frozen at the training 90th percentile: `target_next_net_loss >= 3` bikes/hr (base rates: Train `11.49%`, Val `10.16%`, Test `9.99%`). Unlike the PoC notebook—which used `class_weight="balanced"` and distorted probabilities to an artificial `0.94` cutoff—we estimate **unweighted Maximum Likelihood (`statsmodels` Binomial GLM)** so $\hat{p}_i$ remains a calibrated probability.

### 4.1 Model Inference, Odds Ratios & Driver Sensitivity (Module 3 & Lecture 8)
Adding lagged activity, weather, daylight, spatial/Metro features, and station archetypes (`L2`) decisively outperforms a baseline-only logit (`L1`): **Likelihood Ratio Test = `6,345.5` ($df = 32, p < 0.001$)**, lifting out-of-sample **Test ROC-AUC from `0.6834` to `0.8073`** (within `0.021` of the excluded RF classifier's `0.8285`).

| Key Predictor (L2 MLE Logit) | Log-Odds ($\hat{\beta}$) | $z$-stat | Odds Ratio ($e^{\hat{\beta}}$) | 95% OR CI | Plain-English Odds Interpretation (ceteris paribus) |
| --- | :---: | :---: | :---: | :---: | --- |
| `baseline_hist_avg` (+1 bike/hr) | +0.8547 | 94.66 | **2.351** | [2.309, 2.393] | +135.1% odds of severe shortage |
| `is_morning_rush` (7–9am wkdy) | +0.5759 | 7.75 | **1.779** | [1.538, 2.058] | +77.9% odds during morning commute |
| `ebike_share` (+100% share) | +0.4413 | 15.74 | **1.555** | [1.472, 1.643] | +55.5% odds when departures are e-bike heavy |
| `is_day` (daylight vs. dark) | +0.3947 | 16.23 | **1.484** | [1.415, 1.556] | +48.4% odds during daylight hours |
| `is_raining` (>0.1 mm/hr) | −0.1720 | −5.53 | **0.842** | [0.792, 0.895] | −15.8% odds during rain |
| `near_metro_300m × morning_rush` | −0.2415 | −3.42 | **0.786** | [0.684, 0.902] | −21.5% morning shortage odds at Metro hubs |

Using standardized predictors, normalized sensitivity weights $w_j = |\beta_j|/\sum|\beta_k|$ confirm `baseline_hist_avg` (`48.2%`), `departures` (`18.2%`), `net_lag0` (`14.0%`), `is_day` (`8.3%`), and `temp_c` (`4.4%`) carry 93% of total shortage-risk weight.

![Logistic ROC Curve and Sensitivity Weights](../outputs/figures/fig06_logit_roc_and_weights.png)
*Figure 3: (a) Out-of-sample ROC curves comparing L1, L2 MLE Logit, and the excluded RF benchmark; (b) Normalized driver sensitivity weights $w_j$ on standardized predictors.*

### 4.2 Dispatch Policies & Illustrative Unit Economics
Rather than defaulting blindly to $t = 0.50$, operators choose $t$ on the **Validation set** based on operational priorities and evaluate frozen on **Test** (`57,600` station-hours across 24 days):
- **Crew-Efficiency Mode (Val Precision $\ge 50\%$, $t = 0.54$):** Test Precision **`52.6%`**, Recall **`20.8%`**, `2,280` dispatches (vs. the old repo's distorted logit Recall of `16.5%`).
- **Peak-Protection Mode (Val Recall $\ge 60\%$, $t = 0.11$):** Test Recall **`66.9%`**, Precision `25.5%`, F1 `0.369`.

Using transparent **illustrative unit-cost assumptions** (\$12 marginal truck-stop cost $C_{\text{truck}}$ vs. shortage cost $C_{\text{shortage}} = R \cdot C_{\text{truck}}$ for missed $\ge 3$-bike depletion), validation-tuned thresholds yield clear break-even economics:

| Cost Ratio ($C_{\text{shortage}} / C_{\text{truck}}$) | Illustrative $C_{\text{shortage}}$ | Val-Optimal $t$ | Test Precision | Test Recall | Dispatches | Illustrative Net Savings (24d) | Shortage Cost Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.5×** | \$18 | 0.81 | 64.0% | 9.5% | 850 | −\$408 | −0.4% (Break-even floor) |
| **2.0×** | \$24 | 0.71 | 60.1% | 13.1% | 1,258 | **+\$3,048** | **+2.2%** |
| **3.0×** | \$36 | 0.41 | 46.1% | 27.9% | 3,480 | **+\$16,020** | **+7.7%** |
| **4.0×** | \$48 | 0.34 | 42.3% | 33.2% | 4,517 | **+\$37,476** | **+13.6%** |

---

## 5. Layer 1: Native R Time Series & Dynamic Linear Regression (ARIMAX)

To resolve the serial correlation flagged by Durbin–Watson in Layer 2 and support **24-hour shift-level crew sizing**, we executed the complete **8-step forecasting workflow** in **R** (`forecast` + `ggplot2`) on the continuous **October 2026** hourly series ($T = 744$ hours, `frequency = 24`; Train = Days 1–24 [`576`h], Test = Days 25–31 [`168`h]).

**ACF & PACF Diagnostic Identification (Lectures 9–10):** Before fitting models, classical decomposition and ACF/PACF diagnostics (Appendix A5, Figure A5) establish both series' dependence structure (95% white-noise bound $= \pm 1.96/\sqrt{576} = \pm 0.082$). On **Track A (System Departures)**, the ACF exhibits a strong lag-1 spike ($r_1 = +0.839$), a negative half-day trough ($r_{12} = -0.420$), and repeating diurnal/weekly peaks ($r_{24} = +0.791$, $r_{48} = +0.644$, $r_{168} = +0.639$), while the **PACF cuts off sharply after lag 2** ($\phi_{11} = +0.839$, $\phi_{22} = -0.433$, $\phi_{33} = 0.064$)—directly explaining why `auto.arima()` selects $p=2$ in `SARIMA(2,0,0)(2,1,0)[24]` and `ARIMA(2,0,4)` errors in ARIMAX. On **Track B (`11th & Kenyon` Net Loss)**, the ACF captures the morning-vs.-evening reversal ($r_{12} = -0.300$) and daily recurrence ($r_{24} = +0.387$), while the PACF cuts off after lag 1 ($\phi_{11} = +0.367$, $\phi_{22} = 0.026$) plus a seasonal lag-24 spike ($+0.177$). We compare all course benchmarks against Standard Linear Regression (`lm()`) and **Dynamic Linear Regression (`auto.arima` with `xreg`)** using the exact same apples-to-apples regressor matrix (`temp_c`, `temp_c²`, `is_raining`, `workday`, and 23 `hour_of_day` dummies):

| Model (R `forecast`) | Track A: System Departures (Test $h=168$h) | | | | Track B: `11th & Kenyon` Net Loss | | |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | **Ljung–Box $Q^*$ ($p$)** | **Test MAE** | **Test MASE** | **FVA vs sNaïve** | **Ljung–Box $Q^*$ ($p$)** | **Test MASE** | **FVA vs sNaïve** |
| **Naïve** ($Y_{t-1}$) | 667.9 (<0.001) | 210.48 | 2.345 | −53.6% | 97.9 (<0.001) | 1.137 | +3.5% |
| **Seasonal Naïve (24h)** | 797.3 (<0.001) | 137.07 | 1.527 | 0.0% | 125.9 (<0.001) | 1.178 | 0.0% |
| **ETS (`ETS(A,N,A)`)** | 309.6 (<0.001) | 94.29 | 1.051 | +31.2% | 56.9 (<0.001) | 0.843 | +28.4% |
| **SARIMA** | 65.9 (<0.001) | 116.46 | 1.298 | +15.0% | 67.9 (<0.001) | 0.937 | +20.5% |
| **Standard `lm()`** | **1,032.4** (<0.001) | 82.75 | 0.922 | +39.6% | 55.5 (<0.001) | 0.834 | +29.2% |
| **Dynamic Reg (ARIMAX)** | **100.6** (<0.001) | **82.03** | **0.914** | **+40.2%** | **33.2 (0.101 ✓)** | **0.834** | **+29.2%** |

*Note: Track A ARIMAX fits `ARIMA(2,0,4)` errors; Track B ARIMAX fits `ARIMA(0,0,1)` errors. Track B MAPE is undefined (`Inf`) for all models due to zero net-loss hours.*

![System Departures ACF and PACF](../outputs/figures/fig07b_ts_acf_pacf_compact.png)
*Figure 4a: Training ACF and PACF of October 2026 hourly system departures (`freq = 24`), confirming 24h/168h seasonality and an AR(2) PACF cutoff.*

![October Test Week Forecast Comparison](../outputs/figures/fig08_ts_test_forecasts.png)
*Figure 4b: Oct 25–31 held-out test week comparing Seasonal Naïve, ETS(A,N,A), SARIMA, and Dynamic Linear Regression (ARIMAX) against actual hourly system departures.*

**Three Course-Anchored Time-Series Takeaways:**
1. **Why MASE Replaces MAPE (Lecture 9):** On zero-crossing station net loss (Track B, `35%–43%` zeros), MAPE divides by zero (`Inf`); even on positive system departures (Track A), 3 AM lulls inflate MAPE (`61.9%–199.7%`). Scale-free **MASE** (`< 1.00`) cleanly identifies models beating Seasonal Naïve.
2. **Dynamic Regression vs. `lm()` (Lecture 11):** Mirroring the Victoria electricity case, `hour_of_day` + weather captures most mean variance, so ARIMAX's MAE gain over `lm()` is modest (`82.03` vs. `82.75`). However, `lm()` violates white noise catastrophically (`Q* = 1,032.4`), making `workday` appear insignificant ($p = 0.074$) and overstating rain (`−88.8` trips/hr). **ARIMAX cuts $Q^*$ tenfold**, recovers a statistically significant `workday` lift (`+32.9` trips/hr, $z = 2.41$) and realistic rain drop (`−30.0`, $z = -2.20$), and is the **only model on Track B passing the Ljung–Box white-noise test ($p = 0.101 > 0.05$)**.
3. **Shift-Level Value:** With **`+40.2%` FVA** and calibrated 80%/95% prediction intervals, operations managers can size next-day truck shifts accurately before committing driver overtime.

---

## 6. Startup Prototype, Limitations & Conclusion

**Interactive Product Demo (`outputs/dispatch_dashboard.html`):** To demonstrate practical feasibility for Roadshow investors, we built a self-contained **DockPulse Dispatch Console** integrating all three layers: (i) a live Top-10 next-hour rebalancing queue across seasonal rush hours with actual hit verification, (ii) an interactive probability cutoff $t$ and cost-ratio simulator updating Precision, Recall, and Net Savings in real time, and (iii) an interactive DC station archetype map alongside the 72-hour R ARIMAX demand band.

**Limitations & Next Steps:**
1. **Flow vs. Live Inventory:** Trip logs observe net bike outflow, not real-time dock counts; a 40-dock station losing 4 bikes may remain stocked, while a 12-dock station with 3 bikes empties. *Production fix:* ingest live GBFS `station_status.json` feeds to predict exact stockout time.
2. **Weather Forecast Proxy:** Historical realized weather at `target_hour` proxies a 1-hour-ahead meteorological forecast (highly accurate at $h=1$h, though live deployment should log forecast-vs-realized error).
3. **Seasonal Snapshot Scope:** Four non-consecutive months capture all four seasons cleanly without multi-year drift; a 12-month continuous pilot will allow full annual seasonality (`freq = 8,760`) and multi-season ARIMAX.

**Conclusion:** DockPulse proves that **disciplined, interpretable statistical learning—not black-box complexity—solves real urban mobility operations**. By combining built-environment data (elevation, WMATA Metrorail, daylight) with k-Means archetypes, Interaction OLS, calibrated MLE Logistic Regression, and R Dynamic Linear Regression, our 3-layer stack delivers credible accuracy (`+40.2%` FVA, `0.807` AUC, `31.8%` rush-hour P@10), transparent economics, and immediate pilot readiness for Capital Bikeshare and peer networks like BIXI Montréal.
