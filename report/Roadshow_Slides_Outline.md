# DockPulse — Roadshow Investor Presentation Outline (10 Slides)

**Course:** MGSC 661 — Statistical Foundations of Data Analytics (Group 12)  
**Format:** Startup Investor Pitch & External Stakeholder Showcase (~10–12 minutes + Q&A)

---

### Slide 1 — Title & Startup Hook
- **Headline:** *DockPulse: Turning Bike-Share Trips into Next-Hour Rebalancing Intelligence*
- **Subhead:** A B2B SaaS dispatch engine built on interpretable statistical learning (Capital Bikeshare, Washington, DC).
- **Visual:** Clean dark-mode screenshot of `outputs/dispatch_dashboard.html` header & DC station map.
- **Speaker note:** Open with the commuter pain point: *"At 8:15 AM in Columbia Heights, 15 riders walk up to an empty dock—while two miles downhill at Farragut Square, riders circle looking for an open slot to return their bikes."*

### Slide 2 — The Business Problem & Why Operators Lose Money
- **Key Points:**
  - Bike-share fleets face directional commuter tides; reactive rebalancing trucks arrive *after* docks are already empty.
  - Existing academic work optimizes system-wide average error (dominated by quiet 3 AM hours); operators only care about **which 10 stations will bleed bikes next hour** and **when a truck dispatch pays for itself**.
- **Visual:** `fig01_eda_commute_and_reversal.png` (Weekday 8am/5pm spikes + `11th & Kenyon St NW` vs. `Farragut Square` reversal).

### Slide 3 — Phase 2 Data Architecture (PoC → Production Upgrade)
- **Key Points:**
  - Built on our PoC backbone: 4 seasonal months (**Jan, May, Aug, Oct 2026**; 2.18M raw → 1.65M docked trips; top 100 stations = 46% of network volume).
  - **Phase 2 External Data Upgrades:** 98 WMATA Metrorail stations (Open Data DC), station elevation (6m–67m via Open-Meteo), full-network GBFS 500m dock density, and hourly weather + daylight (`is_day`).
  - **Strict Leakage Discipline:** Chronological per-month split (Days 8–21 train, 22–25 val, 26+ test); zero shuffling; all baselines, clusters, and thresholds frozen on train only.
- **Visual:** `fig02_eda_elevation_and_metro.png` (Downhill asymmetry + Metro proximity intensity).

### Slide 4 — The DockPulse 3-Layer Operational Stack
- **Key Points:** Explain *why* our startup uses three complementary MGSC 661 models rather than one black box:
  1. **Layer 1 (R Time Series / ARIMAX):** 24h shift-level crew sizing with 80%/95% prediction intervals.
  2. **Layer 2 (k-Means + Interaction OLS):** Network-wide Top-10 station ranking + auditable driver elasticities.
  3. **Layer 3 (MLE Logistic Regression):** Calibrated shortage probabilities $P(\text{net\_loss} \ge 3)$ + cost-tuned truck dispatch triggers.
- **Visual:** Clean Mermaid / block diagram of the 3-Layer Stack.

### Slide 5 — Layer 1 (Unsupervised): Discovering 4 Station Archetypes
- **Key Points:**
  - k-Means ($k=4$) on training weekday 24h net-loss profiles reveals 4 physically distinct groups without manual labeling:
    - **Residential Outflow (47 stations):** Highest elevation (35.8m), lowest Metro access (10.6%), +2.66 bikes/hr AM loss.
    - **Downtown Inflow (9 stations):** 66.7% near Metro, largest capacity (36.9 docks), −5.15 AM inflow / +3.68 PM outflow.
    - **Mixed Secondary (18)** & **Balanced Core (26)**.
- **Visual:** `fig04_kmeans_archetypes.png` (4 weekday profile curves + DC spatial map).

### Slide 6 — Layer 2 (OLS + Interactions): Why Simple Models Fail—and Interactions Win
- **Key Points:**
  - Naive Additive OLS (`M1`) fails to beat the Historical Average (`M0`: 1.6025 vs 1.5904 MAE) because global rain/season shifts average out to zero across residential and downtown hubs.
  - Adding **Seasonal/Weather Scaling & Archetype×Hour Interactions (`M3`)** drops AIC by **2,408 points**, cuts Test MAE to **1.5534** (**−16.6% MAE in Winter!**), and achieves **31.8% Rush-Hour Precision@10** (3.2× random).
  - **Classical Diagnostics:** White's test detects heteroskedasticity ($p < 0.001$) → remedied with **HC3 robust SEs**; Durbin–Watson flags station-level serial correlation → motivates Layer 1 ARIMAX; zero observations exceed Cook's $D > 1$.
- **Visual:** Compact comparison table (M0 vs M1 vs M3 vs RF) + `fig05_ols_diagnostics.png`.

### Slide 7 — Layer 3 (MLE Logistic Regression): Calibrated Shortage Alerts & ROI
- **Key Points:**
  - Predicting severe shortage ($\ge 3$ bikes/hr, top 10%): adding context & spatial features lifts Test **ROC-AUC from 0.683 to 0.807** (LRT = 6,345.5, $p < 0.001$).
  - Clear odds-ratio storytelling: Daylight (`+48.4%` odds), e-bike share (`+55.5%`), rain (`−15.8%`), Metro morning sink (`−21.5%`).
  - **Illustrative Unit Economics ($12/truck stop):** Break-even above ~1.6× shortage-to-truck cost ratio; at 3× ($36/shortage), saves **$16,020** over 24 test days (**7.7%** shortage cost reduction); at 4×, saves **$37,476 (13.6%)**.
- **Visual:** `fig06_logit_roc_and_weights.png` + mini unit-economics sensitivity table.

### Slide 8 — Layer 1 (R Time Series & ARIMAX): Shift-Level Crew Planning
- **Key Points:**
  - Continuous October 2026 hourly series ($T=744$h, `freq=24`) evaluated on a held-out 168h test week in R (`forecast`).
  - ACF/PACF confirm strong 24h daily & 168h weekly cycles; Ljung–Box tests separate adequate models from underfit baselines.
  - **Why MASE over MAPE:** On zero-crossing station net loss, MAPE explodes (`Inf`), whereas **MASE** cleanly measures Forecast Value Added (FVA) over Seasonal Naïve.
  - Head-to-head **Dynamic Linear Regression (ARIMAX) vs. Standard `lm()`** shows the exact value of modeling autocorrelated errors alongside weather/calendar regressors.
- **Visual:** `fig08_ts_test_forecasts.png` (Test week forecast vs. actuals) + compact FVA table.

### Slide 9 — Live Product Demo & Why We Excluded Random Forest
- **Live Demo:** Open `outputs/dispatch_dashboard.html` in the browser — demonstrate switching rush hours, sliding the probability cutoff $t$ & cost ratio to watch live Precision/Recall/Savings update, and inspecting the 72h ARIMAX band.
- **Why No Random Forest in Production (Lecture 1 Fig 2.7):** RF improves RMSE by only ~0.01 bikes/hr (0.45%) and AUC by 0.021, *actually scores lower than M3 OLS on Rush-Hour Precision@10* (31.5% vs 31.8%), and sacrifices auditable elasticities, HC3 confidence intervals, and regulatory/city-partner explainability.

### Slide 10 — Limitations, Roadmap & The Ask
- **Honest Limitations:** (1) Trip logs measure *net outflow*, not live dock inventory (next step: ingest live GBFS `station_status` feeds); (2) realized weather proxies 1-hour-ahead weather forecasts; (3) four seasonal months omit multi-year trend.
- **Go-to-Market Roadmap:** Pilot with Capital Bikeshare / BIXI Montreal (deploying live GBFS status + 1h weather API + dispatcher tablet UI).
- **The Ask:** Pilot partnership with 1 regional operator (100 core stations) to validate truck-mile reduction over a 90-day live A/B test.
