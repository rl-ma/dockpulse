<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="dockpulse: predict which bike-share stations drain next hour">
</p>

<h3 align="center">Predict which bike-share stations drain next hour, before docks run empty</h3>

<p align="center">
  Six live city feeds turned into next-hour truck dispatch routes and 24-hour shift staffing plans.<br>
  Built on Capital Bikeshare (Washington, DC) using transparent statistical learning — no black-box trees required.
</p>

<br>

<p align="center">
  <img src="./assets/readme/section-what.svg" width="100%" alt="01 What it does: six live city feeds in, next-hour truck dispatch routes out">
</p>

<p align="center">
  <img src="./outputs/figures/fig04_kmeans_archetypes.png" width="100%" alt="Four discovered station archetypes across Washington, DC">
</p>

- **Sees the commute tide before it hits.** Uphill residential neighborhoods bleed bikes every morning while downtown Metro hubs fill up, then reverse at 5 PM.
- **Built for dispatchers, not benchmarks.** Ranks the top 10 stations most likely to empty next hour (`31.8%` rush-hour Precision@10, 3.2× random) and flags severe shortages (`≥ 3` bikes/hr) at `0.807` test ROC-AUC.
- **Explains every driver.** Quantifies how rain (`−15.8%` shortage odds), daylight (`+48.4%`), elevation (*downhill asymmetry*), and WMATA Metrorail proximity (`−21.5%` morning shortage odds) move bikes.
- **Ships as a clickable ops console.** Open [`outputs/dispatch_dashboard.html`](outputs/dispatch_dashboard.html) to scrub a real DC weekday from 6 AM to 9 PM, switch fleet policies, and build Truck #1's route.

<br>

<p align="center">
  <img src="./assets/readme/section-how.svg" width="100%" alt="02 How it works: three transparent statistical layers">
</p>

1. **Fuse six city feeds.** Clean `2.18M` Capital Bikeshare trips (`1.65M` docked trips across 4 seasonal months) and enrich the top-100 stations with full-network GBFS dock density, `98` WMATA Metrorail stations (Open Data DC), SRTM station elevation (`6m–67m`), hourly weather + daylight, and US federal holidays.
2. **Split strictly by calendar day.** Days 1–7 warm up the 1-week lag; Days 8–21 train (`134.4k` rows); Days 22–25 validate (`38.4k`); Days 26–end test (`57.6k`). Zero shuffling, zero leakage.
3. **Discover station archetypes.** Run train-only k-Means (`k=4`) on weekday 24-hour net-loss profiles — organically separating *Uphill Residential* (`35.8m` elev, `10.6%` near Metro) from *Downtown Metro Hubs* (`66.7%` near Metro).
4. **Rank stations with Interaction OLS.** Scale each station's commute tide by season, rain, holidays, and archetype × hour (`−2,408` AIC vs. additive OLS; `−16.6%` winter MAE), verified with Durbin–Watson, White's HC3 robust SEs, Shapiro–Wilk, and Cook's Distance (`0` rows `> 1`).
5. **Trigger trucks with MLE Logistic Regression.** Calibrated `statsmodels` Binomial GLM probabilities feed three validation-tuned fleet policies (*Lean Fleet*, *Balanced Ops*, *Zero-Stockout Rush*) with break-even unit-cost sensitivity.
6. **Size tomorrow's crews in R.** Dynamic Linear Regression (`auto.arima` with weather + calendar `xreg`) beats Seasonal Naïve by **`+40.2%` FVA** (`MASE 0.914`) and passes Ljung–Box white noise (`p = 0.101`) on flagship residential net loss.

<p align="center">
  <img src="./outputs/figures/fig08_ts_test_forecasts.png" width="100%" alt="October test week system departures forecast comparison in R">
</p>

<br>

<p align="center">
  <img src="./assets/readme/section-start.svg" width="100%" alt="03 Get started: open the Dispatch Console, or rerun the Python + R stack">
</p>

### Try the interactive Dispatch Console

Open [`outputs/dispatch_dashboard.html`](outputs/dispatch_dashboard.html) directly in any browser — it is self-contained (zero backend, zero API keys) and runs on untouched test weekdays.

### Reproduce the full Python + R pipeline

Requires Python 3.10+ (`pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`) and R (`forecast`, `ggplot2`).

```bash
git clone https://github.com/rl-ma/dockpulse.git
cd dockpulse

python3 -u src/01_data_prep_and_eda.py         # Download 6 sources, clean, split & EDA
python3 -u src/02_unsupervised_and_ols.py      # k-Means archetypes, OLS M1–M3 & diagnostics
python3 -u src/03_logistic_classification.py   # MLE Logit, ORs, ROC/AUC & unit economics
Rscript    src/04_time_series_arimax.R         # 8-step R forecasting: ETS, SARIMA, ARIMAX
python3 -u src/05_build_dispatch_demo.py       # Rebuild outputs/dispatch_dashboard.html
```

Or open the pre-executed master notebook [`notebooks/MGSC661_Group12_Master.ipynb`](notebooks/MGSC661_Group12_Master.ipynb) and compiled reports ([`Final_Report.pdf`](report/Final_Report.pdf) · [`Appendix.pdf`](report/Appendix.pdf)).

<details>
<summary><strong>Headline test-set results</strong></summary>
<br>

| Layer | Model | Key Test Metric | Notes |
|---|---|---|---|
| **Layer 1 · Crew Sizing (R)** | Dynamic Reg (ARIMAX) | **MASE 0.914** (`+40.2%` FVA) | Cuts Ljung–Box $Q^*$ 10× vs. `lm()`; passes white noise on flagship station (`p = 0.101`) |
| **Layer 2 · Top-10 Ranking** | Reduced Interaction OLS (`M3`) | **MAE 1.553** · **Rush P@10 31.8%** | Cuts Winter MAE `16.6%`; beats excluded Random Forest on rush-hour P@10 (`31.5%`) |
| **Layer 3 · Dispatch Alerts** | MLE Logistic Regression (`L2`) | **ROC-AUC 0.807** (`+0.124` vs. L1) | `52.6%` precision in Crew-Efficiency mode; illustrative savings `+$16k–$37k` / 24d at 3×–4× |

</details>

<details>
<summary><strong>Files</strong></summary>
<br>

```text
src/01_data_prep_and_eda.py         ingest 6 sources, clean, chronological split & EDA
src/02_unsupervised_and_ols.py      train-only k-Means (k=4), Interaction OLS, 4-assumption suite
src/03_logistic_classification.py   unweighted MLE GLM, odds ratios, ROC/AUC, unit economics
src/04_time_series_arimax.R         native R forecast/ggplot2: decomp, ACF/PACF, ETS, SARIMA, ARIMAX
src/05_build_dispatch_demo.py       generates customer-facing outputs/dispatch_dashboard.html
src/07_extra_report_figures.py      threshold ROI & seasonal/archetype error audit plots
notebooks/MGSC661_Group12_Master.ipynb   pre-executed master walkthrough notebook
outputs/dispatch_dashboard.html     self-contained interactive DC Dispatch Console
report/Final_Report.pdf             6-page final report (+ .tex / .md sources)
report/Appendix.pdf                 5-page technical appendix (+ .tex / .md sources)
```

</details>

<br>

<p align="center">
  MGSC 661 · McGill Desautels MMA · Group 12 (Ayman Bohsali, Justin Brown, Ajevan Nadarajah, Ruilei Ma)
</p>
