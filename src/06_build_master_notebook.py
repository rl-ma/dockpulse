#!/usr/bin/env python3
"""
Generate a clean, executable Master Jupyter Notebook (notebooks/MGSC661_Group12_Master.ipynb)
summarizing the entire DockPulse MGSC 661 workflow, tables, and figures for the teaching team.
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(ROOT, "notebooks")
os.makedirs(NB_DIR, exist_ok=True)
OUT_NB = os.path.join(NB_DIR, "MGSC661_Group12_Master.ipynb")


def md(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


cells = [
    md("""# DockPulse: Next-Hour Bike-Share Shortage & Rebalancing Intelligence
**MGSC 661 — Statistical Foundations of Data Analytics (Group 12)**  
Ayman Bohsali · Justin Brown · Ajevan Nadarajah · Ruilei Ma

This master notebook orchestrates and summarizes our reproducible 3-Layer Statistical Stack:
1. **Data Preparation & Multi-Source Enrichment** (`src/01_data_prep_and_eda.py`): Capital Bikeshare trips (Jan, May, Aug, Oct 2026) + GBFS capacity/density + Open Data DC WMATA Metrorail + Open-Meteo Elevation + Open-Meteo Weather/Daylight + US Federal Holidays.
2. **Layer 2 — Unsupervised k-Means Archetypes + Interaction OLS + 4-Assumption Diagnostics** (`src/02_unsupervised_and_ols.py`).
3. **Layer 3 — MLE Logistic Regression, Odds Ratios, ROC/AUC & Unit-Economics Threshold Tuning** (`src/03_logistic_classification.py`).
4. **Layer 1 — Native R Time Series & Dynamic Linear Regression / ARIMAX** (`src/04_time_series_arimax.R`).
5. **Startup Prototype — Interactive Dispatch Console** (`src/05_build_dispatch_demo.py` → `outputs/dispatch_dashboard.html`)."""),

    code("""import os, subprocess
import pandas as pd
from IPython.display import display, Image

# Works whether opened from notebooks/ or moved to the project root
ROOT = os.path.abspath("..") if os.path.exists(os.path.join("..", "outputs")) else os.path.abspath(".")
TAB_DIR = os.path.join(ROOT, "outputs", "tables")
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
print("Project root:", ROOT)"""),

    md("""## Step 1: Multi-Source Data Ingestion, Cleaning Audit & Chronological Split
Run `src/01_data_prep_and_eda.py` (or inspect its cached outputs below). All baselines, top-100 station selections, k-Means clusters, and classification cutoffs are computed strictly on **training days (Days 8–21)** and frozen for Validation (Days 22–25) and Test (Days 26–end)."""),

    code("""# Uncomment to re-run from scratch:
# subprocess.run(["python3", "-u", os.path.join(ROOT, "src", "01_data_prep_and_eda.py")], check=True)

display(pd.read_csv(os.path.join(TAB_DIR, "01_cleaning_audit.csv")))
display(pd.read_csv(os.path.join(TAB_DIR, "01_split_summary.csv")))
display(Image(filename=os.path.join(FIG_DIR, "fig01_eda_commute_and_reversal.png"), width=820))
display(Image(filename=os.path.join(FIG_DIR, "fig02_eda_elevation_and_metro.png"), width=820))"""),

    md("""## Step 2: Unsupervised k-Means Station Archetypes & Multiple OLS with Interactions (Lectures 1–3)
Following the **Apple Watch / ChatGPT** two-stage pattern (Lecture 1), we cluster the 100 stations on their training weekday 24-hour net-loss profiles into 4 archetypes, then fit nested OLS models (`M1` Additive → `M2` Full Interaction → `M3` Reduced Parsimonious via Nested $F$-test) with full 4-assumption diagnostics and HC3 robust standard errors."""),

    code("""# subprocess.run(["python3", "-u", os.path.join(ROOT, "src", "02_unsupervised_and_ols.py")], check=True)

print("=== Discovered k-Means Station Archetypes ===")
display(pd.read_csv(os.path.join(TAB_DIR, "02_archetype_summary.csv")))

print("=== OLS Progression & Controlled RF Benchmark ===")
display(pd.read_csv(os.path.join(TAB_DIR, "02_ols_model_comparison.csv")))

print("=== 4-Assumption Classical Diagnostic Suite ===")
display(pd.read_csv(os.path.join(TAB_DIR, "02_ols_diagnostics.csv")))

display(Image(filename=os.path.join(FIG_DIR, "fig04_kmeans_archetypes.png"), width=820))
display(Image(filename=os.path.join(FIG_DIR, "fig05_ols_diagnostics.png"), width=860))
display(Image(filename=os.path.join(FIG_DIR, "fig11_ols_h2_error_audit.png"), width=820))"""),

    md("""## Step 3: MLE Logistic Regression, Odds Ratios, ROC/AUC & Dispatch Unit Economics (Module 3 & Lecture 8)
Predicting severe shortages (`target_next_net_loss >= 3`, frozen at the training 90th percentile) using unweighted Maximum Likelihood (`statsmodels` Binomial GLM) so predicted probabilities remain calibrated for cost-based truck dispatch."""),

    code("""# subprocess.run(["python3", "-u", os.path.join(ROOT, "src", "03_logistic_classification.py")], check=True)

print("=== Out-of-Sample ROC-AUC Summary ===")
display(pd.read_csv(os.path.join(TAB_DIR, "03_logit_auc_summary.csv")))

print("=== Frozen Test Dispatch Modes ===")
display(pd.read_csv(os.path.join(TAB_DIR, "03_dispatch_threshold_modes.csv")))

print("=== Illustrative Unit Economics Sensitivity ===")
display(pd.read_csv(os.path.join(TAB_DIR, "03_unit_economics_sensitivity.csv")))

display(Image(filename=os.path.join(FIG_DIR, "fig06_logit_roc_and_weights.png"), width=820))
display(Image(filename=os.path.join(FIG_DIR, "fig10_dispatch_threshold_and_roi.png"), width=820))"""),

    md("""## Step 4: Native R Time Series Forecasting & Dynamic Linear Regression / ARIMAX (Lectures 8–11)
Executed in R (`src/04_time_series_arimax.R` using `forecast` and `ggplot2`) on the continuous 744-hour October 2026 series (`freq = 24`; Train Days 1–24, Test Days 25–31). Compares Naïve, Seasonal Naïve, Average, Drift, SMA(24), SES, ETS, ARMA, ARIMA, SARIMA, Standard `lm()`, and Dynamic Linear Regression (ARIMAX)."""),

    code("""# subprocess.run(["Rscript", os.path.join(ROOT, "src", "04_time_series_arimax.R")], check=True)

print("=== ACF & PACF Lag Diagnostics (Training n=576h; 95% bound = +/-0.082) ===")
display(pd.read_csv(os.path.join(TAB_DIR, "04_acf_pacf_summary.csv")))

print("=== Track A: System-Wide Hourly Departures (Shift Crew Sizing) ===")
display(pd.read_csv(os.path.join(TAB_DIR, "04_ts_system_accuracy.csv")))

print("=== Track B: Flagship Residential Station Net Loss (11th & Kenyon St NW — MAPE vs MASE) ===")
display(pd.read_csv(os.path.join(TAB_DIR, "04_ts_residential_accuracy.csv")))

display(Image(filename=os.path.join(FIG_DIR, "fig07b_ts_acf_pacf.png"), width=820))
display(Image(filename=os.path.join(FIG_DIR, "fig08_ts_test_forecasts.png"), width=840))
display(Image(filename=os.path.join(FIG_DIR, "fig12_trackb_arimax_residuals.png"), width=820))"""),

    md("""## Step 5: Startup Prototype — Interactive Dispatch Console
Run `src/05_build_dispatch_demo.py` to regenerate `outputs/dispatch_dashboard.html`, then open it in any browser to explore the live Top-10 rebalancing queue, interactive probability/cost-ratio threshold simulator, DC archetype map, and 72-hour ARIMAX forecast band."""),

    code("""# subprocess.run(["python3", "-u", os.path.join(ROOT, "src", "05_build_dispatch_demo.py")], check=True)
# subprocess.run(["python3", "-u", os.path.join(ROOT, "src", "07_extra_report_figures.py")], check=True)
dash_path = os.path.join(ROOT, "outputs", "dispatch_dashboard.html")
print(f"Interactive dashboard ready at: {dash_path} ({os.path.getsize(dash_path):,} bytes)")"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT_NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)
print(f"Created master notebook: {OUT_NB}")
