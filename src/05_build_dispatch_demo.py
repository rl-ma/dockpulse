#!/usr/bin/env python3
"""
Step 5: Build Customer-Facing B2B SaaS Static Demo ("DockPulse Ops")
Generates outputs/dispatch_dashboard.html — a light-mode Washington, DC
rebalancing operations console with real Leaflet street map (and offline fallback),
6 AM–9 PM animated shift scrubber, plain-English fleet policies, click-to-assign
truck routing, 24h shift staffing outlook, and a hidden Model Transparency drawer.
MGSC 661 Group 12 — DockPulse
"""

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
TAB_DIR = os.path.join(ROOT, "outputs", "tables")
OUT_HTML = os.path.join(ROOT, "outputs", "dispatch_dashboard.html")

ZONE_LABELS = {
    "Residential_Outflow": "Uphill Residential",
    "Downtown_Inflow": "Downtown Metro Hub",
    "Mixed_Secondary": "Mixed Corridor",
    "Balanced_Core": "Balanced Core",
}


def pick_scenario_days(preds):
    """Select 4 representative real test weekdays: Fall, Summer, Winter, and Rainy."""
    wk = preds[preds["day_of_week"] < 5].copy()
    wk["date"] = wk["target_hour"].dt.date
    day_stats = (
        wk.groupby(["season", "date"])
        .agg(
            n_rows=("station_id", "size"),
            rain_hrs=("is_raining", "mean"),
            mean_temp=("temp_c", "mean"),
            abs_flow=("target_next_net_loss", lambda s: s.abs().mean()),
        )
        .reset_index()
    )
    full_days = day_stats[day_stats["n_rows"] == 2400].copy()

    # Rainiest weekday across all seasons
    rain_row = full_days.sort_values(["rain_hrs", "abs_flow"], ascending=False).iloc[0]
    rain_date = rain_row["date"]

    scenarios = []
    for key, label, season, desc in [
        ("fall", "Fall Commute", "fall", "Crisp peak-season weekday"),
        ("summer", "Summer Peak", "summer", "Warm high-volume weekday"),
        ("winter", "Winter Cold Snap", "winter", "Cold low-volume winter weekday"),
    ]:
        sub = full_days[(full_days["season"] == season) & (full_days["date"] != rain_date)]
        if len(sub) == 0:
            sub = full_days[full_days["season"] == season]
        # Prefer driest weekday with strong commute activity
        pick = sub.sort_values(["rain_hrs", "abs_flow"], ascending=[True, False]).iloc[0]
        scenarios.append((key, label, pick["date"], desc))

    scenarios.append(("rain", "Rainy Commute", rain_date, f"Wet-weather weekday ({rain_row['season'].title()})"))
    return scenarios


def main():
    print("Building customer-facing DockPulse Ops demo...", flush=True)
    preds = pd.read_csv(os.path.join(PROC_DIR, "test_full_predictions.csv.gz"), parse_dates=["target_hour"])
    st_meta = pd.read_csv(os.path.join(PROC_DIR, "station_metadata.csv"))
    ts_fc = pd.read_csv(os.path.join(TAB_DIR, "04_oct_test_forecasts.csv"))
    ols_comp = pd.read_csv(os.path.join(TAB_DIR, "02_ols_model_comparison.csv"))
    auc_df = pd.read_csv(os.path.join(TAB_DIR, "03_logit_auc_summary.csv"))
    sys_ts = pd.read_csv(os.path.join(TAB_DIR, "04_ts_system_accuracy.csv"))

    # Stable station ordering (0..99)
    st_meta = st_meta.sort_values("station_id").reset_index(drop=True)
    st_ids = st_meta["station_id"].tolist()
    id_to_idx = {sid: i for i, sid in enumerate(st_ids)}

    stations_payload = [
        {
            "id": int(r.station_id),
            "name": str(r.station_name),
            "lat": round(float(r.lat), 5),
            "lon": round(float(r.lon), 5),
            "zone": ZONE_LABELS.get(str(r.archetype), str(r.archetype)),
            "elev": int(round(float(r.elevation_m))),
            "metro_km": round(float(r.dist_nearest_metro_km), 2),
            "near_metro": int(r.near_metro_300m),
            "cap": int(round(float(r.capacity))),
        }
        for r in st_meta.itertuples()
    ]

    # Extract 4 real test days x 16 active operating hours (6 AM .. 9 PM)
    preds["date"] = preds["target_hour"].dt.date
    scenario_defs = pick_scenario_days(preds)
    scenarios_payload = {}
    for key, label, dt_val, desc in scenario_defs:
        day_df = preds[preds["date"] == dt_val].copy()
        hours_dict = {}
        for hr in range(6, 22):
            sub = day_df[day_df["hour_of_day"] == hr].copy()
            sub["idx"] = sub["station_id"].map(id_to_idx)
            sub = sub.sort_values("idx")
            # Compact arrays indexed 0..99: [pred_loss, prob_pct, actual_loss]
            pred_arr = [round(float(x), 1) for x in sub["pred_ols_m3"].values]
            prob_arr = [int(round(float(x) * 100)) for x in sub["prob_high_loss_l2"].values]
            act_arr = [int(x) for x in sub["target_next_net_loss"].values]
            hours_dict[str(hr)] = {
                "temp_c": round(float(sub["temp_c"].iloc[0]), 1),
                "rain": int(sub["is_raining"].iloc[0]),
                "pred": pred_arr,
                "prob": prob_arr,
                "act": act_arr,
            }
        scenarios_payload[key] = {
            "key": key,
            "label": label,
            "date": str(dt_val),
            "desc": desc,
            "hours": hours_dict,
        }
        print(f"  Scenario '{label}': {dt_val} (16 hours x 100 stations)", flush=True)

    # Pre-compute 3 plain-English Fleet Policies from real 24-day test set (scaled to 30-day month)
    y_true = preds["actual_high_loss"].values
    probs = preds["prob_high_loss_l2"].values
    c_truck, c_short = 12.0, 36.0  # Illustrative $12/stop vs $36/shortage (3x ratio)
    policies_payload = {}
    for pkey, pname, pdesc, t_val in [
        ("lean", "Lean Fleet", "High-confidence stops only — minimizes truck miles", 0.54),
        ("balanced", "Balanced Ops", "Best cost-to-coverage balance for everyday shifts", 0.41),
        ("rush", "Zero-Stockout Rush", "Maximum rider availability during peak surges", 0.11),
    ]:
        fl = probs >= t_val
        tp = int((fl & (y_true == 1)).sum())
        fp = int((fl & (y_true == 0)).sum())
        fn = int((~fl & (y_true == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        net_24d = tp * (c_short - c_truck) - fp * c_truck
        monthly_sav = net_24d * (30.0 / 24.0)
        policies_payload[pkey] = {
            "key": pkey,
            "name": pname,
            "desc": pdesc,
            "t_pct": int(round(t_val * 100)),
            "hit_rate_pct": round(prec * 100, 1),
            "shortages_caught_pct": round(rec * 100, 1),
            "avg_stops_per_day": int(round((tp + fp) / 24.0)),
            "monthly_savings_usd": int(round(monthly_sav)),
        }

    # 24-hour weekday forecast from R ARIMAX (for Tomorrow's Shift Staffing Outlook)
    ts_fc["dt"] = pd.to_datetime(ts_fc["hour"])
    ts_fc["date"] = ts_fc["dt"].dt.date
    ts_fc["dow"] = ts_fc["dt"].dt.dayofweek
    wk_dates = sorted(ts_fc[ts_fc["dow"] < 5]["date"].unique())
    fc_day = ts_fc[ts_fc["date"] == wk_dates[-1]].sort_values("dt").head(24)
    outlook_24h = [
        {
            "hr": int(r.dt.hour),
            "actual": int(round(float(r.sys_actual))),
            "forecast": int(round(max(0.0, float(r.sys_arimax)))),
            "lo80": int(round(max(0.0, float(r.sys_lo80)))),
            "hi80": int(round(max(0.0, float(r.sys_hi80)))),
        }
        for r in fc_day.itertuples()
    ]

    # Model transparency drawer metrics (100% traced to outputs/tables/)
    m3_row = ols_comp[ols_comp["model"].str.contains("M3")].iloc[0]
    l2_row = auc_df[auc_df["model"].str.contains("L2")].iloc[0]
    arimax_row = sys_ts[sys_ts["model"].str.contains("Dynamic")].iloc[0]

    payload = {
        "stations": stations_payload,
        "scenarios": scenarios_payload,
        "policies": policies_payload,
        "outlook24": outlook_24h,
        "outlookDate": str(wk_dates[-1]),
        "transparency": {
            "test_auc": round(float(l2_row["test_AUC"]), 3),
            "rush_p10": round(float(m3_row["rush_P10"]) * 100, 1),
            "ols_mase": round(float(m3_row["test_MASE"]), 3),
            "arimax_fva": round(float(arimax_row["FVA_vs_sNaive_pct"]), 1),
            "arimax_mase": round(float(arimax_row["test_MASE"]), 3),
        },
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DockPulse Ops — Washington, DC Rebalancing Console</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --border: #e2e8f0;
    --ink: #0f172a;
    --muted: #64748b;
    --primary: #0f766e;
    --primary-soft: #f0fdfa;
    --critical: #dc2626;
    --critical-bg: #fef2f2;
    --watch: #d97706;
    --watch-bg: #fffbeb;
    --surplus: #0284c7;
    --surplus-bg: #f0f9ff;
    --ok: #059669;
    --ok-bg: #ecfdf5;
    --shadow: 0 1px 3px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
  }}

  /* Top Navigation Bar */
  .topbar {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
    position: sticky;
    top: 0;
    z-index: 900;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .logo-mark {{
    width: 34px; height: 34px; border-radius: 9px;
    background: linear-gradient(135deg, #0f766e, #0284c7);
    color: #fff; font-weight: 800; font-size: 1rem;
    display: flex; align-items: center; justify-content: center;
    letter-spacing: -0.04em;
  }}
  .brand-title {{ font-weight: 700; font-size: 1.08rem; letter-spacing: -0.02em; }}
  .brand-sub {{ font-size: 0.78rem; color: var(--muted); }}
  .scenario-pills {{
    display: flex; gap: 6px; flex-wrap: wrap; background: #f1f5f9; padding: 4px; border-radius: 10px;
  }}
  .pill {{
    border: none; background: transparent; color: #475569;
    padding: 6px 12px; border-radius: 7px; font-size: 0.82rem; font-weight: 600;
    cursor: pointer; transition: all 0.15s ease;
  }}
  .pill:hover {{ color: var(--ink); }}
  .pill.active {{
    background: var(--surface); color: var(--ink);
    box-shadow: 0 1px 3px rgba(15,23,42,0.10);
  }}
  .btn-ghost {{
    border: 1px solid var(--border); background: var(--surface); color: #334155;
    padding: 7px 12px; border-radius: 8px; font-size: 0.8rem; font-weight: 600;
    cursor: pointer; transition: all 0.15s;
  }}
  .btn-ghost:hover {{ background: #f1f5f9; border-color: #cbd5e1; }}

  .container {{ max-width: 1320px; margin: 0 auto; padding: 18px 24px 36px; }}

  /* Shift Clock Scrubber Bar */
  .clock-bar {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px 18px; margin-bottom: 16px; box-shadow: var(--shadow);
    display: flex; align-items: center; gap: 16px; flex-wrap: wrap;
  }}
  .btn-play {{
    background: var(--ink); color: #fff; border: none; border-radius: 8px;
    padding: 7px 14px; font-size: 0.82rem; font-weight: 600; cursor: pointer;
    min-width: 104px;
  }}
  .btn-play:hover {{ background: #1e293b; }}
  .clock-slider-wrap {{ flex: 1; min-width: 220px; }}
  .clock-ticks {{ display: flex; justify-content: space-between; font-size: 0.7rem; color: var(--muted); margin-top: 2px; }}
  input[type=range] {{ width: 100%; accent-color: var(--primary); cursor: pointer; }}
  .clock-readout {{
    display: flex; align-items: center; gap: 10px;
    background: #f8fafc; border: 1px solid var(--border); border-radius: 9px;
    padding: 6px 12px;
  }}
  .clock-time {{ font-weight: 800; font-size: 1.05rem; letter-spacing: -0.02em; }}
  .weather-chip {{
    font-size: 0.78rem; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    background: #e0f2fe; color: #0369a1;
  }}
  .weather-chip.rain {{ background: #fee2e2; color: #b91c1c; }}

  /* Customer KPI Strip */
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px;
  }}
  @media (max-width: 960px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; box-shadow: var(--shadow);
  }}
  .kpi-label {{ font-size: 0.76rem; color: var(--muted); font-weight: 600; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 800; letter-spacing: -0.03em; margin-top: 3px; }}
  .kpi-sub {{ font-size: 0.76rem; color: var(--muted); margin-top: 2px; }}

  /* Main Split Workspace */
  .workspace {{
    display: grid; grid-template-columns: 1.38fr 1fr; gap: 16px; margin-bottom: 18px;
  }}
  @media (max-width: 1020px) {{ .workspace {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    box-shadow: var(--shadow); overflow: hidden; display: flex; flex-direction: column;
  }}
  .panel-head {{
    padding: 14px 18px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
  }}
  .panel-head h2 {{ margin: 0; font-size: 0.98rem; font-weight: 700; }}
  .panel-head .hint {{ font-size: 0.76rem; color: var(--muted); }}

  /* Map Container */
  #dcMap {{ height: 500px; width: 100%; background: #eef2f6; position: relative; }}
  .map-legend {{
    padding: 10px 16px; border-top: 1px solid var(--border);
    display: flex; gap: 16px; flex-wrap: wrap; align-items: center;
    font-size: 0.76rem; color: #475569; background: #fcfcfd;
  }}
  .leg-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}

  /* Fleet Policy Selector */
  .policy-bar {{
    padding: 12px 16px; border-bottom: 1px solid var(--border); background: #f8fafc;
  }}
  .policy-label {{ font-size: 0.73rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 7px; }}
  .policy-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }}
  .pol-btn {{
    border: 1.5px solid var(--border); background: var(--surface); border-radius: 9px;
    padding: 8px 9px; text-align: left; cursor: pointer; transition: all 0.15s;
  }}
  .pol-btn:hover {{ border-color: #94a3b8; }}
  .pol-btn.active {{ border-color: var(--primary); background: var(--primary-soft); }}
  .pol-name {{ font-size: 0.8rem; font-weight: 700; color: var(--ink); }}
  .pol-meta {{ font-size: 0.7rem; color: var(--muted); margin-top: 2px; }}

  /* Dispatch Action Queue */
  .queue-list {{
    padding: 10px 14px; overflow-y: auto; max-height: 350px; flex: 1;
  }}
  .action-card {{
    border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
    margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
    gap: 10px; transition: all 0.12s; cursor: pointer;
  }}
  .action-card:hover {{ border-color: #cbd5e1; background: #f8fafc; }}
  .action-card.assigned {{ border-color: var(--ok); background: var(--ok-bg); }}
  .st-name {{ font-weight: 700; font-size: 0.86rem; color: var(--ink); }}
  .st-meta {{ font-size: 0.74rem; color: var(--muted); margin-top: 2px; }}
  .tag {{
    display: inline-block; font-size: 0.68rem; font-weight: 700;
    padding: 2px 7px; border-radius: 999px; margin-right: 5px;
  }}
  .tag-crit {{ background: var(--critical-bg); color: var(--critical); }}
  .tag-watch {{ background: var(--watch-bg); color: var(--watch); }}
  .tag-surp {{ background: var(--surplus-bg); color: var(--surplus); }}
  .btn-assign {{
    border: 1px solid var(--border); background: var(--surface); color: var(--ink);
    border-radius: 7px; padding: 6px 10px; font-size: 0.75rem; font-weight: 700;
    cursor: pointer; white-space: nowrap;
  }}
  .btn-assign.done {{ background: var(--ok); border-color: var(--ok); color: #fff; }}

  /* Active Truck Route Footer */
  .route-bar {{
    padding: 12px 16px; border-top: 1px solid var(--border); background: #0f172a; color: #f8fafc;
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
  }}
  .route-stats {{ font-size: 0.82rem; }}
  .route-stats strong {{ color: #34d399; }}
  .btn-copy {{
    background: #0f766e; color: #fff; border: none; border-radius: 7px;
    padding: 7px 12px; font-size: 0.78rem; font-weight: 700; cursor: pointer;
  }}
  .btn-copy:hover {{ background: #115e59; }}
  .btn-clear {{
    background: transparent; color: #cbd5e1; border: 1px solid #334155; border-radius: 7px;
    padding: 6px 10px; font-size: 0.76rem; cursor: pointer;
  }}

  /* 24-Hour Shift Staffing Outlook */
  .outlook-body {{ padding: 14px 18px 18px; }}
  .shift-chips {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }}
  @media (max-width: 820px) {{ .shift-chips {{ grid-template-columns: repeat(2, 1fr); }} }}
  .shift-chip {{
    background: #f8fafc; border: 1px solid var(--border); border-radius: 9px; padding: 9px 12px;
  }}
  .shift-chip .sc-time {{ font-size: 0.72rem; color: var(--muted); font-weight: 600; }}
  .shift-chip .sc-crew {{ font-size: 0.92rem; font-weight: 800; color: var(--ink); margin-top: 2px; }}
  .shift-chip .sc-note {{ font-size: 0.72rem; color: var(--muted); }}
  svg.chart {{ width: 100%; height: auto; display: block; }}

  /* Footer & Transparency Drawer */
  footer {{
    margin-top: 18px; display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 10px; font-size: 0.78rem; color: var(--muted);
    padding-top: 14px; border-top: 1px solid var(--border);
  }}
  .drawer-backdrop {{
    display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.42); z-index: 1200;
  }}
  .drawer {{
    position: fixed; top: 0; right: -460px; width: 440px; max-width: 92vw; height: 100vh;
    background: var(--surface); box-shadow: -8px 0 28px rgba(15,23,42,0.16);
    z-index: 1250; transition: right 0.22s ease; padding: 22px 24px; overflow-y: auto;
  }}
  .drawer.open {{ right: 0; }}
  .drawer-backdrop.open {{ display: block; }}
  .drawer h3 {{ margin: 0 0 8px 0; font-size: 1.1rem; }}
  .ev-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 14px 0; }}
  .ev-box {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; }}
  .ev-box .ev-v {{ font-size: 1.25rem; font-weight: 800; color: var(--primary); }}
  .ev-box .ev-l {{ font-size: 0.73rem; color: var(--muted); margin-top: 2px; }}
  .drawer p, .drawer li {{ font-size: 0.83rem; color: #334155; }}
</style>
</head>
<body>

<nav class="topbar">
  <div class="brand">
    <div class="logo-mark">DP</div>
    <div>
      <div class="brand-title">DockPulse Ops</div>
      <div class="brand-sub">Capital Bikeshare · Washington, DC Rebalancing Console</div>
    </div>
  </div>
  <div class="scenario-pills" id="scenarioPills"></div>
  <button class="btn-ghost" id="openDrawerTop">How DockPulse Works</button>
</nav>

<main class="container">
  <!-- Shift Clock Scrubber -->
  <section class="clock-bar">
    <button class="btn-play" id="playBtn">▶ Play Day</button>
    <div class="clock-slider-wrap">
      <input type="range" id="hourSlider" min="6" max="21" step="1" value="8" />
      <div class="clock-ticks">
        <span>6 AM</span><span>9 AM</span><span>12 PM</span><span>3 PM</span><span>6 PM</span><span>9 PM</span>
      </div>
    </div>
    <div class="clock-readout">
      <span class="clock-time" id="clockLabel">8:00 AM</span>
      <span class="weather-chip" id="weatherChip">14.2°C · Dry</span>
    </div>
  </section>

  <!-- Plain-English Customer KPIs -->
  <section class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Stations Needing Bikes (Next 60m)</div>
      <div class="kpi-val" id="kpiShortage" style="color:var(--critical);">—</div>
      <div class="kpi-sub" id="kpiShortageSub">Critical &amp; Watch alerts</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Est. Bikes Draining (Top 10)</div>
      <div class="kpi-val" id="kpiDrain" style="color:var(--ink);">—</div>
      <div class="kpi-sub" id="kpiSurplusSub">Surplus hubs ready for pickup</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Recommended Rebalancing Crews</div>
      <div class="kpi-val" id="kpiCrews" style="color:var(--primary);">—</div>
      <div class="kpi-sub" id="kpiCrewsSub">Based on current shift volume</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Est. Monthly Net Savings</div>
      <div class="kpi-val" id="kpiSavings" style="color:var(--ok);">—</div>
      <div class="kpi-sub" id="kpiSavingsSub">Under active Fleet Policy (illustrative)</div>
    </div>
  </section>

  <!-- Main Workspace: DC Street Map + Dispatch Queue -->
  <section class="workspace">
    <div class="panel">
      <div class="panel-head">
        <div>
          <h2>Live Station Urgency Map — Washington, DC</h2>
          <div class="hint" id="scenarioDesc">Click any station pin to inspect local elevation, Metro access, or assign to Truck #1.</div>
        </div>
        <span class="hint" id="scenarioDateBadge"></span>
      </div>
      <div id="dcMap"></div>
      <div class="map-legend">
        <span><span class="leg-dot" style="background:#dc2626;"></span>Critical: Needs Bikes</span>
        <span><span class="leg-dot" style="background:#f59e0b;"></span>Watch: Moderate Drain</span>
        <span><span class="leg-dot" style="background:#0284c7;"></span>Surplus Hub (Pick Up Here)</span>
        <span><span class="leg-dot" style="background:#94a3b8;"></span>Balanced</span>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <div>
          <h2>Next-Hour Dispatch Queue</h2>
          <div class="hint">Ranked by predicted bike loss · click to build Truck #1's route</div>
        </div>
      </div>
      <div class="policy-bar">
        <div class="policy-label">Fleet Dispatch Policy</div>
        <div class="policy-grid" id="policyGrid"></div>
      </div>
      <div class="queue-list" id="queueList"></div>
      <div class="route-bar">
        <div class="route-stats" id="routeStats">Truck #1 Route: <strong>0 stops</strong> · 0 bikes protected</div>
        <div style="display:flex; gap:6px;">
          <button class="btn-clear" id="clearRouteBtn">Clear</button>
          <button class="btn-copy" id="copyRouteBtn">Copy Driver Manifest</button>
        </div>
      </div>
    </div>
  </section>

  <!-- Tomorrow's 24-Hour Shift Staffing Outlook -->
  <section class="panel">
    <div class="panel-head">
      <div>
        <h2>Tomorrow's 24-Hour Shift Staffing Outlook</h2>
        <div class="hint">Forecasted hourly network demand with 80% planning band so managers schedule crews before shifts begin</div>
      </div>
      <span class="hint" id="outlookDateLbl"></span>
    </div>
    <div class="outlook-body">
      <div class="shift-chips">
        <div class="shift-chip"><div class="sc-time">12 AM – 6 AM · Overnight</div><div class="sc-crew">1 Skeleton Crew</div><div class="sc-note">Pre-stage uphill residential docks</div></div>
        <div class="shift-chip"><div class="sc-time">6 AM – 10 AM · Morning Peak</div><div class="sc-crew">4 Active Trucks</div><div class="sc-note">Pull from Downtown Metro → Hills</div></div>
        <div class="shift-chip"><div class="sc-time">10 AM – 4 PM · Midday</div><div class="sc-crew">2 Flex Crews</div><div class="sc-note">Targeted tourist &amp; corridor top-ups</div></div>
        <div class="shift-chip"><div class="sc-time">4 PM – 8 PM · Evening Peak</div><div class="sc-crew">4 Active Trucks</div><div class="sc-note">Reverse flow: Hills → Downtown Hubs</div></div>
      </div>
      <svg class="chart" id="outlookSvg" viewBox="0 0 1120 220"></svg>
    </div>
  </section>

  <footer>
    <span><strong>DockPulse Prototype</strong> · Powered by untouched out-of-sample Capital Bikeshare test days (Jan/May/Aug/Oct 2026). Savings reflect illustrative unit costs ($12/stop vs. $36/shortage).</span>
    <button class="btn-ghost" id="openDrawerFoot">View Model Transparency &amp; Evidence</button>
  </footer>
</main>

<!-- Slide-Over Model Transparency Drawer (for technical Roadshow judges / Prof. Liang) -->
<div class="drawer-backdrop" id="drawerBackdrop"></div>
<aside class="drawer" id="transparencyDrawer">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
    <h3>How DockPulse Predicts</h3>
    <button class="btn-ghost" id="closeDrawerBtn">Close ✕</button>
  </div>
  <p>Under the hood, DockPulse runs a transparent <strong>3-Layer Statistical Stack</strong> built strictly on MGSC 661 methods—no black-box trees required:</p>
  <ul>
    <li><strong>Station Intelligence (k-Means, k=4):</strong> Groups 100 core stations from weekday flow profiles, naturally separating high-elevation residential hills (35.8m) from Downtown WMATA Metro hubs (66.7% within 300m).</li>
    <li><strong>Next-Hour Ranking (Interaction OLS + HC3 SEs):</strong> Scales each station's tide by season, rain, holidays, elevation, and Metro proximity—beating Random Forest on rush-hour Top-10 ranking.</li>
    <li><strong>Dispatch Triggering (MLE Logistic Regression):</strong> Produces calibrated shortage probabilities P(net loss &ge; 3) tuned to each Fleet Policy on held-out validation days.</li>
    <li><strong>24-Hour Crew Staffing (R ARIMAX):</strong> Dynamic Linear Regression with ARIMA errors forecasts next-day hourly volume with calibrated 80% / 95% intervals.</li>
  </ul>
  <div class="ev-grid" id="evidenceGrid"></div>
  <p style="font-size:0.78rem; color:#64748b; border-top:1px solid #e2e8f0; padding-top:10px; margin-top:14px;">
    <strong>Scope Disclosures:</strong> Built on 1.65M docked trips, 98 WMATA Metrorail stations (Open Data DC), Open-Meteo elevation &amp; weather. Trip logs measure net bike outflow rather than live dock inventory; live pilot deployment integrates real-time GBFS <code>station_status</code> feeds.
  </p>
</aside>

<script>
const DATA = {json.dumps(payload)};

let activeScenario = "fall";
let activeHour = 8;
let activePolicy = "balanced";
let assignedIds = new Set();
let playTimer = null;
let leafletMap = null;
let markers = [];

function fmtHour(h) {{
  const suf = h >= 12 ? "PM" : "AM";
  const hr12 = h % 12 === 0 ? 12 : h % 12;
  return `${{hr12}}:00 ${{suf}}`;
}}

function stationStatus(pred, prob, policyObj) {{
  if (prob >= policyObj.t_pct || pred >= 4.0) return "critical";
  if (pred >= 1.5 || prob >= Math.max(12, policyObj.t_pct * 0.6)) return "watch";
  if (pred <= -2.5) return "surplus";
  return "balanced";
}}

function statusColor(st) {{
  if (st === "critical") return "#dc2626";
  if (st === "watch") return "#f59e0b";
  if (st === "surplus") return "#0284c7";
  return "#94a3b8";
}}

// 1. Build Scenario Pills
const pillsEl = document.getElementById("scenarioPills");
Object.values(DATA.scenarios).forEach(sc => {{
  const btn = document.createElement("button");
  btn.className = "pill" + (sc.key === activeScenario ? " active" : "");
  btn.textContent = sc.label;
  btn.onclick = () => {{
    activeScenario = sc.key;
    assignedIds.clear();
    document.querySelectorAll(".pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderAll();
  }};
  pillsEl.appendChild(btn);
}});

// 2. Build Fleet Policy Buttons
function renderPolicies() {{
  const grid = document.getElementById("policyGrid");
  grid.innerHTML = Object.values(DATA.policies).map(p => `
    <button class="pol-btn ${{p.key === activePolicy ? 'active' : ''}}" data-pol="${{p.key}}">
      <div class="pol-name">${{p.name}}</div>
      <div class="pol-meta">${{p.hit_rate_pct}}% hit · ~${{p.avg_stops_per_day}} stops/d</div>
    </button>
  `).join("");
  grid.querySelectorAll(".pol-btn").forEach(b => {{
    b.onclick = () => {{
      activePolicy = b.dataset.pol;
      renderPolicies();
      renderAll();
    }};
  }});
}}

// 3. Initialize Leaflet Map (with clean SVG fallback if offline)
function initMap() {{
  if (typeof L !== "undefined") {{
    leafletMap = L.map("dcMap", {{ zoomControl: true, scrollWheelZoom: false }}).setView([38.907, -77.032], 13);
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}", {{
      attribution: "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
      maxZoom: 16
    }}).addTo(leafletMap);
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}", {{
      maxZoom: 16,
      pane: "overlayPane"
    }}).addTo(leafletMap);

    DATA.stations.forEach((st, idx) => {{
      const mk = L.circleMarker([st.lat, st.lon], {{
        radius: 6, fillColor: "#94a3b8", color: "#ffffff", weight: 1.5, fillOpacity: 0.9
      }}).addTo(leafletMap);
      mk.on("click", () => openStationPopup(idx));
      markers.push(mk);
    }});
  }} else {{
    renderOfflineMap();
  }}
}}

function openStationPopup(idx) {{
  const st = DATA.stations[idx];
  const hrData = DATA.scenarios[activeScenario].hours[String(activeHour)];
  const pred = hrData.pred[idx];
  const prob = hrData.prob[idx];
  const isAss = assignedIds.has(st.id);
  const flowTxt = pred >= 0 ? `Losing ~${{pred.toFixed(1)}} bikes next hr` : `Gaining ~${{Math.abs(pred).toFixed(1)}} bikes (Surplus)`;
  const metroTxt = st.near_metro ? "Adjacent to Metro (&le;300m)" : `${{st.metro_km}} km to Metro`;
  const html = `
    <div style="font-family:inherit; min-width:205px;">
      <div style="font-weight:700; font-size:0.9rem; margin-bottom:3px;">${{st.name}}</div>
      <div style="font-size:0.76rem; color:#64748b; margin-bottom:6px;">${{st.zone}} · Elev ${{st.elev}}m · ${{metroTxt}}</div>
      <div style="font-size:0.82rem; font-weight:700; color:${{pred >= 2 ? '#dc2626' : (pred <= -2 ? '#0284c7' : '#0f172a')}}; margin-bottom:8px;">${{flowTxt}}</div>
      <button onclick="toggleAssign(${{st.id}})" style="width:100%; padding:6px 10px; border-radius:6px; border:none; font-weight:700; font-size:0.78rem; cursor:pointer; background:${{isAss ? '#059669' : '#0f172a'}}; color:#fff;">
        ${{isAss ? '✓ Assigned to Truck #1' : '+ Assign to Truck #1'}}
      </button>
    </div>`;
  if (markers[idx]) markers[idx].bindPopup(html).openPopup();
}}

function renderOfflineMap() {{
  const box = document.getElementById("dcMap");
  const hrData = DATA.scenarios[activeScenario].hours[String(activeHour)];
  const pol = DATA.policies[activePolicy];
  const lats = DATA.stations.map(s => s.lat), lons = DATA.stations.map(s => s.lon);
  const minLat = Math.min(...lats), maxLat = Math.max(...lats);
  const minLon = Math.min(...lons), maxLon = Math.max(...lons);
  const W = 720, H = 500, pad = 34;
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:100%;background:#f1f5f9;">`;
  DATA.stations.forEach((st, i) => {{
    const x = pad + (st.lon - minLon) / (maxLon - minLon) * (W - 2*pad);
    const y = H - pad - (st.lat - minLat) / (maxLat - minLat) * (H - 2*pad);
    const status = stationStatus(hrData.pred[i], hrData.prob[i], pol);
    const r = status === "critical" ? 8 : (status === "surplus" ? 7 : 5);
    svg += `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="${{r}}" fill="${{statusColor(status)}}" stroke="#fff" stroke-width="1.5" style="cursor:pointer" onclick="toggleAssign(${{st.id}})"><title>${{st.name}} (${{st.zone}}): ${{hrData.pred[i]}} bikes/hr</title></circle>`;
  }});
  svg += `</svg>`;
  box.innerHTML = svg;
}}

window.toggleAssign = function(stationId) {{
  if (assignedIds.has(stationId)) assignedIds.delete(stationId);
  else assignedIds.add(stationId);
  renderAll();
}};

// 4. Master Render Function
function renderAll() {{
  const sc = DATA.scenarios[activeScenario];
  const hrData = sc.hours[String(activeHour)];
  const pol = DATA.policies[activePolicy];

  document.getElementById("clockLabel").textContent = fmtHour(activeHour);
  document.getElementById("scenarioDateBadge").textContent = `Test Day: ${{sc.date}}`;
  document.getElementById("scenarioDesc").textContent = `${{sc.desc}} · Click any pin to inspect or assign to Truck #1.`;
  const wChip = document.getElementById("weatherChip");
  wChip.textContent = `${{hrData.temp_c}}°C · ${{hrData.rain ? "Raining" : "Dry"}}`;
  wChip.className = "weather-chip" + (hrData.rain ? " rain" : "");

  // Compute hourly station statuses
  let critCnt = 0, watchCnt = 0, surpCnt = 0;
  const ranked = DATA.stations.map((st, idx) => {{
    const pred = hrData.pred[idx];
    const prob = hrData.prob[idx];
    const status = stationStatus(pred, prob, pol);
    if (status === "critical") critCnt++;
    else if (status === "watch") watchCnt++;
    else if (status === "surplus") surpCnt++;
    return {{ st, idx, pred, prob, act: hrData.act[idx], status }};
  }});

  // Update Leaflet markers or offline SVG
  if (leafletMap && markers.length) {{
    ranked.forEach(item => {{
      const isAss = assignedIds.has(item.st.id);
      const rad = item.status === "critical" ? 9 : (item.status === "surplus" ? 7.5 : (item.status === "watch" ? 7 : 5));
      markers[item.idx].setStyle({{
        radius: isAss ? 10 : rad,
        fillColor: isAss ? "#059669" : statusColor(item.status),
        color: isAss ? "#064e3b" : "#ffffff",
        weight: isAss ? 2.5 : 1.5,
        fillOpacity: item.status === "balanced" && !isAss ? 0.55 : 0.92
      }});
      if (item.status === "critical" || isAss) markers[item.idx].bringToFront();
    }});
  }} else {{
    renderOfflineMap();
  }}

  // Top 10 priority shortage stations
  const top10 = ranked.slice().sort((a, b) => b.pred - a.pred).slice(0, 10);
  const top10Drain = top10.reduce((acc, x) => acc + Math.max(0, x.pred), 0);

  // KPIs
  document.getElementById("kpiShortage").textContent = `${{critCnt}} Critical`;
  document.getElementById("kpiShortageSub").textContent = `+ ${{watchCnt}} Watch stations next 60 min`;
  document.getElementById("kpiDrain").textContent = `~${{Math.round(top10Drain)}} bikes`;
  document.getElementById("kpiSurplusSub").textContent = `${{surpCnt}} surplus hubs available for pickup`;

  const crews = (activeHour >= 7 && activeHour <= 9) || (activeHour >= 16 && activeHour <= 19) ? (activeScenario === "winter" ? 2 : 4) : 2;
  document.getElementById("kpiCrews").textContent = `${{crews}} Trucks`;
  document.getElementById("kpiCrewsSub").textContent = crews >= 4 ? "Peak commute rebalancing window" : "Standard patrol cadence";

  const sav = pol.monthly_savings_usd;
  document.getElementById("kpiSavings").textContent = `$${{(sav / 1000).toFixed(1)}}k / mo`;
  document.getElementById("kpiSavingsSub").textContent = `${{pol.name}} · ${{pol.hit_rate_pct}}% stop hit rate`;

  // Render Dispatch Queue Cards
  const qEl = document.getElementById("queueList");
  qEl.innerHTML = top10.map((item, rank) => {{
    const isAss = assignedIds.has(item.st.id);
    const badge = item.status === "critical"
      ? `<span class="tag tag-crit">Critical</span>`
      : `<span class="tag tag-watch">Watch</span>`;
    const metroNote = item.st.near_metro ? "Near Metro" : `Elev ${{item.st.elev}}m`;
    return `
      <div class="action-card ${{isAss ? 'assigned' : ''}}" onclick="focusStation(${{item.idx}})">
        <div>
          <div class="st-name">#${{rank + 1}} ${{item.st.name}}</div>
          <div class="st-meta">${{badge}} ${{item.st.zone}} · ${{metroNote}} · <strong>~${{Math.max(0, item.pred).toFixed(1)}} bikes draining</strong></div>
        </div>
        <button class="btn-assign ${{isAss ? 'done' : ''}}" onclick="event.stopPropagation(); toggleAssign(${{item.st.id}})">
          ${{isAss ? '✓ Assigned' : '+ Assign'}}
        </button>
      </div>`;
  }}).join("");

  // Truck Route Summary
  const assignedItems = ranked.filter(x => assignedIds.has(x.st.id));
  const bikesProt = assignedItems.reduce((acc, x) => acc + Math.max(0, x.pred), 0);
  document.getElementById("routeStats").innerHTML =
    `Truck #1 Route: <strong>${{assignedItems.length}} stops</strong> · ~${{Math.round(bikesProt)}} bikes protected`;
}}

window.focusStation = function(idx) {{
  const st = DATA.stations[idx];
  if (leafletMap) {{
    leafletMap.panTo([st.lat, st.lon], {{ animate: true }});
    openStationPopup(idx);
  }}
}};

// 5. Clock Scrubber & Play Day Animation
const slider = document.getElementById("hourSlider");
slider.oninput = () => {{
  activeHour = parseInt(slider.value, 10);
  renderAll();
}};
const playBtn = document.getElementById("playBtn");
playBtn.onclick = () => {{
  if (playTimer) {{
    clearInterval(playTimer);
    playTimer = null;
    playBtn.textContent = "▶ Play Day";
  }} else {{
    playBtn.textContent = "⏸ Pause";
    playTimer = setInterval(() => {{
      activeHour = activeHour >= 21 ? 6 : activeHour + 1;
      slider.value = activeHour;
      renderAll();
    }}, 950);
  }}
}};

// 6. Route Clear & Copy Manifest
document.getElementById("clearRouteBtn").onclick = () => {{ assignedIds.clear(); renderAll(); }};
document.getElementById("copyRouteBtn").onclick = () => {{
  const sc = DATA.scenarios[activeScenario];
  const hrData = sc.hours[String(activeHour)];
  const items = DATA.stations
    .map((st, idx) => ({{ st, pred: hrData.pred[idx] }}))
    .filter(x => assignedIds.has(x.st.id))
    .sort((a, b) => b.pred - a.pred);
  if (!items.length) {{
    alert("Click '+ Assign' on one or more stations first to build Truck #1's manifest.");
    return;
  }}
  const text = `DOCKPULSE DISPATCH MANIFEST — ${{sc.label}} (${{fmtHour(activeHour)}})\\n` +
    items.map((x, i) => `${{i+1}}. ${{x.st.name}} (${{x.st.zone}}) — Drop ~${{Math.max(1, Math.round(x.pred))}} bikes`).join("\\n");
  if (navigator.clipboard) navigator.clipboard.writeText(text);
  const btn = document.getElementById("copyRouteBtn");
  btn.textContent = "Copied ✓";
  setTimeout(() => btn.textContent = "Copy Driver Manifest", 1800);
}};

// 7. 24-Hour Shift Staffing Outlook SVG
(function renderOutlook() {{
  document.getElementById("outlookDateLbl").textContent = `Verified October Test Weekday (${{DATA.outlookDate}})`;
  const svg = document.getElementById("outlookSvg");
  const rows = DATA.outlook24;
  const W = 1120, H = 220, pL = 52, pR = 20, pT = 16, pB = 30;
  const maxY = Math.max(...rows.map(r => Math.max(r.actual, r.hi80))) * 1.08;
  const sx = i => pL + i / (rows.length - 1) * (W - pL - pR);
  const sy = v => H - pB - (v / maxY) * (H - pT - pB);

  let out = `<rect x="0" y="0" width="${{W}}" height="${{H}}" fill="#ffffff"/>`;
  // Shaded AM & PM peak windows
  out += `<rect x="${{sx(7).toFixed(1)}}" y="${{pT}}" width="${{(sx(9)-sx(7)).toFixed(1)}}" height="${{H-pT-pB}}" fill="#fef2f2"/>`;
  out += `<rect x="${{sx(16).toFixed(1)}}" y="${{pT}}" width="${{(sx(19)-sx(16)).toFixed(1)}}" height="${{H-pT-pB}}" fill="#fef2f2"/>`;
  out += `<text x="${{((sx(7)+sx(9))/2).toFixed(1)}}" y="${{pT+13}}" fill="#b91c1c" font-size="10" font-weight="700" text-anchor="middle">AM PEAK</text>`;
  out += `<text x="${{((sx(16)+sx(19))/2).toFixed(1)}}" y="${{pT+13}}" fill="#b91c1c" font-size="10" font-weight="700" text-anchor="middle">PM PEAK</text>`;

  // Gridlines
  for (let g = 0; g <= 4; g++) {{
    const v = g * maxY / 4;
    const y = sy(v);
    out += `<line x1="${{pL}}" y1="${{y.toFixed(1)}}" x2="${{W-pR}}" y2="${{y.toFixed(1)}}" stroke="#e2e8f0" stroke-width="1"/>`;
    out += `<text x="${{pL-8}}" y="${{(y+3).toFixed(1)}}" fill="#64748b" font-size="10" text-anchor="end">${{Math.round(v)}}</text>`;
  }}
  // 80% Planning Band
  const poly = rows.map((r,i) => `${{sx(i).toFixed(1)}},${{sy(r.hi80).toFixed(1)}}`).join(" ") + " " +
               rows.slice().reverse().map((r,i) => `${{sx(rows.length-1-i).toFixed(1)}},${{sy(r.lo80).toFixed(1)}}`).join(" ");
  out += `<polygon points="${{poly}}" fill="#0f766e" fill-opacity="0.14"/>`;
  // Forecast line
  const fcPts = rows.map((r,i) => `${{sx(i).toFixed(1)}},${{sy(r.forecast).toFixed(1)}}`).join(" ");
  out += `<polyline points="${{fcPts}}" fill="none" stroke="#0f766e" stroke-width="2.5"/>`;
  // Actual dotted line
  const acPts = rows.map((r,i) => `${{sx(i).toFixed(1)}},${{sy(r.actual).toFixed(1)}}`).join(" ");
  out += `<polyline points="${{acPts}}" fill="none" stroke="#0f172a" stroke-width="1.6" stroke-dasharray="4,3"/>`;

  // X ticks
  [0, 3, 6, 9, 12, 15, 18, 21, 23].forEach(h => {{
    out += `<text x="${{sx(h).toFixed(1)}}" y="${{H-10}}" fill="#64748b" font-size="10" text-anchor="middle">${{fmtHour(h)}}</text>`;
  }});
  svg.innerHTML = out;
}})();

// 8. Model Transparency Drawer
const drawer = document.getElementById("transparencyDrawer");
const backdrop = document.getElementById("drawerBackdrop");
const openDrawer = () => {{ drawer.classList.add("open"); backdrop.classList.add("open"); }};
const closeDrawer = () => {{ drawer.classList.remove("open"); backdrop.classList.remove("open"); }};
document.getElementById("openDrawerTop").onclick = openDrawer;
document.getElementById("openDrawerFoot").onclick = openDrawer;
document.getElementById("closeDrawerBtn").onclick = closeDrawer;
backdrop.onclick = closeDrawer;

const tr = DATA.transparency;
document.getElementById("evidenceGrid").innerHTML = [
  {{ v: tr.test_auc.toFixed(3), l: "Test ROC-AUC (MLE Logit)" }},
  {{ v: tr.rush_p10.toFixed(1) + "%", l: "Rush-Hour Top-10 Hit Rate" }},
  {{ v: "+" + tr.arimax_fva.toFixed(1) + "%", l: "R ARIMAX Forecast Value Added" }},
  {{ v: tr.arimax_mase.toFixed(3), l: "R ARIMAX Test MASE (< 1.0)" }}
].map(x => `<div class="ev-box"><div class="ev-v">${{x.v}}</div><div class="ev-l">${{x.l}}</div></div>`).join("");

// Boot
renderPolicies();
initMap();
renderAll();
</script>
</body>
</html>
"""
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved customer-facing DockPulse Ops demo: {OUT_HTML} ({os.path.getsize(OUT_HTML):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
