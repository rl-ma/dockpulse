#!/usr/bin/env python3
"""
Step 1: Multi-Source Data Ingestion, Cleaning, Leakage-Safe Splitting & EDA
MGSC 661 Group 12 — DockPulse (Capital Bikeshare Rebalancing Intelligence)

Data sources:
  1. Capital Bikeshare trip logs (4 seasonal months: Jan, May, Aug, Oct 2026)
  2. GBFS station_information.json (all stations -> capacity, downtown dist, 500m neighbor density)
  3. Open Data DC WMATA Metrorail GeoJSON (nearest Metro distance & 300m/500m transit density)
  4. Open-Meteo Elevation API (station elevation_m & relative elevation -> downhill asymmetry)
  5. Open-Meteo Historical Weather API (temp_c, apparent_temp_c, precip_mm, snowfall_cm, wind_kmh, is_day)
  6. US Federal Holidays calendar
"""

import json
import math
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
TAB_DIR = os.path.join(ROOT, "outputs", "tables")

for d in (RAW_DIR, PROC_DIR, FIG_DIR, TAB_DIR):
    os.makedirs(d, exist_ok=True)

TARGET_MONTHS = ["202601", "202605", "202608", "202610"]
SEASON_MAP = {1: "winter", 5: "spring", 8: "summer", 10: "fall"}
N_STATIONS = 100
TRAIN_LAST_DAY = 21
VAL_LAST_DAY = 25

DC_LAT, DC_LON = 38.9072, -77.0369
FARRAGUT_LAT, FARRAGUT_LON = 38.9022, -77.0390  # Downtown DC CBD core

S3_BASE = "https://s3.amazonaws.com/capitalbikeshare-data"
GBFS_URL = "https://gbfs.lyft.com/gbfs/2.3/dca-cabi/en/station_information.json"
METRO_URL = (
    "https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/"
    "Transportation_Rail_Bus_WebMercator/MapServer/51/query"
    "?where=1%3D1&outFields=*&f=geojson"
)
ELEV_URL = "https://api.open-meteo.com/v1/elevation"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance in kilometers."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def split_of(ts_series):
    d = ts_series.dt.day
    return np.select([d <= TRAIN_LAST_DAY, d <= VAL_LAST_DAY], ["train", "val"], default="test")


def fetch_json(url, cache_path, timeout=60):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    req = urllib.request.Request(url, headers={"User-Agent": "MGSC661-DockPulse/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def resolve_and_download_trips():
    """Download the 4 seasonal Capital Bikeshare CSVs (using 2026 if on S3, else latest available year)."""
    # First check if target CSVs already exist locally
    local_ok = all(
        os.path.exists(os.path.join(RAW_DIR, f"{m}-capitalbikeshare-tripdata.csv"))
        for m in TARGET_MONTHS
    )
    if local_ok:
        return [os.path.join(RAW_DIR, f"{m}-capitalbikeshare-tripdata.csv") for m in TARGET_MONTHS]

    # Query S3 bucket index to see exact available keys
    print("Checking Capital Bikeshare S3 bucket index...", flush=True)
    keys = []
    marker = ""
    while True:
        url = f"{S3_BASE}/?list-type=2" + (f"&continuation-token={urllib.request.quote(marker)}" if marker else "")
        with urllib.request.urlopen(url, timeout=60) as resp:
            root = ET.fromstring(resp.read())
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for el in root.findall("s3:Contents/s3:Key", ns):
            keys.append(el.text)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            marker = root.find("s3:NextContinuationToken", ns).text
        else:
            break

    # Prefer 2026, fall back to 2025 or 2024 if a 2026 month isn't published yet
    chosen_keys = []
    for m in TARGET_MONTHS:
        cand = f"{m}-capitalbikeshare-tripdata.zip"
        if cand in keys:
            chosen_keys.append((m, cand))
        else:
            # Try same month in 2025, then 2024
            mm = m[4:]
            found = None
            for yr in ("2025", "2024"):
                alt = f"{yr}{mm}-capitalbikeshare-tripdata.zip"
                if alt in keys:
                    found = (f"{yr}{mm}", alt)
                    break
            if found is None:
                raise FileNotFoundError(f"Could not find Capital Bikeshare zip for month {mm} in S3 bucket.")
            chosen_keys.append(found)

    print("Selected S3 trip archives:", [k for _, k in chosen_keys], flush=True)
    csv_paths = []
    for ym, key in chosen_keys:
        zip_path = os.path.join(RAW_DIR, key)
        csv_path = os.path.join(RAW_DIR, f"{ym}-capitalbikeshare-tripdata.csv")
        if not os.path.exists(csv_path):
            if not os.path.exists(zip_path):
                print(f"Downloading {key}...", flush=True)
                urllib.request.urlretrieve(f"{S3_BASE}/{key}", zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                members = [n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
                if not members:
                    raise RuntimeError(f"No CSV inside {zip_path}")
                with zf.open(members[0]) as src, open(csv_path, "wb") as dst:
                    dst.write(src.read())
            print(f"Extracted {csv_path}", flush=True)
        csv_paths.append(csv_path)
    return csv_paths


def main():
    csv_paths = resolve_and_download_trips()
    loaded_ym = [os.path.basename(p)[:6] for p in csv_paths]
    print(f"Loading {len(csv_paths)} monthly CSVs: {loaded_ym}", flush=True)

    trips = pd.concat([pd.read_csv(p, low_memory=False) for p in csv_paths], ignore_index=True)
    trips["started_at"] = pd.to_datetime(trips["started_at"], format="mixed")
    trips["ended_at"] = pd.to_datetime(trips["ended_at"], format="mixed")
    n_raw = len(trips)
    print(f"Raw trips loaded: {n_raw:,}", flush=True)

    # 1. Missingness audit
    miss_df = pd.DataFrame({
        "column": trips.columns,
        "missing_count": trips.isna().sum().values,
        "missing_pct": (trips.isna().mean().values * 100).round(2),
    })
    miss_df.to_csv(os.path.join(TAB_DIR, "01_raw_missingness.csv"), index=False)

    # 2. Data quality & cleaning
    no_station = trips["start_station_id"].isna() | trips["end_station_id"].isna()
    dockless_ebike_share = (trips.loc[no_station, "rideable_type"] == "electric_bike").mean()
    trips["duration_min"] = (trips["ended_at"] - trips["started_at"]).dt.total_seconds() / 60.0
    n_nonpos = int((trips["duration_min"] <= 0).sum())
    n_over24h = int((trips["duration_min"] > 24 * 60).sum())

    periods = [pd.Period(m, "M") for m in loaded_ym]
    in_period = trips["started_at"].dt.to_period("M").isin(periods)
    n_out_period = int((~in_period).sum())

    clean = trips[
        (~no_station)
        & trips["duration_min"].between(0, 24 * 60, inclusive="right")
        & in_period
    ].copy()
    clean["start_station_id"] = pd.to_numeric(clean["start_station_id"], errors="coerce")
    clean["end_station_id"] = pd.to_numeric(clean["end_station_id"], errors="coerce")
    clean = clean.dropna(subset=["start_station_id", "end_station_id"]).copy()
    clean["start_station_id"] = clean["start_station_id"].astype("int64")
    clean["end_station_id"] = clean["end_station_id"].astype("int64")
    n_clean = len(clean)

    audit = pd.DataFrame([
        {"step": "Raw trips (4 seasonal months)", "rows": n_raw, "pct_of_raw": 100.0},
        {"step": "Missing start or end station (dockless e-bikes)", "rows": int(no_station.sum()), "pct_of_raw": round(no_station.mean() * 100, 2)},
        {"step": "Duration <= 0 min", "rows": n_nonpos, "pct_of_raw": round(n_nonpos / n_raw * 100, 4)},
        {"step": "Duration > 24 hours", "rows": n_over24h, "pct_of_raw": round(n_over24h / n_raw * 100, 4)},
        {"step": "Started outside study months", "rows": n_out_period, "pct_of_raw": round(n_out_period / n_raw * 100, 4)},
        {"step": "Final cleaned docked trips", "rows": n_clean, "pct_of_raw": round(n_clean / n_raw * 100, 2)},
    ])
    audit.to_csv(os.path.join(TAB_DIR, "01_cleaning_audit.csv"), index=False)
    print(f"Cleaned trips: {n_clean:,} ({n_clean / n_raw:.1%}); dockless e-bike share of missing-station trips: {dockless_ebike_share:.1%}", flush=True)

    # 3. Aggregate to station-hour
    clean["start_hour"] = clean["started_at"].dt.floor("h")
    clean["end_hour"] = clean["ended_at"].dt.floor("h")
    clean["is_casual"] = (clean["member_casual"] == "casual").astype(int)
    clean["is_ebike"] = (clean["rideable_type"] == "electric_bike").astype(int)

    dep = (
        clean.groupby(["start_station_id", "start_hour"])
        .agg(
            departures=("ride_id", "size"),
            casual_dep=("is_casual", "sum"),
            ebike_dep=("is_ebike", "sum"),
        )
        .rename_axis(["station_id", "hour"])
    )
    arr = (
        clean.groupby(["end_station_id", "end_hour"])
        .size()
        .rename("arrivals")
        .rename_axis(["station_id", "hour"])
    )

    # Top-100 stations selected STRICTLY on training days (days 8-21)
    def is_train_idx(idx):
        hrs = idx.get_level_values("hour").to_series()
        d = hrs.dt.day
        return ((d >= 8) & (d <= TRAIN_LAST_DAY)).to_numpy()

    activity = (
        dep.loc[is_train_idx(dep.index), "departures"]
        .groupby("station_id")
        .sum()
        .add(arr.loc[is_train_idx(arr.index)].groupby("station_id").sum(), fill_value=0)
        .sort_values(ascending=False)
    )
    top_ids = activity.head(N_STATIONS).index
    top_share = activity.head(N_STATIONS).sum() / activity.sum()
    print(f"Top {N_STATIONS} of {len(activity)} stations account for {top_share:.1%} of training-day activity.", flush=True)

    # Complete station x hour grid
    hours = pd.DatetimeIndex(
        np.concatenate([pd.date_range(p.start_time, p.end_time.floor("h"), freq="h") for p in periods])
    )
    grid = pd.MultiIndex.from_product([top_ids, hours], names=["station_id", "hour"])
    sh = (
        pd.DataFrame(index=grid)
        .join(dep)
        .join(arr)
        .fillna(0)
        .astype(int)
        .reset_index()
        .sort_values(["station_id", "hour"])
    )
    sh["net_loss"] = sh["departures"] - sh["arrivals"]
    sh["casual_share"] = (sh["casual_dep"] / sh["departures"]).fillna(0.0)
    sh["ebike_share"] = (sh["ebike_dep"] / sh["departures"]).fillna(0.0)
    sh = sh.drop(columns=["casual_dep", "ebike_dep"])
    sh["month_key"] = sh["hour"].dt.to_period("M").astype(str)
    sh["season"] = sh["hour"].dt.month.map(SEASON_MAP)

    # 4. Target & Lag features (within station & month so lags never cross month gaps)
    g_net = sh.groupby(["station_id", "month_key"])["net_loss"]
    sh["target_next_net_loss"] = g_net.shift(-1)
    sh["net_lag0"] = sh["net_loss"]
    sh["net_lag1"] = g_net.shift(1)
    sh["net_lag2"] = g_net.shift(2)
    sh["net_lag3"] = g_net.shift(3)
    sh["net_sum_3h"] = sh["net_lag0"] + sh["net_lag1"] + sh["net_lag2"]
    sh["net_lag_1w"] = g_net.shift(168 - 1)
    sh["dep_lag_1w"] = sh.groupby(["station_id", "month_key"])["departures"].shift(168 - 1)

    sh["target_hour"] = sh["hour"] + pd.Timedelta(hours=1)
    sh["t_dow"] = sh["target_hour"].dt.dayofweek
    sh["t_hod"] = sh["target_hour"].dt.hour

    # Historical average baseline (training days only!)
    train_for_hist = (
        (sh["target_hour"].dt.day >= 8)
        & (sh["target_hour"].dt.day <= TRAIN_LAST_DAY)
        & sh["net_lag_1w"].notna()
        & sh["target_next_net_loss"].notna()
    )
    hist = (
        sh.loc[train_for_hist]
        .groupby(["station_id", "t_dow", "t_hod"])["target_next_net_loss"]
        .mean()
        .rename("baseline_hist_avg")
    )
    sh = sh.join(hist, on=["station_id", "t_dow", "t_hod"])

    # 5. Calendar & Federal Holidays
    start_dt, end_dt = periods[0].start_time, periods[-1].end_time
    holidays = USFederalHolidayCalendar().holidays(start_dt, end_dt)
    sh["hour_of_day"] = sh["t_hod"]
    sh["day_of_week"] = sh["t_dow"]
    sh["is_weekend"] = (sh["t_dow"] >= 5).astype(int)
    sh["is_holiday"] = sh["target_hour"].dt.normalize().isin(holidays).astype(int)
    sh["month"] = sh["target_hour"].dt.month
    sh = sh.drop(columns=["t_dow", "t_hod"])

    # 6. External Dataset A: Full-Network GBFS Station Info + Spatial Density
    print("Fetching GBFS station_information.json...", flush=True)
    gbfs_raw = fetch_json(GBFS_URL, os.path.join(RAW_DIR, "gbfs_station_info.json"))
    gbfs = pd.DataFrame(gbfs_raw["data"]["stations"])[["short_name", "name", "lat", "lon", "capacity"]].copy()
    gbfs["station_id"] = pd.to_numeric(gbfs["short_name"], errors="coerce")
    gbfs = gbfs.dropna(subset=["station_id", "lat", "lon"]).astype({"station_id": "int64"}).drop_duplicates("station_id")

    # Fallback coordinates from trips for any unmatched top stations
    trip_coords = clean.groupby("start_station_id")[["start_lat", "start_lng"]].median().rename(
        columns={"start_lat": "lat_fb", "start_lng": "lon_fb"}
    )
    trip_names = clean.groupby("start_station_id")["start_station_name"].agg(lambda s: s.mode().iat[0])

    st_meta = pd.DataFrame({"station_id": top_ids})
    st_meta["station_name"] = st_meta["station_id"].map(trip_names)
    st_meta = st_meta.merge(gbfs[["station_id", "lat", "lon", "capacity"]], on="station_id", how="left")
    st_meta = st_meta.merge(trip_coords, left_on="station_id", right_index=True, how="left")
    st_meta["lat"] = st_meta["lat"].fillna(st_meta["lat_fb"])
    st_meta["lon"] = st_meta["lon"].fillna(st_meta["lon_fb"])
    st_meta["capacity"] = st_meta["capacity"].fillna(st_meta["capacity"].median())
    st_meta = st_meta.drop(columns=["lat_fb", "lon_fb"])

    # Distance to Downtown Core (Farragut Square)
    st_meta["dist_downtown_km"] = haversine_km(
        st_meta["lat"].values, st_meta["lon"].values, FARRAGUT_LAT, FARRAGUT_LON
    )

    # Spatial spillover density against ALL ~800+ GBFS stations
    all_lats = gbfs["lat"].values
    all_lons = gbfs["lon"].values
    all_caps = gbfs["capacity"].fillna(0).values
    all_ids = gbfs["station_id"].values
    nearby_cnt, nearby_docks = [], []
    for row in st_meta.itertuples():
        dists = haversine_km(row.lat, row.lon, all_lats, all_lons)
        mask = (dists <= 0.5) & (all_ids != row.station_id)
        nearby_cnt.append(int(mask.sum()))
        nearby_docks.append(float(all_caps[mask].sum()))
    st_meta["nearby_stations_500m"] = nearby_cnt
    st_meta["nearby_docks_500m"] = nearby_docks

    # 7. External Dataset B: Open Data DC WMATA Metrorail Stations
    print("Fetching Open Data DC WMATA Metrorail GeoJSON...", flush=True)
    metro_raw = fetch_json(METRO_URL, os.path.join(RAW_DIR, "wmata_metro_stations.geojson"))
    metro_pts = []
    for feat in metro_raw.get("features", []):
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates")
        if coords and len(coords) >= 2:
            metro_pts.append((float(coords[1]), float(coords[0])))
    metro_arr = np.array(metro_pts)
    print(f"Loaded {len(metro_arr)} WMATA Metrorail stations.", flush=True)

    d_metro, c_metro500 = [], []
    for row in st_meta.itertuples():
        dm = haversine_km(row.lat, row.lon, metro_arr[:, 0], metro_arr[:, 1])
        d_metro.append(float(dm.min()))
        c_metro500.append(int((dm <= 0.5).sum()))
    st_meta["dist_nearest_metro_km"] = d_metro
    st_meta["near_metro_300m"] = (st_meta["dist_nearest_metro_km"] <= 0.30).astype(int)
    st_meta["metro_count_500m"] = c_metro500

    # 8. External Dataset C: Open-Meteo Station Elevation (100 stations in 1 call)
    print("Fetching Open-Meteo station elevations...", flush=True)
    lat_str = ",".join(f"{x:.5f}" for x in st_meta["lat"])
    lon_str = ",".join(f"{x:.5f}" for x in st_meta["lon"])
    elev_url = f"{ELEV_URL}?latitude={lat_str}&longitude={lon_str}"
    elev_raw = fetch_json(elev_url, os.path.join(RAW_DIR, "station_elevations.json"))
    st_meta["elevation_m"] = [float(e) for e in elev_raw["elevation"]]
    st_meta["rel_elevation_m"] = st_meta["elevation_m"] - st_meta["elevation_m"].median()
    print(
        f"Elevation range: {st_meta['elevation_m'].min():.1f}m to {st_meta['elevation_m'].max():.1f}m "
        f"(median {st_meta['elevation_m'].median():.1f}m)",
        flush=True,
    )

    sh = sh.merge(st_meta, on="station_id", how="left")

    # 9. External Dataset D: Open-Meteo Historical Weather & Daylight
    print("Fetching Open-Meteo hourly weather & daylight...", flush=True)
    weather_frames = []
    for p in periods:
        s_str = p.start_time.strftime("%Y-%m-%d")
        e_str = (p.end_time + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        wurl = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={DC_LAT}&longitude={DC_LON}"
            f"&start_date={s_str}&end_date={e_str}"
            "&hourly=temperature_2m,apparent_temperature,precipitation,snowfall,wind_speed_10m,is_day"
            "&timezone=America%2FNew_York"
        )
        wraw = fetch_json(wurl, os.path.join(RAW_DIR, f"weather_{p.strftime('%Y%m')}.json"))
        wf = pd.DataFrame(wraw["hourly"])
        wf["time"] = pd.to_datetime(wf["time"])
        weather_frames.append(wf)

    w = pd.concat(weather_frames, ignore_index=True).drop_duplicates("time").rename(
        columns={
            "time": "target_hour",
            "temperature_2m": "temp_c",
            "apparent_temperature": "apparent_temp_c",
            "precipitation": "precip_mm",
            "snowfall": "snowfall_cm",
            "wind_speed_10m": "wind_kmh",
        }
    )
    sh = sh.merge(w, on="target_hour", how="left")
    sh["is_raining"] = (sh["precip_mm"] > 0.1).astype(int)
    for col in ("temp_c", "apparent_temp_c", "precip_mm", "snowfall_cm", "wind_kmh", "is_day"):
        if sh[col].isna().any():
            sh[col] = sh[col].ffill().bfill()
    sh["is_day"] = sh["is_day"].astype(int)

    # 10. Chronological Split & Export Processed Datasets
    model_df = sh.dropna(subset=["target_next_net_loss", "net_lag3", "net_lag_1w"]).copy()
    model_df["target_next_net_loss"] = model_df["target_next_net_loss"].astype(int)
    model_df["split"] = split_of(model_df["target_hour"])

    keep_cols = [
        "station_id", "station_name", "season", "hour", "target_hour",
        "target_next_net_loss", "baseline_hist_avg",
        "departures", "arrivals", "net_lag0", "net_lag1", "net_lag2", "net_lag3", "net_sum_3h",
        "net_lag_1w", "dep_lag_1w", "casual_share", "ebike_share",
        "hour_of_day", "day_of_week", "is_weekend", "is_holiday", "month",
        "lat", "lon", "capacity", "dist_downtown_km",
        "nearby_stations_500m", "nearby_docks_500m",
        "dist_nearest_metro_km", "near_metro_300m", "metro_count_500m",
        "elevation_m", "rel_elevation_m",
        "temp_c", "apparent_temp_c", "precip_mm", "snowfall_cm", "wind_kmh", "is_day", "is_raining",
    ]

    split_summary = []
    for sp in ("train", "val", "test"):
        part = model_df.loc[model_df["split"] == sp, keep_cols]
        out_p = os.path.join(PROC_DIR, f"station_hour_{sp}.csv.gz")
        part.to_csv(out_p, index=False)
        split_summary.append({
            "split": sp,
            "rows": len(part),
            "unique_hours": int(part["target_hour"].nunique()),
            "mean_target": round(part["target_next_net_loss"].mean(), 4),
            "std_target": round(part["target_next_net_loss"].std(), 4),
            "p90_target": float(part["target_next_net_loss"].quantile(0.90)),
            "zero_share_pct": round((part["target_next_net_loss"] == 0).mean() * 100, 2),
        })
        print(f"Saved {out_p}: {len(part):,} rows", flush=True)
    pd.DataFrame(split_summary).to_csv(os.path.join(TAB_DIR, "01_split_summary.csv"), index=False)

    # Identify flagship residential & downtown stations on TRAINING days only
    tr_wk = model_df[(model_df["split"] == "train") & (model_df["day_of_week"] < 5)]
    wk_prof = tr_wk.groupby(["station_id", "hour_of_day"])["target_next_net_loss"].mean().unstack()
    morning_avg = wk_prof[[7, 8, 9]].mean(axis=1)
    evening_avg = wk_prof[[16, 17, 18]].mean(axis=1)
    res_id = int(morning_avg.idxmax())
    dt_id = int(morning_avg.idxmin())

    st_meta["train_morning_net_loss"] = st_meta["station_id"].map(morning_avg)
    st_meta["train_evening_net_loss"] = st_meta["station_id"].map(evening_avg)
    st_meta["train_total_activity"] = st_meta["station_id"].map(activity)
    st_meta.to_csv(os.path.join(PROC_DIR, "station_metadata.csv"), index=False)

    res_name = st_meta.loc[st_meta["station_id"] == res_id, "station_name"].iat[0]
    dt_name = st_meta.loc[st_meta["station_id"] == dt_id, "station_name"].iat[0]
    print(f"Flagship Residential: {res_name} (id={res_id}) | Flagship Downtown: {dt_name} (id={dt_id})", flush=True)

    # 11. Export Continuous October Hourly Dataset for R Time Series (T = 744 hours)
    oct_key = [p.strftime("%Y-%m") for p in periods if p.month == 10][0]
    oct_sh = sh[sh["month_key"] == oct_key].copy()
    oct_sys = (
        oct_sh.groupby("hour")
        .agg(
            sys_departures=("departures", "sum"),
            sys_arrivals=("arrivals", "sum"),
        )
        .reset_index()
    )
    # Merge weather aligned to `hour` (current hour for continuous time series)
    w_curr = w.rename(columns={"target_hour": "hour"})
    oct_ts = oct_sys.merge(w_curr, on="hour", how="left")
    oct_res = oct_sh.loc[oct_sh["station_id"] == res_id, ["hour", "net_loss", "departures"]].rename(
        columns={"net_loss": "res_net_loss", "departures": "res_departures"}
    )
    oct_dt = oct_sh.loc[oct_sh["station_id"] == dt_id, ["hour", "net_loss", "departures"]].rename(
        columns={"net_loss": "dt_net_loss", "departures": "dt_departures"}
    )
    oct_ts = oct_ts.merge(oct_res, on="hour", how="left").merge(oct_dt, on="hour", how="left")
    oct_ts["is_raining"] = (oct_ts["precip_mm"] > 0.1).astype(int)
    oct_ts["hour_of_day"] = oct_ts["hour"].dt.hour
    oct_ts["day_of_week"] = oct_ts["hour"].dt.dayofweek
    oct_ts["is_holiday"] = oct_ts["hour"].dt.normalize().isin(holidays).astype(int)
    oct_ts["workday"] = ((oct_ts["day_of_week"] < 5) & (oct_ts["is_holiday"] == 0)).astype(int)
    oct_ts = oct_ts.sort_values("hour").reset_index(drop=True)
    for col in ("temp_c", "apparent_temp_c", "precip_mm", "snowfall_cm", "wind_kmh", "is_day"):
        oct_ts[col] = oct_ts[col].ffill().bfill()
    oct_ts["res_station_name"] = res_name
    oct_ts["dt_station_name"] = dt_name
    oct_path = os.path.join(PROC_DIR, "oct2026_hourly_ts.csv")
    oct_ts.to_csv(oct_path, index=False)
    print(f"Saved continuous October time series for R: {oct_path} ({len(oct_ts)} hours)", flush=True)

    # 12. Generate Publication-Ready EDA Figures
    # Fig 1: Commute profile + Residential vs Downtown reversal
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    c_eda = clean.assign(hod=clean["started_at"].dt.hour, weekend=clean["started_at"].dt.dayofweek >= 5)
    n_days = c_eda.groupby("weekend")["started_at"].apply(lambda s: s.dt.date.nunique())
    by_hr = c_eda.groupby(["weekend", "hod"]).size().div(n_days, level="weekend").unstack(0)
    axes[0].plot(by_hr.index, by_hr[False], marker="o", lw=2, color="#1f4e79", label="Weekday")
    axes[0].plot(by_hr.index, by_hr[True], marker="s", lw=2, color="#d97706", label="Weekend")
    axes[0].set(title="(a) System-Wide Trips by Hour", xlabel="Hour of Day", ylabel="Average Trips / Hour", xticks=range(0, 24, 3))
    axes[0].legend(frameon=False)

    axes[1].bar(wk_prof.columns - 0.2, wk_prof.loc[res_id], width=0.4, color="#c0392b", label=f"Residential: {res_name[:22]}")
    axes[1].bar(wk_prof.columns + 0.2, wk_prof.loc[dt_id], width=0.4, color="#2980b9", label=f"Downtown: {dt_name[:22]}")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set(title="(b) Weekday Net Bike Loss Reversal", xlabel="Hour of Day", ylabel="Mean Net Loss (Bikes / Hr)", xticks=range(0, 24, 3))
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig01_eda_commute_and_reversal.png"))
    plt.close(fig)

    # Fig 2: New External Data — Downhill Elevation Asymmetry & Metro Proximity
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    sc = axes[0].scatter(
        st_meta["elevation_m"], st_meta["train_morning_net_loss"],
        c=st_meta["near_metro_300m"], cmap="coolwarm", alpha=0.85, s=48, edgecolors="k", linewidths=0.4
    )
    m_slope, m_int = np.polyfit(st_meta["elevation_m"], st_meta["train_morning_net_loss"], 1)
    xs_el = np.linspace(st_meta["elevation_m"].min(), st_meta["elevation_m"].max(), 50)
    axes[0].plot(xs_el, m_slope * xs_el + m_int, color="#222222", ls="--", lw=1.4)
    r_el = np.corrcoef(st_meta["elevation_m"], st_meta["train_morning_net_loss"])[0, 1]
    axes[0].axhline(0, color="gray", lw=0.7, ls=":")
    axes[0].set(
        title=f"(a) Downhill Asymmetry: Elevation vs. Morning Loss (r = {r_el:.2f})",
        xlabel="Station Elevation (meters)",
        ylabel="Mean 7–9am Weekday Net Loss (Bikes/Hr)",
    )
    # Panel B: Morning loss magnitude by Metro proximity
    st_meta["abs_rush_imbalance"] = (
        st_meta["train_morning_net_loss"].abs() + st_meta["train_evening_net_loss"].abs()
    ) / 2.0
    metro_grp = st_meta.groupby("near_metro_300m")["abs_rush_imbalance"].agg(["mean", "sem"])
    axes[1].bar(
        ["Farther from Metro (>300m)", "Near Metro (<=300m)"],
        metro_grp["mean"].values,
        yerr=1.96 * metro_grp["sem"].values,
        capsize=5,
        color=["#64748b", "#0f766e"],
        width=0.5,
    )
    axes[1].set(
        title="(b) Rush-Hour Imbalance Intensity by Metro Proximity",
        ylabel="Mean |Rush-Hour Net Loss| (Bikes/Hr)",
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig02_eda_elevation_and_metro.png"))
    plt.close(fig)

    # Fig 3: Weather & Seasonality
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    hr_w = (
        sh.groupby("target_hour")
        .agg(trips=("departures", "sum"), temp_c=("temp_c", "first"), is_raining=("is_raining", "first"))
        .dropna()
    )
    hr_w["temp_bin"] = pd.cut(hr_w["temp_c"], bins=[-15, 0, 5, 10, 15, 20, 25, 30, 40])
    by_w = hr_w.groupby(["temp_bin", "is_raining"], observed=True)["trips"].mean().unstack()
    x_pos = np.arange(len(by_w))
    axes[0].bar(x_pos - 0.2, by_w.get(0, 0), width=0.4, color="#2b6cb0", label="Dry")
    axes[0].bar(x_pos + 0.2, by_w.get(1, 0), width=0.4, color="#e53e3e", label="Raining (>0.1mm)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([f"{int(b.left)}–{int(b.right)}" for b in by_w.index], rotation=25, fontsize=8.5)
    axes[0].set(title="(a) Non-Linear Temperature & Rain Effect", xlabel="Temperature (°C)", ylabel="Top-100 Departures / Hour")
    axes[0].legend(frameon=False)

    daily_s = clean.assign(season=clean["started_at"].dt.month.map(SEASON_MAP)).groupby(["season", clean["started_at"].dt.date]).size()
    by_s = daily_s.groupby("season").mean().reindex(["winter", "spring", "summer", "fall"])
    bars = axes[1].bar([s.title() for s in by_s.index], by_s.values, color=["#60a5fa", "#34d399", "#f59e0b", "#d97706"], width=0.55)
    for b, v in zip(bars, by_s.values):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 250, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].set(title="(b) Average Daily Docked Trips by Season", ylabel="Docked Trips / Day")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig03_eda_weather_and_season.png"))
    plt.close(fig)

    print("Step 1 completed successfully!", flush=True)


if __name__ == "__main__":
    main()
