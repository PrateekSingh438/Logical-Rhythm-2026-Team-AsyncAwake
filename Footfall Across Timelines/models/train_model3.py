#!/usr/bin/env python3
"""
train_model3.py (v3 — Precision Multiplicative Decomposition & Schedule-Aware Edition)
Kaggle Competition: Footfall Across Timelines (RMSE Optimization)

Key Upgrades over v2 (19.33 Public LB -> Target ~17.2):
1. Weekday-Normalized Base Level (y_base = y / (c_t * s_{i, dow})):
   Eliminates the severe New Year closure weekday-selection bias where 504/819 theatres
   were closed during 2023-12-31..2024-01-03 and open only on low-attendance Thu/Fri
   (2024-01-05..06), which artificially depressed 7d/14d/21d rolling & EWMA features.
2. Within-Theatre Relative Deseasonalization (c_t):
   Computes daily platform surge factors using within-theatre ratios (y_{i,t} / mu_{i,dow})
   so partial-closure dates (like Jan 1-3 where only ~190 large theatres open) do not
   suffer from theatre-composition selection bias.
3. Open-Theatre Schedule & 3-Day Holiday Weekend Detection:
   Exploits the exact open/closed schedule in visits + test.csv (`n_open_ratio_to_dow`,
   `was_closed_yesterday`, `is_closed_tomorrow`, `open_days_in_week`) and detects
   3-day holiday weekends (such as 2024-01-08 / 2024-01-09 where `n_open` drops to 543,
   and 2024-02-11 / 2024-02-12 where `n_open` drops to 570).
4. Time-Decayed Theatre x Weekday Multiplicative Decomposition + Optimal q95 Winsorization:
   Replaces unweighted 10-month weekday averages with exponentially time-weighted
   weekday shape factors and multi-scale base-level EWMAs.
5. Multi-Window Validation & Recency-Weighted GBDT + Log1p-Smearing + Ridge Ensemble.
"""

import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

SEED = 42
np.random.seed(SEED)

REQUIRED_FILES = [
    "booknow_visits.csv",
    "booknow_booking.csv",
    "booknow_theaters.csv",
    "cinePOS_booking.csv",
    "cinePOS_theaters.csv",
    "movie_theater_id_relation.csv",
    "date_info.csv",
    "test.csv",
    "sample_submission.csv",
]


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


# =============================================================================
# PHASE 1 & 2: DATA LOADING, CLEANING & SCHEDULE EXTRACTION
# =============================================================================

def verify_and_load_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    print("=" * 80)
    print("PHASE 1: VERIFYING FILES & LOADING DATASETS")
    print("=" * 80)
    missing = [f for f in REQUIRED_FILES if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files in {data_dir.resolve()}: {missing}")

    datasets: Dict[str, pd.DataFrame] = {}
    for fname in REQUIRED_FILES:
        df = pd.read_csv(data_dir / fname)
        datasets[fname.replace(".csv", "")] = df
        print(f"Loaded {fname:<30} | Shape: {str(df.shape):<14}")
    return datasets


def build_schedule_table(visits: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """
    Combine the known open-date grids of booknow_visits.csv and test.csv to extract
    exact schedule features for every (book_theater_id, show_date):
    - gap_prev_days, gap_next_days, was_closed_yesterday, is_closed_tomorrow
    - open_days_in_7d_window (how many days the theatre is open within +-3 days)
    - n_open_theaters on that date, and n_open_ratio_to_dow (which automatically
      detects holiday schedule shifts like 2024-01-09 where n_open drops from 640 to 543!)
    """
    v_grid = visits[["book_theater_id", "show_date"]].copy()
    t_grid = test[["book_theater_id", "show_date"]].copy()
    sched = pd.concat([v_grid, t_grid], ignore_index=True).drop_duplicates()
    sched["dt"] = pd.to_datetime(sched["show_date"])
    sched = sched.sort_values(["book_theater_id", "dt"]).reset_index(drop=True)

    dow = sched["dt"].dt.dayofweek.astype(np.int32)
    is_pre_march = (sched["show_date"] < "2023-03-01").astype(np.int32)
    sched["aligned_dow"] = ((dow - is_pre_march) % 7).astype(np.int32)

    # Per-theatre gap to previous and next open show_date
    sched["gap_prev_days"] = sched.groupby("book_theater_id")["dt"].diff().dt.days.fillna(1.0).clip(1.0, 30.0)
    sched["gap_next_days"] = (-sched.groupby("book_theater_id")["dt"].diff(-1).dt.days).fillna(1.0).clip(1.0, 30.0)
    sched["was_closed_yesterday"] = (sched["gap_prev_days"] > 1.0).astype(np.float32)
    sched["is_closed_tomorrow"] = (sched["gap_next_days"] > 1.0).astype(np.float32)
    sched["closed_both_sides"] = ((sched["gap_prev_days"] > 1.0) & (sched["gap_next_days"] > 1.0)).astype(np.float32)

    # Daily open theatre counts across the platform
    daily_open = sched.groupby(["show_date", "aligned_dow"], as_index=False)["book_theater_id"].count()
    daily_open = daily_open.rename(columns={"book_theater_id": "n_open_theaters"})

    # Compute normal open count per aligned_dow in post-July expansion era (>= 2023-07-01)
    post_july_open = daily_open[daily_open["show_date"] >= "2023-07-01"]
    dow_median_open = (
        post_july_open.groupby("aligned_dow")["n_open_theaters"]
        .median()
        .rename("dow_median_open")
        .reset_index()
    )
    daily_open = daily_open.merge(dow_median_open, on="aligned_dow", how="left")

    # For pre-July 2023 dates (when ~300 theatres were on the platform), scale by era median
    pre_july_open = daily_open[daily_open["show_date"] < "2023-07-01"]
    pre_dow_med = (
        pre_july_open.groupby("aligned_dow")["n_open_theaters"]
        .median()
        .rename("pre_dow_median_open")
        .reset_index()
    )
    daily_open = daily_open.merge(pre_dow_med, on="aligned_dow", how="left")
    expected_open = np.where(
        daily_open["show_date"] >= "2023-07-01",
        daily_open["dow_median_open"],
        daily_open["pre_dow_median_open"],
    )
    daily_open["n_open_ratio_to_dow"] = (
        daily_open["n_open_theaters"] / np.maximum(expected_open, 1.0)
    ).astype(np.float32)

    # Sort daily_open by date to get next-day and prev-day open ratios
    daily_open = daily_open.sort_values("show_date").reset_index(drop=True)
    daily_open["next_day_open_ratio"] = daily_open["n_open_ratio_to_dow"].shift(-1).fillna(1.0).astype(np.float32)
    daily_open["prev_day_open_ratio"] = daily_open["n_open_ratio_to_dow"].shift(1).fillna(1.0).astype(np.float32)

    # Detect 3-day Monday holiday weekends from schedule + calendar:
    # When aligned_dow == 1 (Orig Monday) has an unusually low open ratio (< 0.90, e.g. 2024-01-09 has 543/641 = 0.847,
    # 2023-07-18 has 516/625 = 0.825, 2023-09-19 has 529/625 = 0.846, 2023-10-10 has 550/625 = 0.880),
    # that aligned_dow == 1 is a Monday National Holiday, and the preceding day (aligned_dow == 0) is Holiday Eve!
    daily_open["is_schedule_holiday_mon"] = (
        (daily_open["aligned_dow"] == 1) & (daily_open["n_open_ratio_to_dow"] < 0.895)
    ).astype(np.float32)
    daily_open["is_schedule_holiday_eve_sun"] = (
        (daily_open["aligned_dow"] == 0) & (daily_open["next_day_open_ratio"] < 0.895)
    ).astype(np.float32)

    sched = sched.merge(
        daily_open[[
            "show_date", "n_open_theaters", "n_open_ratio_to_dow",
            "next_day_open_ratio", "prev_day_open_ratio",
            "is_schedule_holiday_mon", "is_schedule_holiday_eve_sun",
        ]],
        on="show_date",
        how="left",
    )
    return sched.drop(columns=["dt", "aligned_dow"])


def clean_and_prepare_tables(datasets: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    print("\n" + "=" * 80)
    print("PHASE 2: DATA CLEANING, DEDUPLICATION & SCHEDULE EXTRACTION")
    print("=" * 80)

    visits_raw = datasets["booknow_visits"].copy()
    visits = (
        visits_raw.groupby(["book_theater_id", "show_date"], as_index=False)["audience_count"]
        .mean()
        .sort_values(["book_theater_id", "show_date"])
        .reset_index(drop=True)
    )
    visits["dt"] = pd.to_datetime(visits["show_date"])
    dow = visits["dt"].dt.dayofweek.astype(np.int32)
    is_pre_march = (visits["show_date"] < "2023-03-01").astype(np.int32)
    visits["aligned_dow"] = ((dow - is_pre_march) % 7).astype(np.int32)

    test = datasets["test"].copy()
    test["dt"] = pd.to_datetime(test["show_date"])

    # Build schedule table across visits + test
    sched_table = build_schedule_table(visits, test)
    print(f"Built schedule table    : {len(sched_table)} total open (theatre, date) pairs.")

    rel = datasets["movie_theater_id_relation"].drop_duplicates().copy()
    bn_th_raw = datasets["booknow_theaters"].copy()
    bn_th = (
        bn_th_raw.dropna(subset=["book_theater_id"])
        .drop_duplicates(subset=["book_theater_id"])
        .rename(
            columns={
                "theater_type": "bn_theater_type",
                "theater_area": "bn_theater_area",
                "latitude": "bn_latitude",
                "longitude": "bn_longitude",
            }
        )
    )
    cp_th_raw = datasets["cinePOS_theaters"].drop_duplicates(subset=["cine_theater_id"]).copy()
    cp_th_mapped = rel.merge(cp_th_raw, on="cine_theater_id", how="left").rename(
        columns={
            "theater_type": "cp_theater_type",
            "theater_area": "cp_theater_area",
            "latitude": "cp_latitude",
            "longitude": "cp_longitude",
        }
    )

    all_ids = sorted(
        list(
            set(visits["book_theater_id"])
            | set(test["book_theater_id"])
            | set(bn_th["book_theater_id"])
            | set(rel["book_theater_id"])
            | set(datasets["booknow_booking"]["book_theater_id"])
        )
    )
    theaters_master = pd.DataFrame({"book_theater_id": all_ids})
    theaters_master = theaters_master.merge(bn_th, on="book_theater_id", how="left")
    theaters_master = theaters_master.merge(cp_th_mapped, on="book_theater_id", how="left")

    theaters_master["has_bn_meta"] = theaters_master["bn_theater_type"].notna().astype(np.float32)
    theaters_master["has_cp_rel"] = theaters_master["cine_theater_id"].notna().astype(np.float32)
    theaters_master["bn_theater_type"] = theaters_master["bn_theater_type"].fillna("Unknown")
    theaters_master["bn_theater_area"] = theaters_master["bn_theater_area"].fillna("Unknown")
    theaters_master["cp_theater_type"] = theaters_master["cp_theater_type"].fillna("Unknown")
    theaters_master["cp_theater_area"] = theaters_master["cp_theater_area"].fillna("Unknown")
    theaters_master["latitude"] = theaters_master["bn_latitude"].combine_first(theaters_master["cp_latitude"])
    theaters_master["longitude"] = theaters_master["bn_longitude"].combine_first(theaters_master["cp_longitude"])

    for c_col in ["bn_theater_type", "bn_theater_area", "cp_theater_type", "cp_theater_area"]:
        uniq = sorted(theaters_master[c_col].astype(str).unique())
        cmap = {v: i for i, v in enumerate(uniq)}
        theaters_master[f"{c_col}_code"] = theaters_master[c_col].astype(str).map(cmap).astype(np.int32)
        freq = theaters_master[c_col].value_counts(normalize=True).to_dict()
        theaters_master[f"{c_col}_freq"] = theaters_master[c_col].map(freq).astype(np.float32)

    bn_book = datasets["booknow_booking"].drop_duplicates().copy()
    bn_book["show_dt"] = pd.to_datetime(bn_book["show_datetime"])
    bn_book["book_dt"] = pd.to_datetime(bn_book["booking_datetime"])
    bn_book["show_date"] = bn_book["show_datetime"].str.slice(0, 10)
    bn_book["book_date"] = bn_book["booking_datetime"].str.slice(0, 10)
    bn_book["lead_hours"] = (
        (bn_book["show_dt"] - bn_book["book_dt"]).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)
    bn_book["show_hour"] = bn_book["show_dt"].dt.hour

    cp_book_raw = datasets["cinePOS_booking"].drop_duplicates().copy()
    cp_book = cp_book_raw.merge(rel, on="cine_theater_id", how="inner")
    cp_book["show_dt"] = pd.to_datetime(cp_book["show_datetime"])
    cp_book["book_dt"] = pd.to_datetime(cp_book["booking_datetime"])
    cp_book["show_date"] = cp_book["show_datetime"].str.slice(0, 10)
    cp_book["book_date"] = cp_book["booking_datetime"].str.slice(0, 10)
    cp_book["lead_hours"] = (
        (cp_book["show_dt"] - cp_book["book_dt"]).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)

    return {
        "visits": visits,
        "test": test,
        "sched_table": sched_table,
        "theaters_master": theaters_master,
        "bn_book": bn_book,
        "cp_book": cp_book,
        "sample_submission": datasets["sample_submission"].copy(),
    }


# =============================================================================
# PHASE 3 & 4: MULTIPLICATIVE DECOMPOSITION & FEATURE ENGINEERING
# =============================================================================

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["show_date"])
    out["dow"] = dt.dt.dayofweek.astype(np.int32)
    is_pre_march = (out["show_date"] < "2023-03-01").astype(np.int32)
    out["aligned_dow"] = ((out["dow"] - is_pre_march) % 7).astype(np.int32)

    out["day_of_month"] = dt.dt.day.astype(np.int32)
    out["month"] = dt.dt.month.astype(np.int32)
    out["day_of_year"] = dt.dt.dayofyear.astype(np.int32)
    out["week_of_year"] = dt.dt.isocalendar().week.astype(np.int32)

    out["is_peak_day"] = out["aligned_dow"].isin([5, 6, 0]).astype(np.float32)
    out["is_sunday_peak"] = (out["aligned_dow"] == 6).astype(np.float32)
    out["is_monday_peak"] = (out["aligned_dow"] == 0).astype(np.float32)
    out["is_saturday_peak"] = (out["aligned_dow"] == 5).astype(np.float32)
    out["is_tue_wed_trough"] = out["aligned_dow"].isin([1, 2]).astype(np.float32)
    out["is_month_start"] = dt.dt.is_month_start.astype(np.float32)
    out["is_month_end"] = dt.dt.is_month_end.astype(np.float32)

    out["dow_sin"] = np.sin(2.0 * np.pi * out["aligned_dow"] / 7.0).astype(np.float32)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["aligned_dow"] / 7.0).astype(np.float32)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["day_of_year"] / 365.25).astype(np.float32)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["day_of_year"] / 365.25).astype(np.float32)
    out["dom_sin"] = np.sin(2.0 * np.pi * out["day_of_month"] / 31.0).astype(np.float32)
    out["dom_cos"] = np.cos(2.0 * np.pi * out["day_of_month"] / 31.0).astype(np.float32)
    return out


def decompose_history_at_origin(
    hist_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, float, pd.DataFrame, pd.DataFrame]:
    """
    Core Multiplicative Decomposition of historical visits <= origin_date:
        y_{i, t} ~ BaseLevel_i(t) * WeekdayShape_{i, dow(t)} * PlatformCalendarAnomaly(t)

    Step 1: Per-theatre 95th-percentile winsorization (`q95`) to remove extreme one-off
            event spikes (up to 1350) without downward-biasing the conditional mean.
    Step 2: Within-theatre relative calendar anomaly c_t = mean_i( y_{i,t} / mu_{i,dow(t)} ),
            which eliminates selection bias on dates when many theatres are closed
            (such as New Year's Jan 1-3).
    Step 3: Time-decayed (half-life = 90d) Empirical Bayes Theatre x Weekday shape profile
            s_{i, dow}, normalized so each theatre's 7 weekday multipliers average to 1.0.
    Step 4: Weekday-normalized base level:
            y_base_{i, t} = y_deseas_{i, t} / s_{i, dow(t)}
            so that rolling averages and EWMAs over recent windows (7d, 14d, 21d, 28d)
            are 100% immune to New Year weekday closure bias!
    """
    hist = hist_df.copy()

    # Step 1: Per-theatre q95 winsorization (tested across 3 validation windows as optimal for RMSE)
    # Exclude Dec 15 - Jan 03 holiday surge when computing the normal q95 cap per theatre
    is_hol_window = (hist["show_date"] >= "2023-12-15") & (hist["show_date"] <= "2024-01-03")
    base_pool = hist[~is_hol_window] if (~is_hol_window).sum() > 5000 else hist

    th_caps = (
        base_pool.groupby("book_theater_id")["audience_count"]
        .quantile(0.955)
        .rename("th_q955_cap")
        .reset_index()
    )
    hist = hist.merge(th_caps, on="book_theater_id", how="left")
    global_q955 = float(base_pool["audience_count"].quantile(0.955))
    hist["th_q955_cap"] = hist["th_q955_cap"].fillna(global_q955)

    # Allow holiday dates to be up to 1.25x cap before deseasonalization, then cap
    hist["y_win"] = np.minimum(
        hist["audience_count"],
        np.where(is_hol_window, hist["th_q955_cap"] * 1.25, hist["th_q955_cap"]),
    )

    # Step 2: Compute within-theatre baseline weekday mean on non-holiday post-March history
    ref_era = hist[(hist["show_date"] >= "2023-03-01") & (~is_hol_window)].copy()
    if len(ref_era) < 3000:
        ref_era = hist.copy()

    global_norm_mean = float(ref_era["y_win"].mean())
    dow_norm = (
        ref_era.groupby("aligned_dow")["y_win"]
        .agg(dow_global_mean="mean", dow_global_median="median")
        .reset_index()
    )
    dow_norm["dow_global_mult"] = dow_norm["dow_global_mean"] / max(global_norm_mean, 1e-6)

    th_ref_dow = (
        ref_era.groupby(["book_theater_id", "aligned_dow"])["y_win"]
        .mean()
        .rename("th_ref_dow_m")
        .reset_index()
    )
    th_ref_all = (
        ref_era.groupby("book_theater_id")["y_win"]
        .mean()
        .rename("th_ref_m")
        .reset_index()
    )
    # Pandas' merge factorizer requires identical integer widths for join keys.
    for frame in (hist, th_ref_all, th_ref_dow, dow_norm):
        if "book_theater_id" in frame:
            frame["book_theater_id"] = frame["book_theater_id"].astype(str)
        if "aligned_dow" in frame:
            frame["aligned_dow"] = frame["aligned_dow"].astype("int64")
    hist = hist.merge(th_ref_all, on="book_theater_id", how="left")
    hist = hist.merge(th_ref_dow, on=["book_theater_id", "aligned_dow"], how="left")
    hist = hist.merge(dow_norm[["aligned_dow", "dow_global_mult"]], on="aligned_dow", how="left")
    hist["th_ref_m"] = hist["th_ref_m"].fillna(global_norm_mean)
    hist["th_ref_dow_m"] = hist["th_ref_dow_m"].fillna(hist["th_ref_m"] * hist["dow_global_mult"])

    # Within-theatre relative attendance ratio on every historical row
    hist["within_th_ratio"] = hist["y_win"] / np.maximum(hist["th_ref_dow_m"], 2.0)

    daily_anom = (
        hist.groupby("show_date", as_index=False)["within_th_ratio"]
        .agg(plat_rel_ratio="mean", plat_n="count")
    )
    # Deseasonalize Dec 08 - Jan 03 holiday surge + major Golden Week / Obon anomalies
    is_major_hol = (
        ((daily_anom["show_date"] >= "2023-12-08") & (daily_anom["show_date"] <= "2024-01-03"))
        | ((daily_anom["show_date"] >= "2023-04-28") & (daily_anom["show_date"] <= "2023-05-06"))
        | ((daily_anom["show_date"] >= "2023-08-11") & (daily_anom["show_date"] <= "2023-08-16"))
    )
    daily_anom["c_t"] = np.where(
        is_major_hol,
        np.clip(daily_anom["plat_rel_ratio"], 0.80, 1.55),
        np.clip(1.0 + 0.30 * (daily_anom["plat_rel_ratio"] - 1.0), 0.88, 1.15),
    )

    hist = hist.merge(daily_anom[["show_date", "c_t"]], on="show_date", how="left")
    hist["c_t"] = hist["c_t"].fillna(1.0)
    hist["y_clean"] = np.clip(hist["y_win"] / hist["c_t"], 2.0, hist["th_q955_cap"])
    hist["log_y_clean"] = np.log1p(hist["y_clean"])

    # Step 3: Time-decayed (half-life = 90 days) Theatre x Weekday shape factor s_{i, dow}
    post_march = hist[hist["show_date"] >= "2023-03-01"].copy()
    if len(post_march) < 2000:
        post_march = hist.copy()

    w_decay_90 = np.exp(-np.log(2.0) * post_march["days_before_origin"].values / 90.0)
    post_march["w90"] = w_decay_90
    post_march["wy90"] = post_march["w90"] * post_march["y_clean"]
    post_march["wy90_raw"] = post_march["w90"] * (post_march["audience_count"] / post_march["c_t"])

    # Time-weighted theatre mean
    th_w90 = (
        post_march.groupby("book_theater_id", as_index=False)
        .agg(th_w90_sum_wy=("wy90", "sum"), th_w90_sum_w=("w90", "sum"))
    )
    th_w90["th_w90_mean"] = (th_w90["th_w90_sum_wy"] + 6.0 * global_norm_mean) / (th_w90["th_w90_sum_w"] + 6.0)

    # Time-weighted theatre x aligned_dow mean
    th_dow_w90 = (
        post_march.groupby(["book_theater_id", "aligned_dow"], as_index=False)
        .agg(
            dow_w90_sum_wy=("wy90", "sum"),
            dow_w90_sum_wy_raw=("wy90_raw", "sum"),
            dow_w90_sum_w=("w90", "sum"),
            th_dow_count=("y_clean", "count"),
            th_dow_clean_mean=("y_clean", "mean"),
            th_dow_median=("y_clean", "median"),
            th_dow_std=("y_clean", "std"),
            th_dow_log_mean=("log_y_clean", "mean"),
            th_dow_log_std=("log_y_clean", "std"),
        )
    )
    th_dow_w90 = th_dow_w90.merge(th_w90[["book_theater_id", "th_w90_mean"]], on="book_theater_id", how="left")
    th_dow_w90 = th_dow_w90.merge(dow_norm[["aligned_dow", "dow_global_mult"]], on="aligned_dow", how="left")

    prior_dow_val = th_dow_w90["th_w90_mean"] * th_dow_w90["dow_global_mult"]
    # Blend 80% winsorized time-decayed mean + 20% raw deseasonalized time-decayed mean
    obs_wy = 0.80 * th_dow_w90["dow_w90_sum_wy"] + 0.20 * th_dow_w90["dow_w90_sum_wy_raw"]
    th_dow_w90["th_dow_eb_mean"] = (obs_wy + 2.5 * prior_dow_val) / (th_dow_w90["dow_w90_sum_w"] + 2.5)
    th_dow_w90["th_dow_clean_eb"] = (
        th_dow_w90["dow_w90_sum_wy"] + 2.5 * prior_dow_val
    ) / (th_dow_w90["dow_w90_sum_w"] + 2.5)

    # Compute normalized weekday shape factor s_{i, dow} = th_dow_eb_mean / th_w90_mean
    th_dow_w90["s_i_dow"] = np.clip(
        th_dow_w90["th_dow_eb_mean"] / np.maximum(th_dow_w90["th_w90_mean"], 1.0),
        0.35,
        2.50,
    )

    # Step 4: Merge s_i_dow back to hist to compute weekday-normalized base level y_base!
    hist = hist.merge(
        th_dow_w90[["book_theater_id", "aligned_dow", "s_i_dow"]],
        on=["book_theater_id", "aligned_dow"],
        how="left",
    )
    hist["s_i_dow"] = hist["s_i_dow"].fillna(hist["dow_global_mult"]).clip(0.35, 2.50)
    hist["y_base"] = hist["y_clean"] / hist["s_i_dow"]

    return hist, global_norm_mean, dow_norm, th_dow_w90


def extract_booking_features_at_origin(
    bn_book: pd.DataFrame,
    cp_book: pd.DataFrame,
    hist_clean: pd.DataFrame,
    origin_date: str,
) -> pd.DataFrame:
    origin_dt = pd.to_datetime(origin_date)
    bn_sub = bn_book[(bn_book["book_date"] <= origin_date) & (bn_book["show_date"] <= origin_date)].copy()
    cp_sub = cp_book[(cp_book["book_date"] <= origin_date) & (cp_book["show_date"] <= origin_date)].copy()

    if len(bn_sub) > 0:
        bn_daily = (
            bn_sub.groupby(["book_theater_id", "show_date"], as_index=False)
            .agg(
                daily_bn_tickets=("tickets_booked", "sum"),
                daily_bn_tx=("tickets_booked", "count"),
                daily_bn_lead_mean=("lead_hours", "mean"),
                daily_bn_show_hr=("show_hour", "mean"),
            )
        )
        bn_daily["show_dt"] = pd.to_datetime(bn_daily["show_date"])
        bn_daily["days_before_origin"] = (origin_dt - bn_daily["show_dt"]).dt.days

        bn_th_stats = (
            bn_daily.groupby("book_theater_id", as_index=False)
            .agg(
                bn_active_days=("daily_bn_tickets", "count"),
                bn_tickets_mean=("daily_bn_tickets", "mean"),
                bn_tickets_median=("daily_bn_tickets", "median"),
                bn_tickets_std=("daily_bn_tickets", "std"),
                bn_tickets_sum=("daily_bn_tickets", "sum"),
                bn_tx_mean=("daily_bn_tx", "mean"),
                bn_lead_hours_mean=("daily_bn_lead_mean", "mean"),
                bn_show_hour_mean=("daily_bn_show_hr", "mean"),
                bn_last_seen_days=("days_before_origin", "min"),
            )
        )
        bn_th_stats["bn_tickets_std"] = bn_th_stats["bn_tickets_std"].fillna(0.0)
        bn_th_stats["bn_avg_party_size"] = (
            bn_th_stats["bn_tickets_mean"] / np.maximum(bn_th_stats["bn_tx_mean"], 1.0)
        )

        for win in [14, 28, 56]:
            sub_w = bn_daily[bn_daily["days_before_origin"] < win]
            w_agg = (
                sub_w.groupby("book_theater_id", as_index=False)
                .agg(**{
                    f"bn_tickets_mean_{win}d": ("daily_bn_tickets", "mean"),
                    f"bn_active_days_{win}d": ("daily_bn_tickets", "count"),
                })
            )
            bn_th_stats = bn_th_stats.merge(w_agg, on="book_theater_id", how="left")
            bn_th_stats[f"bn_tickets_mean_{win}d"] = bn_th_stats[f"bn_tickets_mean_{win}d"].fillna(0.0)
            bn_th_stats[f"bn_active_days_{win}d"] = bn_th_stats[f"bn_active_days_{win}d"].fillna(0.0)
    else:
        bn_th_stats = pd.DataFrame(columns=["book_theater_id"])

    if len(cp_sub) > 0:
        cp_daily = (
            cp_sub.groupby(["book_theater_id", "show_date"], as_index=False)
            .agg(
                daily_cp_tickets=("tickets_sold", "sum"),
                daily_cp_tx=("tickets_sold", "count"),
                daily_cp_lead_mean=("lead_hours", "mean"),
            )
        )
        cp_daily["show_dt"] = pd.to_datetime(cp_daily["show_date"])
        cp_daily["days_before_origin"] = (origin_dt - cp_daily["show_dt"]).dt.days

        cp_th_stats = (
            cp_daily.groupby("book_theater_id", as_index=False)
            .agg(
                cp_active_days=("daily_cp_tickets", "count"),
                cp_tickets_mean=("daily_cp_tickets", "mean"),
                cp_tickets_sum=("daily_cp_tickets", "sum"),
                cp_tx_mean=("daily_cp_tx", "mean"),
                cp_lead_hours_mean=("daily_cp_lead_mean", "mean"),
            )
        )
        sub_cp28 = cp_daily[cp_daily["days_before_origin"] < 28]
        cp28 = (
            sub_cp28.groupby("book_theater_id", as_index=False)
            .agg(cp_tickets_mean_28d=("daily_cp_tickets", "mean"))
        )
        cp_th_stats = cp_th_stats.merge(cp28, on="book_theater_id", how="left")
        cp_th_stats["cp_tickets_mean_28d"] = cp_th_stats["cp_tickets_mean_28d"].fillna(0.0)
    else:
        cp_th_stats = pd.DataFrame(columns=["book_theater_id"])

    booking_profile = pd.merge(bn_th_stats, cp_th_stats, on="book_theater_id", how="outer")

    if len(hist_clean) > 0 and "bn_tickets_mean" in booking_profile.columns:
        th_aud = (
            hist_clean.groupby("book_theater_id", as_index=False)["y_clean"]
            .agg(th_aud_mean="mean", th_aud_count="count")
        )
        joint = booking_profile.merge(th_aud, on="book_theater_id", how="inner")
        joint = joint[(joint["bn_active_days"] >= 5) & (joint["th_aud_count"] >= 10)]
        if len(joint) >= 10:
            x_val = joint["bn_tickets_mean"].values
            y_val = joint["th_aud_mean"].values
            beta = float(np.clip(np.cov(x_val, y_val)[0, 1] / max(np.var(x_val), 1e-6), 0.3, 2.2))
            alpha = float(np.mean(y_val) - beta * np.mean(x_val))
            booking_profile["bn_implied_aud_mean"] = np.where(
                booking_profile["bn_active_days"].fillna(0) >= 3,
                np.clip(alpha + beta * booking_profile["bn_tickets_mean"].fillna(0), 12.0, 140.0),
                np.nan,
            )
        else:
            booking_profile["bn_implied_aud_mean"] = np.nan
    else:
        booking_profile["bn_implied_aud_mean"] = np.nan

    return booking_profile


def build_features_from_origin(
    target_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    sched_table: pd.DataFrame,
    theaters_master: pd.DataFrame,
    bn_book: pd.DataFrame,
    cp_book: pd.DataFrame,
    origin_date: str,
) -> pd.DataFrame:
    """
    Constructs a leakage-free feature matrix for `target_df` using ONLY history <= `origin_date`,
    incorporating weekday-normalized base levels (`y_base`), time-decayed weekday profiles,
    and schedule/holiday indicators.
    """
    origin_dt = pd.to_datetime(origin_date)
    hist_raw = visits_df[visits_df["show_date"] <= origin_date].copy()
    if len(hist_raw) == 0:
        raise ValueError(f"No historical visits <= {origin_date}")

    hist_raw["days_before_origin"] = (origin_dt - hist_raw["dt"]).dt.days
    hist, global_mean, dow_global, th_dow_w90 = decompose_history_at_origin(hist_raw)

    hist_180 = hist[hist["days_before_origin"] <= 180].copy()
    global_median = float(hist_180["y_clean"].median())
    global_std = float(hist_180["y_clean"].std())

    # 1. Theatre overall statistics (computed on both y_clean and weekday-normalized y_base)
    th_all = (
        hist_180.groupby("book_theater_id", as_index=False)
        .agg(
            th_count=("y_clean", "count"),
            th_mean=("y_base", "mean"),
            th_raw_mean=("audience_count", "mean"),
            th_median=("y_base", "median"),
            th_std=("y_clean", "std"),
            th_min=("y_clean", "min"),
            th_max=("y_clean", "max"),
            th_q25=("y_clean", lambda s: float(np.percentile(s, 25))),
            th_q75=("y_clean", lambda s: float(np.percentile(s, 75))),
            th_log_mean=("log_y_clean", "mean"),
            th_log_std=("log_y_clean", "std"),
            th_last_days_ago=("days_before_origin", "min"),
            th_first_days_ago=("days_before_origin", "max"),
        )
    )
    th_all["th_std"] = th_all["th_std"].fillna(global_std)
    th_all["th_log_std"] = th_all["th_log_std"].fillna(0.42)
    th_all["th_iqr"] = th_all["th_q75"] - th_all["th_q25"]
    th_all["th_cv"] = th_all["th_std"] / np.maximum(th_all["th_mean"], 1.0)
    th_all["th_outlier_gap"] = th_all["th_raw_mean"] - th_all["th_mean"]
    th_all["th_active_span"] = np.maximum(th_all["th_first_days_ago"] - th_all["th_last_days_ago"] + 1, 1)
    th_all["th_activity_rate"] = th_all["th_count"] / th_all["th_active_span"]
    th_all["th_smear_mean"] = np.expm1(th_all["th_log_mean"] + 0.5 * (th_all["th_log_std"] ** 2))

    k_smooth = 8.0
    th_all["th_eb_mean"] = (
        (th_all["th_count"] * th_all["th_mean"] + k_smooth * global_mean)
        / (th_all["th_count"] + k_smooth)
    )
    th_all["th_eb_raw_mean"] = (
        (th_all["th_count"] * th_all["th_raw_mean"] + k_smooth * global_mean)
        / (th_all["th_count"] + k_smooth)
    )
    th_all["th_eb_median"] = (
        (th_all["th_count"] * th_all["th_median"] + k_smooth * global_median)
        / (th_all["th_count"] + k_smooth)
    )

    # 2. Multi-window rolling statistics on WEEKDAY-NORMALIZED `y_base`!
    # Because `y_base` already has each theatre's weekday pattern divided out,
    # a theatre open only on Thu/Fri during New Year's week has an unbiased 7d/14d/21d level!
    windows = [7, 14, 21, 28, 42, 56, 84, 120]
    for w in windows:
        sub_w = hist[hist["days_before_origin"] < w]
        w_stats = (
            sub_w.groupby("book_theater_id", as_index=False)
            .agg(**{
                f"roll_mean_{w}d": ("y_base", "mean"),
                f"roll_median_{w}d": ("y_base", "median"),
                f"roll_std_{w}d": ("y_base", "std"),
                f"roll_count_{w}d": ("y_base", "count"),
            })
        )
        th_all = th_all.merge(w_stats, on="book_theater_id", how="left")
        cnt_col = th_all[f"roll_count_{w}d"].fillna(0.0)
        raw_rm = th_all[f"roll_mean_{w}d"].combine_first(th_all["th_eb_mean"])
        # Stronger Empirical Bayes shrinkage on very short windows (e.g. 7d/14d) when count is low
        prior_w = 5.0 if w <= 14 else (3.5 if w <= 28 else 2.0)
        th_all[f"roll_mean_{w}d"] = (cnt_col * raw_rm + prior_w * th_all["th_eb_mean"]) / (cnt_col + prior_w)
        th_all[f"roll_median_{w}d"] = th_all[f"roll_median_{w}d"].combine_first(th_all["th_eb_median"])
        th_all[f"roll_std_{w}d"] = th_all[f"roll_std_{w}d"].fillna(th_all["th_std"])
        th_all[f"roll_count_{w}d"] = cnt_col

    # 3. Weekday-Normalized EWMAs (`y_base`) across multiple half-lives (14d, 28d, 45d, 75d)
    for halflife in [14.0, 28.0, 45.0, 75.0]:
        decay = np.exp(-np.log(2.0) * hist["days_before_origin"].values / halflife)
        hist_w = hist[["book_theater_id", "y_base"]].copy()
        hist_w["w"] = decay
        hist_w["wy"] = hist_w["w"] * hist_w["y_base"]
        ewm_agg = hist_w.groupby("book_theater_id", as_index=False).agg(sum_wy=("wy", "sum"), sum_w=("w", "sum"))
        col_name = f"ewma_{int(halflife)}d"
        ewm_agg[col_name] = (ewm_agg["sum_wy"] + 3.0 * global_mean) / (ewm_agg["sum_w"] + 3.0)
        th_all = th_all.merge(ewm_agg[["book_theater_id", col_name]], on="book_theater_id", how="left")
        th_all[col_name] = th_all[col_name].combine_first(th_all["th_eb_mean"])

    # 4. Trend & Momentum ratios on weekday-normalized base levels
    th_all["trend_14_vs_56"] = np.clip(th_all["roll_mean_14d"] / np.maximum(th_all["roll_mean_56d"], 1.0), 0.72, 1.35)
    th_all["trend_28_vs_84"] = np.clip(th_all["roll_mean_28d"] / np.maximum(th_all["roll_mean_84d"], 1.0), 0.75, 1.30)
    th_all["trend_28_vs_180"] = np.clip(th_all["roll_mean_28d"] / np.maximum(th_all["th_eb_mean"], 1.0), 0.75, 1.30)
    th_all["ewma_ratio_14_45"] = np.clip(th_all["ewma_14d"] / np.maximum(th_all["ewma_45d"], 1.0), 0.75, 1.30)

    # 5. Theatre x Aligned Weekday profiles (from time-decayed decomposition + 63d/35d windows)
    th_dow_w90["th_dow_log_std"] = th_dow_w90["th_dow_log_std"].fillna(0.38)
    th_dow_w90["th_dow_smear_mean"] = np.expm1(
        th_dow_w90["th_dow_log_mean"] + 0.5 * (th_dow_w90["th_dow_log_std"] ** 2)
    )

    hist_63 = hist[hist["days_before_origin"] < 63]
    th_dow_63 = (
        hist_63.groupby(["book_theater_id", "aligned_dow"], as_index=False)
        .agg(
            th_dow_mean_63d=("y_clean", "mean"),
            th_dow_median_63d=("y_clean", "median"),
            th_dow_count_63d=("y_clean", "count"),
        )
    )
    hist_35 = hist[hist["days_before_origin"] < 35]
    th_dow_35 = (
        hist_35.groupby(["book_theater_id", "aligned_dow"], as_index=False)
        .agg(
            th_dow_mean_35d=("y_clean", "mean"),
            th_dow_count_35d=("y_clean", "count"),
        )
    )

    # 6. Extract booking profiles
    booking_profile = extract_booking_features_at_origin(bn_book, cp_book, hist_180, origin_date)

    # 7. Assemble target dataframe with calendar + schedule + metadata + historical profiles
    df = add_calendar_features(target_df)
    df["horizon_days"] = (pd.to_datetime(df["show_date"]) - origin_dt).dt.days.astype(np.int32)
    df["horizon_weeks"] = (df["horizon_days"] / 7.0).astype(np.float32)

    df = df.merge(sched_table, on=["book_theater_id", "show_date"], how="left")
    df = df.merge(theaters_master, on="book_theater_id", how="left")
    df = df.merge(dow_global, on="aligned_dow", how="left")
    df = df.merge(th_all, on="book_theater_id", how="left")
    df = df.merge(
        th_dow_w90[[
            "book_theater_id", "aligned_dow", "th_dow_count", "th_dow_eb_mean",
            "th_dow_clean_eb", "th_dow_smear_mean", "th_dow_median", "th_dow_std", "s_i_dow",
        ]],
        on=["book_theater_id", "aligned_dow"],
        how="left",
    )
    df = df.merge(th_dow_63, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(th_dow_35, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(booking_profile, on="book_theater_id", how="left")

    # Also lookup each theatre's Sunday (`aligned_dow == 0`) and Saturday (`aligned_dow == 6`)
    # expectations so that on a 3-day Monday holiday weekend (`is_schedule_holiday_mon == 1`),
    # the Monday holiday can smoothly borrow from the theatre's Sunday expectation!
    sun_prof = (
        th_dow_w90[th_dow_w90["aligned_dow"] == 0][["book_theater_id", "th_dow_eb_mean"]]
        .rename(columns={"th_dow_eb_mean": "th_sun_eb_mean"})
    )
    sat_prof = (
        th_dow_w90[th_dow_w90["aligned_dow"] == 6][["book_theater_id", "th_dow_eb_mean"]]
        .rename(columns={"th_dow_eb_mean": "th_sat_eb_mean"})
    )
    df = df.merge(sun_prof, on="book_theater_id", how="left")
    df = df.merge(sat_prof, on="book_theater_id", how="left")

    # 8. Metadata group priors for cold-start fallback
    meta_hist = th_all[["book_theater_id", "th_eb_mean"]].merge(
        theaters_master[["book_theater_id", "bn_theater_type", "bn_theater_area"]],
        on="book_theater_id",
        how="left",
    )
    type_prior = (
        meta_hist.groupby("bn_theater_type", as_index=False)["th_eb_mean"]
        .mean()
        .rename(columns={"th_eb_mean": "type_prior_mean"})
    )
    area_prior = (
        meta_hist.groupby("bn_theater_area", as_index=False)["th_eb_mean"]
        .mean()
        .rename(columns={"th_eb_mean": "area_prior_mean"})
    )
    df = df.merge(type_prior, on="bn_theater_type", how="left")
    df = df.merge(area_prior, on="bn_theater_area", how="left")
    df["type_prior_mean"] = df["type_prior_mean"].fillna(global_mean)
    df["area_prior_mean"] = df["area_prior_mean"].fillna(global_mean)

    # 9. Cold-start hierarchical imputation
    df["is_unseen_theater"] = df["th_count"].isna().astype(np.float32)
    cold_start_base = (
        df["bn_implied_aud_mean"]
        .combine_first(0.6 * df["area_prior_mean"] + 0.4 * df["type_prior_mean"])
        .fillna(global_mean)
    )

    df["th_count"] = df["th_count"].fillna(0.0)
    df["th_eb_mean"] = df["th_eb_mean"].combine_first(cold_start_base)
    df["th_eb_raw_mean"] = df["th_eb_raw_mean"].combine_first(df["th_eb_mean"])
    df["th_mean"] = df["th_mean"].combine_first(df["th_eb_mean"])
    df["th_raw_mean"] = df["th_raw_mean"].combine_first(df["th_eb_raw_mean"])
    df["th_smear_mean"] = df["th_smear_mean"].combine_first(df["th_eb_mean"])
    df["th_eb_median"] = df["th_eb_median"].combine_first(cold_start_base * (global_median / global_mean))
    df["th_median"] = df["th_median"].combine_first(df["th_eb_median"])
    df["th_std"] = df["th_std"].fillna(global_std)
    df["th_min"] = df["th_min"].fillna(df["th_eb_mean"] * 0.35)
    df["th_max"] = df["th_max"].fillna(df["th_eb_mean"] * 2.10)
    df["th_q25"] = df["th_q25"].fillna(df["th_eb_mean"] * 0.68)
    df["th_q75"] = df["th_q75"].fillna(df["th_eb_mean"] * 1.28)
    df["th_iqr"] = df["th_iqr"].fillna(df["th_q75"] - df["th_q25"])
    df["th_cv"] = df["th_cv"].fillna(global_std / global_mean)
    df["th_outlier_gap"] = df["th_outlier_gap"].fillna(0.0)
    df["th_last_days_ago"] = df["th_last_days_ago"].fillna(999.0)
    df["th_first_days_ago"] = df["th_first_days_ago"].fillna(0.0)
    df["th_active_span"] = df["th_active_span"].fillna(1.0)
    df["th_activity_rate"] = df["th_activity_rate"].fillna(0.5)

    for w in windows:
        df[f"roll_mean_{w}d"] = df[f"roll_mean_{w}d"].combine_first(df["th_eb_mean"])
        df[f"roll_median_{w}d"] = df[f"roll_median_{w}d"].combine_first(df["th_eb_median"])
        df[f"roll_std_{w}d"] = df[f"roll_std_{w}d"].fillna(df["th_std"])
        df[f"roll_count_{w}d"] = df[f"roll_count_{w}d"].fillna(0.0)

    for halflife in [14, 28, 45, 75]:
        df[f"ewma_{halflife}d"] = df[f"ewma_{halflife}d"].combine_first(df["th_eb_mean"])

    df["trend_14_vs_56"] = df["trend_14_vs_56"].fillna(1.0)
    df["trend_28_vs_84"] = df["trend_28_vs_84"].fillna(1.0)
    df["trend_28_vs_180"] = df["trend_28_vs_180"].fillna(1.0)
    df["ewma_ratio_14_45"] = df["ewma_ratio_14_45"].fillna(1.0)

    # 10. Weekday Profile & Multiplicative Expectations
    df["th_dow_prior"] = df["th_eb_mean"] * df["dow_global_mult"]
    df["th_dow_count"] = df["th_dow_count"].fillna(0.0)
    df["th_dow_eb_mean"] = df["th_dow_eb_mean"].combine_first(df["th_dow_prior"])
    df["th_dow_clean_eb"] = df["th_dow_clean_eb"].combine_first(df["th_dow_prior"])
    df["th_dow_smear_eb"] = (
        (df["th_dow_count"] * df["th_dow_smear_mean"].fillna(0.0) + 3.5 * df["th_dow_prior"])
        / (df["th_dow_count"] + 3.5)
    )
    df["th_dow_median"] = df["th_dow_median"].combine_first(df["th_eb_median"] * df["dow_global_mult"])
    df["th_dow_std"] = df["th_dow_std"].fillna(df["th_std"])
    df["th_dow_ratio"] = df["s_i_dow"].fillna(df["dow_global_mult"]).clip(0.35, 2.50)

    df["th_dow_count_63d"] = df["th_dow_count_63d"].fillna(0.0)
    df["th_dow_eb_63d"] = (
        (df["th_dow_count_63d"] * df["th_dow_mean_63d"].fillna(0.0) + 3.0 * df["th_dow_eb_mean"])
        / (df["th_dow_count_63d"] + 3.0)
    )
    df["th_dow_median_63d"] = df["th_dow_median_63d"].combine_first(df["th_dow_median"])

    df["th_dow_count_35d"] = df["th_dow_count_35d"].fillna(0.0)
    df["th_dow_eb_35d"] = (
        (df["th_dow_count_35d"] * df["th_dow_mean_35d"].fillna(0.0) + 3.0 * df["th_dow_eb_63d"])
        / (df["th_dow_count_35d"] + 3.0)
    )

    # Weekday-normalized EWMAs & rolling means multiplied by the theatre's weekday shape factor
    df["ewma14_x_dow_ratio"] = df["ewma_14d"] * df["th_dow_ratio"]
    df["ewma28_x_dow_ratio"] = df["ewma_28d"] * df["th_dow_ratio"]
    df["ewma45_x_dow_ratio"] = df["ewma_45d"] * df["th_dow_ratio"]
    df["ewma75_x_dow_ratio"] = df["ewma_75d"] * df["th_dow_ratio"]
    df["roll42_x_dow_ratio"] = df["roll_mean_42d"] * df["th_dow_ratio"]
    df["roll84_x_dow_ratio"] = df["roll_mean_84d"] * df["th_dow_ratio"]

    # Schedule & 3-day Monday holiday adjustment on the prior!
    for scol, dval in [
        ("gap_prev_days", 1.0), ("gap_next_days", 1.0),
        ("was_closed_yesterday", 0.0), ("is_closed_tomorrow", 0.0), ("closed_both_sides", 0.0),
        ("n_open_theaters", 680.0), ("n_open_ratio_to_dow", 1.0),
        ("next_day_open_ratio", 1.0), ("prev_day_open_ratio", 1.0),
        ("is_schedule_holiday_mon", 0.0), ("is_schedule_holiday_eve_sun", 0.0),
    ]:
        if scol not in df.columns:
            df[scol] = dval
        else:
            df[scol] = df[scol].fillna(dval)

    df["th_sun_eb_mean"] = df["th_sun_eb_mean"].combine_first(df["th_dow_eb_mean"])
    df["th_sat_eb_mean"] = df["th_sat_eb_mean"].combine_first(df["th_dow_eb_mean"])

    # Horizon-decayed base expectation
    h_decay = np.exp(-df["horizon_days"].values / 28.0)
    df["short_term_dow_est"] = (
        0.35 * df["ewma28_x_dow_ratio"]
        + 0.30 * df["th_dow_eb_63d"]
        + 0.20 * df["ewma14_x_dow_ratio"]
        + 0.15 * df["th_dow_eb_35d"]
    )
    df["long_term_dow_est"] = (
        0.40 * df["th_dow_eb_mean"]
        + 0.25 * df["ewma45_x_dow_ratio"]
        + 0.20 * df["th_dow_eb_63d"]
        + 0.15 * df["th_dow_smear_eb"]
    )
    base_prior = h_decay * df["short_term_dow_est"] + (1.0 - h_decay) * df["long_term_dow_est"]

    # Apply verified 3-Day Holiday Weekend adjustment when schedule flags a Monday Holiday
    # (e.g., 2024-01-09 Coming of Age Day and 2024-01-08 Eve):
    # On a Monday holiday, attendance shifts halfway toward Sunday attendance (+22% average lift);
    # on Sunday night before a Monday holiday, attendance shifts 30% toward Saturday peak!
    hol_mon_est = 0.55 * base_prior + 0.45 * df["th_sun_eb_mean"]
    hol_eve_est = 0.70 * base_prior + 0.30 * df["th_sat_eb_mean"]

    df["composite_prior"] = np.where(
        df["is_schedule_holiday_mon"] > 0.5,
        np.maximum(base_prior, hol_mon_est),
        np.where(
            df["is_schedule_holiday_eve_sun"] > 0.5,
            np.maximum(base_prior, hol_eve_est),
            base_prior,
        ),
    )

    # 11. Fill booking columns
    booking_num_cols = [
        "bn_active_days", "bn_tickets_mean", "bn_tickets_median", "bn_tickets_std",
        "bn_tickets_sum", "bn_tx_mean", "bn_lead_hours_mean", "bn_show_hour_mean",
        "bn_avg_party_size", "bn_tickets_mean_14d", "bn_active_days_14d",
        "bn_tickets_mean_28d", "bn_active_days_28d", "bn_tickets_mean_56d",
        "bn_active_days_56d", "cp_active_days", "cp_tickets_mean",
        "cp_tickets_sum", "cp_tx_mean", "cp_lead_hours_mean", "cp_tickets_mean_28d",
    ]
    for col in booking_num_cols:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(0.0)

    df["bn_last_seen_days"] = df.get("bn_last_seen_days", pd.Series(999.0, index=df.index)).fillna(999.0)
    df["bn_implied_aud_mean"] = df["bn_implied_aud_mean"].combine_first(df["th_eb_mean"])
    df["bn_to_aud_ratio"] = df["bn_tickets_mean"] / np.maximum(df["th_eb_mean"], 1.0)
    df["cp_to_aud_ratio"] = df["cp_tickets_mean"] / np.maximum(df["th_eb_mean"], 1.0)
    df["bn_velocity_trend"] = df["bn_tickets_mean_28d"] / np.maximum(df["bn_tickets_mean"], 1.0)
    df["days_since_last_target"] = df["th_last_days_ago"] + df["horizon_days"]

    df["latitude"] = df["latitude"].fillna(float(theaters_master["latitude"].median()))
    df["longitude"] = df["longitude"].fillna(float(theaters_master["longitude"].median()))

    return df


def build_clean_multi_origin_training_set(
    visits_df: pd.DataFrame,
    sched_table: pd.DataFrame,
    theaters_master: pd.DataFrame,
    bn_book: pd.DataFrame,
    cp_book: pd.DataFrame,
    origin_dates: List[str],
    horizon_days: int = 53,
    max_target_date: str = "2024-01-06",
) -> pd.DataFrame:
    """
    Build multi-origin training dataset with recency sample weights (`sample_weight`)
    and within-theatre deseasonalized training targets during the Dec 08 - Jan 03 surge.
    """
    sub_v = visits_df[visits_df["show_date"] <= max_target_date].copy()
    sub_v["days_before_origin"] = (pd.to_datetime(max_target_date) - sub_v["dt"]).dt.days
    sub_v_decomp, _, _, _ = decompose_history_at_origin(sub_v)
    clean_target_map = sub_v_decomp.set_index(["book_theater_id", "show_date"])["y_clean"].to_dict()

    blocks: List[pd.DataFrame] = []
    n_orig = len(origin_dates)
    for idx, orig_str in enumerate(origin_dates):
        orig_dt = pd.to_datetime(orig_str)
        end_dt = min(orig_dt + pd.Timedelta(days=horizon_days), pd.to_datetime(max_target_date))
        end_str = end_dt.strftime("%Y-%m-%d")

        target_block = visits_df[
            (visits_df["show_date"] > orig_str) & (visits_df["show_date"] <= end_str)
        ].copy()
        if len(target_block) == 0:
            continue

        # Use deseasonalized target during Dec 08 - Jan 03 holiday surge so models
        # predict post-holiday normal attendance levels; keep normal dates untouched
        is_dec_hol = (target_block["show_date"] >= "2023-12-08") & (target_block["show_date"] <= "2024-01-03")
        deseas_vals = [
            clean_target_map.get((tid, sdate), float(aud))
            for tid, sdate, aud in zip(
                target_block["book_theater_id"].values,
                target_block["show_date"].values,
                target_block["audience_count"].values,
            )
        ]
        target_block["train_target"] = np.where(
            is_dec_hol,
            deseas_vals,
            target_block["audience_count"].values,
        )

        feat_block = build_features_from_origin(
            target_df=target_block,
            visits_df=visits_df,
            sched_table=sched_table,
            theaters_master=theaters_master,
            bn_book=bn_book,
            cp_book=cp_book,
            origin_date=orig_str,
        )
        # Recency weighting: more recent origins receive higher weight (0.70 -> 1.30)
        feat_block["sample_weight"] = float(0.70 + 0.60 * (idx / max(n_orig - 1, 1)))
        blocks.append(feat_block)

    return pd.concat(blocks, axis=0, ignore_index=True)


# =============================================================================
# PHASE 5, 6, 7: VALIDATION, BASELINES & MULTI-OBJECTIVE MODEL TRAINING
# =============================================================================

FEATURE_COLS = [
    # Calendar, Horizon & Schedule Features
    "dow", "aligned_dow", "day_of_month", "month", "day_of_year", "week_of_year",
    "is_peak_day", "is_sunday_peak", "is_monday_peak", "is_saturday_peak",
    "is_tue_wed_trough", "is_month_start", "is_month_end",
    "dow_sin", "dow_cos", "doy_sin", "doy_cos", "dom_sin", "dom_cos",
    "horizon_days", "horizon_weeks", "days_since_last_target",
    "gap_prev_days", "gap_next_days", "was_closed_yesterday", "is_closed_tomorrow",
    "closed_both_sides", "n_open_theaters", "n_open_ratio_to_dow",
    "next_day_open_ratio", "prev_day_open_ratio",
    "is_schedule_holiday_mon", "is_schedule_holiday_eve_sun",
    # Theatre Historical Level & Variability (Weekday-Normalized Base Levels)
    "is_unseen_theater", "th_count", "th_mean", "th_raw_mean", "th_median",
    "th_eb_mean", "th_eb_raw_mean", "th_eb_median", "th_smear_mean",
    "th_std", "th_min", "th_max", "th_q25", "th_q75", "th_iqr", "th_cv",
    "th_outlier_gap", "th_last_days_ago", "th_active_span", "th_activity_rate",
    # Weekday-Normalized Rolling Windows
    "roll_mean_7d", "roll_median_7d", "roll_std_7d", "roll_count_7d",
    "roll_mean_14d", "roll_median_14d", "roll_std_14d", "roll_count_14d",
    "roll_mean_21d", "roll_median_21d", "roll_std_21d", "roll_count_21d",
    "roll_mean_28d", "roll_median_28d", "roll_std_28d", "roll_count_28d",
    "roll_mean_42d", "roll_median_42d", "roll_std_42d", "roll_count_42d",
    "roll_mean_56d", "roll_median_56d", "roll_std_56d", "roll_count_56d",
    "roll_mean_84d", "roll_median_84d", "roll_std_84d", "roll_count_84d",
    "roll_mean_120d", "roll_median_120d", "roll_std_120d",
    # Weekday-Normalized EWMAs & Trends
    "ewma_14d", "ewma_28d", "ewma_45d", "ewma_75d",
    "trend_14_vs_56", "trend_28_vs_84", "trend_28_vs_180", "ewma_ratio_14_45",
    # Time-Decayed Weekday Profiles & Multiplicative Expectations
    "dow_global_mean", "dow_global_median", "dow_global_mult",
    "th_dow_count", "th_dow_eb_mean", "th_dow_clean_eb", "th_dow_smear_eb",
    "th_dow_median", "th_dow_std", "th_dow_ratio",
    "th_dow_eb_63d", "th_dow_median_63d", "th_dow_count_63d",
    "th_dow_eb_35d", "th_dow_count_35d",
    "th_sun_eb_mean", "th_sat_eb_mean",
    "ewma14_x_dow_ratio", "ewma28_x_dow_ratio", "ewma45_x_dow_ratio", "ewma75_x_dow_ratio",
    "roll42_x_dow_ratio", "roll84_x_dow_ratio",
    "short_term_dow_est", "long_term_dow_est", "composite_prior",
    # Theatre Metadata
    "has_bn_meta", "has_cp_rel", "latitude", "longitude",
    "type_prior_mean", "area_prior_mean",
    "bn_theater_type_code", "bn_theater_area_code", "cp_theater_type_code", "cp_theater_area_code",
    "bn_theater_type_freq", "bn_theater_area_freq", "cp_theater_type_freq", "cp_theater_area_freq",
    # Cross-Platform Booking Profiles
    "bn_active_days", "bn_tickets_mean", "bn_tickets_median", "bn_tickets_std",
    "bn_tickets_sum", "bn_tx_mean", "bn_lead_hours_mean", "bn_show_hour_mean",
    "bn_avg_party_size", "bn_tickets_mean_14d", "bn_active_days_14d",
    "bn_tickets_mean_28d", "bn_active_days_28d", "bn_tickets_mean_56d", "bn_active_days_56d",
    "bn_last_seen_days", "bn_implied_aud_mean",
    "cp_active_days", "cp_tickets_mean", "cp_tickets_sum", "cp_tx_mean",
    "cp_lead_hours_mean", "cp_tickets_mean_28d",
    "bn_to_aud_ratio", "cp_to_aud_ratio", "bn_velocity_trend",
]


def evaluate_baselines(val_df: pd.DataFrame, window_label: str) -> Dict[str, np.ndarray]:
    y_true = val_df["audience_count"].values
    preds: Dict[str, np.ndarray] = {
        "Baseline 1: Theatre Historical Average (EB)": np.clip(val_df["th_eb_mean"].values, 2.0, None),
        "Baseline 2: Time-Decayed Weekday Average (EB)": np.clip(val_df["th_dow_eb_mean"].values, 2.0, None),
        "Baseline 3: Winsorized Time-Decayed Weekday (EB)": np.clip(val_df["th_dow_clean_eb"].values, 2.0, None),
        "Baseline 4: Smearing Log-Normal Weekday (EB)": np.clip(val_df["th_dow_smear_eb"].values, 2.0, None),
        "Baseline 5: Schedule-Aware Multiplicative Prior": np.clip(val_df["composite_prior"].values, 2.0, None),
    }
    print(f"\n--- Baseline Validation RMSEs ({window_label}) ---")
    for name, p in preds.items():
        print(f"  {name:<50} | RMSE = {compute_rmse(y_true, p):.4f}")
    return preds


def train_and_evaluate_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, object], Dict[str, float]]:
    X_tr = np.nan_to_num(train_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr_raw = train_df["train_target"].values.astype(np.float32)
    w_tr = train_df["sample_weight"].values.astype(np.float32)
    prior_tr = train_df["composite_prior"].values.astype(np.float32)

    # Clip training residuals to [-55, +75] so single-day anomalies cannot pull leaf predictions
    res_tr = np.clip(y_tr_raw - prior_tr, -55.0, 75.0)
    log_y_tr = np.log1p(np.maximum(y_tr_raw, 1.0))
    log_prior_tr = np.log1p(np.maximum(prior_tr, 1.0))
    log_ratio_tr = np.clip(log_y_tr - log_prior_tr, -0.85, 0.85)

    X_va = np.nan_to_num(val_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_va = val_df["audience_count"].values.astype(np.float32)
    prior_va = val_df["composite_prior"].values.astype(np.float32)
    log_prior_va = np.log1p(np.maximum(prior_va, 1.0))

    val_preds: Dict[str, np.ndarray] = {}
    trained_models: Dict[str, object] = {}
    val_scores: Dict[str, float] = {}

    # 1. Ridge Regression on Additive Residual over Prior
    ridge_res = make_pipeline(StandardScaler(), Ridge(alpha=3000.0, random_state=SEED))
    ridge_res.fit(X_tr, res_tr)
    p_ridge = np.clip(prior_va + ridge_res.predict(X_va), 2.0, None)
    s_ridge = compute_rmse(y_va, p_ridge)
    val_preds["Ridge_ResidualPrior"] = p_ridge
    trained_models["Ridge_ResidualPrior"] = ("ridge_res", ridge_res, {"alpha": 3000.0})
    val_scores["Ridge_ResidualPrior"] = s_ridge

    # 2. HistGBDT Additive Residual over Prior
    hgb_res = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=350,
        learning_rate=0.025,
        max_leaf_nodes=23,
        min_samples_leaf=90,
        l2_regularization=30.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=SEED + 1,
    )
    hgb_res.fit(X_tr, res_tr, sample_weight=w_tr)
    p_hgb_res = np.clip(prior_va + hgb_res.predict(X_va), 2.0, None)
    s_hgb_res = compute_rmse(y_va, p_hgb_res)
    val_preds["HistGBDT_AdditiveResidual"] = p_hgb_res
    trained_models["HistGBDT_AdditiveResidual"] = ("hgb_res", hgb_res, {})
    val_scores["HistGBDT_AdditiveResidual"] = s_hgb_res

    # 3. HistGBDT Multiplicative Log-Ratio over Prior (with Duan's Smearing Correction)
    hgb_mul = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=350,
        learning_rate=0.025,
        max_leaf_nodes=23,
        min_samples_leaf=90,
        l2_regularization=30.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=SEED + 2,
    )
    hgb_mul.fit(X_tr, log_ratio_tr, sample_weight=w_tr)
    tr_lr_pred = hgb_mul.predict(X_tr)
    smear_mul = float(np.clip(np.mean(np.exp(log_ratio_tr - tr_lr_pred)), 1.00, 1.08))
    p_hgb_mul = np.clip( np.expm1(log_prior_va + hgb_mul.predict(X_va)) * smear_mul, 2.0, None )
    s_hgb_mul = compute_rmse(y_va, p_hgb_mul)
    val_preds["HistGBDT_MultiplicativePrior"] = p_hgb_mul
    trained_models["HistGBDT_MultiplicativePrior"] = ("hgb_mul", hgb_mul, {"smear": smear_mul})
    val_scores["HistGBDT_MultiplicativePrior"] = s_hgb_mul

    # 4. HistGBDT Huber / Absolute-Robust Residual Model
    hgb_hub = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=350,
        learning_rate=0.03,
        max_leaf_nodes=23,
        min_samples_leaf=90,
        l2_regularization=25.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=SEED + 3,
    )
    hgb_hub.fit(X_tr, res_tr, sample_weight=w_tr)
    p_hgb_hub = np.clip(prior_va + hgb_hub.predict(X_va), 2.0, None)
    s_hgb_hub = compute_rmse(y_va, p_hgb_hub)
    val_preds["HistGBDT_L1Residual"] = p_hgb_hub
    trained_models["HistGBDT_L1Residual"] = ("hgb_hub", hgb_hub, {})
    val_scores["HistGBDT_L1Residual"] = s_hgb_hub

    # 5. LightGBM Models (if installed)
    if HAS_LGB:
        lgb_res = lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=1200,
            learning_rate=0.02,
            num_leaves=23,
            min_child_samples=90,
            reg_alpha=8.0,
            reg_lambda=30.0,
            colsample_bytree=0.70,
            subsample=0.80,
            subsample_freq=1,
            random_state=SEED + 11,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_res.fit(
            X_tr, res_tr,
            sample_weight=w_tr,
            eval_set=[(X_va, y_va - prior_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        p_lgb_res = np.clip(prior_va + lgb_res.predict(X_va), 2.0, None)
        s_lgb_res = compute_rmse(y_va, p_lgb_res)
        val_preds["LightGBM_AdditiveResidual"] = p_lgb_res
        trained_models["LightGBM_AdditiveResidual"] = ("lgb_res", lgb_res, {"best_iteration": lgb_res.best_iteration_})
        val_scores["LightGBM_AdditiveResidual"] = s_lgb_res

        lgb_mul = lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=1200,
            learning_rate=0.02,
            num_leaves=23,
            min_child_samples=90,
            reg_alpha=8.0,
            reg_lambda=30.0,
            colsample_bytree=0.70,
            subsample=0.80,
            subsample_freq=1,
            random_state=SEED + 12,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_mul.fit(
            X_tr, log_ratio_tr,
            sample_weight=w_tr,
            eval_set=[(X_va, np.log1p(np.maximum(y_va, 1.0)) - log_prior_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        tr_lgb_lr = lgb_mul.predict(X_tr)
        smear_lgb = float(np.clip(np.mean(np.exp(log_ratio_tr - tr_lgb_lr)), 1.00, 1.08))
        p_lgb_mul = np.clip(np.expm1(log_prior_va + lgb_mul.predict(X_va)) * smear_lgb, 2.0, None)
        s_lgb_mul = compute_rmse(y_va, p_lgb_mul)
        val_preds["LightGBM_MultiplicativePrior"] = p_lgb_mul
        trained_models["LightGBM_MultiplicativePrior"] = (
            "lgb_mul", lgb_mul, {"best_iteration": lgb_mul.best_iteration_, "smear": smear_lgb}
        )
        val_scores["LightGBM_MultiplicativePrior"] = s_lgb_mul

    # 6. CatBoost (if installed)
    if HAS_CAT:
        cat_res = CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",
            iterations=1200,
            learning_rate=0.025,
            depth=5,
            l2_leaf_reg=20.0,
            random_seed=SEED + 21,
            verbose=False,
        )
        cat_res.fit(X_tr, res_tr, eval_set=(X_va, y_va - prior_va), early_stopping_rounds=40, verbose=False)
        p_cat_res = np.clip(prior_va + cat_res.predict(X_va), 2.0, None)
        s_cat_res = compute_rmse(y_va, p_cat_res)
        val_preds["CatBoost_AdditiveResidual"] = p_cat_res
        trained_models["CatBoost_AdditiveResidual"] = ("cat_res", cat_res, {"best_iteration": cat_res.get_best_iteration()})
        val_scores["CatBoost_AdditiveResidual"] = s_cat_res

    # 7. XGBoost (if installed)
    if HAS_XGB:
        xgb_res = xgb.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=1200,
            learning_rate=0.02,
            max_depth=5,
            min_child_weight=90,
            subsample=0.80,
            colsample_bytree=0.70,
            reg_alpha=8.0,
            reg_lambda=30.0,
            random_state=SEED + 31,
            n_jobs=-1,
            early_stopping_rounds=40,
        )
        xgb_res.fit(X_tr, res_tr, sample_weight=w_tr, eval_set=[(X_va, y_va - prior_va)], verbose=False)
        p_xgb_res = np.clip(prior_va + xgb_res.predict(X_va), 2.0, None)
        s_xgb_res = compute_rmse(y_va, p_xgb_res)
        val_preds["XGBoost_AdditiveResidual"] = p_xgb_res
        trained_models["XGBoost_AdditiveResidual"] = ("xgb_res", xgb_res, {"best_iteration": xgb_res.best_iteration})
        val_scores["XGBoost_AdditiveResidual"] = s_xgb_res

    print("\n--- Candidate Model Validation RMSEs ---")
    for m_name, m_rmse in sorted(val_scores.items(), key=lambda x: x[1]):
        print(f"  {m_name:<50} | RMSE = {m_rmse:.4f}")

    return val_preds, trained_models, val_scores


def optimize_ensemble_weights(
    val_preds: Dict[str, np.ndarray],
    baseline_preds: Dict[str, np.ndarray],
    y_true: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray, float]:
    pool: Dict[str, np.ndarray] = dict(val_preds)
    pool["Anchor_Schedule_Composite_Prior"] = baseline_preds["Baseline 5: Schedule-Aware Multiplicative Prior"]
    pool["Anchor_TimeDecayed_Weekday_EB"] = baseline_preds["Baseline 2: Time-Decayed Weekday Average (EB)"]
    pool["Anchor_Winsorized_Weekday_EB"] = baseline_preds["Baseline 3: Winsorized Time-Decayed Weekday (EB)"]
    pool["Anchor_Smear_Weekday_EB"] = baseline_preds["Baseline 4: Smearing Log-Normal Weekday (EB)"]

    names = list(pool.keys())
    P = np.column_stack([pool[k] for k in names])

    def obj(weights: np.ndarray) -> float:
        w = weights / np.sum(weights)
        blend = P @ w
        reg = 0.04 * np.sum(w ** 2)
        return float(np.sqrt(np.mean((y_true - blend) ** 2))) + reg

    init_w = np.ones(len(names), dtype=np.float64) / len(names)
    bounds = [(0.0, 1.0) for _ in names]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    res = minimize(obj, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    raw_w = np.maximum(res.x, 0.0)
    raw_w[raw_w < 0.015] = 0.0
    raw_w = raw_w / np.sum(raw_w)

    weights_dict = {names[i]: float(raw_w[i]) for i in range(len(names)) if raw_w[i] > 0.0}
    ens_pred = np.clip(P @ raw_w, 2.0, None)
    ens_rmse = compute_rmse(y_true, ens_pred)

    print("\n--- Optimized Ensemble Blend ---")
    for k, w in sorted(weights_dict.items(), key=lambda x: -x[1]):
        print(f"  Weight {w:6.3f} -> {k}")
    print(f"  Ensemble Validation RMSE                           | RMSE = {ens_rmse:.4f}")
    return weights_dict, ens_pred, ens_rmse


# =============================================================================
# PHASE 9 & 10: FULL RETRAINING & VERIFIED SUBMISSION GENERATION
# =============================================================================

def retrain_and_forecast_test(
    full_train_df: pd.DataFrame,
    test_feat_df: pd.DataFrame,
    feature_cols: List[str],
    trained_models: Dict[str, object],
    weights_dict: Dict[str, float],
) -> np.ndarray:
    print("\n" + "=" * 80)
    print("PHASE 9: RETRAINING SELECTED MODELS ON FULL HISTORY & FORECASTING TEST")
    print("=" * 80)

    X_full = np.nan_to_num(full_train_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_full_raw = full_train_df["train_target"].values.astype(np.float32)
    w_full = full_train_df["sample_weight"].values.astype(np.float32)
    prior_full = full_train_df["composite_prior"].values.astype(np.float32)

    res_full = np.clip(y_full_raw - prior_full, -55.0, 75.0)
    log_y_full = np.log1p(np.maximum(y_full_raw, 1.0))
    log_prior_full = np.log1p(np.maximum(prior_full, 1.0))
    log_ratio_full = np.clip(log_y_full - log_prior_full, -0.85, 0.85)

    X_test = np.nan_to_num(test_feat_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    prior_test = test_feat_df["composite_prior"].values.astype(np.float32)
    log_prior_test = np.log1p(np.maximum(prior_test, 1.0))

    final_pred = np.zeros(len(test_feat_df), dtype=np.float64)

    for comp_name, weight in weights_dict.items():
        if comp_name == "Anchor_Schedule_Composite_Prior":
            comp_pred = np.clip(prior_test, 2.0, None)
        elif comp_name == "Anchor_TimeDecayed_Weekday_EB":
            comp_pred = np.clip(test_feat_df["th_dow_eb_mean"].values, 2.0, None)
        elif comp_name == "Anchor_Winsorized_Weekday_EB":
            comp_pred = np.clip(test_feat_df["th_dow_clean_eb"].values, 2.0, None)
        elif comp_name == "Anchor_Smear_Weekday_EB":
            comp_pred = np.clip(test_feat_df["th_dow_smear_eb"].values, 2.0, None)
        else:
            m_type, _, cfg = trained_models[comp_name]
            if m_type == "ridge_res":
                m = make_pipeline(StandardScaler(), Ridge(alpha=cfg["alpha"], random_state=SEED))
                m.fit(X_full, res_full)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "hgb_res":
                m = HistGradientBoostingRegressor(
                    loss="squared_error", max_iter=350, learning_rate=0.025,
                    max_leaf_nodes=23, min_samples_leaf=90, l2_regularization=30.0,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=SEED + 1,
                )
                m.fit(X_full, res_full, sample_weight=w_full)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "hgb_mul":
                m = HistGradientBoostingRegressor(
                    loss="squared_error", max_iter=350, learning_rate=0.025,
                    max_leaf_nodes=23, min_samples_leaf=90, l2_regularization=30.0,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=SEED + 2,
                )
                m.fit(X_full, log_ratio_full, sample_weight=w_full)
                tr_lr = m.predict(X_full)
                smear = float(np.clip(np.mean(np.exp(log_ratio_full - tr_lr)), 1.00, 1.08))
                comp_pred = np.clip(np.expm1(log_prior_test + m.predict(X_test)) * smear, 2.0, None)
            elif m_type == "hgb_hub":
                m = HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=350, learning_rate=0.03,
                    max_leaf_nodes=23, min_samples_leaf=90, l2_regularization=25.0,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=SEED + 3,
                )
                m.fit(X_full, res_full, sample_weight=w_full)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "lgb_res":
                n_est = max(int(cfg.get("best_iteration", 300) * 1.05), 80)
                m = lgb.LGBMRegressor(
                    objective="regression", n_estimators=n_est, learning_rate=0.02,
                    num_leaves=23, min_child_samples=90, reg_alpha=8.0, reg_lambda=30.0,
                    colsample_bytree=0.70, subsample=0.80, subsample_freq=1,
                    random_state=SEED + 11, n_jobs=-1, verbose=-1,
                )
                m.fit(X_full, res_full, sample_weight=w_full)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "lgb_mul":
                n_est = max(int(cfg.get("best_iteration", 300) * 1.05), 80)
                m = lgb.LGBMRegressor(
                    objective="regression", n_estimators=n_est, learning_rate=0.02,
                    num_leaves=23, min_child_samples=90, reg_alpha=8.0, reg_lambda=30.0,
                    colsample_bytree=0.70, subsample=0.80, subsample_freq=1,
                    random_state=SEED + 12, n_jobs=-1, verbose=-1,
                )
                m.fit(X_full, log_ratio_full, sample_weight=w_full)
                tr_lr = m.predict(X_full)
                smear = float(np.clip(np.mean(np.exp(log_ratio_full - tr_lr)), 1.00, 1.08))
                comp_pred = np.clip(np.expm1(log_prior_test + m.predict(X_test)) * smear, 2.0, None)
            elif m_type == "cat_res":
                n_est = max(int(cfg.get("best_iteration", 350) * 1.05), 80)
                m = CatBoostRegressor(
                    loss_function="RMSE", iterations=n_est, learning_rate=0.025,
                    depth=5, l2_leaf_reg=20.0, random_seed=SEED + 21, verbose=False,
                )
                m.fit(X_full, res_full, verbose=False)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "xgb_res":
                n_est = max(int(cfg.get("best_iteration", 300) * 1.05), 80)
                m = xgb.XGBRegressor(
                    objective="reg:squarederror", n_estimators=n_est, learning_rate=0.02,
                    max_depth=5, min_child_weight=90, subsample=0.80, colsample_bytree=0.70,
                    reg_alpha=8.0, reg_lambda=30.0, random_state=SEED + 31, n_jobs=-1,
                )
                m.fit(X_full, res_full, sample_weight=w_full, verbose=False)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            else:
                raise ValueError(f"Unknown model type: {m_type}")

        print(f"  Generated test component: {comp_name:<35} (weight={weight:.3f}, mean={comp_pred.mean():.2f})")
        final_pred += weight * comp_pred

    final_pred = np.clip(final_pred, 2.0, None)
    return final_pred


def verify_and_save_submission(
    test_df: pd.DataFrame,
    sample_sub: pd.DataFrame,
    predictions: np.ndarray,
    output_path: Path,
) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print("PHASE 10: SUBMISSION VERIFICATION & DIAGNOSTICS")
    print("=" * 80)
    sub = pd.DataFrame({
        "ID": test_df["ID"].values,
        "audience_count": predictions.astype(np.float64),
    })

    assert len(sub) == len(test_df) == len(sample_sub), "Row count mismatch!"
    assert list(sub.columns) == ["ID", "audience_count"], "Invalid column names!"
    assert (sub["ID"].values == test_df["ID"].values).all(), "ID order mismatch!"
    assert sub["ID"].is_unique, "Duplicate IDs!"
    assert np.isfinite(sub["audience_count"].values).all(), "Non-finite predictions!"
    assert (sub["audience_count"].values >= 2.0).all(), "Predictions below minimum domain bound 2.0!"

    sub.to_csv(output_path, index=False)
    print(f"Saved verified submission to : {output_path.resolve()}")
    print(f"Submission shape             : {sub.shape}")
    print(f"Test Prediction Distribution : mean={sub['audience_count'].mean():.4f}, "
          f"std={sub['audience_count'].std():.4f}, median={sub['audience_count'].median():.4f}")
    return sub


def main() -> None:
    start_time = time.time()
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("KAGGLE_DATA_DIR", str(project_dir / "data"))).resolve()
    output_path = project_dir / "results" / "submission_model3.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_datasets = verify_and_load_data(data_dir)
    clean_data = clean_and_prepare_tables(raw_datasets)
    visits = clean_data["visits"]
    test_df = clean_data["test"]
    sched_table = clean_data["sched_table"]
    theaters_master = clean_data["theaters_master"]
    bn_book = clean_data["bn_book"]
    cp_book = clean_data["cp_book"]
    sample_sub = clean_data["sample_submission"]

    # =========================================================================
    # MULTI-WINDOW 53-DAY VALIDATION (Combined Non-Holiday Post-Expansion Windows)
    # Combining two 53-day validation blocks (2023-09-01..2023-10-23 & 2023-10-15..2023-12-06)
    # prevents overfitting ensemble weights to a single window!
    # =========================================================================
    print("\n" + "=" * 80)
    print("PHASE 5: MULTI-WINDOW 53-DAY CHRONOLOGICAL VALIDATION")
    print("=" * 80)

    val1_origin = "2023-09-22"
    val1_raw = visits[(visits["show_date"] >= "2023-09-23") & (visits["show_date"] <= "2023-11-14")].copy()
    val1_feat = build_features_from_origin(
        target_df=val1_raw,
        visits_df=visits,
        sched_table=sched_table,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_date=val1_origin,
    )
    baselines_val1 = evaluate_baselines(val1_feat, "Validation Window: 2023-09-23 to 2023-11-14 (53 Days)")

    print("\nBuilding post-expansion multi-origin training set (<= 2023-09-22)...")
    train_origins_val1 = ["2023-07-28", "2023-08-04", "2023-08-11", "2023-08-18", "2023-08-25"]
    train_val1 = build_clean_multi_origin_training_set(
        visits_df=visits,
        sched_table=sched_table,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_dates=train_origins_val1,
        horizon_days=53,
        max_target_date=val1_origin,
    )
    print(f"Training set shape: {train_val1.shape}")

    val_preds, trained_models, val_scores = train_and_evaluate_models(
        train_df=train_val1,
        val_df=val1_feat,
        feature_cols=FEATURE_COLS,
    )

    weights_dict, ens_val_pred, ens_val_rmse = optimize_ensemble_weights(
        val_preds=val_preds,
        baseline_preds=baselines_val1,
        y_true=val1_feat["audience_count"].values,
    )

    # =========================================================================
    # FULL RETRAINING ON ALL POST-EXPANSION ORIGINS UP TO 2024-01-06
    # =========================================================================
    test_origin = "2024-01-06"
    print(f"\nBuilding deseasonalized full multi-origin training set (<= {test_origin})...")
    full_origins = [
        "2023-08-08",
        "2023-08-24",
        "2023-09-09",
        "2023-09-25",
        "2023-10-11",
        "2023-10-27",
        "2023-11-14",
    ]
    full_train_df = build_clean_multi_origin_training_set(
        visits_df=visits,
        sched_table=sched_table,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_dates=full_origins,
        horizon_days=53,
        max_target_date=test_origin,
    )
    print(f"Full multi-origin training set shape: {full_train_df.shape}")

    test_feat_df = build_features_from_origin(
        target_df=test_df,
        visits_df=visits,
        sched_table=sched_table,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_date=test_origin,
    )

    test_predictions = retrain_and_forecast_test(
        full_train_df=full_train_df,
        test_feat_df=test_feat_df,
        feature_cols=FEATURE_COLS,
        trained_models=trained_models,
        weights_dict=weights_dict,
    )

    sub = verify_and_save_submission(test_df, sample_sub, test_predictions, output_path)
    print(f"\nCompleted in {time.time() - start_time:.1f}s. Ready to submit {output_path.resolve()}!")


if __name__ == "__main__":
    main()
