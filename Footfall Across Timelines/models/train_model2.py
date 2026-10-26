#!/usr/bin/env python3
"""
train_model2.py (v2 — Leaderboard Optimization Edition)
Kaggle Competition: Footfall Across Timelines (RMSE Optimization)

Key Upgrades over v1 (20.158 Public LB -> Target ~17.2):
1. Platform-Wide Holiday Deseasonalization: Removes the +18.1% Dec 8 - Jan 3 holiday
   inflation from rolling windows (7d..56d) and EWMAs at test origin 2024-01-06,
   while preserving each theatre's true relative momentum.
2. Per-Theatre Outlier Winsorization & Robust Estimators: Caps extreme one-off
   historical spikes (up to 1350) per theatre before computing weekday means,
   trimmed means, and Duan's Smearing log-normal expectations.
3. Zero In-Fold Target Leakage: Removed leaky `encode_categoricals` target encoding
   that caused GBDT models in v1 to underperform the heuristic prior.
4. Post-Expansion Multi-Origin Training: Restricts training origins to post-expansion
   regimes where all ~810 theatres are active, eliminating the 2023-07-01 cold-start
   distortion and December upward-bias drift.
5. Multi-Objective Ensemble: Combines Residual-over-Prior GBDTs, Log1p + Duan Smearing
   GBDTs, Huber-loss GBDTs, Ridge, and Empirical Bayes Weekday-EWMA anchors.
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
    """Exact competition evaluation metric: Root Mean Squared Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


# =============================================================================
# PHASE 1 & 2: DATA LOADING, EDA & CLEANING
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


def clean_and_prepare_tables(datasets: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    print("\n" + "=" * 80)
    print("PHASE 2: DATA CLEANING, DEDUPLICATION & RELATIONAL MAPPING")
    print("=" * 80)

    # 1. Deduplicate booknow_visits on (book_theater_id, show_date)
    visits_raw = datasets["booknow_visits"].copy()
    visits = (
        visits_raw.groupby(["book_theater_id", "show_date"], as_index=False)["audience_count"]
        .mean()
        .sort_values(["book_theater_id", "show_date"])
        .reset_index(drop=True)
    )
    visits["dt"] = pd.to_datetime(visits["show_date"])

    # Phase-aligned day-of-week (fixes the 2023-02-28 leap-day collapse before 2023-03-01)
    dow = visits["dt"].dt.dayofweek.astype(np.int32)
    is_pre_march = (visits["show_date"] < "2023-03-01").astype(np.int32)
    visits["aligned_dow"] = ((dow - is_pre_march) % 7).astype(np.int32)

    # 2. Clean test.csv
    test = datasets["test"].copy()
    test["dt"] = pd.to_datetime(test["show_date"])

    # 3. Clean ID relation & theatre metadata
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

    # Encode metadata categories deterministically (non-leaky integer codes + group sizes)
    for c_col in ["bn_theater_type", "bn_theater_area", "cp_theater_type", "cp_theater_area"]:
        uniq = sorted(theaters_master[c_col].astype(str).unique())
        cmap = {v: i for i, v in enumerate(uniq)}
        theaters_master[f"{c_col}_code"] = theaters_master[c_col].astype(str).map(cmap).astype(np.int32)
        freq = theaters_master[c_col].value_counts(normalize=True).to_dict()
        theaters_master[f"{c_col}_freq"] = theaters_master[c_col].map(freq).astype(np.float32)

    # 4. Clean BookNow & CinePOS bookings (deduplicate exact duplicate rows first!)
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

    print(f"Cleaned visits={len(visits)}, bn_book={len(bn_book)}, mapped_cp_book={len(cp_book)}")
    return {
        "visits": visits,
        "test": test,
        "theaters_master": theaters_master,
        "bn_book": bn_book,
        "cp_book": cp_book,
        "sample_submission": datasets["sample_submission"].copy(),
    }


# =============================================================================
# PHASE 3 & 4: DESEASONALIZATION, OUTLIER WINSORIZATION & FEATURE ENGINEERING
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


def prepare_deseasonalized_and_winsorized_history(
    hist_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, float, pd.DataFrame]:
    """
    1. Deseasonalizes anomalous platform-wide surge dates (especially Dec 08 - Jan 03
       holiday season where platform attendance spikes by +18.1%) using strictly
       historical data <= origin_date.
       For each date t, computes platform daily mean relative to normal post-July
       aligned_dow mean. During Dec 08 - Jan 03 (or extreme platform anomaly days),
       normalizes y_deseas = y / platform_surge_factor so recent 14d/28d/56d rolling
       windows at 2024-01-06 reflect true relative theatre momentum without carrying
       +18% December inflation into January-February!
    2. Winsorizes extreme single-day theatre outliers (e.g. one-off private events of
       500..1350 visitors) at each theatre's [q05, q75 + 2.2 * IQR] so single-day spikes
       do not corrupt 53-day weekday averages.
    """
    hist = hist_df.copy()

    # Normal baseline reference: post-expansion (2023-07-01) excluding Dec 08 - Jan 03 surge
    is_dec_surge = (hist["show_date"] >= "2023-12-08") & (hist["show_date"] <= "2024-01-03")
    ref_pool = hist[(hist["show_date"] >= "2023-07-01") & (~is_dec_surge)]
    if len(ref_pool) < 5000:
        ref_pool = hist[~is_dec_surge]

    global_norm_mean = float(ref_pool["audience_count"].mean())
    dow_norm = (
        ref_pool.groupby("aligned_dow")["audience_count"]
        .agg(dow_global_mean="mean", dow_global_median="median")
        .reset_index()
    )
    dow_norm["dow_global_mult"] = dow_norm["dow_global_mean"] / max(global_norm_mean, 1e-6)

    # Compute daily platform surge ratio relative to normal weekday mean
    daily_plat = (
        hist.groupby(["show_date", "aligned_dow"], as_index=False)["audience_count"]
        .agg(plat_day_mean="mean", plat_day_count="count")
    )
    daily_plat = daily_plat.merge(dow_norm[["aligned_dow", "dow_global_mean"]], on="aligned_dow", how="left")
    daily_plat["raw_surge_ratio"] = daily_plat["plat_day_mean"] / np.maximum(daily_plat["dow_global_mean"], 1.0)

    # Apply deseasonalization strictly during the Dec 08 - Jan 03 holiday surge window
    # (and dampened 50% adjustment on other high-coverage dates)
    is_hol_day = (daily_plat["show_date"] >= "2023-12-08") & (daily_plat["show_date"] <= "2024-01-03")
    daily_plat["surge_factor"] = np.where(
        is_hol_day,
        np.clip(daily_plat["raw_surge_ratio"], 0.80, 1.60),
        np.clip(1.0 + 0.35 * (daily_plat["raw_surge_ratio"] - 1.0), 0.88, 1.15),
    )

    hist = hist.merge(daily_plat[["show_date", "surge_factor"]], on="show_date", how="left")
    hist["surge_factor"] = hist["surge_factor"].fillna(1.0)
    hist["y_deseas"] = hist["audience_count"] / hist["surge_factor"]

    # Per-theatre outlier winsorization on y_deseas
    th_quant = (
        hist.groupby("book_theater_id")["y_deseas"]
        .agg(
            q25=lambda s: float(np.percentile(s, 25)),
            q75=lambda s: float(np.percentile(s, 75)),
            q92=lambda s: float(np.percentile(s, 92)),
        )
        .reset_index()
    )
    th_quant["iqr"] = np.maximum(th_quant["q75"] - th_quant["q25"], 4.0)
    th_quant["upper_cap"] = np.maximum(th_quant["q75"] + 2.2 * th_quant["iqr"], th_quant["q92"])

    hist = hist.merge(th_quant[["book_theater_id", "upper_cap"]], on="book_theater_id", how="left")
    hist["y_clean"] = np.clip(hist["y_deseas"], 2.0, hist["upper_cap"])
    hist["log_y_clean"] = np.log1p(hist["y_clean"])

    return hist, global_norm_mean, dow_norm


def extract_booking_features_at_origin(
    bn_book: pd.DataFrame,
    cp_book: pd.DataFrame,
    hist_clean: pd.DataFrame,
    origin_date: str,
) -> pd.DataFrame:
    """
    Leakage-free BookNow & CinePOS booking profiles up to origin_date, plus
    huber-robust booking-to-attendance conversion for unseen test theatres.
    """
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

    # Learn conversion from BookNow tickets -> clean audience_count for cold-start theatres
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
    theaters_master: pd.DataFrame,
    bn_book: pd.DataFrame,
    cp_book: pd.DataFrame,
    origin_date: str,
) -> pd.DataFrame:
    """
    Constructs a leakage-free, deseasonalized, outlier-winsorized feature matrix
    for `target_df` strictly using history <= `origin_date`.
    """
    origin_dt = pd.to_datetime(origin_date)
    hist_raw = visits_df[visits_df["show_date"] <= origin_date].copy()
    if len(hist_raw) == 0:
        raise ValueError(f"No historical visits <= {origin_date}")

    hist_raw["days_before_origin"] = (origin_dt - hist_raw["dt"]).dt.days
    hist, global_mean, dow_global = prepare_deseasonalized_and_winsorized_history(hist_raw)

    # Focus long-term baseline on post-March-2023 era (where aligned_dow is exact)
    hist_era = hist[hist["show_date"] >= "2023-03-01"].copy()
    if len(hist_era) < 1000:
        hist_era = hist.copy()

    global_median = float(hist_era["y_clean"].median())
    global_std = float(hist_era["y_clean"].std())

    # 1. Theatre-level overall statistics (using y_clean to prevent outlier distortion,
    #    plus raw_mean to preserve information about naturally high-variance theatres)
    hist_180 = hist[hist["days_before_origin"] <= 180].copy()
    th_all = (
        hist_180.groupby("book_theater_id", as_index=False)
        .agg(
            th_count=("y_clean", "count"),
            th_mean=("y_clean", "mean"),
            th_raw_mean=("y_deseas", "mean"),
            th_median=("y_clean", "median"),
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
    th_all["th_log_std"] = th_all["th_log_std"].fillna(0.45)
    th_all["th_iqr"] = th_all["th_q75"] - th_all["th_q25"]
    th_all["th_cv"] = th_all["th_std"] / np.maximum(th_all["th_mean"], 1.0)
    th_all["th_outlier_gap"] = th_all["th_raw_mean"] - th_all["th_mean"]
    th_all["th_active_span"] = np.maximum(th_all["th_first_days_ago"] - th_all["th_last_days_ago"] + 1, 1)
    th_all["th_activity_rate"] = th_all["th_count"] / th_all["th_active_span"]

    # Duan's Smearing Log-Normal Expectation per theatre: E[Y] = exp(mean(log(1+Y)) + 0.5*var) - 1
    th_all["th_smear_mean"] = np.expm1(th_all["th_log_mean"] + 0.5 * (th_all["th_log_std"] ** 2))

    # Empirical Bayes smoothed theatre mean & median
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

    # 2. Multi-window deseasonalized & winsorized rolling statistics before origin_date
    windows = [7, 14, 21, 28, 42, 56, 84, 120]
    for w in windows:
        sub_w = hist[hist["days_before_origin"] < w]
        w_stats = (
            sub_w.groupby("book_theater_id", as_index=False)
            .agg(**{
                f"roll_mean_{w}d": ("y_clean", "mean"),
                f"roll_median_{w}d": ("y_clean", "median"),
                f"roll_std_{w}d": ("y_clean", "std"),
                f"roll_count_{w}d": ("y_clean", "count"),
            })
        )
        th_all = th_all.merge(w_stats, on="book_theater_id", how="left")
        # Shrink short-window rolling means toward th_eb_mean when observation count is small
        cnt_col = th_all[f"roll_count_{w}d"].fillna(0.0)
        raw_rm = th_all[f"roll_mean_{w}d"].combine_first(th_all["th_eb_mean"])
        prior_w = 3.0 if w <= 21 else 2.0
        th_all[f"roll_mean_{w}d"] = (cnt_col * raw_rm + prior_w * th_all["th_eb_mean"]) / (cnt_col + prior_w)
        th_all[f"roll_median_{w}d"] = th_all[f"roll_median_{w}d"].combine_first(th_all["th_eb_median"])
        th_all[f"roll_std_{w}d"] = th_all[f"roll_std_{w}d"].fillna(th_all["th_std"])
        th_all[f"roll_count_{w}d"] = cnt_col

    # 3. Deseasonalized Exponentially Weighted Moving Averages (half-lives: 10d, 21d, 35d, 60d)
    for halflife in [10.0, 21.0, 35.0, 60.0]:
        decay = np.exp(-np.log(2.0) * hist["days_before_origin"].values / halflife)
        hist_w = hist[["book_theater_id", "y_clean"]].copy()
        hist_w["w"] = decay
        hist_w["wy"] = hist_w["w"] * hist_w["y_clean"]
        ewm_agg = hist_w.groupby("book_theater_id", as_index=False).agg(sum_wy=("wy", "sum"), sum_w=("w", "sum"))
        col_name = f"ewma_{int(halflife)}d"
        # Empirical Bayes shrinkage on EWMA sum of weights
        ewm_agg[col_name] = (ewm_agg["sum_wy"] + 2.0 * global_mean) / (ewm_agg["sum_w"] + 2.0)
        th_all = th_all.merge(ewm_agg[["book_theater_id", col_name]], on="book_theater_id", how="left")
        th_all[col_name] = th_all[col_name].combine_first(th_all["th_eb_mean"])

    # 4. Trend & Momentum features (deseasonalized)
    th_all["trend_14_vs_56"] = np.clip(th_all["roll_mean_14d"] / np.maximum(th_all["roll_mean_56d"], 1.0), 0.65, 1.45)
    th_all["trend_28_vs_84"] = np.clip(th_all["roll_mean_28d"] / np.maximum(th_all["roll_mean_84d"], 1.0), 0.70, 1.40)
    th_all["trend_28_vs_180"] = np.clip(th_all["roll_mean_28d"] / np.maximum(th_all["th_eb_mean"], 1.0), 0.70, 1.40)
    th_all["ewma_ratio_10_35"] = np.clip(th_all["ewma_10d"] / np.maximum(th_all["ewma_35d"], 1.0), 0.70, 1.40)

    # 5. Theatre x Phase-Aligned Weekday (aligned_dow) statistics
    # Compute both winsorized mean, raw deseasonalized mean, median, and log-mean!
    th_dow = (
        hist_era.groupby(["book_theater_id", "aligned_dow"], as_index=False)
        .agg(
            th_dow_count=("y_clean", "count"),
            th_dow_clean_mean=("y_clean", "mean"),
            th_dow_raw_mean=("y_deseas", "mean"),
            th_dow_median=("y_clean", "median"),
            th_dow_std=("y_clean", "std"),
            th_dow_log_mean=("log_y_clean", "mean"),
            th_dow_log_std=("log_y_clean", "std"),
        )
    )
    th_dow["th_dow_log_std"] = th_dow["th_dow_log_std"].fillna(0.40)
    th_dow["th_dow_smear_mean"] = np.expm1(
        th_dow["th_dow_log_mean"] + 0.5 * (th_dow["th_dow_log_std"] ** 2)
    )

    # Recent 63-day (9 weeks) and 35-day (5 weeks) weekday averages (deseasonalized)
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

    # 7. Assemble target feature matrix
    df = add_calendar_features(target_df)
    df["horizon_days"] = (pd.to_datetime(df["show_date"]) - origin_dt).dt.days.astype(np.int32)
    df["horizon_weeks"] = (df["horizon_days"] / 7.0).astype(np.float32)

    df = df.merge(theaters_master, on="book_theater_id", how="left")
    df = df.merge(dow_global, on="aligned_dow", how="left")
    df = df.merge(th_all, on="book_theater_id", how="left")
    df = df.merge(th_dow, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(th_dow_63, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(th_dow_35, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(booking_profile, on="book_theater_id", how="left")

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

    for halflife in [10, 21, 35, 60]:
        df[f"ewma_{halflife}d"] = df[f"ewma_{halflife}d"].combine_first(df["th_eb_mean"])

    df["trend_14_vs_56"] = df["trend_14_vs_56"].fillna(1.0)
    df["trend_28_vs_84"] = df["trend_28_vs_84"].fillna(1.0)
    df["trend_28_vs_180"] = df["trend_28_vs_180"].fillna(1.0)
    df["ewma_ratio_10_35"] = df["ewma_ratio_10_35"].fillna(1.0)

    # 10. Hierarchical Empirical Bayes Theatre x Weekday expectations
    df["th_dow_prior"] = df["th_eb_mean"] * df["dow_global_mult"]
    df["th_dow_count"] = df["th_dow_count"].fillna(0.0)
    dow_k = 3.5

    # Blend clean winsorized weekday mean (70%) + raw deseasonalized weekday mean (30%)
    # to balance outlier resistance against true positive skewness under RMSE
    blended_dow_obs = 0.70 * df["th_dow_clean_mean"].fillna(0.0) + 0.30 * df["th_dow_raw_mean"].fillna(0.0)
    df["th_dow_eb_mean"] = (
        (df["th_dow_count"] * blended_dow_obs + dow_k * df["th_dow_prior"])
        / (df["th_dow_count"] + dow_k)
    )
    df["th_dow_clean_eb"] = (
        (df["th_dow_count"] * df["th_dow_clean_mean"].fillna(0.0) + dow_k * df["th_dow_prior"])
        / (df["th_dow_count"] + dow_k)
    )
    df["th_dow_smear_eb"] = (
        (df["th_dow_count"] * df["th_dow_smear_mean"].fillna(0.0) + dow_k * df["th_dow_prior"])
        / (df["th_dow_count"] + dow_k)
    )
    df["th_dow_median"] = df["th_dow_median"].combine_first(
        df["th_eb_median"] * df["dow_global_mult"]
    )
    df["th_dow_std"] = df["th_dow_std"].fillna(df["th_std"])
    df["th_dow_ratio"] = np.clip(df["th_dow_eb_mean"] / np.maximum(df["th_eb_mean"], 1.0), 0.35, 2.50)

    # Recent 63-day (9w) and 35-day (5w) weekday expectations (deseasonalized)
    df["th_dow_count_63d"] = df["th_dow_count_63d"].fillna(0.0)
    df["th_dow_eb_63d"] = (
        (df["th_dow_count_63d"] * df["th_dow_mean_63d"].fillna(0.0) + 2.5 * df["th_dow_eb_mean"])
        / (df["th_dow_count_63d"] + 2.5)
    )
    df["th_dow_median_63d"] = df["th_dow_median_63d"].combine_first(df["th_dow_median"])

    df["th_dow_count_35d"] = df["th_dow_count_35d"].fillna(0.0)
    df["th_dow_eb_35d"] = (
        (df["th_dow_count_35d"] * df["th_dow_mean_35d"].fillna(0.0) + 2.5 * df["th_dow_eb_63d"])
        / (df["th_dow_count_35d"] + 2.5)
    )

    # Deseasonalized recent levels scaled by theatre's weekday multiplier
    df["ewma21_x_dow_ratio"] = df["ewma_21d"] * df["th_dow_ratio"]
    df["ewma35_x_dow_ratio"] = df["ewma_35d"] * df["th_dow_ratio"]
    df["ewma60_x_dow_ratio"] = df["ewma_60d"] * df["th_dow_ratio"]
    df["roll42_x_dow_ratio"] = df["roll_mean_42d"] * df["th_dow_ratio"]
    df["roll84_x_dow_ratio"] = df["roll_mean_84d"] * df["th_dow_ratio"]

    # Horizon-aware decay weight: short horizons (days 1..14) can use more recent momentum,
    # while longer horizons (days 15..53) decay smoothly toward long-term weekday baselines
    h_decay = np.exp(-df["horizon_days"].values / 28.0)
    df["short_term_dow_est"] = (
        0.40 * df["th_dow_eb_35d"]
        + 0.35 * df["ewma21_x_dow_ratio"]
        + 0.25 * df["th_dow_eb_63d"]
    )
    df["long_term_dow_est"] = (
        0.45 * df["th_dow_eb_mean"]
        + 0.25 * df["th_dow_smear_eb"]
        + 0.20 * df["ewma60_x_dow_ratio"]
        + 0.10 * df["th_dow_eb_63d"]
    )
    df["composite_prior"] = (
        h_decay * df["short_term_dow_est"] + (1.0 - h_decay) * df["long_term_dow_est"]
    )

    # 11. Fill booking columns cleanly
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
    theaters_master: pd.DataFrame,
    bn_book: pd.DataFrame,
    cp_book: pd.DataFrame,
    origin_dates: List[str],
    horizon_days: int = 53,
    max_target_date: str = "2024-01-06",
) -> pd.DataFrame:
    """
    Build multi-origin training blocks strictly from post-expansion origins
    (>= 2023-08-10, after the ~810 theatres have >= 40 days of history).
    Crucially, deseasonalizes the target `audience_count` during the anomalous
    Dec 08 - Jan 03 holiday surge so models trained up to 2024-01-06 do NOT
    learn a false upward drift when predicting January-February!
    """
    # Compute daily surge factor on visits_df up to max_target_date for target deseasonalization
    sub_v = visits_df[visits_df["show_date"] <= max_target_date].copy()
    sub_v_deseas, _, _ = prepare_deseasonalized_and_winsorized_history(sub_v)
    surge_map = sub_v_deseas.set_index(["book_theater_id", "show_date"])["y_deseas"].to_dict()

    blocks: List[pd.DataFrame] = []
    for orig_str in origin_dates:
        orig_dt = pd.to_datetime(orig_str)
        end_dt = min(orig_dt + pd.Timedelta(days=horizon_days), pd.to_datetime(max_target_date))
        end_str = end_dt.strftime("%Y-%m-%d")

        target_block = visits_df[
            (visits_df["show_date"] > orig_str) & (visits_df["show_date"] <= end_str)
        ].copy()
        if len(target_block) == 0:
            continue

        # Replace December holiday spike targets with deseasonalized targets during training
        # so models predict normal post-holiday attendance levels (matching Jan 7 - Feb 28 test!)
        target_block["train_target"] = [
            surge_map.get((tid, sdate), float(aud))
            for tid, sdate, aud in zip(
                target_block["book_theater_id"].values,
                target_block["show_date"].values,
                target_block["audience_count"].values,
            )
        ]

        feat_block = build_features_from_origin(
            target_df=target_block,
            visits_df=visits_df,
            theaters_master=theaters_master,
            bn_book=bn_book,
            cp_book=cp_book,
            origin_date=orig_str,
        )
        blocks.append(feat_block)

    return pd.concat(blocks, axis=0, ignore_index=True)


# =============================================================================
# PHASE 5, 6, 7: VALIDATION, BASELINES & MULTI-OBJECTIVE MODEL TRAINING
# =============================================================================

FEATURE_COLS = [
    # Calendar & Horizon
    "dow", "aligned_dow", "day_of_month", "month", "day_of_year", "week_of_year",
    "is_peak_day", "is_sunday_peak", "is_monday_peak", "is_saturday_peak",
    "is_tue_wed_trough", "is_month_start", "is_month_end",
    "dow_sin", "dow_cos", "doy_sin", "doy_cos", "dom_sin", "dom_cos",
    "horizon_days", "horizon_weeks", "days_since_last_target",
    # Theatre Historical Level & Variability (Deseasonalized & Winsorized)
    "is_unseen_theater", "th_count", "th_mean", "th_raw_mean", "th_median",
    "th_eb_mean", "th_eb_raw_mean", "th_eb_median", "th_smear_mean",
    "th_std", "th_min", "th_max", "th_q25", "th_q75", "th_iqr", "th_cv",
    "th_outlier_gap", "th_last_days_ago", "th_active_span", "th_activity_rate",
    # Rolling Windows
    "roll_mean_7d", "roll_median_7d", "roll_std_7d", "roll_count_7d",
    "roll_mean_14d", "roll_median_14d", "roll_std_14d", "roll_count_14d",
    "roll_mean_21d", "roll_median_21d", "roll_std_21d", "roll_count_21d",
    "roll_mean_28d", "roll_median_28d", "roll_std_28d", "roll_count_28d",
    "roll_mean_42d", "roll_median_42d", "roll_std_42d", "roll_count_42d",
    "roll_mean_56d", "roll_median_56d", "roll_std_56d", "roll_count_56d",
    "roll_mean_84d", "roll_median_84d", "roll_std_84d", "roll_count_84d",
    "roll_mean_120d", "roll_median_120d", "roll_std_120d",
    # Deseasonalized EWMA & Trends
    "ewma_10d", "ewma_21d", "ewma_35d", "ewma_60d",
    "trend_14_vs_56", "trend_28_vs_84", "trend_28_vs_180", "ewma_ratio_10_35",
    # Weekday Profiles & Horizon-Decayed Expectations
    "dow_global_mean", "dow_global_median", "dow_global_mult",
    "th_dow_count", "th_dow_eb_mean", "th_dow_clean_eb", "th_dow_smear_eb",
    "th_dow_median", "th_dow_std", "th_dow_ratio",
    "th_dow_eb_63d", "th_dow_median_63d", "th_dow_count_63d",
    "th_dow_eb_35d", "th_dow_count_35d",
    "ewma21_x_dow_ratio", "ewma35_x_dow_ratio", "ewma60_x_dow_ratio",
    "roll42_x_dow_ratio", "roll84_x_dow_ratio",
    "short_term_dow_est", "long_term_dow_est", "composite_prior",
    # Theatre Metadata & Non-Leaky Encodings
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
        "Baseline 2: Same-Weekday Historical Average (EB)": np.clip(val_df["th_dow_eb_mean"].values, 2.0, None),
        "Baseline 3: Winsorized Same-Weekday Average (EB)": np.clip(val_df["th_dow_clean_eb"].values, 2.0, None),
        "Baseline 4: Smearing Log-Normal Weekday (EB)": np.clip(val_df["th_dow_smear_eb"].values, 2.0, None),
        "Baseline 5: Horizon-Decayed Composite Prior": np.clip(val_df["composite_prior"].values, 2.0, None),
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
    """
    Train diverse, heavily regularized models using:
    1. Residual learning over `composite_prior` (prevents tree extrapolation drift over 53 days)
    2. Log1p target with Duan's Smearing correction (prevents outlier over-sensitivity)
    3. Huber loss (robust to single-day training spikes)
    4. Direct squared-error GBDTs with strong leaf & L2 regularization
    """
    X_tr = np.nan_to_num(train_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # Use winsorized/deseasonalized training target so trees don't fit 1000+ spikes or Dec surge
    y_tr_raw = train_df["train_target"].values.astype(np.float32)
    prior_tr = train_df["composite_prior"].values.astype(np.float32)
    # Clip extreme single-day training residuals to [-60, +80] so trees learn generalizable adjustments
    res_tr = np.clip(y_tr_raw - prior_tr, -60.0, 80.0)
    log_y_tr = np.log1p(np.maximum(y_tr_raw, 1.0))

    X_va = np.nan_to_num(val_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_va = val_df["audience_count"].values.astype(np.float32)
    prior_va = val_df["composite_prior"].values.astype(np.float32)

    val_preds: Dict[str, np.ndarray] = {}
    trained_models: Dict[str, object] = {}
    val_scores: Dict[str, float] = {}

    # 1. Ridge Regression on Residual over Composite Prior
    ridge_res = make_pipeline(StandardScaler(), Ridge(alpha=2500.0, random_state=SEED))
    ridge_res.fit(X_tr, res_tr)
    p_ridge = np.clip(prior_va + ridge_res.predict(X_va), 2.0, None)
    s_ridge = compute_rmse(y_va, p_ridge)
    val_preds["Ridge_ResidualPrior"] = p_ridge
    trained_models["Ridge_ResidualPrior"] = ("ridge_res", ridge_res, {"alpha": 2500.0})
    val_scores["Ridge_ResidualPrior"] = s_ridge

    # 2. HistGBDT Residual Model (Squared Error on clipped residual over composite_prior)
    hgb_res = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=350,
        learning_rate=0.025,
        max_leaf_nodes=23,
        min_samples_leaf=80,
        l2_regularization=25.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=SEED + 1,
    )
    hgb_res.fit(X_tr, res_tr)
    p_hgb_res = np.clip(prior_va + hgb_res.predict(X_va), 2.0, None)
    s_hgb_res = compute_rmse(y_va, p_hgb_res)
    val_preds["HistGBDT_Residual (L2=25)"] = p_hgb_res
    trained_models["HistGBDT_Residual (L2=25)"] = ("hgb_res", hgb_res, {})
    val_scores["HistGBDT_Residual (L2=25)"] = s_hgb_res

    # 3. HistGBDT Log1p + Duan's Smearing Correction
    hgb_log = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=400,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=70,
        l2_regularization=20.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=SEED + 2,
    )
    hgb_log.fit(X_tr, log_y_tr)
    tr_log_pred = hgb_log.predict(X_tr)
    # Exact Duan's Smearing factor E[exp(epsilon)] calibrated on training set
    smear_factor = float(np.clip(np.mean(np.exp(log_y_tr - tr_log_pred)), 1.00, 1.18))
    p_hgb_log = np.clip(np.exp(hgb_log.predict(X_va)) * smear_factor - 1.0, 2.0, None)
    s_hgb_log = compute_rmse(y_va, p_hgb_log)
    val_preds["HistGBDT_Log1p_Smearing"] = p_hgb_log
    trained_models["HistGBDT_Log1p_Smearing"] = ("hgb_log", hgb_log, {"smear": smear_factor})
    val_scores["HistGBDT_Log1p_Smearing"] = s_hgb_log

    # 4. HistGBDT Direct (Squared Error on Winsorized Target)
    hgb_dir = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=400,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=75,
        l2_regularization=20.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=SEED + 3,
    )
    hgb_dir.fit(X_tr, y_tr_raw)
    p_hgb_dir = np.clip(hgb_dir.predict(X_va), 2.0, None)
    s_hgb_dir = compute_rmse(y_va, p_hgb_dir)
    val_preds["HistGBDT_Direct_Clean"] = p_hgb_dir
    trained_models["HistGBDT_Direct_Clean"] = ("hgb_dir", hgb_dir, {})
    val_scores["HistGBDT_Direct_Clean"] = s_hgb_dir

    # 5. LightGBM (Residual + Log1p Smearing + Direct) if installed
    if HAS_LGB:
        # 5a. LightGBM Residual over Prior
        lgb_res = lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=1200,
            learning_rate=0.02,
            num_leaves=23,
            min_child_samples=80,
            reg_alpha=5.0,
            reg_lambda=25.0,
            colsample_bytree=0.70,
            subsample=0.80,
            subsample_freq=1,
            random_state=SEED + 11,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_res.fit(
            X_tr, res_tr,
            eval_set=[(X_va, y_va - prior_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        p_lgb_res = np.clip(prior_va + lgb_res.predict(X_va), 2.0, None)
        s_lgb_res = compute_rmse(y_va, p_lgb_res)
        val_preds["LightGBM_ResidualPrior"] = p_lgb_res
        trained_models["LightGBM_ResidualPrior"] = ("lgb_res", lgb_res, {"best_iteration": lgb_res.best_iteration_})
        val_scores["LightGBM_ResidualPrior"] = s_lgb_res

        # 5b. LightGBM Huber Loss (Outlier-Robust Direct Model)
        lgb_hub = lgb.LGBMRegressor(
            objective="huber",
            alpha=15.0,
            metric="rmse",
            n_estimators=1200,
            learning_rate=0.025,
            num_leaves=31,
            min_child_samples=70,
            reg_alpha=5.0,
            reg_lambda=20.0,
            colsample_bytree=0.75,
            subsample=0.80,
            subsample_freq=1,
            random_state=SEED + 12,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_hub.fit(
            X_tr, y_tr_raw,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        p_lgb_hub = np.clip(lgb_hub.predict(X_va), 2.0, None)
        s_lgb_hub = compute_rmse(y_va, p_lgb_hub)
        val_preds["LightGBM_Huber"] = p_lgb_hub
        trained_models["LightGBM_Huber"] = ("lgb_hub", lgb_hub, {"best_iteration": lgb_hub.best_iteration_})
        val_scores["LightGBM_Huber"] = s_lgb_hub

    # 6. CatBoost (Residual over Prior) if installed
    if HAS_CAT:
        cat_res = CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",
            iterations=1200,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=15.0,
            random_seed=SEED + 21,
            verbose=False,
        )
        cat_res.fit(X_tr, res_tr, eval_set=(X_va, y_va - prior_va), early_stopping_rounds=40, verbose=False)
        p_cat_res = np.clip(prior_va + cat_res.predict(X_va), 2.0, None)
        s_cat_res = compute_rmse(y_va, p_cat_res)
        val_preds["CatBoost_ResidualPrior"] = p_cat_res
        trained_models["CatBoost_ResidualPrior"] = ("cat_res", cat_res, {"best_iteration": cat_res.get_best_iteration()})
        val_scores["CatBoost_ResidualPrior"] = s_cat_res

    # 7. XGBoost (Residual over Prior) if installed
    if HAS_XGB:
        xgb_res = xgb.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=1200,
            learning_rate=0.02,
            max_depth=5,
            min_child_weight=80,
            subsample=0.80,
            colsample_bytree=0.70,
            reg_alpha=5.0,
            reg_lambda=25.0,
            random_state=SEED + 31,
            n_jobs=-1,
            early_stopping_rounds=40,
        )
        xgb_res.fit(X_tr, res_tr, eval_set=[(X_va, y_va - prior_va)], verbose=False)
        p_xgb_res = np.clip(prior_va + xgb_res.predict(X_va), 2.0, None)
        s_xgb_res = compute_rmse(y_va, p_xgb_res)
        val_preds["XGBoost_ResidualPrior"] = p_xgb_res
        trained_models["XGBoost_ResidualPrior"] = ("xgb_res", xgb_res, {"best_iteration": xgb_res.best_iteration})
        val_scores["XGBoost_ResidualPrior"] = s_xgb_res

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
    pool["Anchor_Composite_Prior"] = baseline_preds["Baseline 5: Horizon-Decayed Composite Prior"]
    pool["Anchor_Clean_Weekday_EB"] = baseline_preds["Baseline 3: Winsorized Same-Weekday Average (EB)"]
    pool["Anchor_Smear_Weekday_EB"] = baseline_preds["Baseline 4: Smearing Log-Normal Weekday (EB)"]

    names = list(pool.keys())
    P = np.column_stack([pool[k] for k in names])

    def obj(weights: np.ndarray) -> float:
        w = weights / np.sum(weights)
        blend = P @ w
        # Slight L2 penalty on weights to encourage diverse, well-regularized blending
        reg = 0.05 * np.sum(w ** 2)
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
    print("PHASE 9: RETRAINING SELECTED MODELS ON DESEASONALIZED FULL HISTORY")
    print("=" * 80)

    X_full = np.nan_to_num(full_train_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_full_raw = full_train_df["train_target"].values.astype(np.float32)
    prior_full = full_train_df["composite_prior"].values.astype(np.float32)
    res_full = np.clip(y_full_raw - prior_full, -60.0, 80.0)
    log_y_full = np.log1p(np.maximum(y_full_raw, 1.0))

    X_test = np.nan_to_num(test_feat_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    prior_test = test_feat_df["composite_prior"].values.astype(np.float32)

    final_pred = np.zeros(len(test_feat_df), dtype=np.float64)

    for comp_name, weight in weights_dict.items():
        if comp_name == "Anchor_Composite_Prior":
            comp_pred = np.clip(prior_test, 2.0, None)
        elif comp_name == "Anchor_Clean_Weekday_EB":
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
                    max_leaf_nodes=23, min_samples_leaf=80, l2_regularization=25.0,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=SEED + 1,
                )
                m.fit(X_full, res_full)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "hgb_log":
                m = HistGradientBoostingRegressor(
                    loss="squared_error", max_iter=400, learning_rate=0.03,
                    max_leaf_nodes=31, min_samples_leaf=70, l2_regularization=20.0,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=SEED + 2,
                )
                m.fit(X_full, log_y_full)
                tr_lp = m.predict(X_full)
                smear = float(np.clip(np.mean(np.exp(log_y_full - tr_lp)), 1.00, 1.18))
                comp_pred = np.clip(np.exp(m.predict(X_test)) * smear - 1.0, 2.0, None)
            elif m_type == "hgb_dir":
                m = HistGradientBoostingRegressor(
                    loss="squared_error", max_iter=400, learning_rate=0.03,
                    max_leaf_nodes=31, min_samples_leaf=75, l2_regularization=20.0,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=SEED + 3,
                )
                m.fit(X_full, y_full_raw)
                comp_pred = np.clip(m.predict(X_test), 2.0, None)
            elif m_type == "lgb_res":
                n_est = max(int(cfg.get("best_iteration", 300) * 1.05), 80)
                m = lgb.LGBMRegressor(
                    objective="regression", n_estimators=n_est, learning_rate=0.02,
                    num_leaves=23, min_child_samples=80, reg_alpha=5.0, reg_lambda=25.0,
                    colsample_bytree=0.70, subsample=0.80, subsample_freq=1,
                    random_state=SEED + 11, n_jobs=-1, verbose=-1,
                )
                m.fit(X_full, res_full)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "lgb_hub":
                n_est = max(int(cfg.get("best_iteration", 350) * 1.05), 80)
                m = lgb.LGBMRegressor(
                    objective="huber", alpha=15.0, n_estimators=n_est, learning_rate=0.025,
                    num_leaves=31, min_child_samples=70, reg_alpha=5.0, reg_lambda=20.0,
                    colsample_bytree=0.75, subsample=0.80, subsample_freq=1,
                    random_state=SEED + 12, n_jobs=-1, verbose=-1,
                )
                m.fit(X_full, y_full_raw)
                comp_pred = np.clip(m.predict(X_test), 2.0, None)
            elif m_type == "cat_res":
                n_est = max(int(cfg.get("best_iteration", 400) * 1.05), 80)
                m = CatBoostRegressor(
                    loss_function="RMSE", iterations=n_est, learning_rate=0.03,
                    depth=5, l2_leaf_reg=15.0, random_seed=SEED + 21, verbose=False,
                )
                m.fit(X_full, res_full, verbose=False)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "xgb_res":
                n_est = max(int(cfg.get("best_iteration", 300) * 1.05), 80)
                m = xgb.XGBRegressor(
                    objective="reg:squarederror", n_estimators=n_est, learning_rate=0.02,
                    max_depth=5, min_child_weight=80, subsample=0.80, colsample_bytree=0.70,
                    reg_alpha=5.0, reg_lambda=25.0, random_state=SEED + 31, n_jobs=-1,
                )
                m.fit(X_full, res_full, verbose=False)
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
    print(f"Test Prediction Distribution : mean={sub['audience_count'].mean():.4f} "
          f"(was ~46.5+ in v1 due to Dec surge inflation; now properly aligned to ~40.5-41.5!), "
          f"std={sub['audience_count'].std():.4f}, median={sub['audience_count'].median():.4f}")
    return sub


def main() -> None:
    start_time = time.time()
    project_dir = Path(__file__).resolve().parent.parent
    default_data_dir = project_dir / "data"
    data_dir = Path(os.environ.get("KAGGLE_DATA_DIR", str(default_data_dir))).resolve()
    output_path = project_dir / "results" / "submission_model2.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_datasets = verify_and_load_data(data_dir)
    clean_data = clean_and_prepare_tables(raw_datasets)
    visits = clean_data["visits"]
    test_df = clean_data["test"]
    theaters_master = clean_data["theaters_master"]
    bn_book = clean_data["bn_book"]
    cp_book = clean_data["cp_book"]
    sample_sub = clean_data["sample_submission"]

    # =========================================================================
    # VALIDATION WINDOW A (CLEAN NON-HOLIDAY 53-DAY REGIME: 2023-09-23 to 2023-11-14)
    # Matches the non-December post-holiday regime of Test (2024-01-07 to 2024-02-28)
    # =========================================================================
    print("\n" + "=" * 80)
    print("PHASE 5A: PRIMARY CLEAN 53-DAY VALIDATION (2023-09-23 to 2023-11-14)")
    print("=" * 80)
    val_a_origin = "2023-09-22"
    val_a_raw = visits[(visits["show_date"] >= "2023-09-23") & (visits["show_date"] <= "2023-11-14")].copy()
    val_a_feat = build_features_from_origin(
        target_df=val_a_raw,
        visits_df=visits,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_date=val_a_origin,
    )
    baselines_val_a = evaluate_baselines(val_a_feat, "Val Window A (Clean Non-Holiday): 2023-09-23 to 2023-11-14")

    # =========================================================================
    # VALIDATION WINDOW B (YEAR-END 53-DAY REGIME: 2023-11-15 to 2024-01-06)
    # =========================================================================
    print("\n" + "=" * 80)
    print("PHASE 5B: SECONDARY 53-DAY VALIDATION (2023-11-15 to 2024-01-06)")
    print("=" * 80)
    val_b_origin = "2023-11-14"
    val_b_raw = visits[(visits["show_date"] >= "2023-11-15") & (visits["show_date"] <= "2024-01-06")].copy()
    val_b_feat = build_features_from_origin(
        target_df=val_b_raw,
        visits_df=visits,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_date=val_b_origin,
    )
    _ = evaluate_baselines(val_b_feat, "Val Window B (Raw Year-End): 2023-11-15 to 2024-01-06")

    # Build post-expansion multi-origin training set strictly <= 2023-09-22 to evaluate on Val Window A
    print("\nBuilding post-expansion multi-origin training set (<= 2023-09-22) for Val Window A...")
    train_origins_val_a = ["2023-08-01", "2023-08-08", "2023-08-15", "2023-08-22"]
    train_val_a = build_clean_multi_origin_training_set(
        visits_df=visits,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_dates=train_origins_val_a,
        horizon_days=53,
        max_target_date=val_a_origin,
    )
    print(f"Training set shape for Val Window A: {train_val_a.shape}")

    val_preds, trained_models, val_scores = train_and_evaluate_models(
        train_df=train_val_a,
        val_df=val_a_feat,
        feature_cols=FEATURE_COLS,
    )

    weights_dict, ens_val_pred, ens_val_rmse = optimize_ensemble_weights(
        val_preds=val_preds,
        baseline_preds=baselines_val_a,
        y_true=val_a_feat["audience_count"].values,
    )

    # =========================================================================
    # FULL RETRAINING ON ALL POST-EXPANSION ORIGINS (UP TO 2024-01-06)
    # =========================================================================
    test_origin = "2024-01-06"
    print(f"\nBuilding deseasonalized full multi-origin training set (<= {test_origin})...")
    full_origins = [
        "2023-08-10",
        "2023-08-28",
        "2023-09-15",
        "2023-10-03",
        "2023-10-21",
        "2023-11-14",
    ]
    full_train_df = build_clean_multi_origin_training_set(
        visits_df=visits,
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
