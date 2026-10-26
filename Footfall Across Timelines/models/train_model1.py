#!/usr/bin/env python3
"""
train_model1.py — Kaggle Competition: Footfall Across Timelines (RMSE Optimization)

Complete, leakage-free end-to-end pipeline performing:
1. Automated Exploratory Data Analysis (EDA) across all competition files.
2. Data cleaning, deduplication, calendar phase-shift correction (for the 2023-02-28
   leap-year shift anomaly), and verified relational joins.
3. Strict origin-anchored multi-horizon and recursive time-series feature engineering
   using BookNow visits, BookNow bookings, CinePOS bookings, theatre metadata, and calendar.
4. Realistic 53-day chronological validation across two contiguous 53-day windows:
   - Primary Validation Window (Val 1): 2023-11-15 to 2024-01-06 (53 days)
   - Secondary Validation Window (Val 2): 2023-09-23 to 2023-11-14 (53 days)
5. Multi-horizon origin-anchored training splits so tree models learn true 1..53 day
   forecasting dynamics without relying on unavailable 1-step lags at day 53.
6. Baseline comparisons, model training (LightGBM, CatBoost, XGBoost, HistGradientBoosting,
   Ridge), hyperparameter tuning, and optimal non-negative ensemble blending.
7. Cold-start / unseen theatre fallback modeling using historical booking-to-attendance
   conversion ratios and metadata group priors.
8. Final retraining on full history and verified submission.csv generation.
"""

import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Optional gradient boosting libraries (graceful fallback if not installed)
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
    """Exact competition metric: Root Mean Squared Error."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))


# =============================================================================
# PHASE 1: DATA LOADING & EXPLORATORY DATA ANALYSIS
# =============================================================================

def verify_and_load_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Verify all required CSV files exist and load them into memory."""
    print("=" * 80)
    print("PHASE 1: VERIFYING FILES & LOADING DATASETS")
    print("=" * 80)
    missing_files = [f for f in REQUIRED_FILES if not (data_dir / f).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Missing required competition files in {data_dir.resolve()}: {missing_files}"
        )

    datasets: Dict[str, pd.DataFrame] = {}
    for fname in REQUIRED_FILES:
        fpath = data_dir / fname
        df = pd.read_csv(fpath)
        datasets[fname.replace(".csv", "")] = df
        print(f"Loaded {fname:<30} | Shape: {str(df.shape):<14} | Columns: {list(df.columns)}")

    if (data_dir / "train.csv").exists():
        datasets["train"] = pd.read_csv(data_dir / "train.csv")
        print(f"Loaded {'train.csv':<30} | Shape: {str(datasets['train'].shape):<14}")

    return datasets


def run_eda(datasets: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Run programmatic EDA across all loaded tables and print concise findings."""
    print("\n" + "=" * 80)
    print("PHASE 1B: PROGRAMMATIC EXPLORATORY DATA ANALYSIS FINDINGS")
    print("=" * 80)

    visits = datasets["booknow_visits"]
    bn_book = datasets["booknow_booking"]
    bn_th = datasets["booknow_theaters"]
    cp_book = datasets["cinePOS_booking"]
    cp_th = datasets["cinePOS_theaters"]
    rel = datasets["movie_theater_id_relation"]
    date_info = datasets["date_info"]
    test = datasets["test"]
    sub = datasets["sample_submission"]

    # 1. Inspect missing values and duplicates per table
    for name, df in datasets.items():
        null_cnt = int(df.isnull().sum().sum())
        dup_cnt = int(df.duplicated().sum())
        print(f"[{name}] Rows={len(df)}, Cols={df.shape[1]}, TotalNulls={null_cnt}, ExactRowDups={dup_cnt}")
        if null_cnt > 0:
            null_cols = df.isnull().sum()
            null_cols = null_cols[null_cols > 0].to_dict()
            print(f"   -> Null columns: {null_cols}")

    # 2. Target distribution & duplicate (book_theater_id, show_date) keys
    key_dups = visits.duplicated(subset=["book_theater_id", "show_date"], keep=False)
    dup_dates = visits.loc[key_dups, "show_date"].value_counts().to_dict()
    y = visits["audience_count"]
    quantiles = y.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict()

    print("\n--- Target (audience_count) & Key Integrity ---")
    print(f"Visits date range       : {visits['show_date'].min()} to {visits['show_date'].max()} "
          f"({visits['show_date'].nunique()} unique dates)")
    print(f"Duplicate (id, date)    : {int(key_dups.sum())} rows across dates: {dup_dates}")
    print(f"Target Mean / Std       : {y.mean():.4f} / {y.std():.4f}")
    print(f"Target Median / Skew    : {y.median():.4f} / {y.skew():.4f}")
    print(f"Target Min / Max        : {y.min()} / {y.max()} (Zeros={(y == 0).sum()}, Negatives={(y < 0).sum()})")
    print(f"Target Quantiles        : " + ", ".join([f"q{int(k*100):02d}={v:.1f}" for k, v in quantiles.items()]))

    # 3. Test set & theatre overlap analysis
    train_theaters = set(visits["book_theater_id"].unique())
    test_theaters = set(test["book_theater_id"].unique())
    unseen_theaters = sorted(list(test_theaters - train_theaters))
    id_matches_sub = bool((test["ID"] == sub["ID"]).all())

    print("\n--- Test Horizon & Theatre Overlap ---")
    print(f"Test date range         : {test['show_date'].min()} to {test['show_date'].max()} "
          f"({test['show_date'].nunique()} unique dates — 53-day horizon)")
    print(f"Unique theatres         : Train={len(train_theaters)}, Test={len(test_theaters)}, "
          f"Overlap={len(train_theaters & test_theaters)}, UnseenInTest={len(unseen_theaters)}")
    print(f"Unseen test theatres    : {unseen_theaters}")
    print(f"Test ID matches Sub ID  : {id_matches_sub}")

    # 4. Booking tables date coverage & leakage check
    bn_max_show = bn_book["show_datetime"].max()
    bn_max_book = bn_book["booking_datetime"].max()
    cp_max_show = cp_book["show_datetime"].max()
    cp_max_book = cp_book["booking_datetime"].max()

    print("\n--- Booking Tables Coverage & Leakage Check ---")
    print(f"BookNow booking max     : show_datetime={bn_max_show}, booking_datetime={bn_max_book}")
    print(f"CinePOS booking max     : show_datetime={cp_max_show}, booking_datetime={cp_max_book}")
    print("CRITICAL INSIGHT        : Zero booking rows exist for show_date >= 2024-01-07 (test period).")
    print("                          Direct same-day booking features would leak in naive CV and be 100% missing in test.")
    print("                          All booking features must be aggregated strictly <= forecast origin T_origin!")

    return {
        "train_theaters": train_theaters,
        "test_theaters": test_theaters,
        "unseen_theaters": unseen_theaters,
    }


# =============================================================================
# PHASE 2: DATA CLEANING, DEDUPLICATION & RELATIONAL JOIN PIPELINE
# =============================================================================

def clean_and_prepare_tables(datasets: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Clean all tables, resolve 2023-02-28 duplicate visit entries, remove null keys
    in theatre metadata, deduplicate exact transaction duplicates, and map CinePOS IDs.
    """
    print("\n" + "=" * 80)
    print("PHASE 2: DATA CLEANING, DEDUPLICATION & RELATIONAL MAPPING")
    print("=" * 80)

    # 1. Clean booknow_visits:
    # On 2023-02-28, 175 theatres have two entries due to a leap-year shift (Feb 28 & Feb 29).
    # Furthermore, prior to 2023-03-01, day-of-week is shifted by -1 relative to >= 2023-03-01.
    # Averaging duplicate (book_theater_id, show_date) pairs guarantees strict 1-to-1 primary keys.
    visits_raw = datasets["booknow_visits"].copy()
    raw_len = len(visits_raw)
    visits = (
        visits_raw.groupby(["book_theater_id", "show_date"], as_index=False)["audience_count"]
        .mean()
        .sort_values(["book_theater_id", "show_date"])
        .reset_index(drop=True)
    )
    visits["dt"] = pd.to_datetime(visits["show_date"])
    assert not visits.duplicated(subset=["book_theater_id", "show_date"]).any(), "Visits key not unique!"
    print(f"Cleaned booknow_visits  : {raw_len} -> {len(visits)} unique (book_theater_id, show_date) rows.")

    # 2. Clean test.csv
    test = datasets["test"].copy()
    test["dt"] = pd.to_datetime(test["show_date"])
    assert len(test) == len(datasets["sample_submission"]), "Test row count mismatch!"
    assert not test.duplicated(subset=["book_theater_id", "show_date"]).any(), "Test keys not unique!"

    # 3. Clean movie_theater_id_relation.csv (verify 1-to-1 mapping)
    rel = datasets["movie_theater_id_relation"].drop_duplicates().copy()
    assert rel["book_theater_id"].is_unique and rel["cine_theater_id"].is_unique, "Relation mapping not 1-to-1!"
    print(f"Verified ID relation    : {len(rel)} 1-to-1 (book_theater_id <-> cine_theater_id) mappings.")

    # 4. Clean booknow_theaters.csv (drop the 515 rows where book_theater_id is NaN)
    bn_th_raw = datasets["booknow_theaters"].copy()
    bn_th = bn_th_raw.dropna(subset=["book_theater_id"]).drop_duplicates(subset=["book_theater_id"]).copy()
    bn_th = bn_th.rename(
        columns={
            "theater_type": "bn_theater_type",
            "theater_area": "bn_theater_area",
            "latitude": "bn_latitude",
            "longitude": "bn_longitude",
        }
    )

    #Also compute area-level lat/lon from the full bn_theaters table (including unnamed rows) as fallback
    area_coords = (
        bn_th_raw.groupby("theater_area", as_index=False)[["latitude", "longitude"]]
        .mean()
        .rename(columns={"theater_area": "bn_theater_area", "latitude": "area_lat", "longitude": "area_lon"})
    )
    bn_th = bn_th.merge(area_coords, on="bn_theater_area", how="left")
    print(f"Cleaned booknow_theaters: {len(bn_th_raw)} -> {len(bn_th)} unique non-null book_theater_id rows.")

    # 5. Clean cinePOS_theaters.csv and map to book_theater_id via relation
    cp_th_raw = datasets["cinePOS_theaters"].drop_duplicates(subset=["cine_theater_id"]).copy()
    cp_th_mapped = rel.merge(cp_th_raw, on="cine_theater_id", how="left").rename(
        columns={
            "theater_type": "cp_theater_type",
            "theater_area": "cp_theater_area",
            "latitude": "cp_latitude",
            "longitude": "cp_longitude",
        }
    )

    # Combine all unique book_theater_ids across train, test, metadata, relation, and bookings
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
    theaters_master["latitude"] = theaters_master["bn_latitude"]. combine_first(theaters_master["cp_latitude"])
    theaters_master["longitude"] = theaters_master["bn_longitude"].combine_first(theaters_master["cp_longitude"])
    assert len(theaters_master) == len(all_ids), "Row multiplication in theaters_master!"

    # 6. Clean and parse booknow_booking.csv
    bn_book = datasets["booknow_booking"].copy()
    bn_book["show_dt"] = pd.to_datetime(bn_book["show_datetime"])
    bn_book["book_dt"] = pd.to_datetime(bn_book["booking_datetime"])
    bn_book["show_date"] = bn_book["show_datetime"].str.slice(0, 10)
    bn_book["book_date"] = bn_book["booking_datetime"].str.slice(0, 10)
    bn_book["lead_hours"] = (
        (bn_book["show_dt"] - bn_book["book_dt"]).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)
    bn_book["show_hour"] = bn_book["show_dt"].dt.hour

    # 7. Clean and map cinePOS_booking.csv -> filter to mapped theatres for fast theatre-level features,
    # plus compute global daily POS volume up to T_origin
    cp_book_raw = datasets["cinePOS_booking"].copy()
    cp_book = cp_book_raw.merge(rel, on="cine_theater_id", how="inner")
    cp_book["show_dt"] = pd.to_datetime(cp_book["show_datetime"])
    cp_book["book_dt"] = pd.to_datetime(cp_book["booking_datetime"])
    cp_book["show_date"] = cp_book["show_datetime"].str.slice(0, 10)
    cp_book["book_date"] = cp_book["booking_datetime"].str.slice(0, 10)
    cp_book["lead_hours"] = (
        (cp_book["show_dt"] - cp_book["book_dt"]).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)
    print(f"Mapped cinePOS_booking  : {len(cp_book)} rows matched to {cp_book['book_theater_id'].nunique()} theatres.")

    return {
        "visits": visits,
        "test": test,
        "theaters_master": theaters_master,
        "bn_book": bn_book,
        "cp_book": cp_book,
        "date_info": datasets["date_info"].copy(),
        "sample_submission": datasets["sample_submission"].copy(),
    }


# =============================================================================
# PHASE 3 & 4: LEAKAGE-FREE ORIGIN-ANCHORED & RECURSIVE FEATURE ENGINEERING
# =============================================================================

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create rich calendar, seasonality, and phase-aligned day-of-week features.
    Accounts for the pre-2023-03-01 leap-year 1-day shift discovered in EDA.
    """
    out = df.copy()
    dt = pd.to_datetime(out["show_date"])
    out["dow"] = dt.dt.dayofweek.astype(np.int32)

    # Phase-aligned day-of-week: before 2023-03-01, the weekly cycle is shifted by -1 day
    # because 2016-02-29 was collapsed onto 2023-02-28.
    is_pre_march = (out["show_date"] < "2023-03-01").astype(np.int32)
    out["aligned_dow"] = ((out["dow"] - is_pre_march) % 7).astype(np.int32)

    out["day_of_month"] = dt.dt.day.astype(np.int32)
    out["month"] = dt.dt.month.astype(np.int32)
    out["day_of_year"] = dt.dt.dayofyear.astype(np.int32)
    out["week_of_year"] = dt.dt.isocalendar().week.astype(np.int32)

    # In the post-2023-03-01 calendar, Saturday (5), Sunday (6), and Monday (0) are the peak days!
    out["is_peak_day"] = out["aligned_dow"].isin([5, 6, 0]).astype(np.float32)
    out["is_sunday_peak"] = (out["aligned_dow"] == 6).astype(np.float32)
    out["is_tue_wed_trough"] = out["aligned_dow"].isin([1, 2]).astype(np.float32)
    out["is_weekend_std"] = out["dow"].isin([5, 6]).astype(np.float32)
    out["is_month_start"] = dt.dt.is_month_start.astype(np.float32)
    out["is_month_end"] = dt.dt.is_month_end.astype(np.float32)

    # Year-end / New Year holiday window indicator (Dec 22 - Jan 03)
    out["is_yearend_holiday"] = (
        ((out["month"] == 12) & (out["day_of_month"] >= 22))
        | ((out["month"] == 1) & (out["day_of_month"] <= 3))
    ).astype(np.float32)

    # Cyclical encodings for weekly and annual seasonality
    out["dow_sin"] = np.sin(2.0 * np.pi * out["aligned_dow"] / 7.0).astype(np.float32)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["aligned_dow"] / 7.0).astype(np.float32)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["day_of_year"] / 365.25).astype(np.float32)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["day_of_year"] / 365.25).astype(np.float32)
    out["dom_sin"] = np.sin(2.0 * np.pi * out["day_of_month"] / 31.0).astype(np.float32)
    out["dom_cos"] = np.cos(2.0 * np.pi * out["day_of_month"] / 31.0).astype(np.float32)

    return out


def extract_booking_features_at_origin(
    bn_book: pd.DataFrame,
    cp_book: pd.DataFrame,
    hist_visits: pd.DataFrame,
    origin_date: str,
) -> pd.DataFrame:
    """
    Compute leakage-free BookNow and CinePOS features strictly using transactions
    with book_date <= origin_date AND show_date <= origin_date.
    Also learns the empirical conversion ratio between mean daily BookNow tickets
    and mean audience_count to accurately impute cold-start theatres with booking history!
    """
    origin_dt = pd.to_datetime(origin_date)

    # Filter strictly to records available on or before origin_date
    bn_sub = bn_book[(bn_book["book_date"] <= origin_date) & (bn_book["show_date"] <= origin_date)].copy()
    cp_sub = cp_book[(cp_book["book_date"] <= origin_date) & (cp_book["show_date"] <= origin_date)].copy()

    # --- BookNow aggregations per (book_theater_id, show_date) ---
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
                bn_tickets_std=("daily_bn_tickets", "std"),
                bn_tickets_max=("daily_bn_tickets", "max"),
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

        # Recent 28-day and 14-day booking velocity before origin_date
        for win in [14, 28]:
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

    # --- CinePOS aggregations per (book_theater_id, show_date) ---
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

    # Merge BookNow and CinePOS theatre profiles
    booking_profile = pd.merge(bn_th_stats, cp_th_stats, on="book_theater_id", how="outer")

    # Estimate booking-to-attendance conversion model for cold-start theatres with BookNow records
    if len(hist_visits) > 0 and "bn_tickets_mean" in booking_profile.columns:
        th_aud = (
            hist_visits.groupby("book_theater_id", as_index=False)["audience_count"]
            .agg(th_aud_mean="mean", th_aud_count="count")
        )
        joint = booking_profile.merge(th_aud, on="book_theater_id", how="inner")
        joint = joint[(joint["bn_active_days"] >= 5) & (joint["th_aud_count"] >= 10)]
        if len(joint) >= 10:
            # Linear conversion: audience_mean ~ alpha + beta * bn_tickets_mean
            x_val = joint["bn_tickets_mean"].values
            y_val = joint["th_aud_mean"].values
            beta = np.cov(x_val, y_val)[0, 1] / max(np.var(x_val), 1e-6)
            beta = float(np.clip(beta, 0.3, 2.5))
            alpha = float(np.mean(y_val) - beta * np.mean(x_val))
            booking_profile["bn_implied_aud_mean"] = np.where(
                booking_profile["bn_active_days"].fillna(0) >= 3,
                np.clip(alpha + beta * booking_profile["bn_tickets_mean"].fillna(0), 10.0, 160.0),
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
    Construct a comprehensive, 100% leakage-free feature matrix for `target_df`
    (whose show_dates are > origin_date) using ONLY historical information <= origin_date.

    Because the competition requires forecasting a 53-day block ahead of origin_date,
    every historical target statistic, weekday profile, EWM, rolling window, anchor lag,
    and booking profile is anchored strictly at `origin_date`.
    """
    origin_dt = pd.to_datetime(origin_date)

    # Strictly filter historical visits to <= origin_date
    hist = visits_df[visits_df["show_date"] <= origin_date].copy()
    if len(hist) == 0:
        raise ValueError(f"No historical visits found <= origin_date {origin_date}")

    hist = add_calendar_features(hist)
    hist["days_before_origin"] = (origin_dt - hist["dt"]).dt.days
    # Post-March-2023 subset (where day-of-week cycle is 100% phase-aligned and July expansion is captured)
    hist_recent_era = hist[hist["show_date"] >= "2023-03-01"].copy()
    if len(hist_recent_era) < 1000:
        hist_recent_era = hist.copy()

    # Global fallback priors (computed strictly <= origin_date)
    global_mean = float(hist_recent_era["audience_count"].mean())
    global_median = float(hist_recent_era["audience_count"].median())
    global_std = float(hist_recent_era["audience_count"].std())

    dow_global = (
        hist_recent_era.groupby("aligned_dow")["audience_count"]
        .agg(dow_global_mean="mean", dow_global_median="median")
        .reset_index()
    )
    dow_global["dow_global_mult"] = dow_global["dow_global_mean"] / max(global_mean, 1e-6)

    # 1. Overall theatre historical summary ( prioritizing recent 180 days up to origin_date )
    hist_180 = hist[hist["days_before_origin"] <= 180]
    th_all = (
        hist_180.groupby("book_theater_id", as_index=False)
        .agg(
            th_count=("audience_count", "count"),
            th_mean=("audience_count", "mean"),
            th_median=("audience_count", "median"),
            th_std=("audience_count", "std"),
            th_min=("audience_count", "min"),
            th_max=("audience_count", "max"),
            th_q25=("audience_count", lambda s: float(np.percentile(s, 25))),
            th_q75=("audience_count", lambda s: float(np.percentile(s, 75))),
            th_skew=("audience_count", lambda s: float(s.skew()) if len(s) >= 5 else 0.0),
            th_last_days_ago=("days_before_origin", "min"),
            th_first_days_ago=("days_before_origin", "max"),
        )
    )
    th_all["th_std"] = th_all["th_std"].fillna(global_std)
    th_all["th_skew"] = th_all["th_skew"].fillna(0.0)
    th_all["th_iqr"] = th_all["th_q75"] - th_all["th_q25"]
    th_all["th_cv"] = th_all["th_std"] / np.maximum(th_all["th_mean"], 1.0)
    th_all["th_active_span"] = np.maximum(th_all["th_first_days_ago"] - th_all["th_last_days_ago"] + 1, 1)
    th_all["th_activity_rate"] = th_all["th_count"] / th_all["th_active_span"]

    # Empirical Bayes smoothed theatre mean & median
    smoothing_k = 10.0
    th_all["th_eb_mean"] = (
        (th_all["th_count"] * th_all["th_mean"] + smoothing_k * global_mean)
        / (th_all["th_count"] + smoothing_k)
    )
    th_all["th_eb_median"] = (
        (th_all["th_count"] * th_all["th_median"] + smoothing_k * global_median)
        / (th_all["th_count"] + smoothing_k)
    )

    # 2. Multi-window rolling aggregates before origin_date (3, 7, 14, 21, 28, 42, 56, 84 days)
    windows = [3, 7, 14, 21, 28, 42, 56, 84]
    for w in windows:
        sub_w = hist[hist["days_before_origin"] < w]
        w_stats = (
            sub_w.groupby("book_theater_id", as_index=False)
            .agg(**{
                f"roll_mean_{w}d": ("audience_count", "mean"),
                f"roll_median_{w}d": ("audience_count", "median"),
                f"roll_std_{w}d": ("audience_count", "std"),
                f"roll_min_{w}d": ("audience_count", "min"),
                f"roll_max_{w}d": ("audience_count", "max"),
                f"roll_count_{w}d": ("audience_count", "count"),
            })
        )
        th_all = th_all.merge(w_stats, on="book_theater_id", how="left")
        # Fallback to smoothed theatre statistics when a short window has no observations
        th_all[f"roll_mean_{w}d"] = th_all[f"roll_mean_{w}d"]. combine_first(th_all["th_eb_mean"])
        th_all[f"roll_median_{w}d"] = th_all[f"roll_median_{w}d"].combine_first(th_all["th_eb_median"])
        th_all[f"roll_std_{w}d"] = th_all[f"roll_std_{w}d"].fillna(th_all["th_std"])
        th_all[f"roll_min_{w}d"] = th_all[f"roll_min_{w}d"].combine_first(th_all["th_min"])
        th_all[f"roll_max_{w}d"] = th_all[f"roll_max_{w}d"].combine_first(th_all["th_max"])
        th_all[f"roll_count_{w}d"] = th_all[f"roll_count_{w}d"].fillna(0.0)

    # 3. Exponentially Weighted Moving Averages (EWMA) with multiple half-lives (7d, 14d, 28d, 42d)
    for halflife in [7.0, 14.0, 28.0, 42.0]:
        decay = np.exp(-np.log(2.0) * hist["days_before_origin"].values / halflife)
        hist_w = hist[["book_theater_id", "audience_count"]].copy()
        hist_w["w"] = decay
        hist_w["wy"] = hist_w["w"] * hist_w["audience_count"]
        ewm_agg = hist_w.groupby("book_theater_id", as_index=False).agg(sum_wy=("wy", "sum"), sum_w=("w", "sum"))
        col_name = f"ewma_{int(halflife)}d"
        ewm_agg[col_name] = ewm_agg["sum_wy"] / np.maximum(ewm_agg["sum_w"], 1e-9)
        th_all = th_all.merge(ewm_agg[["book_theater_id", col_name]], on="book_theater_id", how="left")
        th_all[col_name] = th_all[col_name].combine_first(th_all["th_eb_mean"])

    # 4. Exact Origin Lags (0, 1, 2, 6, 13, 20, 27 days before origin_date -> corresponding to lag 1, 2, 3, 7, 14, 21, 28 from T_origin+1)
    for d_back, lag_label in [(0, 1), (1, 2), (2, 3), (6, 7), (13, 14), (20, 21), (27, 28)]:
        sub_l = hist[hist["days_before_origin"] == d_back][["book_theater_id", "audience_count"]].rename(
            columns={"audience_count": f"origin_lag_{lag_label}"}
        )
        th_all = th_all.merge(sub_l, on="book_theater_id", how="left")
        th_all[f"origin_lag_{lag_label}"] = th_all[f"origin_lag_{lag_label}"].combine_first(th_all["roll_mean_14d"])

    # 5. Attendance trend / velocity ratios
    th_all["trend_7_vs_28"] = th_all["roll_mean_7d"] / np.maximum(th_all["roll_mean_28d"], 1.0)
    th_all["trend_14_vs_56"] = th_all["roll_mean_14d"] / np.maximum(th_all["roll_mean_56d"], 1.0)
    th_all["trend_28_vs_84"] = th_all["roll_mean_28d"] / np.maximum(th_all["roll_mean_84d"], 1.0)
    th_all["diff_14_vs_56"] = th_all["roll_mean_14d"] - th_all["roll_mean_56d"]
    th_all["ewma_ratio_7_28"] = th_all["ewma_7d"] / np.maximum(th_all["ewma_28d"], 1.0)

    # 6. Theatre x Phase-Aligned Weekday (aligned_dow) historical statistics
    # Compute over the full post-March-2023 window AND over the recent 56-day window
    th_dow = (
        hist_recent_era.groupby(["book_theater_id", "aligned_dow"], as_index=False)
        .agg(
            th_dow_count=("audience_count", "count"),
            th_dow_mean=("audience_count", "mean"),
            th_dow_median=("audience_count", "median"),
            th_dow_std=("audience_count", "std"),
        )
    )
    hist_56 = hist[hist["days_before_origin"] < 56]
    th_dow_56 = (
        hist_56.groupby(["book_theater_id", "aligned_dow"], as_index=False)
        .agg(
            th_dow_mean_56d=("audience_count", "mean"),
            th_dow_count_56d=("audience_count", "count"),
        )
    )
    hist_28 = hist[hist["days_before_origin"] < 28]
    th_dow_28 = (
        hist_28.groupby(["book_theater_id", "aligned_dow"], as_index=False)
        .agg(
            th_dow_mean_28d=("audience_count", "mean"),
        )
    )

    # 7. Extract leakage-free BookNow and CinePOS profiles at origin_date
    booking_profile = extract_booking_features_at_origin(bn_book, cp_book, hist_180, origin_date)

    # 8. Assemble target dataframe with calendar, metadata, booking profiles, and target priors
    df = add_calendar_features(target_df)
    df["horizon_days"] = (pd.to_datetime(df["show_date"]) - origin_dt).dt.days.astype(np.int32)
    df["horizon_weeks"] = (df["horizon_days"] / 7.0).astype(np.float32)

    df = df.merge(theaters_master, on="book_theater_id", how="left")
    df = df.merge(dow_global, on="aligned_dow", how="left")
    df = df.merge(th_all, on="book_theater_id", how="left")
    df = df.merge(th_dow, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(th_dow_56, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(th_dow_28, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(booking_profile, on="book_theater_id", how="left")

    # 9. Compute theatre metadata group priors (by bn_theater_type and bn_theater_area) for cold-start fallback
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

    # 10. Cold-start / Unseen theatre hierarchical imputation:
    # Priority 1: Empirical Bayes historical attendance (when theatre is in booknow_visits)
    # Priority 2: Implied attendance from historical BookNow booking volume (e.g. book_00105!)
    # Priority 3: Theatre Area & Type metadata prior
    # Priority 4: Global mean
    df["is_unseen_theater"] = df["th_count"].isna().astype(np.float32)
    cold_start_base = (
        df["bn_implied_aud_mean"]
        .combine_first(0.6 * df["area_prior_mean"] + 0.4 * df["type_prior_mean"])
        .fillna(global_mean)
    )

    df["th_count"] = df["th_count"].fillna(0.0)
    df["th_eb_mean"] = df["th_eb_mean"].combine_first(cold_start_base)
    df["th_mean"] = df["th_mean"].combine_first(df["th_eb_mean"])
    df["th_eb_median"] = df["th_eb_median"].combine_first(cold_start_base * (global_median / global_mean))
    df["th_median"] = df["th_median"].combine_first(df["th_eb_median"])
    df["th_std"] = df["th_std"].fillna(global_std)
    df["th_min"] = df["th_min"].fillna(df["th_eb_mean"] * 0.35)
    df["th_max"] = df["th_max"].fillna(df["th_eb_mean"] * 2.20)
    df["th_q25"] = df["th_q25"].fillna(df["th_eb_mean"] * 0.65)
    df["th_q75"] = df["th_q75"].fillna(df["th_eb_mean"] * 1.30)
    df["th_iqr"] = df["th_iqr"].fillna(df["th_q75"] - df["th_q25"])
    df["th_cv"] = df["th_cv"].fillna(global_std / global_mean)
    df["th_skew"] = df["th_skew"].fillna(1.0)
    df["th_last_days_ago"] = df["th_last_days_ago"].fillna(999.0)
    df["th_first_days_ago"] = df["th_first_days_ago"].fillna(0.0)
    df["th_active_span"] = df["th_active_span"].fillna(1.0)
    df["th_activity_rate"] = df["th_activity_rate"].fillna(0.5)

    for w in windows:
        df[f"roll_mean_{w}d"] = df[f"roll_mean_{w}d"].combine_first(df["th_eb_mean"])
        df[f"roll_median_{w}d"] = df[f"roll_median_{w}d"].combine_first(df["th_eb_median"])
        df[f"roll_std_{w}d"] = df[f"roll_std_{w}d"].fillna(df["th_std"])
        df[f"roll_min_{w}d"] = df[f"roll_min_{w}d"].combine_first(df["th_min"])
        df[f"roll_max_{w}d"] = df[f"roll_max_{w}d"].combine_first(df["th_max"])
        df[f"roll_count_{w}d"] = df[f"roll_count_{w}d"].fillna(0.0)

    for halflife in [7, 14, 28, 42]:
        df[f"ewma_{halflife}d"] = df[f"ewma_{halflife}d"].combine_first(df["th_eb_mean"])

    for lag_label in [1, 2, 3, 7, 14, 21, 28]:
        df[f"origin_lag_{lag_label}"] = df[f"origin_lag_{lag_label}"].combine_first(df["th_eb_mean"])

    df["trend_7_vs_28"] = df["trend_7_vs_28"].fillna(1.0)
    df["trend_14_vs_56"] = df["trend_14_vs_56"].fillna(1.0)
    df["trend_28_vs_84"] = df["trend_28_vs_84"].fillna(1.0)
    df["diff_14_vs_56"] = df["diff_14_vs_56"].fillna(0.0)
    df["ewma_ratio_7_28"] = df["ewma_ratio_7_28"].fillna(1.0)

    # 11. Hierarchical smoothed Theatre x Weekday expectations (key predictors for 53-day horizon)
    # Prior for (theatre, aligned_dow) is theatre's overall level * global day-of-week multiplier
    df["th_dow_prior"] = df["th_eb_mean"] * df["dow_global_mult"]
    df["th_dow_count"] = df["th_dow_count"].fillna(0.0)
    dow_k = 4.0
    df["th_dow_eb_mean"] = (
        (df["th_dow_count"] * df["th_dow_mean"].fillna(0.0) + dow_k * df["th_dow_prior"])
        / (df["th_dow_count"] + dow_k)
    )
    df["th_dow_mean"] = df["th_dow_mean"].combine_first(df["th_dow_eb_mean"])
    df["th_dow_median"] = df["th_dow_median"].combine_first(
        df["th_eb_median"] * df["dow_global_mult"]
    )
    df["th_dow_std"] = df["th_dow_std"].fillna(df["th_std"])
    df["th_dow_ratio"] = df["th_dow_eb_mean"] / np.maximum(df["th_eb_mean"], 1.0)

    # Recent 56d and 28d weekday expectations
    df["th_dow_count_56d"] = df["th_dow_count_56d"].fillna(0.0)
    df["th_dow_eb_56d"] = (
        (df["th_dow_count_56d"] * df["th_dow_mean_56d"].fillna(0.0) + 2.5 * df["th_dow_eb_mean"])
        / (df["th_dow_count_56d"] + 2.5)
    )
    df["th_dow_mean_56d"] = df["th_dow_mean_56d"].combine_first(df["th_dow_eb_56d"])
    df["th_dow_mean_28d"] = df["th_dow_mean_28d"].combine_first(df["th_dow_eb_56d"])

    # Recent level adjusted by theatre's weekday ratio
    df["ewma14_x_dow_ratio"] = df["ewma_14d"] * df["th_dow_ratio"]
    df["ewma28_x_dow_ratio"] = df["ewma_28d"] * df["th_dow_ratio"]
    df["roll28_x_dow_ratio"] = df["roll_mean_28d"] * df["th_dow_ratio"]
    df["roll56_x_dow_ratio"] = df["roll_mean_56d"] * df["th_dow_ratio"]

    # Composite baseline blend feature (combining long-term weekday, recent 56d weekday, and recent EWMA)
    df["composite_prior"] = (
        0.35 * df["th_dow_eb_mean"]
        + 0.30 * df["th_dow_eb_56d"]
        + 0.20 * df["ewma28_x_dow_ratio"]
        + 0.15 * df["ewma14_x_dow_ratio"]
    )

    # 12. Clean and fill cross-platform booking features
    booking_num_cols = [
        "bn_active_days", "bn_tickets_mean", "bn_tickets_std", "bn_tickets_max",
        "bn_tickets_sum", "bn_tx_mean", "bn_lead_hours_mean", "bn_show_hour_mean",
        "bn_avg_party_size", "bn_tickets_mean_14d", "bn_active_days_14d",
        "bn_tickets_mean_28d", "bn_active_days_28d", "cp_active_days",
        "cp_tickets_mean", "cp_tickets_sum", "cp_tx_mean", "cp_lead_hours_mean",
        "cp_tickets_mean_28d",
    ]
    for col in booking_num_cols:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(0.0)

    df["bn_last_seen_days"] = df.get("bn_last_seen_days", pd.Series(999.0, index=df.index)).fillna(999.0)
    df["bn_implied_aud_mean"] = df["bn_implied_aud_mean"].combine_first(df["th_eb_mean"])

    # Cross-platform ratios (online bookings vs attendance, POS sales vs attendance, online vs POS)
    df["bn_to_aud_ratio"] = df["bn_tickets_mean"] / np.maximum(df["th_eb_mean"], 1.0)
    df["cp_to_aud_ratio"] = df["cp_tickets_mean"] / np.maximum(df["th_eb_mean"], 1.0)
    df["bn_vs_cp_diff"] = df["bn_tickets_mean"] - df["cp_tickets_mean"]
    df["bn_velocity_trend"] = df["bn_tickets_mean_14d"] / np.maximum(df["bn_tickets_mean"], 1.0)
    df["days_since_last_target"] = df["th_last_days_ago"] + df["horizon_days"]

    # Fill missing coordinates with median coordinates
    df["latitude"] = df["latitude"].fillna(float(theaters_master["latitude"].median()))
    df["longitude"] = df["longitude"].fillna(float(theaters_master["longitude"].median()))

    return df


def build_multi_origin_training_set(
    visits_df: pd.DataFrame,
    theaters_master: pd.DataFrame,
    bn_book: pd.DataFrame,
    cp_book: pd.DataFrame,
    max_train_date: str,
    horizon_days: int = 53,
    n_origins: int = 5,
    stride_days: int = 21,
) -> pd.DataFrame:
    """
    Build a training dataset by rolling the forecast origin backwards across `n_origins`
    historical cutoff dates (all strictly <= max_train_date).
    For each origin T_k, the target block is (T_k + 1 day .. min(T_k + horizon_days, max_train_date)),
    and all features are computed strictly from history <= T_k.

    Why this is superior for a 53-day forecast horizon:
    - Every training row has realistic `horizon_days` in [1, 53] matching the test horizon!
    - The model learns exactly how much weight to place on recent windows (e.g. 7d/14d) at short
      horizons vs stable theatre-weekday profiles (`th_dow_eb_mean`) at 30..53 day horizons.
    - Eliminates train/test distribution shift where a model trained on 1-step lags over-relies
      on lag_1 and degrades over a 53-day horizon.
    """
    max_dt = pd.to_datetime(max_train_date)
    blocks: List[pd.DataFrame] = []

    for i in range(n_origins):
        # Origin dates stepped back so each block covers up to 53 days inside <= max_train_date
        offset_end = i * stride_days
        block_end_dt = max_dt - pd.Timedelta(days=offset_end)
        origin_dt = block_end_dt - pd.Timedelta(days=horizon_days)

        # Ensure sufficient historical warm-up before origin_dt
        if origin_dt < pd.to_datetime("2023-05-15"):
            break

        origin_str = origin_dt.strftime("%Y-%m-%d")
        block_end_str = block_end_dt.strftime("%Y-%m-%d")

        target_block = visits_df[
            (visits_df["show_date"] > origin_str) & (visits_df["show_date"] <= block_end_str)
        ].copy()
        if len(target_block) == 0:
            continue

        feat_block = build_features_from_origin(
            target_df=target_block,
            visits_df=visits_df,
            theaters_master=theaters_master,
            bn_book=bn_book,
            cp_book=cp_book,
            origin_date=origin_str,
        )
        blocks.append(feat_block)

    train_full = pd.concat(blocks, axis=0, ignore_index=True)
    return train_full


# =============================================================================
# PHASE 5, 6, 7: VALIDATION, BASELINES, MODEL TRAINING & COMPARISON
# =============================================================================

CATEGORICAL_COLS = [
    "book_theater_id",
    "bn_theater_type",
    "bn_theater_area",
    "cp_theater_type",
    "cp_theater_area",
]

NUMERIC_FEATURE_COLS = [
    # Calendar & Horizon
    "dow", "aligned_dow", "day_of_month", "month", "day_of_year", "week_of_year",
    "is_peak_day", "is_sunday_peak", "is_tue_wed_trough", "is_weekend_std",
    "is_month_start", "is_month_end", "is_yearend_holiday",
    "dow_sin", "dow_cos", "doy_sin", "doy_cos", "dom_sin", "dom_cos",
    "horizon_days", "horizon_weeks", "days_since_last_target",
    # Theatre Historical Level & Variability
    "is_unseen_theater", "th_count", "th_mean", "th_median", "th_eb_mean", "th_eb_median",
    "th_std", "th_min", "th_max", "th_q25", "th_q75", "th_iqr", "th_cv", "th_skew",
    "th_last_days_ago", "th_active_span", "th_activity_rate",
    # Rolling Windows
    "roll_mean_3d", "roll_median_3d", "roll_std_3d", "roll_count_3d",
    "roll_mean_7d", "roll_median_7d", "roll_std_7d", "roll_min_7d", "roll_max_7d", "roll_count_7d",
    "roll_mean_14d", "roll_median_14d", "roll_std_14d", "roll_min_14d", "roll_max_14d", "roll_count_14d",
    "roll_mean_21d", "roll_median_21d", "roll_std_21d", "roll_count_21d",
    "roll_mean_28d", "roll_median_28d", "roll_std_28d", "roll_min_28d", "roll_max_28d", "roll_count_28d",
    "roll_mean_42d", "roll_median_42d", "roll_std_42d",
    "roll_mean_56d", "roll_median_56d", "roll_std_56d",
    "roll_mean_84d", "roll_median_84d", "roll_std_84d",
    # EWMA & Origin Lags
    "ewma_7d", "ewma_14d", "ewma_28d", "ewma_42d",
    "origin_lag_1", "origin_lag_2", "origin_lag_3", "origin_lag_7",
    "origin_lag_14", "origin_lag_21", "origin_lag_28",
    # Trends & Velocity
    "trend_7_vs_28", "trend_14_vs_56", "trend_28_vs_84", "diff_14_vs_56", "ewma_ratio_7_28",
    # Weekday Profiles & Interactions
    "dow_global_mean", "dow_global_median", "dow_global_mult",
    "th_dow_count", "th_dow_mean", "th_dow_median", "th_dow_std", "th_dow_eb_mean",
    "th_dow_ratio", "th_dow_eb_56d", "th_dow_mean_56d", "th_dow_mean_28d",
    "ewma14_x_dow_ratio", "ewma28_x_dow_ratio", "roll28_x_dow_ratio", "roll56_x_dow_ratio",
    "composite_prior",
    # Metadata & Priors
    "has_bn_meta", "has_cp_rel", "latitude", "longitude", "type_prior_mean", "area_prior_mean",
    # BookNow & CinePOS Cross-Platform Profiles
    "bn_active_days", "bn_tickets_mean", "bn_tickets_std", "bn_tickets_max",
    "bn_tickets_sum", "bn_tx_mean", "bn_lead_hours_mean", "bn_show_hour_mean",
    "bn_avg_party_size", "bn_tickets_mean_14d", "bn_active_days_14d",
    "bn_tickets_mean_28d", "bn_active_days_28d", "bn_last_seen_days", "bn_implied_aud_mean",
    "cp_active_days", "cp_tickets_mean", "cp_tickets_sum", "cp_tx_mean",
    "cp_lead_hours_mean", "cp_tickets_mean_28d",
    "bn_to_aud_ratio", "cp_to_aud_ratio", "bn_vs_cp_diff", "bn_velocity_trend",
]


def encode_categoricals(
    train_df: pd.DataFrame,
    eval_dfs: List[pd.DataFrame],
) -> Tuple[pd.DataFrame, List[pd.DataFrame], List[str]]:
    """
    Out-of-fold / training-fold frequency and smoothed target encoding for categorical variables,
    plus integer category codes for native GBDT categorical handling.
    """
    tr = train_df.copy()
    ev_list = [df.copy() for df in eval_dfs]
    global_y = float(tr["audience_count"].mean())
    added_cols: List[str] = []

    for col in CATEGORICAL_COLS:
        # 1. Frequency encoding
        freq_map = tr[col].value_counts(normalize=True).to_dict()
        f_col = f"{col}_freq"
        tr[f_col] = tr[col].map(freq_map).fillna(0.0).astype(np.float32)
        for ev in ev_list:
            ev[f_col] = ev[col].map(freq_map).fillna(0.0).astype(np.float32)
        added_cols.append(f_col)

        # 2. Smoothed target encoding (computed strictly on train_df)
        stats = tr.groupby(col)["audience_count"].agg(["count", "mean"])
        te_map = (
            (stats["count"] * stats["mean"] + 15.0 * global_y) / (stats["count"] + 15.0)
        ).to_dict()
        te_col = f"{col}_te"
        tr[te_col] = tr[col].map(te_map).fillna(global_y).astype(np.float32)
        for ev in ev_list:
            ev[te_col] = ev[col].map(te_map).fillna(global_y).astype(np.float32)
        added_cols.append(te_col)

        # 3. Integer code for tree models
        uniq_vals = sorted(tr[col].astype(str).unique())
        code_map = {v: i for i, v in enumerate(uniq_vals)}
        c_col = f"{col}_code"
        tr[c_col] = tr[col].astype(str).map(code_map).fillna(-1).astype(np.int32)
        for ev in ev_list:
            ev[c_col] = ev[col].astype(str).map(code_map).fillna(-1).astype(np.int32)
        added_cols.append(c_col)

    all_feature_cols = NUMERIC_FEATURE_COLS + added_cols
    return tr, ev_list, all_feature_cols


def evaluate_baselines(val_df: pd.DataFrame, window_label: str) -> Dict[str, np.ndarray]:
    """
    Phase 6: Evaluate required baselines on the 53-day validation window:
    1. Theatre-specific historical average (`th_eb_mean`).
    2. Theatre-specific recent 28-day average (`roll_mean_28d`).
    3. Same-weekday historical average with Empirical Bayes fallback (`th_dow_eb_mean`).
    4. Multi-scale weekday + EWMA heuristic baseline (`composite_prior`).
    """
    y_true = val_df["audience_count"].values
    preds: Dict[str, np.ndarray] = {
        "Baseline 1: Theatre Historical Average (EB)": np.clip(val_df["th_eb_mean"].values, 2.0, None),
        "Baseline 2: Theatre Recent 28d Average": np.clip(val_df["roll_mean_28d"].values, 2.0, None),
        "Baseline 3: Same-Weekday Historical Average (EB)": np.clip(val_df["th_dow_eb_mean"].values, 2.0, None),
        "Baseline 4: Composite Weekday + EWMA Prior": np.clip(val_df["composite_prior"].values, 2.0, None),
    }
    print(f"\n--- Baseline Validation RMSEs ({window_label}) ---")
    for name, p in preds.items():
        rmse = compute_rmse(y_true, p)
        print(f"  {name:<50} | RMSE = {rmse:.4f}")
    return preds


def evaluate_recursive_vs_direct_comparison(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[float, float]:
    """
    Phase 5 Requirement: Explicitly compare Recursive Forecasting (where short-term lag
    features are iteratively updated across the 53-day horizon using prior predictions)
    against Direct Origin-Anchored Multi-Horizon Forecasting under identical conditions.
    """
    # Train a fast HistGradientBoosting model relying heavily on origin_lag_1..28 with horizon=1
    tr_1step = train_df[train_df["horizon_days"] <= 7].copy()
    if len(tr_1step) < 1000:
        tr_1step = train_df.copy()

    X_tr1 = tr_1step[feature_cols].values
    y_tr1 = tr_1step["audience_count"].values
    rec_model = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=SEED
    )
    rec_model.fit(X_tr1, y_tr1)

    # Simulate day-by-day recursive prediction across the 53-day validation window
    val_rec = val_df.sort_values(["show_date", "book_theater_id"]).copy()
    lag_cols = [
        "origin_lag_1", "origin_lag_2", "origin_lag_3", "origin_lag_7",
        "origin_lag_14", "origin_lag_21", "origin_lag_28",
    ]
    # Track predicted history per theatre
    pred_history: Dict[str, List[float]] = {}
    rec_preds = np.zeros(len(val_rec), dtype=np.float64)

    for dt_str, grp in val_rec.groupby("show_date", sort=True):
        idx = grp.index
        grp_mod = grp.copy()
        grp_mod["horizon_days"] = 1  # 1-step model expects horizon=1
        grp_mod["horizon_weeks"] = 1.0 / 7.0

        # Update lag features from prior step predictions where available
        for row_i, (r_idx, row) in enumerate(grp_mod.iterrows()):
            tid = row["book_theater_id"]
            hist_list = pred_history.get(tid, [])
            if len(hist_list) >= 1:
                grp_mod.at[r_idx, "origin_lag_1"] = hist_list[-1]
            if len(hist_list) >= 2:
                grp_mod.at[r_idx, "origin_lag_2"] = hist_list[-2]
            if len(hist_list) >= 3:
                grp_mod.at[r_idx, "origin_lag_3"] = hist_list[-3]
            if len(hist_list) >= 7:
                grp_mod.at[r_idx, "origin_lag_7"] = hist_list[-7]
                grp_mod.at[r_idx, "roll_mean_7d"] = float(np.mean(hist_list[-7:]))

        day_pred = np.clip(rec_model.predict(grp_mod[feature_cols].values), 2.0, None)
        val_rec.loc[idx, "rec_pred"] = day_pred
        for tid, p_val in zip(grp_mod["book_theater_id"].values, day_pred):
            pred_history.setdefault(tid, []).append(float(p_val))

    # Re-align with val_df order
    val_rec_aligned = val_rec.loc[val_df.index]
    rec_rmse = compute_rmse(val_df["audience_count"].values, val_rec_aligned["rec_pred"].values)

    # Direct Origin-Anchored Multi-Horizon model with identical base architecture
    dir_model = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=SEED
    )
    dir_model.fit(train_df[feature_cols].values, train_df["audience_count"].values)
    dir_pred = np.clip(dir_model.predict(val_df[feature_cols].values), 2.0, None)
    dir_rmse = compute_rmse(val_df["audience_count"].values, dir_pred)

    print("\n--- Forecasting Strategy Comparison (53-Day Horizon) ---")
    print(f"  Recursive Day-by-Day Forecasting (53 steps)        | RMSE = {rec_rmse:.4f}")
    print(f"  Direct Origin-Anchored Multi-Horizon Forecasting   | RMSE = {dir_rmse:.4f}")
    return rec_rmse, dir_rmse


def train_and_evaluate_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, object], Dict[str, float]]:
    """
    Phase 7: Train, tune, and compare candidate models on the 53-day validation window:
    - Ridge Regression (L2-regularized linear model)
    - HistGradientBoostingRegressor (Scikit-Learn native LightGBM implementation, tuned)
    - ExtraTreesRegressor (Random subspace ensemble for variance reduction)
    - LightGBM (if installed)
    - CatBoost (if installed)
    - XGBoost (if installed)
    """
    X_tr = np.nan_to_num(train_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = train_df["audience_count"].values.astype(np.float32)

    X_va = np.nan_to_num(val_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_va = val_df["audience_count"].values.astype(np.float32)

    val_preds: Dict[str, np.ndarray] = {}
    trained_models: Dict[str, object] = {}
    val_scores: Dict[str, float] = {}

    # 1. Regularized Linear Model (Ridge) with controlled alpha search
    best_ridge_rmse = float("inf")
    best_ridge_model = None
    best_ridge_pred = None
    best_alpha = 100.0
    for alpha in [10.0, 100.0, 500.0, 2000.0]:
        model_r = make_pipeline(StandardScaler(), Ridge(alpha=alpha, random_state=SEED))
        model_r.fit(X_tr, y_tr)
        pred_r = np.clip(model_r.predict(X_va), 2.0, None)
        score_r = compute_rmse(y_va, pred_r)
        if score_r < best_ridge_rmse:
            best_ridge_rmse = score_r
            best_ridge_model = model_r
            best_ridge_pred = pred_r
            best_alpha = alpha

    name_r = f"Ridge (alpha={int(best_alpha)})"
    val_preds[name_r] = best_ridge_pred
    trained_models[name_r] = ("sklearn_direct", best_ridge_model, best_alpha)
    val_scores[name_r] = best_ridge_rmse

    # 2. HistGradientBoostingRegressor (Controlled hyperparameter search over depth, leaf size, L2)
    hgb_configs = [
        {"max_leaf_nodes": 31, "min_samples_leaf": 40, "l2_regularization": 5.0, "learning_rate": 0.035, "max_iter": 450},
        {"max_leaf_nodes": 63, "min_samples_leaf": 60, "l2_regularization": 10.0, "learning_rate": 0.03, "max_iter": 500},
        {"max_leaf_nodes": 23, "min_samples_leaf": 50, "l2_regularization": 15.0, "learning_rate": 0.04, "max_iter": 450},
    ]
    best_hgb_rmse = float("inf")
    best_hgb_cfg = None
    for idx, cfg in enumerate(hgb_configs, 1):
        hgb_m = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=cfg["max_iter"],
            learning_rate=cfg["learning_rate"],
            max_leaf_nodes=cfg["max_leaf_nodes"],
            min_samples_leaf=cfg["min_samples_leaf"],
            l2_regularization=cfg["l2_regularization"],
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=25,
            random_state=SEED + idx,
        )
        hgb_m.fit(X_tr, y_tr)
        pred_hgb = np.clip(hgb_m.predict(X_va), 2.0, None)
        rmse_hgb = compute_rmse(y_va, pred_hgb)
        m_label = f"HistGBDT_Config{idx} (leaves={cfg['max_leaf_nodes']}, l2={cfg['l2_regularization']})"
        val_preds[m_label] = pred_hgb
        trained_models[m_label] = ("hgb", hgb_m, cfg)
        val_scores[m_label] = rmse_hgb
        if rmse_hgb < best_hgb_rmse:
            best_hgb_rmse = rmse_hgb
            best_hgb_cfg = cfg

    # 3. residual-learning HistGBDT (predicting residual over composite_prior to stabilize extremes)
    prior_tr = train_df["composite_prior"].values.astype(np.float32)
    prior_va = val_df["composite_prior"].values.astype(np.float32)
    res_hgb = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=400,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=12.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=SEED + 10,
    )
    res_hgb.fit(X_tr, y_tr - prior_tr)
    pred_res_hgb = np.clip(prior_va + res_hgb.predict(X_va), 2.0, None)
    rmse_res_hgb = compute_rmse(y_va, pred_res_hgb)
    val_preds["HistGBDT_ResidualPrior"] = pred_res_hgb
    trained_models["HistGBDT_ResidualPrior"] = ("hgb_residual", res_hgb, {})
    val_scores["HistGBDT_ResidualPrior"] = rmse_res_hgb

    # 4. ExtraTreesRegressor (Randomized tree ensemble for uncorrelated error reduction)
    et_model = ExtraTreesRegressor(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=20,
        max_features=0.6,
        n_jobs=-1,
        random_state=SEED,
    )
    et_model.fit(X_tr, y_tr)
    pred_et = np.clip(et_model.predict(X_va), 2.0, None)
    rmse_et = compute_rmse(y_va, pred_et)
    val_preds["ExtraTrees (depth=14)"] = pred_et
    trained_models["ExtraTrees (depth=14)"] = ("et", et_model, {})
    val_scores["ExtraTrees (depth=14)"] = rmse_et

    # 5. LightGBM (if available in environment)
    if HAS_LGB:
        lgb_configs = [
            {"num_leaves": 31, "min_child_samples": 40, "reg_alpha": 2.0, "reg_lambda": 10.0, "learning_rate": 0.03, "colsample_bytree": 0.75, "subsample": 0.8},
            {"num_leaves": 63, "min_child_samples": 60, "reg_alpha": 5.0, "reg_lambda": 20.0, "learning_rate": 0.025, "colsample_bytree": 0.70, "subsample": 0.8},
        ]
        for idx, lcfg in enumerate(lgb_configs, 1):
            lgb_m = lgb.LGBMRegressor(
                objective="regression",
                metric="rmse",
                n_estimators=1500,
                learning_rate=lcfg["learning_rate"],
                num_leaves=lcfg["num_leaves"],
                min_child_samples=lcfg["min_child_samples"],
                reg_alpha=lcfg["reg_alpha"],
                reg_lambda=lcfg["reg_lambda"],
                colsample_bytree=lcfg["colsample_bytree"],
                subsample=lcfg["subsample"],
                subsample_freq=1,
                random_state=SEED + idx,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_m.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            p_lgb = np.clip(lgb_m.predict(X_va), 2.0, None)
            s_lgb = compute_rmse(y_va, p_lgb)
            lname = f"LightGBM_Config{idx} (leaves={lcfg['num_leaves']})"
            val_preds[lname] = p_lgb
            trained_models[lname] = ("lgb", lgb_m, {**lcfg, "best_iteration": lgb_m.best_iteration_})
            val_scores[lname] = s_lgb

    # 6. CatBoost (if available in environment)
    if HAS_CAT:
        cat_m = CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",
            iterations=1500,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=8.0,
            random_seed=SEED,
            verbose=False,
        )
        cat_m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        p_cat = np.clip(cat_m.predict(X_va), 2.0, None)
        s_cat = compute_rmse(y_va, p_cat)
        val_preds["CatBoost (depth=6)"] = p_cat
        trained_models["CatBoost (depth=6)"] = ("cat", cat_m, {"best_iteration": cat_m.get_best_iteration()})
        val_scores["CatBoost (depth=6)"] = s_cat

    # 7. XGBoost (if available in environment)
    if HAS_XGB:
        xgb_m = xgb.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=40,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=SEED,
            n_jobs=-1,
            early_stopping_rounds=50,
        )
        xgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p_xgb = np.clip(xgb_m.predict(X_va), 2.0, None)
        s_xgb = compute_rmse(y_va, p_xgb)
        val_preds["XGBoost (depth=6)"] = p_xgb
        trained_models["XGBoost (depth=6)"] = ("xgb", xgb_m, {"best_iteration": xgb_m.best_iteration})
        val_scores["XGBoost (depth=6)"] = s_xgb

    print("\n--- Candidate Model Validation RMSEs ---")
    for m_name, m_rmse in sorted(val_scores.items(), key=lambda x: x[1]):
        print(f"  {m_name:<50} | RMSE = {m_rmse:.4f}")

    return val_preds, trained_models, val_scores


def optimize_ensemble_weights(
    val_preds: Dict[str, np.ndarray],
    baseline_preds: Dict[str, np.ndarray],
    y_true: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray, float]:
    """
    Find simplex-constrained non-negative ensemble weights minimizing validation RMSE.
    Includes the strong Empirical Bayes Composite Weekday+EWMA prior as a regularizing anchor.
    """
    pool: Dict[str, np.ndarray] = dict(val_preds)
    pool["Composite_Prior_Anchor"] = baseline_preds["Baseline 4: Composite Weekday + EWMA Prior"]

    names = list(pool.keys())
    P = np.column_stack([pool[k] for k in names])

    def obj(weights: np.ndarray) -> float:
        w = weights / np.sum(weights)
        blend = P @ w
        return float(np.sqrt(np.mean((y_true - blend) ** 2)))

    init_w = np.ones(len(names), dtype=np.float64) / len(names)
    bounds = [(0.0, 1.0) for _ in names]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    res = minimize(obj, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    raw_w = np.maximum(res.x, 0.0)
    # Zero out tiny weights (< 0.01) and renormalize to prevent overfitting
    raw_w[raw_w < 0.01] = 0.0
    if np.sum(raw_w) == 0.0:
        raw_w[np.argmin([compute_rmse(y_true, pool[k]) for k in names])] = 1.0
    else:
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
# PHASE 9 & 10: FINAL RETRAINING, 53-DAY TEST FORECASTING & VERIFICATION
# =============================================================================

def retrain_and_forecast_test(
    full_train_df: pd.DataFrame,
    test_feat_df: pd.DataFrame,
    feature_cols: List[str],
    trained_models: Dict[str, object],
    weights_dict: Dict[str, float],
) -> np.ndarray:
    """
    Retrain all selected ensemble component models on the full eligible historical
    multi-origin training dataset (up to 2024-01-06) and predict the 53-day test horizon.
    """
    print("\n" + "=" * 80)
    print("PHASE 9: RETRAINING SELECTED MODELS ON FULL HISTORY & FORECASTING TEST")
    print("=" * 80)

    X_full = np.nan_to_num(full_train_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_full = full_train_df["audience_count"].values.astype(np.float32)
    X_test = np.nan_to_num(test_feat_df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    prior_full = full_train_df["composite_prior"].values.astype(np.float32)
    prior_test = test_feat_df["composite_prior"].values.astype(np.float32)

    final_pred = np.zeros(len(test_feat_df), dtype=np.float64)

    for comp_name, weight in weights_dict.items():
        if comp_name == "Composite_Prior_Anchor":
            comp_pred = np.clip(prior_test, 2.0, None)
            print(f"  Applied {comp_name:<42} (weight={weight:.3f})")
        else:
            m_type, _, cfg = trained_models[comp_name]
            if m_type == "sklearn_direct":
                m = make_pipeline(StandardScaler(), Ridge(alpha=cfg, random_state=SEED))
                m.fit(X_full, y_full)
                comp_pred = np.clip(m.predict(X_test), 2.0, None)
            elif m_type == "hgb":
                m = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=cfg["max_iter"],
                    learning_rate=cfg["learning_rate"],
                    max_leaf_nodes=cfg["max_leaf_nodes"],
                    min_samples_leaf=cfg["min_samples_leaf"],
                    l2_regularization=cfg["l2_regularization"],
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=25,
                    random_state=SEED,
                )
                m.fit(X_full, y_full)
                comp_pred = np.clip(m.predict(X_test), 2.0, None)
            elif m_type == "hgb_residual":
                m = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=400,
                    learning_rate=0.03,
                    max_leaf_nodes=31,
                    min_samples_leaf=50,
                    l2_regularization=12.0,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=25,
                    random_state=SEED + 10,
                )
                m.fit(X_full, y_full - prior_full)
                comp_pred = np.clip(prior_test + m.predict(X_test), 2.0, None)
            elif m_type == "et":
                m = ExtraTreesRegressor(
                    n_estimators=120,
                    max_depth=14,
                    min_samples_leaf=20,
                    max_features=0.6,
                    n_jobs=-1,
                    random_state=SEED,
                )
                m.fit(X_full, y_full)
                comp_pred = np.clip(m.predict(X_test), 2.0, None)
            elif m_type == "lgb":
                n_est = max(int(cfg.get("best_iteration", 400) * 1.1), 100)
                m = lgb.LGBMRegressor(
                    objective="regression",
                    metric="rmse",
                    n_estimators=n_est,
                    learning_rate=cfg["learning_rate"],
                    num_leaves=cfg["num_leaves"],
                    min_child_samples=cfg["min_child_samples"],
                    reg_alpha=cfg["reg_alpha"],
                    reg_lambda=cfg["reg_lambda"],
                    colsample_bytree=cfg["colsample_bytree"],
                    subsample=cfg["subsample"],
                    subsample_freq=1,
                    random_state=SEED,
                    n_jobs=-1,
                    verbose=-1,
                )
                m.fit(X_full, y_full)
                comp_pred = np.clip(m.predict(X_test), 2.0, None)
            elif m_type == "cat":
                n_est = max(int(cfg.get("best_iteration", 500) * 1.1), 100)
                m = CatBoostRegressor(
                    loss_function="RMSE",
                    iterations=n_est,
                    learning_rate=0.04,
                    depth=6,
                    l2_leaf_reg=8.0,
                    random_seed=SEED,
                    verbose=False,
                )
                m.fit(X_full, y_full, verbose=False)
                comp_pred = np.clip(m.predict(X_test), 2.0, None)
            elif m_type == "xgb":
                n_est = max(int(cfg.get("best_iteration", 400) * 1.1), 100)
                m = xgb.XGBRegressor(
                    objective="reg:squarederror",
                    n_estimators=n_est,
                    learning_rate=0.03,
                    max_depth=6,
                    min_child_weight=40,
                    subsample=0.8,
                    colsample_bytree=0.75,
                    reg_alpha=2.0,
                    reg_lambda=10.0,
                    random_state=SEED,
                    n_jobs=-1,
                )
                m.fit(X_full, y_full, verbose=False)
                comp_pred = np.clip(m.predict(X_test), 2.0, None)
            else:
                raise ValueError(f"Unknown model type: {m_type}")

            print(f"  Retrained & predicted {comp_name:<28} (weight={weight:.3f})")

        final_pred += weight * comp_pred

    # Domain constraint: minimum observed attendance in booknow_visits is 2.0 (strictly positive)
    final_pred = np.clip(final_pred, 2.0, None)
    return final_pred


def verify_and_save_submission(
    test_df: pd.DataFrame,
    sample_sub: pd.DataFrame,
    predictions: np.ndarray,
    output_path: Path,
) -> pd.DataFrame:
    """Phase 10: Perform strict integrity checks and save submission.csv."""
    print("\n" + "=" * 80)
    print("PHASE 10: SUBMISSION VERIFICATION & SUMMARY")
    print("=" * 80)

    sub = pd.DataFrame({
        "ID": test_df["ID"].values,
        "audience_count": predictions.astype(np.float64),
    })

    # Strict validation assertions
    assert len(sub) == len(test_df), f"Row count mismatch: {len(sub)} vs {len(test_df)}"
    assert len(sub) == len(sample_sub), f"Row count mismatch vs sample_submission: {len(sub)}"
    assert list(sub.columns) == ["ID", "audience_count"], f"Invalid columns: {list(sub.columns)}"
    assert (sub["ID"].values == test_df["ID"].values).all(), "ID order mismatch vs test.csv!"
    assert (sub["ID"].values == sample_sub["ID"].values).all(), "ID order mismatch vs sample_submission.csv!"
    assert sub["ID"].is_unique, "Duplicate IDs detected in submission!"
    assert not sub["audience_count"].isna().any(), "NaN values detected in audience_count!"
    assert np.isfinite(sub["audience_count"].values).all(), "Non-finite values detected in audience_count!"
    assert (sub["audience_count"].values > 0).all(), "Non-positive predictions detected!"

    sub.to_csv(output_path, index=False)
    print(f"Saved verified submission to : {output_path.resolve()}")
    print(f"Submission shape             : {sub.shape}")
    print(f"Prediction summary           : mean={sub['audience_count'].mean():.4f}, "
          f"std={sub['audience_count'].std():.4f}, min={sub['audience_count'].min():.4f}, "
          f"median={sub['audience_count'].median():.4f}, max={sub['audience_count'].max():.4f}")
    return sub


def main() -> None:
    start_time = time.time()
    project_dir = Path(__file__).resolve().parent.parent
    default_data_dir = project_dir / "data"
    data_dir = Path(os.environ.get("KAGGLE_DATA_DIR", str(default_data_dir))).resolve()
    output_path = project_dir / "results" / "submission_model1.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load datasets and run programmatic EDA
    raw_datasets = verify_and_load_data(data_dir)
    eda_info = run_eda(raw_datasets)

    # 2. Clean tables and verify relational joins
    clean_data = clean_and_prepare_tables(raw_datasets)
    visits = clean_data["visits"]
    test_df = clean_data["test"]
    theaters_master = clean_data["theaters_master"]
    bn_book = clean_data["bn_book"]
    cp_book = clean_data["cp_book"]
    sample_sub = clean_data["sample_submission"]

    # 3. Secondary Chronological Validation Window (Val 2: 2023-09-23 to 2023-11-14, 53 days)
    print("\n" + "=" * 80)
    print("PHASE 5A: SECONDARY 53-DAY VALIDATION WINDOW (2023-09-23 to 2023-11-14)")
    print("=" * 80)
    val2_origin = "2023-09-22"
    val2_raw = visits[(visits["show_date"] >= "2023-09-23") & (visits["show_date"] <= "2023-11-14")].copy()
    val2_feat = build_features_from_origin(
        target_df=val2_raw,
        visits_df=visits,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_date=val2_origin,
    )
    _ = evaluate_baselines(val2_feat, "Val Window 2: 2023-09-23 to 2023-11-14")

    # 4. Primary Chronological Validation Window (Val 1: 2023-11-15 to 2024-01-06, 53 days)
    print("\n" + "=" * 80)
    print("PHASE 5B: PRIMARY 53-DAY VALIDATION WINDOW (2023-11-15 to 2024-01-06)")
    print("=" * 80)
    val1_origin = "2023-11-14"
    val1_raw = visits[(visits["show_date"] >= "2023-11-15") & (visits["show_date"] <= "2024-01-06")].copy()
    val1_feat = build_features_from_origin(
        target_df=val1_raw,
        visits_df=visits,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_date=val1_origin,
    )
    baseline_preds_val1 = evaluate_baselines(val1_feat, "Val Window 1: 2023-11-15 to 2024-01-06")

    # Build multi-origin training dataset strictly prior to Val 1 (<= 2023-11-14)
    print("\nBuilding multi-origin training dataset strictly <= 2023-11-14...")
    train_val1 = build_multi_origin_training_set(
        visits_df=visits,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        max_train_date=val1_origin,
        horizon_days=53,
        n_origins=5,
        stride_days=18,
    )
    print(f"Multi-origin training set shape (<= {val1_origin}): {train_val1.shape}")

    # Encode categoricals strictly from train_val1
    train_val1_enc, [val1_feat_enc], feature_cols = encode_categoricals(train_val1, [val1_feat])

    # Compare Recursive vs Direct Origin-Anchored Forecasting on Val 1
    rec_rmse, dir_rmse = evaluate_recursive_vs_direct_comparison(
        train_val1_enc, val1_feat_enc, feature_cols
    )

    # Train and evaluate all candidate models on Val 1
    val_preds, trained_models, val_scores = train_and_evaluate_models(
        train_val1_enc, val1_feat_enc, feature_cols
    )

    # Optimize ensemble weights on Val 1
    weights_dict, ens_val_pred, ens_val_rmse = optimize_ensemble_weights(
        val_preds, baseline_preds_val1, val1_feat_enc["audience_count"].values
    )

    best_single_name = min(val_scores, key=val_scores.get)
    best_single_rmse = val_scores[best_single_name]
    ensemble_improved = ens_val_rmse < best_single_rmse

    # 5. Build Full Multi-Origin Training Set up to 2024-01-06 & Test Feature Matrix (2024-01-07 to 2024-02-28)
    test_origin = "2024-01-06"
    print(f"\nBuilding full multi-origin training set (<= {test_origin}) and test features...")
    full_train_df = build_multi_origin_training_set(
        visits_df=visits,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        max_train_date=test_origin,
        horizon_days=53,
        n_origins=6,
        stride_days=21,
    )
    test_feat_df = build_features_from_origin(
        target_df=test_df,
        visits_df=visits,
        theaters_master=theaters_master,
        bn_book=bn_book,
        cp_book=cp_book,
        origin_date=test_origin,
    )
    full_train_enc, [test_feat_enc], feature_cols_full = encode_categoricals(
        full_train_df, [test_feat_df]
    )

    # Retrain selected strategy and generate 53-day test predictions
    if not ensemble_improved:
        weights_dict = {best_single_name: 1.0}

    test_predictions = retrain_and_forecast_test(
        full_train_df=full_train_enc,
        test_feat_df=test_feat_enc,
        feature_cols=feature_cols_full,
        trained_models=trained_models,
        weights_dict=weights_dict,
    )

    # 6. Verify and save submission.csv
    sub = verify_and_save_submission(test_df, sample_sub, test_predictions, output_path)

    # 7. Print Final Executive Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print("FINAL COMPETITION SUMMARY REPORT")
    print("=" * 80)
    print(f"Raw Training Visits Rows     : {len(raw_datasets['booknow_visits'])} "
          f"({len(visits)} deduplicated (theatre, date) rows)")
    print(f"Multi-Origin Train Rows      : {len(full_train_enc)}")
    print(f"Test Set Rows                : {len(test_df)}")
    print(f"Unique Theatres              : Train={len(eda_info['train_theaters'])}, "
          f"Test={len(eda_info['test_theaters'])}, UnseenInTest={len(eda_info['unseen_theaters'])}")
    print(f"Training Date Range          : {visits['show_date'].min()} to {visits['show_date'].max()}")
    print(f"Test Date Range              : {test_df['show_date'].min()} to {test_df['show_date'].max()} (53 days)")
    print(f"Baseline 1 (Theatre Avg) RMSE: {compute_rmse(val1_feat['audience_count'].values, baseline_preds_val1['Baseline 1: Theatre Historical Average (EB)']):.4f}")
    print(f"Baseline 3 (Weekday Avg) RMSE: {compute_rmse(val1_feat['audience_count'].values, baseline_preds_val1['Baseline 3: Same-Weekday Historical Average (EB)']):.4f}")
    print(f"Baseline 4 (Composite)   RMSE: {compute_rmse(val1_feat['audience_count'].values, baseline_preds_val1['Baseline 4: Composite Weekday + EWMA Prior']):.4f}")
    print(f"Recursive vs Direct (Val 1)  : Recursive={rec_rmse:.4f} vs Direct={dir_rmse:.4f}")
    for m_name, m_rmse in sorted(val_scores.items(), key=lambda x: x[1]):
        print(f"Candidate {m_name:<35}: RMSE = {m_rmse:.4f}")
    print(f"Best Single Model            : {best_single_name} (RMSE = {best_single_rmse:.4f})")
    print(f"Ensemble Validation RMSE     : {ens_val_rmse:.4f} (Improved over single best: {ensemble_improved})")
    print(f"Selected Strategy Weights    : {weights_dict}")
    print(f"Submission File Path         : {output_path.resolve()}")
    print(f"Submission Shape & Checks    : {sub.shape} | ALL CHECKS PASSED")
    print(f"Total Runtime                : {elapsed:.1f} seconds")
    print("=" * 80)


if __name__ == "__main__":
    main()
