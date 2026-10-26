#!/usr/bin/env python3
import os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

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


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def load_data(data_dir: Path):
    visits = pd.read_csv(data_dir / "booknow_visits.csv")
    visits = visits.groupby(["book_theater_id", "show_date"], as_index=False)["audience_count"].mean()
    visits["dt"] = pd.to_datetime(visits["show_date"])
    visits["aligned_dow"] = ((visits["dt"].dt.dayofweek - (visits["show_date"] < "2023-03-01").astype(int)) % 7).astype(np.int32)

    test = pd.read_csv(data_dir / "test.csv")
    test["dt"] = pd.to_datetime(test["show_date"])
    sub = pd.read_csv(data_dir / "sample_submission.csv")
    rel = pd.read_csv(data_dir / "movie_theater_id_relation.csv").drop_duplicates()

    sched = pd.concat([visits[["book_theater_id", "show_date"]], test[["book_theater_id", "show_date"]]], ignore_index=True).drop_duplicates()
    sched["dt"] = pd.to_datetime(sched["show_date"])
    sched = sched.sort_values(["book_theater_id", "dt"]).reset_index(drop=True)
    sched["aligned_dow"] = ((sched["dt"].dt.dayofweek - (sched["show_date"] < "2023-03-01").astype(int)) % 7).astype(np.int32)
    sched["gap_prev"] = sched.groupby("book_theater_id")["dt"].diff().dt.days.fillna(1.0).clip(1.0, 30.0)
    sched["gap_next"] = (-sched.groupby("book_theater_id")["dt"].diff(-1).dt.days).fillna(1.0).clip(1.0, 30.0)
    sched["closed_prev"] = (sched["gap_prev"] > 1.0).astype(np.float32)
    sched["closed_next"] = (sched["gap_next"] > 1.0).astype(np.float32)

    d_open = sched.groupby(["show_date", "aligned_dow"], as_index=False)["book_theater_id"].count().rename(columns={"book_theater_id": "n_open"})
    post_med = d_open[d_open["show_date"] >= "2023-07-01"].groupby("aligned_dow")["n_open"].median().to_dict()
    pre_med = d_open[d_open["show_date"] < "2023-07-01"].groupby("aligned_dow")["n_open"].median().to_dict()
    exp_open = np.where(d_open["show_date"] >= "2023-07-01", d_open["aligned_dow"].map(post_med), d_open["aligned_dow"].map(pre_med))
    d_open["open_ratio"] = (d_open["n_open"] / np.maximum(exp_open, 1.0)).astype(np.float32)
    d_open = d_open.sort_values("show_date").reset_index(drop=True)
    d_open["next_open_ratio"] = d_open["open_ratio"].shift(-1).fillna(1.0).astype(np.float32)
    d_open["prev_open_ratio"] = d_open["open_ratio"].shift(1).fillna(1.0).astype(np.float32)
    d_open["is_hol_mon"] = ((d_open["aligned_dow"] == 1) & (d_open["open_ratio"] < 0.895)).astype(np.float32)
    d_open["is_hol_eve"] = ((d_open["aligned_dow"] == 0) & (d_open["next_open_ratio"] < 0.895)).astype(np.float32)
    sched = sched.merge(d_open.drop(columns=["aligned_dow"]), on="show_date", how="left").drop(columns=["dt", "aligned_dow"])

    bn_th = pd.read_csv(data_dir / "booknow_theaters.csv").dropna(subset=["book_theater_id"]).drop_duplicates("book_theater_id")
    cp_th = rel.merge(pd.read_csv(data_dir / "cinePOS_theaters.csv").drop_duplicates("cine_theater_id"), on="cine_theater_id", how="left")
    all_ids = sorted(list(set(visits["book_theater_id"]) | set(test["book_theater_id"]) | set(bn_th["book_theater_id"]) | set(rel["book_theater_id"])))
    meta = pd.DataFrame({"book_theater_id": all_ids})
    meta = meta.merge(bn_th.rename(columns={"theater_type": "bn_type", "theater_area": "bn_area"}), on="book_theater_id", how="left")
    meta = meta.merge(cp_th[["book_theater_id", "theater_type", "theater_area"]].rename(columns={"theater_type": "cp_type", "theater_area": "cp_area"}), on="book_theater_id", how="left")
    for c in ["bn_type", "bn_area", "cp_type", "cp_area"]:
        meta[c] = meta[c].fillna("Unknown")
        u = {v: i for i, v in enumerate(sorted(meta[c].unique()))}
        meta[f"{c}_code"] = meta[c].map(u).astype(np.int32)
    meta["latitude"] = meta["latitude"].fillna(meta["latitude"].median())
    meta["longitude"] = meta["longitude"].fillna(meta["longitude"].median())

    bn_b = pd.read_csv(data_dir / "booknow_booking.csv").drop_duplicates()
    bn_b["show_date"] = bn_b["show_datetime"].str.slice(0, 10)
    bn_b["book_date"] = bn_b["booking_datetime"].str.slice(0, 10)
    cp_b = pd.read_csv(data_dir / "cinePOS_booking.csv").drop_duplicates().merge(rel, on="cine_theater_id", how="inner")
    cp_b["show_date"] = cp_b["show_datetime"].str.slice(0, 10)
    cp_b["book_date"] = cp_b["booking_datetime"].str.slice(0, 10)
    return visits, test, sub, sched, meta, bn_b, cp_b


def clean_history_at_origin(visits_df: pd.DataFrame, origin_date: str):
    """
    1. Per-theatre q955 outlier winsorization.
    2. Ratio-of-sums daily platform calendar deseasonalization (c_t).
    3. Asymmetric Theatre-Specific December Holiday Shrinkage:
       Eliminates temporary Dec 08 - Jan 03 party surges (w_up = 0.10) while preserving
       genuine December attendance declines (w_down = 0.50).
    """
    orig_dt = pd.to_datetime(origin_date)
    hist = visits_df[(visits_df["show_date"] >= "2023-03-01") & (visits_df["show_date"] <= origin_date)].copy().reset_index(drop=True)
    hist["db"] = (orig_dt - hist["dt"]).dt.days

    is_dec_hol = ((hist["show_date"] >= "2023-12-08") & (hist["show_date"] <= "2024-01-03")).values
    base_pool = hist[~is_dec_hol] if (~is_dec_hol).sum() > 5000 else hist

    caps = base_pool.groupby("book_theater_id")["audience_count"].quantile(0.955).rename("cap")
    hist = hist.merge(caps, on="book_theater_id", how="left")
    hist["cap"] = hist["cap"].fillna(base_pool["audience_count"].quantile(0.955))
    is_dec_hol = ((hist["show_date"] >= "2023-12-08") & (hist["show_date"] <= "2024-01-03")).values
    hist["y_win"] = np.minimum(hist["audience_count"], np.where(is_dec_hol, hist["cap"] * 1.25, hist["cap"]))

    ref_pool = hist[(hist["show_date"] >= "2023-07-01") & (~is_dec_hol)]
    if len(ref_pool) < 5000:
        ref_pool = hist[~is_dec_hol]

    g_mean = float(ref_pool["y_win"].mean())
    dow_df = ref_pool.groupby("aligned_dow")["y_win"].agg(dow_g_mean="mean", dow_g_med="median").reset_index()
    dow_df["dow_g_mult"] = dow_df["dow_g_mean"] / g_mean
    g_dow = dow_df.set_index("aligned_dow")["dow_g_mult"].to_dict()

    th_ref_dow = ref_pool.groupby(["book_theater_id", "aligned_dow"])["y_win"].mean().rename("th_ref_dow_m").reset_index()
    th_ref_all = ref_pool.groupby("book_theater_id")["y_win"].mean().rename("th_ref_m").reset_index()
    hist = hist.merge(th_ref_all, on="book_theater_id", how="left").merge(th_ref_dow, on=["book_theater_id", "aligned_dow"], how="left")
    hist["th_ref_m"] = hist["th_ref_m"].fillna(g_mean)
    hist["th_ref_dow_m"] = hist["th_ref_dow_m"].fillna(hist["th_ref_m"] * hist["aligned_dow"].map(g_dow))

    # Ratio of sums (unbiased by small-theatre ratio skewness!)
    d_sum = hist.groupby("show_date", as_index=False).agg(sum_y=("y_win", "sum"), sum_ref=("th_ref_dow_m", "sum"))
    d_sum["raw_c"] = d_sum["sum_y"] / np.maximum(d_sum["sum_ref"], 1.0)
    is_m_hol = (
        ((d_sum["show_date"] >= "2023-12-08") & (d_sum["show_date"] <= "2024-01-03"))
        | ((d_sum["show_date"] >= "2023-04-28") & (d_sum["show_date"] <= "2023-05-06"))
        | ((d_sum["show_date"] >= "2023-08-11") & (d_sum["show_date"] <= "2023-08-16"))
    )
    d_sum["c_t"] = np.where(is_m_hol, np.clip(d_sum["raw_c"], 0.78, 1.55), np.clip(1.0 + 0.30 * (d_sum["raw_c"] - 1.0), 0.88, 1.14))
    hist = hist.merge(d_sum[["show_date", "c_t"]], on="show_date", how="left")
    hist["y_deseas"] = np.clip(hist["y_win"] / hist["c_t"], 2.0, hist["cap"])

    # Asymmetric Theatre-Specific Holiday Shrinkage on 2023-12-08 .. 2024-01-03
    if origin_date >= "2023-12-10":
        pre_dec = hist[(hist["show_date"] >= "2023-10-01") & (hist["show_date"] <= "2023-12-07")].copy()
        dec_sub = hist[(hist["show_date"] >= "2023-12-08") & (hist["show_date"] <= "2024-01-03")].copy()
        if len(pre_dec) > 0 and len(dec_sub) > 0:
            pre_m = (pre_dec["y_deseas"] / pre_dec["aligned_dow"].map(g_dow)).groupby(pre_dec["book_theater_id"]).mean().rename("pre_m")
            dec_m = (dec_sub["y_deseas"] / dec_sub["aligned_dow"].map(g_dow)).groupby(dec_sub["book_theater_id"]).mean().rename("dec_m")
            sh = pd.concat([pre_m, dec_m], axis=1).dropna()
            # Upward December party surges shrink 90% back to Oct-Nov; downward declines keep 50%
            target_m = np.where(sh["dec_m"] >= sh["pre_m"], 0.90 * sh["pre_m"] + 0.10 * sh["dec_m"], 0.50 * sh["pre_m"] + 0.50 * sh["dec_m"])
            sh["dec_scale"] = np.clip(target_m / np.maximum(sh["dec_m"], 2.0), 0.45, 1.15)
            hist = hist.merge(sh[["dec_scale"]], left_on="book_theater_id", right_index=True, how="left")
            hist["dec_scale"] = hist["dec_scale"].fillna(1.0)
            is_dec_row = (hist["show_date"] >= "2023-12-08") & (hist["show_date"] <= "2024-01-03")
            hist["y_clean"] = np.where(is_dec_row, np.clip(hist["y_deseas"] * hist["dec_scale"], 2.0, hist["cap"]), hist["y_deseas"])
            hist["y_raw_deseas"] = np.where(is_dec_row, (hist["audience_count"] / hist["c_t"]) * hist["dec_scale"], hist["audience_count"] / hist["c_t"])
        else:
            hist["y_clean"] = hist["y_deseas"]
            hist["y_raw_deseas"] = hist["audience_count"] / hist["c_t"]
    else:
        hist["y_clean"] = hist["y_deseas"]
        hist["y_raw_deseas"] = hist["audience_count"] / hist["c_t"]

    hist["y_pow"] = np.power(hist["y_clean"], 0.55)
    hist["log_y"] = np.log1p(hist["y_clean"])
    return hist, g_mean, dow_df, g_dow


def build_features(target_df, visits_df, sched_df, meta_df, bn_b, cp_b, origin_date: str):
    orig_dt = pd.to_datetime(origin_date)
    hist, g_mean, dow_df, g_dow = clean_history_at_origin(visits_df, origin_date)
    g_med = float(hist["y_clean"].median())
    g_std = float(hist["y_clean"].std())
    g_pow = float(hist["y_pow"].mean())

    # 1. Direct Time-Decayed Theatre x Weekday Profiles (hl=50d and hl=95d + Power-Mean p=0.55)
    for hl in [50.0, 95.0]:
        w = np.exp(-np.log(2.0) * hist["db"].values / hl)
        hist[f"w{int(hl)}"] = w
        hist[f"wy{int(hl)}"] = w * (0.82 * hist["y_clean"] + 0.18 * hist["y_raw_deseas"])
        hist[f"wc{int(hl)}"] = w * hist["y_clean"]
        hist[f"wp{int(hl)}"] = w * hist["y_pow"]

    th_w = hist.groupby("book_theater_id", as_index=False).agg(
        th_cnt=("y_clean", "count"), th_mean=("y_clean", "mean"), th_med=("y_clean", "median"),
        th_std=("y_clean", "std"), th_q25=("y_clean", lambda s: float(np.percentile(s, 25))),
        th_q75=("y_clean", lambda s: float(np.percentile(s, 75))), th_last_db=("db", "min"),
        th_log_mean=("log_y", "mean"), th_log_std=("log_y", "std"),
        swy50=("wy50", "sum"), sw50=("w50", "sum"), swp50=("wp50", "sum"),
        swy95=("wy95", "sum"), sw95=("w95", "sum"), swc95=("wc95", "sum"),
    )
    th_w["th_std"] = th_w["th_std"].fillna(g_std)
    th_w["th_log_std"] = th_w["th_log_std"].fillna(0.40)
    th_w["th_iqr"] = th_w["th_q75"] - th_w["th_q25"]
    th_w["th_eb_mean"] = (th_w["th_cnt"] * th_w["th_mean"] + 8.0 * g_mean) / (th_w["th_cnt"] + 8.0)
    th_w["th_eb_med"] = (th_w["th_cnt"] * th_w["th_med"] + 8.0 * g_med) / (th_w["th_cnt"] + 8.0)
    th_w["th_m50"] = (th_w["swy50"] + 6.0 * g_mean) / (th_w["sw50"] + 6.0)
    th_w["th_m95"] = (th_w["swy95"] + 6.0 * g_mean) / (th_w["sw95"] + 6.0)
    th_w["th_p50"] = (th_w["swp50"] + 6.0 * g_pow) / (th_w["sw50"] + 6.0)

    td = hist.groupby(["book_theater_id", "aligned_dow"], as_index=False).agg(
        th_dow_cnt=("y_clean", "count"), th_dow_med=("y_clean", "median"), th_dow_std=("y_clean", "std"),
        th_dow_log_m=("log_y", "mean"), th_dow_log_s=("log_y", "std"),
        d_swy50=("wy50", "sum"), d_sw50=("w50", "sum"), d_swp50=("wp50", "sum"),
        d_swy95=("wy95", "sum"), d_sw95=("w95", "sum"), d_swc95=("wc95", "sum"),
    )
    td = td.merge(th_w[["book_theater_id", "th_m50", "th_m95", "th_p50"]], on="book_theater_id", how="left")
    td["g_mult"] = td["aligned_dow"].map(g_dow)
    td["th_dow_eb50"] = (td["d_swy50"] + 2.5 * td["th_m50"] * td["g_mult"]) / (td["d_sw50"] + 2.5)
    td["th_dow_eb95"] = (td["d_swy95"] + 2.5 * td["th_m95"] * td["g_mult"]) / (td["d_sw95"] + 2.5)
    td["th_dow_clean_eb"] = (td["d_swc95"] + 2.5 * td["th_m95"] * td["g_mult"]) / (td["d_sw95"] + 2.5)

    # Power-Mean (p=0.55) Theatre x Weekday Estimator + Least-Squares Jensen Calibration
    g_dow_p = (hist.groupby("aligned_dow")["y_pow"].mean() / g_pow).to_dict()
    td["p_est"] = (td["d_swp50"] + 2.5 * td["th_p50"] * td["aligned_dow"].map(g_dow_p)) / (td["d_sw50"] + 2.5)
    td["th_dow_pow_raw"] = np.power(np.maximum(td["p_est"], 0.0), 1.0 / 0.55)
    h_cal = hist[hist["db"] < 56].merge(td[["book_theater_id", "aligned_dow", "th_dow_pow_raw"]], on=["book_theater_id", "aligned_dow"], how="inner")
    pow_mult = float(np.clip(np.sum(h_cal["y_clean"] * h_cal["th_dow_pow_raw"]) / max(np.sum(h_cal["th_dow_pow_raw"] ** 2), 1e-6), 1.01, 1.08))
    td["th_dow_pow_eb"] = td["th_dow_pow_raw"] * pow_mult

    td["th_dow_log_s"] = td["th_dow_log_s"].fillna(0.38)
    smear_raw = np.expm1(td["th_dow_log_m"] + 0.5 * (td["th_dow_log_s"] ** 2))
    td["th_dow_smear_eb"] = (td["th_dow_cnt"] * smear_raw + 3.5 * td["th_m95"] * td["g_mult"]) / (td["th_dow_cnt"] + 3.5)
    td["s_i_dow"] = np.clip(td["th_dow_eb95"] / np.maximum(td["th_m95"], 1.0), 0.35, 2.50)

    # 2. Weekday-Normalized Base Series (`y_base`) for Rolling & EWMA Windows
    hist = hist.merge(td[["book_theater_id", "aligned_dow", "s_i_dow"]], on=["book_theater_id", "aligned_dow"], how="left")
    hist["s_i_dow"] = hist["s_i_dow"].fillna(hist["aligned_dow"].map(g_dow)).clip(0.35, 2.50)
    hist["y_base"] = hist["y_clean"] / hist["s_i_dow"]

    for hl in [21.0, 42.0, 84.0]:
        w = np.exp(-np.log(2.0) * hist["db"].values / hl)
        ew = hist.assign(w=w, wy=w * hist["y_base"]).groupby("book_theater_id", as_index=False).agg(swy=("wy", "sum"), sw=("w", "sum"))
        ew[f"ewma_{int(hl)}d"] = (ew["swy"] + 3.0 * g_mean) / (ew["sw"] + 3.0)
        th_w = th_w.merge(ew[["book_theater_id", f"ewma_{int(hl)}d"]], on="book_theater_id", how="left")

    for win in [14, 28, 56, 84]:
        sub_w = hist[hist["db"] < win].groupby("book_theater_id", as_index=False).agg(
            **{f"rm_{win}d": ("y_base", "mean"), f"rc_{win}d": ("y_base", "count"), f"rmed_{win}d": ("y_base", "median")}
        )
        th_w = th_w.merge(sub_w, on="book_theater_id", how="left")
        rc = th_w[f"rc_{win}d"].fillna(0.0)
        pw = 5.0 if win <= 28 else 2.5
        th_w[f"rm_{win}d"] = (rc * th_w[f"rm_{win}d"].fillna(0.0) + pw * th_w["ewma_84d"]) / (rc + pw)
        th_w[f"rmed_{win}d"] = th_w[f"rmed_{win}d"].combine_first(th_w["th_eb_med"])
        th_w[f"rc_{win}d"] = rc

    th_w["trend_21_84"] = np.clip(th_w["ewma_21d"] / np.maximum(th_w["ewma_84d"], 1.0), 0.75, 1.30)
    th_w["trend_28_95"] = np.clip(th_w["rm_28d"] / np.maximum(th_w["th_m95"], 1.0), 0.75, 1.30)

    # Recent 63d direct weekday average
    td63 = hist[hist["db"] < 63].groupby(["book_theater_id", "aligned_dow"], as_index=False).agg(
        td63_m=("y_clean", "mean"), td63_c=("y_clean", "count")
    )

    # 3. Bookings profile (BookNow + CinePOS)
    bn_sub = bn_b[(bn_b["book_date"] <= origin_date) & (bn_b["show_date"] <= origin_date)]
    if len(bn_sub) > 0:
        bn_d = bn_sub.groupby(["book_theater_id", "show_date"], as_index=False).agg(t_sum=("tickets_booked", "sum"), t_cnt=("tickets_booked", "count"))
        bn_prof = bn_d.groupby("book_theater_id", as_index=False).agg(bn_days=("t_sum", "count"), bn_mean=("t_sum", "mean"), bn_sum=("t_sum", "sum"), bn_tx=("t_cnt", "mean"))
        j = bn_prof.merge(th_w[["book_theater_id", "th_eb_mean", "th_cnt"]], on="book_theater_id")
        j = j[(j["bn_days"] >= 5) & (j["th_cnt"] >= 10)]
        if len(j) >= 10:
            beta = float(np.clip(np.cov(j["bn_mean"], j["th_eb_mean"])[0, 1] / max(np.var(j["bn_mean"]), 1e-6), 0.3, 2.2))
            alpha = float(j["th_eb_mean"].mean() - beta * j["bn_mean"].mean())
            bn_prof["bn_imp"] = np.where(bn_prof["bn_days"] >= 3, np.clip(alpha + beta * bn_prof["bn_mean"], 12.0, 140.0), np.nan)
        else:
            bn_prof["bn_imp"] = np.nan
    else:
        bn_prof = pd.DataFrame(columns=["book_theater_id", "bn_days", "bn_mean", "bn_sum", "bn_tx", "bn_imp"])

    cp_sub = cp_b[(cp_b["book_date"] <= origin_date) & (cp_b["show_date"] <= origin_date)]
    if len(cp_sub) > 0:
        cp_d = cp_sub.groupby(["book_theater_id", "show_date"], as_index=False)["tickets_sold"].sum()
        cp_prof = cp_d.groupby("book_theater_id", as_index=False).agg(cp_days=("tickets_sold", "count"), cp_mean=("tickets_sold", "mean"))
    else:
        cp_prof = pd.DataFrame(columns=["book_theater_id", "cp_days", "cp_mean"])

    # 4. Assemble Target Feature Matrix
    df = target_df.copy()
    dt = pd.to_datetime(df["show_date"])
    df["dow"] = dt.dt.dayofweek.astype(np.int32)
    df["aligned_dow"] = ((df["dow"] - (df["show_date"] < "2023-03-01").astype(int)) % 7).astype(np.int32)
    df["dom"] = dt.dt.day.astype(np.int32)
    df["doy"] = dt.dt.dayofyear.astype(np.int32)
    df["horizon"] = (dt - orig_dt).dt.days.astype(np.int32)
    df["dow_sin"] = np.sin(2 * np.pi * df["aligned_dow"] / 7.0).astype(np.float32)
    df["dow_cos"] = np.cos(2 * np.pi * df["aligned_dow"] / 7.0).astype(np.float32)
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25).astype(np.float32)

    df = df.merge(sched_df, on=["book_theater_id", "show_date"], how="left")
    df = df.merge(meta_df, on="book_theater_id", how="left")
    df = df.merge(dow_df, on="aligned_dow", how="left")
    df = df.merge(th_w, on="book_theater_id", how="left")
    df = df.merge(
        td[["book_theater_id", "aligned_dow", "th_dow_cnt", "th_dow_eb50", "th_dow_eb95", "th_dow_clean_eb", "th_dow_pow_eb", "th_dow_smear_eb", "th_dow_med", "th_dow_std", "s_i_dow"]],
        on=["book_theater_id", "aligned_dow"], how="left"
    )
    df = df.merge(td63, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(bn_prof, on="book_theater_id", how="left").merge(cp_prof, on="book_theater_id", how="left")

    area_p = df.groupby("bn_area")["th_eb_mean"].transform("mean").fillna(g_mean)
    type_p = df.groupby("bn_type")["th_eb_mean"].transform("mean").fillna(g_mean)
    cs_base = df["bn_imp"].combine_first(0.6 * area_p + 0.4 * type_p).fillna(g_mean)

    for c in ["th_eb_mean", "th_mean", "th_m50", "th_m95", "ewma_21d", "ewma_42d", "ewma_84d", "rm_14d", "rm_28d", "rm_56d", "rm_84d"]:
        df[c] = df[c].combine_first(cs_base)
    for c in ["th_eb_med", "th_med", "rmed_14d", "rmed_28d", "rmed_56d", "rmed_84d"]:
        df[c] = df[c].combine_first(cs_base * (g_med / g_mean))
    df["th_cnt"] = df["th_cnt"].fillna(0.0)
    df["th_std"] = df["th_std"].fillna(g_std)
    df["th_iqr"] = df["th_iqr"].fillna(g_std * 1.1)
    df["th_last_db"] = df["th_last_db"].fillna(999.0)
    df["trend_21_84"] = df["trend_21_84"].fillna(1.0)
    df["trend_28_95"] = df["trend_28_95"].fillna(1.0)

    df["s_i_dow"] = df["s_i_dow"].combine_first(df["dow_g_mult"]).clip(0.35, 2.50)
    dow_prior = df["th_eb_mean"] * df["dow_g_mult"]
    for c in ["th_dow_eb50", "th_dow_eb95", "th_dow_clean_eb", "th_dow_pow_eb", "th_dow_smear_eb"]:
        df[c] = df[c].combine_first(dow_prior)
    df["th_dow_med"] = df["th_dow_med"].combine_first(df["th_eb_med"] * df["dow_g_mult"])
    df["th_dow_std"] = df["th_dow_std"].fillna(df["th_std"])
    df["th_dow_cnt"] = df["th_dow_cnt"].fillna(0.0)

    df["td63_c"] = df["td63_c"].fillna(0.0)
    df["th_dow_eb63"] = (df["td63_c"] * df["td63_m"].fillna(0.0) + 3.0 * df["th_dow_eb95"]) / (df["td63_c"] + 3.0)

    df["ewma21_x_dow"] = df["ewma_21d"] * df["s_i_dow"]
    df["ewma42_x_dow"] = df["ewma_42d"] * df["s_i_dow"]
    df["ewma84_x_dow"] = df["ewma_84d"] * df["s_i_dow"]

    # Holiday Sunday/Saturday lookup
    sun_map = td[td["aligned_dow"] == 0].set_index("book_theater_id")["th_dow_eb95"].to_dict()
    sat_map = td[td["aligned_dow"] == 6].set_index("book_theater_id")["th_dow_eb95"].to_dict()
    df["th_sun_eb"] = df["book_theater_id"].map(sun_map).fillna(dow_prior)
    df["th_sat_eb"] = df["book_theater_id"].map(sat_map).fillna(dow_prior)

    # Multi-estimator Composite Prior (Direct Weekday EB + Power-Mean + Multiplicative EWMA + Smearing)
    h_w = np.exp(-df["horizon"].values / 30.0)
    short_p = 0.30 * df["th_dow_eb50"] + 0.25 * df["th_dow_pow_eb"] + 0.25 * df["ewma21_x_dow"] + 0.20 * df["th_dow_eb63"]
    long_p = 0.35 * df["th_dow_eb95"] + 0.25 * df["th_dow_pow_eb"] + 0.20 * df["ewma42_x_dow"] + 0.20 * df["th_dow_smear_eb"]
    base_prior = h_w * short_p + (1.0 - h_w) * long_p

    df["is_hol_mon"] = df["is_hol_mon"].fillna(0.0)
    df["is_hol_eve"] = df["is_hol_eve"].fillna(0.0)
    df["composite_prior"] = np.where(
        df["is_hol_mon"] > 0.5, np.maximum(base_prior, 0.55 * base_prior + 0.45 * df["th_sun_eb"]),
        np.where(df["is_hol_eve"] > 0.5, np.maximum(base_prior, 0.70 * base_prior + 0.30 * df["th_sat_eb"]), base_prior)
    )

    for col in ["bn_days", "bn_mean", "bn_sum", "bn_tx", "cp_days", "cp_mean", "closed_prev", "closed_next", "gap_prev", "gap_next", "n_open", "open_ratio", "next_open_ratio", "prev_open_ratio"]:
        df[col] = df[col].fillna(0.0 if ("bn_" in col or "cp_" in col or "closed" in col) else 1.0)
    return df


FEATURES = [
    "dow", "aligned_dow", "dom", "doy", "horizon", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "gap_prev", "gap_next", "closed_prev", "closed_next", "n_open", "open_ratio", "next_open_ratio", "prev_open_ratio",
    "is_hol_mon", "is_hol_eve", "bn_type_code", "bn_area_code", "cp_type_code", "cp_area_code", "latitude", "longitude",
    "th_cnt", "th_eb_mean", "th_eb_med", "th_m50", "th_m95", "th_std", "th_iqr", "th_last_db",
    "ewma_21d", "ewma_42d", "ewma_84d", "rm_14d", "rm_28d", "rm_56d", "rm_84d",
    "rmed_14d", "rmed_28d", "rmed_56d", "rmed_84d", "rc_14d", "rc_28d", "rc_56d", "rc_84d",
    "trend_21_84", "trend_28_95", "dow_g_mean", "dow_g_med", "dow_g_mult", "s_i_dow", "th_dow_cnt", "td63_c",
    "th_dow_eb50", "th_dow_eb95", "th_dow_clean_eb", "th_dow_pow_eb", "th_dow_smear_eb", "th_dow_med", "th_dow_std",
    "th_dow_eb63", "ewma21_x_dow", "ewma42_x_dow", "ewma84_x_dow", "th_sun_eb", "th_sat_eb", "composite_prior",
    "bn_days", "bn_mean", "bn_sum", "bn_tx", "cp_days", "cp_mean",
]


def build_train_blocks(visits, sched, meta, bn_b, cp_b, origins, max_date):
    sub_v = visits[visits["show_date"] <= max_date].copy()
    clean_v, _, _, _ = clean_history_at_origin(sub_v, max_date)
    clean_map = clean_v.set_index(["book_theater_id", "show_date"])["y_clean"].to_dict()

    blocks = []
    for idx, orig in enumerate(origins):
        end_str = min(pd.to_datetime(orig) + pd.Timedelta(days=53), pd.to_datetime(max_date)).strftime("%Y-%m-%d")
        t_blk = visits[(visits["show_date"] > orig) & (visits["show_date"] <= end_str)].copy()
        if len(t_blk) == 0:
            continue
        is_dec_hol = (t_blk["show_date"] >= "2023-12-08") & (t_blk["show_date"] <= "2024-01-03")
        deseas_y = [clean_map.get((t, d), float(y)) for t, d, y in zip(t_blk["book_theater_id"], t_blk["show_date"], t_blk["audience_count"])]
        t_blk["train_target"] = np.where(is_dec_hol, deseas_y, t_blk["audience_count"].values)
        fb = build_features(t_blk, visits, sched, meta, bn_b, cp_b, orig)
        fb["sw"] = float(0.70 + 0.60 * (idx / max(len(origins) - 1, 1)))
        blocks.append(fb)
    return pd.concat(blocks, ignore_index=True)


def fit_and_predict(train_df, eval_df):
    X_tr = np.nan_to_num(train_df[FEATURES].values.astype(np.float32), 0.0)
    y_tr = train_df["train_target"].values.astype(np.float32)
    w_tr = train_df["sw"].values.astype(np.float32)
    p_tr = train_df["composite_prior"].values.astype(np.float32)
    res_tr = np.clip(y_tr - p_tr, -50.0, 65.0)
    lr_tr = np.clip(np.log1p(np.maximum(y_tr, 1.0)) - np.log1p(np.maximum(p_tr, 1.0)), -0.80, 0.80)

    X_ev = np.nan_to_num(eval_df[FEATURES].values.astype(np.float32), 0.0)
    p_ev = eval_df["composite_prior"].values.astype(np.float32)
    lp_ev = np.log1p(np.maximum(p_ev, 1.0))

    preds = {
        "Anchor_Composite": np.clip(p_ev, 2.0, None),
        "Anchor_Pow55_DOW": np.clip(eval_df["th_dow_pow_eb"].values, 2.0, None),
        "Anchor_Direct50_DOW": np.clip(eval_df["th_dow_eb50"].values, 2.0, None),
        "Anchor_Direct95_DOW": np.clip(eval_df["th_dow_eb95"].values, 2.0, None),
        "Anchor_Clean_DOW": np.clip(eval_df["th_dow_clean_eb"].values, 2.0, None),
    }

    m_ridge = make_pipeline(StandardScaler(), Ridge(alpha=3500.0, random_state=SEED))
    m_ridge.fit(X_tr, res_tr)
    preds["Ridge_Res"] = np.clip(p_ev + m_ridge.predict(X_ev), 2.0, None)

    m_hgb_r = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.025, max_leaf_nodes=23, min_samples_leaf=95, l2_regularization=30.0, early_stopping=True, random_state=SEED + 1)
    m_hgb_r.fit(X_tr, res_tr, sample_weight=w_tr)
    preds["HGB_AddRes"] = np.clip(p_ev + m_hgb_r.predict(X_ev), 2.0, None)

    m_hgb_m = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.025, max_leaf_nodes=23, min_samples_leaf=95, l2_regularization=30.0, early_stopping=True, random_state=SEED + 2)
    m_hgb_m.fit(X_tr, lr_tr, sample_weight=w_tr)
    smear = float(np.clip(np.mean(np.exp(lr_tr - m_hgb_m.predict(X_tr))), 1.00, 1.06))
    preds["HGB_MulRes"] = np.clip(np.expm1(lp_ev + m_hgb_m.predict(X_ev)) * smear, 2.0, None)

    m_hgb_l1 = HistGradientBoostingRegressor(loss="absolute_error", max_iter=350, learning_rate=0.025, max_leaf_nodes=23, min_samples_leaf=95, l2_regularization=25.0, early_stopping=True, random_state=SEED + 3)
    m_hgb_l1.fit(X_tr, res_tr, sample_weight=w_tr)
    preds["HGB_L1Res"] = np.clip(p_ev + m_hgb_l1.predict(X_ev), 2.0, None)

    if HAS_LGB:
        m_lgb = lgb.LGBMRegressor(n_estimators=420, learning_rate=0.02, num_leaves=23, min_child_samples=95, reg_alpha=8.0, reg_lambda=30.0, colsample_bytree=0.7, subsample=0.8, subsample_freq=1, random_state=SEED + 4, n_jobs=-1, verbose=-1)
        m_lgb.fit(X_tr, res_tr, sample_weight=w_tr)
        preds["LGB_AddRes"] = np.clip(p_ev + m_lgb.predict(X_ev), 2.0, None)

    if HAS_CAT:
        m_cat = CatBoostRegressor(iterations=480, learning_rate=0.025, depth=5, l2_leaf_reg=20.0, random_seed=SEED + 5, verbose=False)
        m_cat.fit(X_tr, res_tr, verbose=False)
        preds["Cat_AddRes"] = np.clip(p_ev + m_cat.predict(X_ev), 2.0, None)

    if HAS_XGB:
        m_xgb = xgb.XGBRegressor(n_estimators=420, learning_rate=0.02, max_depth=5, min_child_weight=95, subsample=0.8, colsample_bytree=0.7, reg_alpha=8.0, reg_lambda=30.0, random_state=SEED + 6, n_jobs=-1)
        m_xgb.fit(X_tr, res_tr, sample_weight=w_tr, verbose=False)
        preds["XGB_AddRes"] = np.clip(p_ev + m_xgb.predict(X_ev), 2.0, None)

    return preds


def main():
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("KAGGLE_DATA_DIR", str(project_dir / "data"))).resolve()
    visits, test, sub, sched, meta, bn_b, cp_b = load_data(data_dir)

    val_df = build_features(visits[(visits["show_date"] >= "2023-09-23") & (visits["show_date"] <= "2023-11-14")], visits, sched, meta, bn_b, cp_b, "2023-09-22")
    tr_val = build_train_blocks(visits, sched, meta, bn_b, cp_b, ["2023-07-28", "2023-08-04", "2023-08-11", "2023-08-18", "2023-08-25"], "2023-09-22")
    val_preds = fit_and_predict(tr_val, val_df)

    y_va = val_df["audience_count"].values
    names = list(val_preds.keys())
    P = np.column_stack([val_preds[k] for k in names])
    for k in names:
        print(f"Val RMSE [{k:<20}]: {rmse(y_va, val_preds[k]):.4f}")

    res = minimize(
        lambda w: rmse(y_va, P @ (w / np.sum(w))) + 0.04 * float(np.sum((w / np.sum(w)) ** 2)),
        np.ones(len(names)) / len(names),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.maximum(res.x, 0.0)
    w_opt[w_opt < 0.015] = 0.0
    w_opt /= np.sum(w_opt)
    print(f"Ensemble Val RMSE         : {rmse(y_va, P @ w_opt):.4f}")
    for k, w in zip(names, w_opt):
        if w > 0:
            print(f"  Weight {w:.3f} -> {k}")

    full_origins = ["2023-08-08", "2023-08-24", "2023-09-09", "2023-09-25", "2023-10-11", "2023-10-27", "2023-11-14"]
    full_tr = build_train_blocks(visits, sched, meta, bn_b, cp_b, full_origins, "2024-01-06")
    test_feat = build_features(test, visits, sched, meta, bn_b, cp_b, "2024-01-06")
    test_preds_dict = fit_and_predict(full_tr, test_feat)

    P_test = np.column_stack([test_preds_dict[k] for k in names])
    final_pred = np.clip(P_test @ w_opt, 2.0, None)

    out = pd.DataFrame({"ID": test["ID"].values, "audience_count": final_pred})
    assert len(out) == len(sub) and not out["audience_count"].isna().any()
    output_path = project_dir / "results" / "submission_model5.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"Saved {output_path} | mean={out['audience_count'].mean():.3f}, std={out['audience_count'].std():.3f}")


if __name__ == "__main__":
    main()
