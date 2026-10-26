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


def load_and_clean(data_dir: Path):
    visits = pd.read_csv(data_dir / "booknow_visits.csv")
    visits = visits.groupby(["book_theater_id", "show_date"], as_index=False)["audience_count"].mean()
    visits["dt"] = pd.to_datetime(visits["show_date"])
    visits["aligned_dow"] = ((visits["dt"].dt.dayofweek - (visits["show_date"] < "2023-03-01").astype(int)) % 7).astype(np.int32)

    test = pd.read_csv(data_dir / "test.csv")
    test["dt"] = pd.to_datetime(test["show_date"])
    sub = pd.read_csv(data_dir / "sample_submission.csv")
    rel = pd.read_csv(data_dir / "movie_theater_id_relation.csv").drop_duplicates()

    # Schedule & holiday anomaly table across visits + test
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

    # Metadata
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

    # Bookings
    bn_b = pd.read_csv(data_dir / "booknow_booking.csv").drop_duplicates()
    bn_b["show_date"] = bn_b["show_datetime"].str.slice(0, 10)
    bn_b["book_date"] = bn_b["booking_datetime"].str.slice(0, 10)
    cp_b = pd.read_csv(data_dir / "cinePOS_booking.csv").drop_duplicates().merge(rel, on="cine_theater_id", how="inner")
    cp_b["show_date"] = cp_b["show_datetime"].str.slice(0, 10)
    cp_b["book_date"] = cp_b["booking_datetime"].str.slice(0, 10)

    return visits, test, sub, sched, meta, bn_b, cp_b


def iterative_decompose(hist_df: pd.DataFrame, origin_date: str):
    """
    3-Step Iterative Multiplicative Decomposition (Alternating Least Squares):
    1. Deseasonalizes both the Dec 08 - Jan 03 holiday surge AND the Jan 04 - Jan 06
       post-New-Year reopening dip (where raw mean drops to 36.45) against non-holiday baselines.
    2. Decouples local 21-day theatre popularity drift (mu_local) from relative weekday
       shape (s_i_dow) so past popularity shifts never distort day-of-week multipliers.
    """
    orig_dt = pd.to_datetime(origin_date)
    hist = hist_df[(hist_df["show_date"] >= "2023-03-01") & (hist_df["show_date"] <= origin_date)].copy().reset_index(drop=True)
    hist["db"] = (orig_dt - hist["dt"]).dt.days

    # Anomaly windows: Dec 08 - Jan 06 (surge + Jan 4-6 reopening dip), Golden Week, Obon
    is_anom = (
        ((hist["show_date"] >= "2023-12-08") & (hist["show_date"] <= "2024-01-06"))
        | ((hist["show_date"] >= "2023-04-28") & (hist["show_date"] <= "2023-05-06"))
        | ((hist["show_date"] >= "2023-08-11") & (hist["show_date"] <= "2023-08-16"))
    ).values
    base_pool = hist[~is_anom] if (~is_anom).sum() > 5000 else hist

    caps = base_pool.groupby("book_theater_id")["audience_count"].quantile(0.95).rename("cap")
    hist = hist.merge(caps, on="book_theater_id", how="left")
    hist["cap"] = hist["cap"].fillna(base_pool["audience_count"].quantile(0.95))
    is_anom = (
        ((hist["show_date"] >= "2023-12-08") & (hist["show_date"] <= "2024-01-06"))
        | ((hist["show_date"] >= "2023-04-28") & (hist["show_date"] <= "2023-05-06"))
        | ((hist["show_date"] >= "2023-08-11") & (hist["show_date"] <= "2023-08-16"))
    ).values
    hist["y_cap"] = np.minimum(hist["audience_count"], np.where(is_anom, hist["cap"] * 1.25, hist["cap"]))

    g_mean = float(hist.loc[~is_anom, "y_cap"].mean())
    dow_df = hist.loc[~is_anom].groupby("aligned_dow")["y_cap"].agg(dow_g_mean="mean", dow_g_med="median").reset_index()
    dow_df["dow_g_mult"] = dow_df["dow_g_mean"] / g_mean
    g_dow = dow_df.set_index("aligned_dow")["dow_g_mult"].to_dict()

    # Non-anomaly reference per theatre for unbiased daily platform factor c_t
    th_ref = hist.loc[~is_anom].groupby("book_theater_id")["y_cap"].mean().rename("th_ref_m")
    hist = hist.merge(th_ref, on="book_theater_id", how="left")
    hist["th_ref_m"] = hist["th_ref_m"].fillna(g_mean)

    hist["c_t"] = 1.0
    hist["s_i_dow"] = hist["aligned_dow"].map(g_dow)
    hist["bi"] = (hist["db"] // 21).astype(int)

    for _ in range(3):
        # Step A: Daily platform calendar factor c_t referenced against non-holiday level
        hist["r_cal"] = hist["y_cap"] / np.maximum(hist["th_ref_m"] * hist["s_i_dow"], 2.0)
        d_cal = hist.groupby("show_date", as_index=False)["r_cal"].mean()
        d_anom = (
            ((d_cal["show_date"] >= "2023-12-08") & (d_cal["show_date"] <= "2024-01-06"))
            | ((d_cal["show_date"] >= "2023-04-28") & (d_cal["show_date"] <= "2023-05-06"))
            | ((d_cal["show_date"] >= "2023-08-11") & (d_cal["show_date"] <= "2023-08-16"))
        )
        d_cal["c_t"] = np.where(d_anom, np.clip(d_cal["r_cal"], 0.72, 1.55), np.clip(1.0 + 0.40 * (d_cal["r_cal"] - 1.0), 0.86, 1.16))
        hist = hist.drop(columns=["c_t"]).merge(d_cal[["show_date", "c_t"]], on="show_date", how="left")

        # Step B: Local 21-day block theatre level mu_local on deseasonalized & weekday-adjusted series
        hist["z"] = hist["y_cap"] / (hist["c_t"] * hist["s_i_dow"])
        th_z = hist.groupby("book_theater_id")["z"].transform("mean")
        bm = hist.groupby(["book_theater_id", "bi"])["z"].transform("mean")
        bc = hist.groupby(["book_theater_id", "bi"])["z"].transform("count")
        hist["mu_local"] = (bc * bm + 3.5 * th_z) / (bc + 3.5)

        # Step C: De-trended relative weekday shape s_i_dow (half-life = 110d)
        hist["r_dow"] = hist["y_cap"] / np.maximum(hist["mu_local"] * hist["c_t"], 2.0)
        hist["w_s"] = np.exp(-np.log(2.0) * hist["db"].values / 110.0)
        hist["wr_s"] = hist["w_s"] * hist["r_dow"]
        dow_agg = hist.groupby(["book_theater_id", "aligned_dow"], as_index=False).agg(
            swr=("wr_s", "sum"), sw=("w_s", "sum"), th_dow_cnt=("y_cap", "count")
        )
        dow_agg["g_mult"] = dow_agg["aligned_dow"].map(g_dow)
        dow_agg["s_raw"] = (dow_agg["swr"] + 4.0 * dow_agg["g_mult"]) / (dow_agg["sw"] + 4.0)
        norm_f = dow_agg.groupby("book_theater_id")["s_raw"].transform("mean") / dow_agg.groupby("book_theater_id")["g_mult"].transform("mean")
        dow_agg["s_i_dow"] = np.clip(dow_agg["s_raw"] / np.maximum(norm_f, 0.5), 0.35, 2.50)
        hist = hist.drop(columns=["s_i_dow"]).merge(dow_agg[["book_theater_id", "aligned_dow", "s_i_dow"]], on=["book_theater_id", "aligned_dow"], how="left")

    hist["y_clean"] = np.clip(hist["y_cap"] / hist["c_t"], 2.0, hist["cap"])
    hist["y_base"] = hist["y_clean"] / hist["s_i_dow"]
    hist["log_y_base"] = np.log1p(hist["y_base"])
    return hist, g_mean, dow_df, dow_agg


def build_features(target_df, visits_df, sched_df, meta_df, bn_b, cp_b, origin_date: str):
    orig_dt = pd.to_datetime(origin_date)
    hist, g_mean, dow_df, dow_agg = iterative_decompose(visits_df, origin_date)
    g_std = float(hist["y_base"].std())
    g_med = float(hist["y_base"].median())

    # Theatre base-level statistics & multi-scale EWMAs (18d, 35d, 75d, 140d)
    for hl in [18.0, 35.0, 75.0, 140.0]:
        w = np.exp(-np.log(2.0) * hist["db"].values / hl)
        hist[f"w_{int(hl)}"] = w
        hist[f"wy_{int(hl)}"] = w * hist["y_base"]
        hist[f"wly_{int(hl)}"] = w * hist["log_y_base"]

    th = hist.groupby("book_theater_id", as_index=False).agg(
        th_cnt=("y_base", "count"), th_mean=("y_base", "mean"), th_med=("y_base", "median"),
        th_std=("y_base", "std"), th_q25=("y_base", lambda s: float(np.percentile(s, 25))),
        th_q75=("y_base", lambda s: float(np.percentile(s, 75))),
        th_last_db=("db", "min"), th_log_std=("log_y_base", "std"),
        swy18=("wy_18", "sum"), sw18=("w_18", "sum"),
        swy35=("wy_35", "sum"), sw35=("w_35", "sum"),
        swy75=("wy_75", "sum"), sw75=("w_75", "sum"),
        swy140=("wy_140", "sum"), sw140=("w_140", "sum"),
        swly35=("wly_35", "sum"),
    )
    th["th_std"] = th["th_std"].fillna(g_std)
    th["th_log_std"] = th["th_log_std"].fillna(0.38)
    th["th_iqr"] = th["th_q75"] - th["th_q25"]
    th["th_eb_mean"] = (th["th_cnt"] * th["th_mean"] + 8.0 * g_mean) / (th["th_cnt"] + 8.0)
    th["th_eb_med"] = (th["th_cnt"] * th["th_med"] + 8.0 * g_med) / (th["th_cnt"] + 8.0)

    # Shrink short-horizon EWMA (18d) toward medium EWMA (75d) so sparse theatres don't overfit 2-3 days
    th["ewma_140d"] = (th["swy140"] + 3.0 * g_mean) / (th["sw140"] + 3.0)
    th["ewma_75d"] = (th["swy75"] + 2.5 * th["ewma_140d"]) / (th["sw75"] + 2.5)
    th["ewma_35d"] = (th["swy35"] + 2.5 * th["ewma_75d"]) / (th["sw35"] + 2.5)
    th["ewma_18d"] = (th["swy18"] + 3.0 * th["ewma_35d"]) / (th["sw18"] + 3.0)

    log_m35 = (th["swly35"] + 2.5 * np.log1p(th["ewma_75d"])) / (th["sw35"] + 2.5)
    th["smear_base_35d"] = np.expm1(log_m35 + 0.5 * (th["th_log_std"] ** 2))

    for w in [14, 28, 56, 90]:
        sub_w = hist[hist["db"] < w].groupby("book_theater_id", as_index=False).agg(
            **{f"rm_{w}d": ("y_base", "mean"), f"rc_{w}d": ("y_base", "count"), f"rmed_{w}d": ("y_base", "median")}
        )
        th = th.merge(sub_w, on="book_theater_id", how="left")
        rc = th[f"rc_{w}d"].fillna(0.0)
        p_w = 4.0 if w <= 28 else 2.5
        th[f"rm_{w}d"] = (rc * th[f"rm_{w}d"].fillna(0.0) + p_w * th["ewma_75d"]) / (rc + p_w)
        th[f"rmed_{w}d"] = th[f"rmed_{w}d"].combine_first(th["th_eb_med"])
        th[f"rc_{w}d"] = rc

    th["trend_18_75"] = np.clip(th["ewma_18d"] / np.maximum(th["ewma_75d"], 1.0), 0.72, 1.32)
    th["trend_35_140"] = np.clip(th["ewma_35d"] / np.maximum(th["ewma_140d"], 1.0), 0.75, 1.28)

    # Booking conversion for cold-start theatres
    bn_sub = bn_b[(bn_b["book_date"] <= origin_date) & (bn_b["show_date"] <= origin_date)]
    if len(bn_sub) > 0:
        bn_d = bn_sub.groupby(["book_theater_id", "show_date"], as_index=False)["tickets_booked"].sum()
        bn_prof = bn_d.groupby("book_theater_id", as_index=False).agg(
            bn_days=("tickets_booked", "count"), bn_mean=("tickets_booked", "mean"), bn_sum=("tickets_booked", "sum")
        )
        j = bn_prof.merge(th[["book_theater_id", "th_eb_mean", "th_cnt"]], on="book_theater_id")
        j = j[(j["bn_days"] >= 5) & (j["th_cnt"] >= 10)]
        if len(j) >= 10:
            beta = float(np.clip(np.cov(j["bn_mean"], j["th_eb_mean"])[0, 1] / max(np.var(j["bn_mean"]), 1e-6), 0.3, 2.2))
            alpha = float(j["th_eb_mean"].mean() - beta * j["bn_mean"].mean())
            bn_prof["bn_imp"] = np.where(bn_prof["bn_days"] >= 3, np.clip(alpha + beta * bn_prof["bn_mean"], 12.0, 140.0), np.nan)
        else:
            bn_prof["bn_imp"] = np.nan
    else:
        bn_prof = pd.DataFrame(columns=["book_theater_id", "bn_days", "bn_mean", "bn_sum", "bn_imp"])

    # Recent 56d direct weekday stats
    td56 = hist[hist["db"] < 56].groupby(["book_theater_id", "aligned_dow"], as_index=False).agg(
        td56_m=("y_clean", "mean"), td56_c=("y_clean", "count"), td56_med=("y_clean", "median")
    )

    # Assemble target dataframe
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
    df = df.merge(th, on="book_theater_id", how="left")
    df = df.merge(dow_agg[["book_theater_id", "aligned_dow", "s_i_dow", "th_dow_cnt"]], on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(td56, on=["book_theater_id", "aligned_dow"], how="left")
    df = df.merge(bn_prof, on="book_theater_id", how="left")

    # Cold-start fallbacks
    area_p = df.groupby("bn_area")["th_eb_mean"].transform("mean").fillna(g_mean)
    type_p = df.groupby("bn_type")["th_eb_mean"].transform("mean").fillna(g_mean)
    cs_base = df["bn_imp"].combine_first(0.6 * area_p + 0.4 * type_p).fillna(g_mean)

    for c in ["th_eb_mean", "th_mean", "ewma_18d", "ewma_35d", "ewma_75d", "ewma_140d", "smear_base_35d", "rm_14d", "rm_28d", "rm_56d", "rm_90d"]:
        df[c] = df[c].combine_first(cs_base)
    for c in ["th_eb_med", "th_med", "rmed_14d", "rmed_28d", "rmed_56d", "rmed_90d"]:
        df[c] = df[c].combine_first(cs_base * (g_med / g_mean))
    df["th_cnt"] = df["th_cnt"].fillna(0.0)
    df["th_std"] = df["th_std"].fillna(g_std)
    df["th_iqr"] = df["th_iqr"].fillna(g_std * 1.1)
    df["th_last_db"] = df["th_last_db"].fillna(999.0)
    df["trend_18_75"] = df["trend_18_75"].fillna(1.0)
    df["trend_35_140"] = df["trend_35_140"].fillna(1.0)
    df["s_i_dow"] = df["s_i_dow"].combine_first(df["dow_g_mult"]).clip(0.35, 2.50)
    df["th_dow_cnt"] = df["th_dow_cnt"].fillna(0.0)

    # De-trended multiplicative weekday expectations at multiple time scales
    df["est_18d_dow"] = df["ewma_18d"] * df["s_i_dow"]
    df["est_35d_dow"] = df["ewma_35d"] * df["s_i_dow"]
    df["est_75d_dow"] = df["ewma_75d"] * df["s_i_dow"]
    df["est_140d_dow"] = df["ewma_140d"] * df["s_i_dow"]
    df["est_smear_dow"] = df["smear_base_35d"] * df["s_i_dow"]
    df["est_med_dow"] = df["th_eb_med"] * df["s_i_dow"]

    df["td56_c"] = df["td56_c"].fillna(0.0)
    df["est_td56_eb"] = (df["td56_c"] * df["td56_m"].fillna(0.0) + 3.0 * df["est_35d_dow"]) / (df["td56_c"] + 3.0)

    # Sunday & Saturday expectations for 3-day holiday weekend lift
    sun_s = dow_agg[dow_agg["aligned_dow"] == 0].set_index("book_theater_id")["s_i_dow"].to_dict()
    sat_s = dow_agg[dow_agg["aligned_dow"] == 6].set_index("book_theater_id")["s_i_dow"].to_dict()
    df["sun_mult"] = df["book_theater_id"].map(sun_s).fillna(dow_df.loc[dow_df["aligned_dow"] == 0, "dow_g_mult"].values[0])
    df["sat_mult"] = df["book_theater_id"].map(sat_s).fillna(dow_df.loc[dow_df["aligned_dow"] == 6, "dow_g_mult"].values[0])

    # Horizon-adaptive base level blend (weights 18d/35d heavily to capture theatre drift!)
    h_w = np.exp(-df["horizon"].values / 32.0)
    near_est = 0.42 * df["est_18d_dow"] + 0.33 * df["est_35d_dow"] + 0.15 * df["est_td56_eb"] + 0.10 * df["est_smear_dow"]
    far_est = 0.30 * df["est_18d_dow"] + 0.35 * df["est_35d_dow"] + 0.20 * df["est_75d_dow"] + 0.15 * df["est_smear_dow"]
    base_prior = h_w * near_est + (1.0 - h_w) * far_est

    # 3-day Monday holiday lift
    df["is_hol_mon"] = df["is_hol_mon"].fillna(0.0)
    df["is_hol_eve"] = df["is_hol_eve"].fillna(0.0)
    sun_est = df["ewma_35d"] * df["sun_mult"]
    sat_est = df["ewma_35d"] * df["sat_mult"]
    df["composite_prior"] = np.where(
        df["is_hol_mon"] > 0.5, np.maximum(base_prior, 0.55 * base_prior + 0.45 * sun_est),
        np.where(df["is_hol_eve"] > 0.5, np.maximum(base_prior, 0.70 * base_prior + 0.30 * sat_est), base_prior)
    )

    for col in ["bn_days", "bn_mean", "bn_sum", "closed_prev", "closed_next", "gap_prev", "gap_next", "n_open", "open_ratio", "next_open_ratio", "prev_open_ratio"]:
        df[col] = df[col].fillna(0.0 if "bn_" in col or "closed" in col else 1.0)
    return df


FEATURES = [
    "dow", "aligned_dow", "dom", "doy", "horizon", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "gap_prev", "gap_next", "closed_prev", "closed_next", "n_open", "open_ratio", "next_open_ratio", "prev_open_ratio",
    "is_hol_mon", "is_hol_eve", "bn_type_code", "bn_area_code", "cp_type_code", "cp_area_code", "latitude", "longitude",
    "th_cnt", "th_eb_mean", "th_eb_med", "th_std", "th_iqr", "th_last_db",
    "ewma_18d", "ewma_35d", "ewma_75d", "ewma_140d", "smear_base_35d",
    "rm_14d", "rm_28d", "rm_56d", "rm_90d", "rmed_14d", "rmed_28d", "rmed_56d", "rmed_90d",
    "rc_14d", "rc_28d", "rc_56d", "rc_90d", "trend_18_75", "trend_35_140",
    "dow_g_mean", "dow_g_med", "dow_g_mult", "s_i_dow", "th_dow_cnt", "td56_c",
    "est_18d_dow", "est_35d_dow", "est_75d_dow", "est_140d_dow", "est_smear_dow", "est_med_dow", "est_td56_eb",
    "composite_prior", "bn_days", "bn_mean", "bn_sum",
]


def build_train_blocks(visits, sched, meta, bn_b, cp_b, origins, max_date):
    sub_v = visits[visits["show_date"] <= max_date].copy()
    decomp_v, _, _, _ = iterative_decompose(sub_v, max_date)
    clean_map = decomp_v.set_index(["book_theater_id", "show_date"])["y_clean"].to_dict()

    blocks = []
    for idx, orig in enumerate(origins):
        end_str = min(pd.to_datetime(orig) + pd.Timedelta(days=53), pd.to_datetime(max_date)).strftime("%Y-%m-%d")
        t_blk = visits[(visits["show_date"] > orig) & (visits["show_date"] <= end_str)].copy()
        if len(t_blk) == 0:
            continue
        is_dec_jan = (t_blk["show_date"] >= "2023-12-08") & (t_blk["show_date"] <= "2024-01-06")
        deseas_y = [clean_map.get((t, d), float(y)) for t, d, y in zip(t_blk["book_theater_id"], t_blk["show_date"], t_blk["audience_count"])]
        t_blk["train_target"] = np.where(is_dec_jan, deseas_y, t_blk["audience_count"].values)
        fb = build_features(t_blk, visits, sched, meta, bn_b, cp_b, orig)
        fb["sw"] = float(0.65 + 0.70 * (idx / max(len(origins) - 1, 1)))
        blocks.append(fb)
    return pd.concat(blocks, ignore_index=True)


def fit_and_predict(train_df, eval_df, fit_full=False, models_cfg=None, weights=None):
    X_tr = np.nan_to_num(train_df[FEATURES].values.astype(np.float32), 0.0)
    y_tr = train_df["train_target"].values.astype(np.float32)
    w_tr = train_df["sw"].values.astype(np.float32)
    p_tr = train_df["composite_prior"].values.astype(np.float32)
    res_tr = np.clip(y_tr - p_tr, -50.0, 65.0)
    lr_tr = np.clip(np.log1p(np.maximum(y_tr, 1.0)) - np.log1p(np.maximum(p_tr, 1.0)), -0.8, 0.8)

    X_ev = np.nan_to_num(eval_df[FEATURES].values.astype(np.float32), 0.0)
    p_ev = eval_df["composite_prior"].values.astype(np.float32)
    lp_ev = np.log1p(np.maximum(p_ev, 1.0))

    preds = {
        "Prior_Composite": np.clip(p_ev, 2.0, None),
        "Prior_35d_DOW": np.clip(eval_df["est_35d_dow"].values, 2.0, None),
        "Prior_18d_DOW": np.clip(eval_df["est_18d_dow"].values, 2.0, None),
        "Prior_Smear_DOW": np.clip(eval_df["est_smear_dow"].values, 2.0, None),
    }

    # 1. Ridge Residual
    m_ridge = make_pipeline(StandardScaler(), Ridge(alpha=4000.0, random_state=SEED))
    m_ridge.fit(X_tr, res_tr)
    preds["Ridge_Res"] = np.clip(p_ev + m_ridge.predict(X_ev), 2.0, None)

    # 2. HistGBDT Additive Residual
    m_hgb_r = HistGradientBoostingRegressor(max_iter=320, learning_rate=0.025, max_leaf_nodes=23, min_samples_leaf=100, l2_regularization=35.0, early_stopping=True, random_state=SEED + 1)
    m_hgb_r.fit(X_tr, res_tr, sample_weight=w_tr)
    preds["HGB_AddRes"] = np.clip(p_ev + m_hgb_r.predict(X_ev), 2.0, None)

    # 3. HistGBDT Multiplicative Log-Ratio
    m_hgb_m = HistGradientBoostingRegressor(max_iter=320, learning_rate=0.025, max_leaf_nodes=23, min_samples_leaf=100, l2_regularization=35.0, early_stopping=True, random_state=SEED + 2)
    m_hgb_m.fit(X_tr, lr_tr, sample_weight=w_tr)
    smear = float(np.clip(np.mean(np.exp(lr_tr - m_hgb_m.predict(X_tr))), 1.00, 1.06))
    preds["HGB_MulRes"] = np.clip(np.expm1(lp_ev + m_hgb_m.predict(X_ev)) * smear, 2.0, None)

    # 4. HistGBDT L1 Residual (Median-anchored robustness)
    m_hgb_l1 = HistGradientBoostingRegressor(loss="absolute_error", max_iter=320, learning_rate=0.025, max_leaf_nodes=23, min_samples_leaf=100, l2_regularization=30.0, early_stopping=True, random_state=SEED + 3)
    m_hgb_l1.fit(X_tr, res_tr, sample_weight=w_tr)
    preds["HGB_L1Res"] = np.clip(p_ev + m_hgb_l1.predict(X_ev), 2.0, None)

    if HAS_LGB:
        m_lgb = lgb.LGBMRegressor(n_estimators=450, learning_rate=0.02, num_leaves=23, min_child_samples=100, reg_alpha=10.0, reg_lambda=35.0, colsample_bytree=0.7, subsample=0.8, subsample_freq=1, random_state=SEED + 4, n_jobs=-1, verbose=-1)
        m_lgb.fit(X_tr, res_tr, sample_weight=w_tr)
        preds["LGB_AddRes"] = np.clip(p_ev + m_lgb.predict(X_ev), 2.0, None)

    if HAS_CAT:
        m_cat = CatBoostRegressor(iterations=500, learning_rate=0.025, depth=5, l2_leaf_reg=25.0, random_seed=SEED + 5, verbose=False)
        m_cat.fit(X_tr, res_tr, verbose=False)
        preds["Cat_AddRes"] = np.clip(p_ev + m_cat.predict(X_ev), 2.0, None)

    if HAS_XGB:
        m_xgb = xgb.XGBRegressor(n_estimators=450, learning_rate=0.02, max_depth=5, min_child_weight=100, subsample=0.8, colsample_bytree=0.7, reg_alpha=10.0, reg_lambda=35.0, random_state=SEED + 6, n_jobs=-1)
        m_xgb.fit(X_tr, res_tr, sample_weight=w_tr, verbose=False)
        preds["XGB_AddRes"] = np.clip(p_ev + m_xgb.predict(X_ev), 2.0, None)

    return preds


def main():
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("KAGGLE_DATA_DIR", str(project_dir / "data"))).resolve()
    visits, test, sub, sched, meta, bn_b, cp_b = load_and_clean(data_dir)

    # Validate across two post-expansion 53-day windows (W_A: Sep23..Nov14 & W_B: Oct15..Dec06)
    val_a = build_features(visits[(visits["show_date"] >= "2023-09-23") & (visits["show_date"] <= "2023-11-14")], visits, sched, meta, bn_b, cp_b, "2023-09-22")
    val_b = build_features(visits[(visits["show_date"] >= "2023-10-15") & (visits["show_date"] <= "2023-12-06")], visits, sched, meta, bn_b, cp_b, "2023-10-14")
    val_comb = pd.concat([val_a, val_b], ignore_index=True)

    tr_val = build_train_blocks(visits, sched, meta, bn_b, cp_b, ["2023-07-28", "2023-08-06", "2023-08-15", "2023-08-24"], "2023-09-22")
    val_preds = fit_and_predict(tr_val, val_comb)

    y_va = val_comb["audience_count"].values
    names = list(val_preds.keys())
    P = np.column_stack([val_preds[k] for k in names])
    for k in names:
        print(f"Val RMSE [{k:<18}]: {rmse(y_va, val_preds[k]):.4f}")

    res = minimize(
        lambda w: rmse(y_va, P @ (w / np.sum(w))) + 0.05 * float(np.sum((w / np.sum(w)) ** 2)),
        np.ones(len(names)) / len(names),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.maximum(res.x, 0.0)
    w_opt[w_opt < 0.02] = 0.0
    w_opt /= np.sum(w_opt)
    print(f"Ensemble Val RMSE       : {rmse(y_va, P @ w_opt):.4f}")
    for k, w in zip(names, w_opt):
        if w > 0:
            print(f"  Weight {w:.3f} -> {k}")

    # Full training up to 2024-01-06 & Test prediction
    full_origins = ["2023-08-10", "2023-08-26", "2023-09-11", "2023-09-27", "2023-10-13", "2023-10-29", "2023-11-14"]
    full_tr = build_train_blocks(visits, sched, meta, bn_b, cp_b, full_origins, "2024-01-06")
    test_feat = build_features(test, visits, sched, meta, bn_b, cp_b, "2024-01-06")
    test_preds_dict = fit_and_predict(full_tr, test_feat)

    P_test = np.column_stack([test_preds_dict[k] for k in names])
    final_pred = np.clip(P_test @ w_opt, 2.0, None)

    out = pd.DataFrame({"ID": test["ID"].values, "audience_count": final_pred})
    assert len(out) == len(sub) and not out["audience_count"].isna().any()
    output_path = project_dir / "results" / "submission_model4.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"Saved {output_path} | mean={out['audience_count'].mean():.3f}, std={out['audience_count'].std():.3f}")


if __name__ == "__main__":
    main()
