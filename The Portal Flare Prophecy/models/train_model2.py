"""High-precision NYC taxi fare prediction using a domain physics baseline and a 10-fold stacked ensemble.

Run from this directory with:
    python models/train_model2.py --validate
    python models/train_model2.py --folds 10
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import RidgeCV
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TARGET = "total_amount"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_physics_baseline_and_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build exact NYC TLC domain accounting features and a physics-informed baseline estimate."""
    feat = pd.DataFrame(index=df.index)

    imp = pd.to_numeric(df["improvement_surcharge"], errors="coerce").fillna(1.0)
    dist = pd.to_numeric(df["trip_distance"], errors="coerce").fillna(0.0).clip(lower=0.0)
    sign = np.where(imp < 0.0, -1.0, 1.0)
    is_zero_trip = (imp == 0.0) & (dist == 0.0)

    feat["sign"] = sign
    feat["is_zero_trip"] = is_zero_trip.astype(float)

    vid = pd.to_numeric(df["VendorID"], errors="coerce").fillna(1.0)
    feat["VendorID"] = vid
    feat["is_vendor_0"] = (vid == 0).astype(float)

    rate = pd.to_numeric(df["RatecodeID"], errors="coerce")
    rc = rate.fillna(-1.0).to_numpy()
    feat["rate_missing"] = rate.isna().astype(float)
    feat["rate_code"] = rc
    for code in [1, 2, 3, 4, 5, 99]:
        feat[f"rate_is_{code}"] = (rc == code).astype(float)

    extra = pd.to_numeric(df["extra"], errors="coerce").fillna(0.0)
    tolls = pd.to_numeric(df["tolls_amount"], errors="coerce").fillna(0.0)
    cong = pd.to_numeric(df["congestion_surcharge"], errors="coerce").fillna(0.0)
    airport = pd.to_numeric(df["Airport_fee"], errors="coerce").fillna(0.0)
    raw_tip = pd.to_numeric(df["tip_amount"], errors="coerce").fillna(0.0)

    for col in ["extra", "tip_amount", "tolls_amount", "improvement_surcharge", "congestion_surcharge", "Airport_fee"]:
        vals = pd.to_numeric(df[col], errors="coerce")
        feat[f"{col}_missing"] = vals.isna().astype(float)
        feat[col] = vals.fillna(0.0)
        feat[f"{col}_abs"] = vals.fillna(0.0).abs()

    pt = df["payment_type"].fillna("unknown").astype(str)
    for p_val in ["Credit Card", "Cash", "Wallet", "unknown", "UPI"]:
        feat[f"pt_{p_val}"] = (pt == p_val).astype(float)

    # Datetime & duration parsing
    pickup = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
    duration = (dropoff - pickup).dt.total_seconds() / 60.0
    dur_abs = duration.abs().fillna(15.0).clip(0.0, 240.0)

    feat["duration_min"] = duration.fillna(0.0).clip(-180.0, 240.0)
    feat["duration_abs"] = dur_abs
    feat["duration_pos"] = np.where(duration > 0, duration, 0.0).clip(0.0, 240.0)
    feat["duration_neg"] = (duration < 0).astype(float)
    feat["duration_log_abs"] = np.log1p(dur_abs)

    # 1. Exact Vendor-Specific Surcharges
    # VendorID == 0 (CMT) already bundles congestion_surcharge and Airport_fee into 'extra'
    # RatecodeID == 99 has no 0.50 MTA tax and no congestion/airport fees
    mta_tax = np.where(rc == 99, 0.0, 0.5 * sign)
    surcharges = np.where(
        vid == 0,
        extra + tolls + imp + mta_tax,
        extra + tolls + imp + cong + airport + mta_tax,
    )
    # Wallet trips have NaN congestion_surcharge; add expected congestion surcharge
    is_wallet = (pt == "Wallet").to_numpy()
    surcharges = np.where(is_wallet, surcharges + 2.25, surcharges)
    feat["exact_surcharges"] = surcharges

    # 2. Ratecode & Edge-Case Meter Fare Physics (unsigned magnitude)
    # Standard Ratecode 1 meter: $3.00 base + ~$3.65/mile + slow-traffic duration adjustment
    rc1_meter = 3.0 + 3.65 * dist + np.clip(dur_abs - 3.0 * dist, 0.0, 60.0) * 0.08
    # If trip_distance == 0 on Ratecode 1 but tolls >= 6.55, it's a 12-16 mile bridge/tunnel trip
    rc1_meter = np.where((dist == 0.0) & (tolls.abs() >= 6.0), 50.0, rc1_meter)
    rc1_meter = np.where((dist == 0.0) & (tolls.abs() < 6.0), 6.5, rc1_meter)

    # Ratecode 2: $70 JFK flat fare (unless 0-distance negative cancellation like row 3604)
    rc2_meter = np.where((dist <= 0.05) & (sign < 0), 3.0, 70.0)

    # Ratecode 3: Newark Airport ($20 surcharge + ~$4.35/mile)
    rc3_meter = np.where(dist <= 0.1, 24.0, 21.0 + 4.35 * dist)

    # Ratecode 4: Nassau/Westchester (double rate outside city boundary -> ~$5.85/mile)
    rc4_meter = np.where(dist <= 0.1, 7.0, 3.0 + 5.85 * dist + np.maximum(0.0, dist - 25.0) * 0.85)

    # Ratecode 5: Negotiated fare
    rc5_meter = np.where(dist <= 0.5, 48.0, 14.0 + 4.50 * dist)

    # Ratecode 99: Special flat/curb rate
    rc99_meter = np.where(dist <= 0.2, 39.0, 14.5 + 2.45 * dist)

    # Wallet (Ratecode NaN): e-hail / Flex-Fare
    # When VendorID == 0 and dist == 0, distance was unrecorded; average pre-tip fare is ~$24.50
    wallet_meter = np.where(
        dist == 0.0,
        22.5 + 0.12 * dur_abs,
        3.5 + 3.85 * dist + 0.06 * dur_abs,
    )

    meter_est = np.select(
        [rc == 1, rc == 2, rc == 3, rc == 4, rc == 5, rc == 99, is_wallet],
        [rc1_meter, rc2_meter, rc3_meter, rc4_meter, rc5_meter, rc99_meter, wallet_meter],
        default=rc1_meter,
    )

    # 3. Tip Physics & Implied Pre-Tip Fare from High Card Tips
    # Ratecode 99 ALWAYS has 0 true tip even though payment_type is Credit Card
    is_tipped = ((pt.isin(["Credit Card", "Wallet"])) & (rc != 99)).to_numpy()
    feat["is_tipped"] = is_tipped.astype(float)

    # True tip T must strictly lie in [tip_min, tip_max] because noise U ~ Uniform(0, 5)
    tip_min = np.where(is_tipped, np.maximum(0.0, raw_tip - 5.0), 0.0)
    tip_max = np.where(is_tipped, np.maximum(0.0, raw_tip), 0.0)
    # Bayesian expectation of T under Uniform(0, 5) noise without fare prior:
    # When raw_tip >= 5, E[T] = raw_tip - 2.5; when raw_tip < 5, T is in [0, raw_tip] with point mass at 0
    tip_uncond = np.where(
        ~is_tipped,
        0.0,
        np.where(raw_tip >= 5.0, raw_tip - 2.5, 0.35 * (raw_tip ** 2) / 5.0),
    )

    # When a passenger tips on Credit Card/Wallet and tip_min > 0, the tip is ~20% of pre_tip_total!
    # For zero/tiny distance trips, Ratecode 4, Ratecode 5, or when tip_min strongly exceeds 25% of expected fare,
    # the tip itself reveals the true pre-tip fare: pre_tip ~= 5.0 * tip_uncond
    pre_tip_from_meter = meter_est + surcharges * sign
    implied_pre_tip_from_tip = 5.0 * tip_uncond
    implied_meter_from_tip = np.maximum(3.0, implied_pre_tip_from_tip - surcharges * sign)

    # Blend meter_est with implied_meter_from_tip when distance is missing/negotiated or tip is unusually high
    use_tip_signal = is_tipped & (raw_tip > 5.2)
    meter_refined = np.where(
        use_tip_signal & ((rc == 5) | (dist < 0.25)),
        0.20 * meter_est + 0.80 * implied_meter_from_tip,
        np.where(
            use_tip_signal & (rc == 4),
            0.55 * meter_est + 0.45 * implied_meter_from_tip,
            np.where(
                use_tip_signal & (tip_min > 0.28 * np.maximum(5.0, pre_tip_from_meter)),
                0.55 * meter_est + 0.45 * implied_meter_from_tip,
                meter_est,
            ),
        ),
    )

    pre_tip_est = meter_refined * sign + surcharges

    # 4. Denoise Tip Using the 20% NYC Tip Anchor Clipped to Exact [tip_min, tip_max] Bounds
    # In NYC yellow cabs, Vendor 1 often computes 20% tip on (pre_tip - Airport_fee)
    tip_base_20 = np.where((vid == 1) & (airport > 0), np.abs(pre_tip_est) - airport.abs(), np.abs(pre_tip_est))
    tip_20_pct = 0.20 * np.maximum(0.0, tip_base_20)
    tip_20_clipped = np.clip(tip_20_pct, tip_min, tip_max)
    in_bounds_20 = (tip_20_pct >= tip_min) & (tip_20_pct <= tip_max)

    tip_refined = np.where(
        ~is_tipped,
        0.0,
        np.where(
            in_bounds_20,
            0.55 * tip_20_clipped + 0.45 * tip_uncond,
            0.20 * tip_20_clipped + 0.80 * tip_uncond,
        ),
    )

    physics_base = np.where(is_zero_trip, 0.0, pre_tip_est + tip_refined)

    # Store all engineered features
    feat["trip_distance"] = dist
    feat["signed_distance"] = dist * sign
    feat["distance_log"] = np.log1p(dist)
    feat["distance_sqrt"] = np.sqrt(dist)
    feat["distance_sq"] = (dist ** 2).clip(upper=3500.0)
    feat["is_zero_distance"] = (dist == 0.0).astype(float)

    feat["meter_est_signed"] = meter_est * sign
    feat["meter_refined_signed"] = meter_refined * sign
    feat["pre_tip_est"] = pre_tip_est
    feat["tip_min"] = tip_min
    feat["tip_max"] = tip_max
    feat["tip_uncond"] = tip_uncond
    feat["tip_20_pct"] = np.where(is_tipped, tip_20_pct, 0.0)
    feat["tip_20_clipped"] = np.where(is_tipped, tip_20_clipped, 0.0)
    feat["in_bounds_20"] = (is_tipped & in_bounds_20).astype(float)
    feat["tip_refined"] = tip_refined
    feat["implied_meter_from_tip"] = np.where(is_tipped, implied_meter_from_tip, meter_est)
    feat["tip_minus_20pct"] = np.where(is_tipped, tip_uncond - tip_20_pct, 0.0)
    feat["tip_ratio_est"] = np.where(is_tipped, tip_uncond / np.maximum(5.0, np.abs(pre_tip_est)), 0.0)
    feat["physics_base"] = physics_base

    # Ratecode x distance interaction features so trees can fit exact slopes per ratecode
    for code in [1, 2, 3, 4, 5, 99]:
        mask_c = (rc == code).astype(float)
        feat[f"dist_rc_{code}"] = dist * mask_c * sign
        feat[f"tip_rc_{code}"] = tip_uncond * mask_c

    feat["dist_wallet"] = dist * is_wallet.astype(float) * sign
    feat["v0_extra_net"] = np.where(
        vid == 0,
        np.maximum(0.0, extra.abs() - cong.abs() - airport.abs()),
        extra.abs(),
    )
    feat["has_tolls"] = (tolls.abs() > 0).astype(float)
    feat["has_airport_fee"] = (airport.abs() > 0).astype(float)
    feat["speed_proxy"] = (dist / ((dur_abs + 5.0) / 60.0)).clip(0.0, 100.0)

    mid_time = pickup + (dropoff - pickup) / 2
    for name, moment in (("pu", pickup), ("do", dropoff), ("mid", mid_time)):
        hr = moment.dt.hour.astype(float) + moment.dt.minute.astype(float) / 60.0
        hr_filled = hr.fillna(12.0)
        feat[f"{name}_hour"] = hr_filled
        feat[f"{name}_hour_sin"] = np.sin(2 * np.pi * hr_filled / 24.0)
        feat[f"{name}_hour_cos"] = np.cos(2 * np.pi * hr_filled / 24.0)
        feat[f"{name}_weekday"] = moment.dt.dayofweek.astype(float).fillna(3.0)
        feat[f"{name}_day"] = moment.dt.day.astype(float).fillna(29.0)

    feat["is_weekend"] = (mid_time.dt.dayofweek >= 5).astype(float)
    feat["is_rush_hour"] = (
        ((mid_time.dt.hour >= 7) & (mid_time.dt.hour <= 10))
        | ((mid_time.dt.hour >= 16) & (mid_time.dt.hour <= 19))
    ).astype(float)
    feat["is_night"] = ((mid_time.dt.hour >= 20) | (mid_time.dt.hour <= 5)).astype(float)

    pcount = pd.to_numeric(df["passenger_count"], errors="coerce")
    feat["passenger_count"] = pcount.fillna(-1.0)
    feat["passenger_missing"] = pcount.isna().astype(float)
    feat["store_Y"] = (df["store_and_fwd_flag"] == "Y").astype(float)

    pu_loc = pd.to_numeric(df["PULocationID"], errors="coerce").fillna(0).astype(int)
    do_loc = pd.to_numeric(df["DOLocationID"], errors="coerce").fillna(0).astype(int)
    feat["PULocationID"] = pu_loc.astype(float)
    feat["DOLocationID"] = do_loc.astype(float)
    feat["same_zone"] = (pu_loc == do_loc).astype(float)
    feat["loc_diff_abs"] = (pu_loc - do_loc).abs().astype(float)
    feat["is_jfk_loc"] = ((pu_loc == 132) | (do_loc == 132)).astype(float)
    feat["is_lga_loc"] = ((pu_loc == 138) | (do_loc == 138)).astype(float)
    feat["is_ewr_loc"] = ((pu_loc == 1) | (do_loc == 1)).astype(float)

    # Frequency encoding over combined train+test
    for col in ["PULocationID", "DOLocationID"]:
        freq = df[col].value_counts( normalize=True)
        feat[f"{col}_freq"] = df[col].map(freq).fillna(0.0).astype(float)

    return feat


def add_fold_target_encodings(
    feat: pd.DataFrame,
    df: pd.DataFrame,
    residual: np.ndarray,
    fit_idx: np.ndarray,
) -> pd.DataFrame:
    """Compute smoothed out-of-fold target statistics on the physics residual and fare-per-mile."""
    out = feat.copy()
    sign = out["sign"].to_numpy()
    dist = np.maximum(0.5, out["trip_distance"].to_numpy())

    # Sign-normalize residual so negative refund trips align with positive trips
    signed_res = residual * sign
    fit_df = pd.DataFrame(
        {
            "_res": np.clip(signed_res[fit_idx], -40.0, 80.0),
            "_rpm": np.clip((out["meter_refined_signed"].to_numpy()[fit_idx] * sign[fit_idx] + signed_res[fit_idx]) / dist[fit_idx], 0.0, 50.0),
        },
        index=fit_idx,
    )
    global_res = float(fit_df["_res"].median())
    global_rpm = float(fit_df["_rpm"].median())

    pair_series = df["PULocationID"].astype(str) + "_" + df["DOLocationID"].astype(str)
    rc_pt_series = df["RatecodeID"].fillna(-1).astype(str) + "_" + df["payment_type"].fillna("u").astype(str)

    groupings = [
        ("RatecodeID", df["RatecodeID"].fillna(-1).astype(str), 5.0),
        ("rc_pt", rc_pt_series, 6.0),
        ("PULocationID", df["PULocationID"].astype(str), 15.0),
        ("DOLocationID", df["DOLocationID"].astype(str), 15.0),
        ("zone_pair", pair_series, 8.0),
    ]

    for name, series, smooth in groupings:
        tr_keys = series.iloc[fit_idx]
        stats = fit_df.groupby(tr_keys).agg(
            cnt=("_res", "count"),
            mean_res=("_res", "mean"),
            mean_rpm=("_rpm", "mean"),
        )
        sm_res = (stats["cnt"] * stats["mean_res"] + smooth * global_res) / (stats["cnt"] + smooth)
        sm_rpm = (stats["cnt"] * stats["mean_rpm"] + smooth * global_rpm) / (stats["cnt"] + smooth)

        out[f"{name}_te_res"] = series.map(sm_res).fillna(global_res).to_numpy() * sign
        out[f"{name}_te_rpm"] = series.map(sm_rpm).fillna(global_rpm).to_numpy()

    return out


class ResidualMLP(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(160, 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(80, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_predict_mlp(
    x_all: np.ndarray,
    y_residual: np.ndarray,
    fit_idx: np.ndarray,
    pred_idx: np.ndarray,
    seed: int,
) -> np.ndarray:
    set_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    med = np.nanmedian(x_all[fit_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x_filled = np.where(np.isfinite(x_all), x_all, med)
    low = np.quantile(x_filled[fit_idx], 0.001, axis=0)
    high = np.quantile(x_filled[fit_idx], 0.999, axis=0)
    x_clip = np.clip(x_filled, low, high)
    mean = x_clip[fit_idx].mean(axis=0)
    std = np.where(x_clip[fit_idx].std(axis=0) < 1e-6, 1.0, x_clip[fit_idx].std(axis=0))
    x_norm = ((x_clip - mean) / std).astype(np.float32)

    y_mean = float(y_residual[fit_idx].mean())
    y_std = float(max(1e-6, y_residual[fit_idx].std()))
    y_norm = ((y_residual - y_mean) / y_std).astype(np.float32)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(fit_idx)
    cut = int(len(perm) * 0.9)
    tr_idx, va_idx = perm[:cut], perm[cut:]

    x_tensor = torch.from_numpy(x_norm)
    y_tensor = torch.from_numpy(y_norm)
    loader = DataLoader(TensorDataset(x_tensor[tr_idx], y_tensor[tr_idx]), batch_size=256, shuffle=True)

    model = ResidualMLP(x_all.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.6)

    best_loss = float("inf")
    best_state = None
    patience = 16
    bad = 0

    for _ in range(120):
        model.train()
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(x_tensor[va_idx]).numpy() * y_std + y_mean
            va_rmse = float(np.sqrt(np.mean((va_pred - y_residual[va_idx]) ** 2)))
        if va_rmse < best_loss:
            best_loss = va_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(x_tensor[pred_idx]).numpy() * y_std + y_mean
    return pred


def fit_predict_fold_models(
    base_feat: pd.DataFrame,
    full_df: pd.DataFrame,
    residual: np.ndarray,
    fit_idx: np.ndarray,
    pred_indices_list: list[np.ndarray],
    seed: int,
) -> list[np.ndarray]:
    """Fit 5 diverse model families on fit_idx and return [n_rows, n_models] predictions for each index array."""
    fold_feat = add_fold_target_encodings(base_feat, full_df, residual, fit_idx)
    x_raw = fold_feat.to_numpy(dtype=float)

    med = np.nanmedian(x_raw[fit_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x_all = np.where(np.isfinite(x_raw), x_raw, med)

    # Winsorize only extreme unexplainable noise (> $95 from physics baseline) rather than dropping rare ratecodes
    y_fit_clipped = np.clip(residual[fit_idx], -95.0, 95.0)
    x_fit = x_all[fit_idx]

    tree_models = [
        HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.035,
            max_iter=550,
            max_leaf_nodes=31,
            min_samples_leaf=8,
            l2_regularization=2.5,
            random_state=seed,
        ),
        HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.03,
            max_iter=600,
            max_leaf_nodes=45,
            min_samples_leaf=6,
            l2_regularization=4.0,
            random_state=seed + 10,
        ),
        HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.04,
            max_iter=500,
            max_leaf_nodes=31,
            min_samples_leaf=10,
            l2_regularization=1.5,
            random_state=seed + 20,
        ),
        GradientBoostingRegressor(
            loss="huber",
            alpha=0.90,
            learning_rate=0.04,
            n_estimators=400,
            max_depth=5,
            min_samples_leaf=6,
            subsample=0.85,
            max_features=0.8,
            random_state=seed + 30,
        ),
        ExtraTreesRegressor(
            n_estimators=300,
            max_features=0.75,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=seed + 40,
        ),
        RandomForestRegressor(
            n_estimators=250,
            max_features=0.70,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=seed + 50,
        ),
    ]

    for reg in tree_models:
        reg.fit(x_fit, y_fit_clipped)

    # Combine all pred_indices_list for a single MLP pass
    combined_pred_idx = np.concatenate(pred_indices_list)
    mlp_combined = fit_predict_mlp(x_all, y_fit_clipped_full(residual, fit_idx), fit_idx, combined_pred_idx, seed + 60)

    outputs = []
    offset = 0
    for idx_arr in pred_indices_list:
        n_curr = len(idx_arr)
        x_pred = x_all[idx_arr]
        preds = [reg.predict(x_pred) for reg in tree_models]
        preds.append(mlp_combined[offset : offset + n_curr])
        offset += n_curr

        mat = np.column_stack(preds)
        is_zero = fold_feat["is_zero_trip"].to_numpy()[idx_arr] > 0.5
        mat[is_zero, :] = 0.0
        outputs.append(mat)

    return outputs


def y_fit_clipped_full(residual: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
    out = residual.copy()
    out[fit_idx] = np.clip(out[fit_idx], -95.0, 95.0)
    return out


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    return train, test


def validate() -> None:
    train, test = load_data()
    full_df = pd.concat([train.drop(columns=[TARGET]), test.drop(columns=["id"])], ignore_index=True)
    base_feat = compute_physics_baseline_and_features(full_df)
    physics_train = base_feat["physics_base"].to_numpy()[: len(train)]
    actual = train[TARGET].to_numpy(dtype=float)
    residual = actual - physics_train

    n_train = len(train)
    indices = np.arange(n_train)
    rng = np.random.default_rng(2026)
    rng.shuffle(indices)
    split = int(n_train * 0.8)
    fit_indices, valid_indices = indices[:split], indices[split:]

    val_mat = fit_predict_fold_models(
        base_feat, full_df, residual, fit_indices, [valid_indices], seed=2026
    )[0]
    weights = np.array([0.24, 0.20, 0.10, 0.18, 0.10, 0.08, 0.10])
    res_pred = val_mat @ weights
    prediction = res_pred + physics_train[valid_indices]

    phys_rmse = float(np.sqrt(np.mean((physics_train[valid_indices] - actual[valid_indices]) ** 2)))
    rmse = float(np.sqrt(np.mean((prediction - actual[valid_indices]) ** 2)))
    baseline = float(np.sqrt(np.mean((actual[valid_indices].mean() - actual[valid_indices]) ** 2)))
    print(f"Holdout rows: {len(valid_indices)}")
    print(f"Mean baseline RMSE: {baseline:.4f}")
    print(f"Physics baseline RMSE: {phys_rmse:.4f}")
    print(f"Model RMSE: {rmse:.4f}")


def train_submission(folds: int = 10) -> None:
    train, test = load_data()
    full_df = pd.concat([train.drop(columns=[TARGET]), test.drop(columns=["id"])], ignore_index=True)
    base_feat = compute_physics_baseline_and_features(full_df)
    physics_all = base_feat["physics_base"].to_numpy()
    physics_train = physics_all[: len(train)]
    physics_test = physics_all[len(train) :]

    actual = train[TARGET].to_numpy(dtype=float)
    residual = actual - physics_train

    n_train = len(train)
    rng = np.random.default_rng(2026)
    indices = rng.permutation(n_train)
    split_indices = np.array_split(indices, folds)
    test_indices = np.arange(n_train, n_train + len(test))

    n_models = 7
    oof_mat = np.zeros((n_train, n_models), dtype=float)
    test_mats = []

    default_weights = np.array([0.24, 0.20, 0.10, 0.18, 0.10, 0.08, 0.10])

    for fold, valid_indices in enumerate(split_indices, start=1):
        fit_indices = np.setdiff1d(indices, valid_indices, assume_unique=False)
        val_preds, tst_preds = fit_predict_fold_models(
            base_feat,
            full_df,
            residual,
            fit_indices,
            [valid_indices, test_indices],
            seed=2026 + fold * 100,
        )
        oof_mat[valid_indices] = val_preds
        test_mats.append(tst_preds)

        fold_pred = val_preds @ default_weights + physics_train[valid_indices]
        fold_rmse = float(np.sqrt(np.mean((fold_pred - actual[valid_indices]) ** 2)))
        print(f"Completed fold {fold}/{folds} | Fold RMSE: {fold_rmse:.4f}")

    # Learn optimal ridge stacking weights on out-of-fold residual predictions
    stacker = RidgeCV(alphas=np.logspace(-1, 4, 30), fit_intercept=False)
    stacker.fit(oof_mat, residual)
    learned_weights = np.clip(stacker.coef_, 0.0, None)
    if learned_weights.sum() > 1e-6:
        learned_weights = learned_weights / learned_weights.sum()
        blend_weights = 0.65 * learned_weights + 0.35 * default_weights
    else:
        blend_weights = default_weights

    oof_total = (oof_mat @ blend_weights) + physics_train
    oof_rmse = float(np.sqrt(np.mean((oof_total - actual) ** 2)))
    print(f"Stacking weights: {np.round(blend_weights, 3)}")
    print(f"Out-of-Fold Stacked Ensemble RMSE: {oof_rmse:.4f}")

    mean_test_mat = np.mean(test_mats, axis=0)
    total_prediction = (mean_test_mat @ blend_weights) + physics_test

    # Final exact zero-trip guard on test set
    test_is_zero = base_feat["is_zero_trip"].to_numpy()[test_indices] > 0.5
    total_prediction = np.where(test_is_zero, 0.0, total_prediction)

    output = pd.DataFrame({"id": test["id"], TARGET: total_prediction})
    RESULTS.mkdir(parents=True, exist_ok=True)
    output.to_csv(RESULTS / "submission_model2.csv", index=False)
    print(f"Wrote {len(output)} predictions to {RESULTS / 'submission_model2.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="score a deterministic 80/20 holdout")
    parser.add_argument("--folds", type=int, default=10, help="number of folds for the submission ensemble")
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        train_submission(folds=max(2, args.folds))


if __name__ == "__main__":
    main()
