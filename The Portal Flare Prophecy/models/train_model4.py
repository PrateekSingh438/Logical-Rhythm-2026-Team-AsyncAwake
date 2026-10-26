import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_error
import lightgbm as lgb
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
train = pd.read_csv(DATA / 'train.csv')
test = pd.read_csv(DATA / 'test.csv')

def build_features(df):
    d = df.copy()

    # --- 1. Sign & Refund Regime ---
    d['is_refund'] = (d['improvement_surcharge'] < 0).astype(int)
    d['sign'] = np.where(d['improvement_surcharge'] < 0, -1.0, 1.0)
    d['is_wallet_missing'] = d['RatecodeID'].isna().astype(int)

    # --- 2. Exact Vendor-Aware Surcharges & Clean Extra ---
    cong = d['congestion_surcharge'].fillna(0.0)
    air = d['Airport_fee'].fillna(0.0)

    # VendorID == 0 (CMT) already embeds congestion_surcharge and Airport_fee inside 'extra'
    d['true_surcharges'] = np.where(
        d['VendorID'] == 0,
        d['extra'] + d['tolls_amount'] + d['improvement_surcharge'],
        d['extra'] + d['tolls_amount'] + d['improvement_surcharge'] + cong + air
    )
    d['naive_surcharges'] = d['extra'] + d['tolls_amount'] + d['improvement_surcharge'] + cong + air

    # Recover true un-bundled extra surcharge ($0=Day, $1=Night, $2.5=Rush, +$5=LGA)
    d['clean_extra'] = np.where(d['VendorID'] == 0, d['extra'] - cong - air, d['extra'])
    d['abs_clean_extra'] = d['clean_extra'].abs()
    d['has_lga_surcharge'] = (d['abs_clean_extra'] >= 4.5).astype(int)
    d['true_tod_extra'] = np.where(d['abs_clean_extra'] >= 4.5, d['abs_clean_extra'] - 5.0, d['abs_clean_extra'])
    d['is_true_rush_extra'] = (np.isclose(d['true_tod_extra'], 2.5)).astype(int)
    d['is_true_night_extra'] = (np.isclose(d['true_tod_extra'], 1.0)).astype(int)

    # --- 3. De-noised Tip & Credit Card Inverse Meter Sensor ---
    zero_tip_mask = d['payment_type'].isin(['Cash', 'UPI', 'unknown'])
    d['zero_tip_type'] = zero_tip_mask.astype(int)

    # Expected value and bounds of true_tip given Uniform(0, 5) noise
    # If tip_amount < 5.0, conditional expectation of Uniform(0,5) giventrue_tip >= 0 is shifted
    d['est_tip_expected'] = np.where(
        zero_tip_mask, 0.0,
        np.where(d['tip_amount'] >= 5.0, d['tip_amount'] - 2.5, d['tip_amount'] / 2.0)
    )
    d['est_tip_lower'] = np.where(zero_tip_mask, 0.0, np.clip(d['tip_amount'] - 5.0, 0.0, None))
    d['est_tip_upper'] = np.where(zero_tip_mask, 0.0, d['tip_amount'])
    d['is_tip_under_5'] = ((~zero_tip_mask) & (d['tip_amount'] < 5.0)).astype(int)

    # Physics Base Fare Proxy (Ratecode 2 = $70 flat + $0.50 MTA = $70.50; Ratecode 1 = $3.50 + ~$2.80/mi)
    rc = d['RatecodeID'].fillna(1.0)
    d['is_rc1'] = (rc == 1.0).astype(int)
    d['is_rc2'] = (rc == 2.0).astype(int)
    d['is_rc3'] = (rc == 3.0).astype(int)
    d['is_rc4'] = (rc == 4.0).astype(int)
    d['is_rc5'] = (rc == 5.0).astype(int)
    d['is_rc99'] = (rc == 99.0).astype(int)

    # Minimum possible meter fare from distance alone (5 units/mile * $0.70 = $3.50/mile + $3.50 initial)
    d['min_meter_fare_mta'] = d['sign'] * (3.50 + 3.50 * d['trip_distance'])
    d['est_fare_mta'] = np.where(
        rc == 2.0,
        d['sign'] * 70.50,
        d['sign'] * (3.50 + 4.10 * d['trip_distance'])
    )

    # Deterministic Baseline Proxy for Residual Learning
    d['deterministic_proxy'] = d['est_fare_mta'] + d['true_surcharges'] + d['est_tip_expected']

    # Inverse Tip Sensor: If passenger tipped 20% on Credit Card, what was the pre-tip total?
    d['tip_implied_pre_tip_mid'] = np.where(zero_tip_mask, 0.0, d['est_tip_expected'] / 0.20)
    d['tip_implied_pre_tip_min'] = np.where(zero_tip_mask, 0.0, d['est_tip_lower'] / 0.20)
    d['tip_implied_fare_mta_mid'] = np.where(zero_tip_mask, 0.0, d['tip_implied_pre_tip_mid'] - d['true_surcharges'])
    d['tip_implied_fare_mta_min'] = np.where(zero_tip_mask, 0.0, d['tip_implied_pre_tip_min'] - d['true_surcharges'])

    # Excess tip over expected 20% of distance-based fare (detects heavy traffic or negotiated high fares!)
    expected_pre_tip = d['est_fare_mta'] + d['true_surcharges']
    d['expected_20pct_tip'] = np.where(zero_tip_mask, 0.0, 0.20 * np.clip(expected_pre_tip, 0, None))
    d['tip_minus_expected_20pct'] = np.where(
        zero_tip_mask, 0.0, d['est_tip_expected'] - d['expected_20pct_tip']
    )
    # Check if a 0% tip or 20% tip falls inside the feasible [tip_amount - 5, tip_amount] window
    d['can_be_zero_tip'] = ((d['tip_amount'] <= 5.0)).astype(int)
    d['dist_from_20pct_window'] = np.where(
        zero_tip_mask, 0.0,
        np.maximum(0.0, d['est_tip_lower'] - d['expected_20pct_tip']) +
        np.maximum(0.0, d['expected_20pct_tip'] - d['est_tip_upper'])
    )

    # --- 4. De-noised Temporal & Speed Features ---
    pu_dt = pd.to_datetime(d['tpep_pickup_datetime'])
    do_dt = pd.to_datetime(d['tpep_dropoff_datetime'])
    d['diff_sec'] = (do_dt - pu_dt).dt.total_seconds()
    d['abs_diff_sec'] = d['diff_sec'].abs()

    # Since diff_sec = real_duration + Triangular(-7200s, +7200s), clip extreme jitter
    d['diff_sec_clipped'] = d['diff_sec'].clip(-7200, 14400)
    # Expected duration from distance (~12 mph average in NYC = 300 sec/mile)
    d['est_duration_sec'] = 300.0 * d['trip_distance']
    d['duration_residual_sec'] = d['diff_sec_clipped'] - d['est_duration_sec']

    # Midpoint timestamp (variance of (U1 + U2)/2 is half the variance of U1 alone!)
    mid_dt = pu_dt + pd.to_timedelta(d['diff_sec'] / 2.0, unit='s')
    d['mid_hour'] = mid_dt.dt.hour + mid_dt.dt.minute / 60.0
    d['mid_hour_sin'] = np.sin(2 * np.pi * d['mid_hour'] / 24.0)
    d['mid_hour_cos'] = np.cos(2 * np.pi * d['mid_hour'] / 24.0)
    d['mid_dow'] = mid_dt.dt.dayofweek
    d['pu_hour'] = pu_dt.dt.hour + pu_dt.dt.minute / 60.0
    d['do_hour'] = do_dt.dt.hour + do_dt.dt.minute / 60.0

    # Distance & Non-linear transformations
    d['signed_distance'] = d['sign'] * d['trip_distance']
    d['log_distance'] = np.log1p(d['trip_distance'])
    d['sqrt_distance'] = np.sqrt(d['trip_distance'])
    d['is_zero_distance'] = (d['trip_distance'] == 0).astype(int)
    d['is_very_short_dist'] = (d['trip_distance'] < 0.2).astype(int)
    d['has_tolls'] = (d['tolls_amount'].abs() > 0).astype(int)

    # Categorical encodings
    d['RatecodeID_filled'] = d['RatecodeID'].fillna(-1.0)
    d['passenger_count_filled'] = d['passenger_count'].fillna(-1.0)
    d['congestion_filled'] = d['congestion_surcharge'].fillna(-99.0)
    d['airport_filled'] = d['Airport_fee'].fillna(-99.0)
    d['store_and_fwd_flag'] = d['store_and_fwd_flag'].fillna('M').map({'N': 0, 'Y': 1, 'M': -1})
    d['payment_type_cat'] = d['payment_type'].map({
        'Credit Card': 0, 'Cash': 1, 'Wallet': 2, 'unknown': 3, 'UPI': 4
    }).fillna(-1).astype(int)

    drop_cols = ['tpep_pickup_datetime', 'tpep_dropoff_datetime', 'payment_type']
    return d.drop(columns=drop_cols)

train_df = build_features(train)
test_df = build_features(test)

feature_cols = [c for c in train_df.columns if c not in ['id', 'total_amount']]
X = train_df[feature_cols].copy()
y = train_df['total_amount'].values
proxy_train = train_df['deterministic_proxy'].values
y_resid = y - proxy_train  # Train models on the residual!

X_test = test_df[feature_cols].copy()
proxy_test = test_df['deterministic_proxy'].values

# 10-Fold Cross-Validation with Multi-Model & Multi-Loss Ensembling
kf = KFold(n_splits=10, shuffle=True, random_state=42)

model_names = ['lgb_l2', 'lgb_huber', 'xgb_l2', 'xgb_huber', 'cat_l2', 'cat_huber']
oof_preds = {m: np.zeros(len(train)) for m in model_names}
test_preds = {m: np.zeros(len(test)) for m in model_names}

for fold, (trn_idx, val_idx) in enumerate(kf.split(X, y)):
    X_tr, y_tr = X.iloc[trn_idx], y_resid[trn_idx]
    X_va, y_va = X.iloc[val_idx], y_resid[val_idx]

    # 1. LightGBM L2 (RMSE)
    m_lgb_l2 = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=3000,
        learning_rate=0.015,
        num_leaves=23,
        max_depth=6,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=42 + fold,
        n_jobs=-1,
        verbose=-1
    )
    m_lgb_l2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_preds['lgb_l2'][val_idx] = proxy_train[val_idx] + m_lgb_l2.predict(X_va)
    test_preds['lgb_l2'] += (proxy_test + m_lgb_l2.predict(X_test)) / kf.n_splits

    # 2. LightGBM Huber (Robust to meter outliers)
    m_lgb_hub = lgb.LGBMRegressor(
        objective='huber',
        alpha=6.0,
        n_estimators=3000,
        learning_rate=0.015,
        num_leaves=23,
        max_depth=6,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=142 + fold,
        n_jobs=-1,
        verbose=-1
    )
    m_lgb_hub.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_preds['lgb_huber'][val_idx] = proxy_train[val_idx] + m_lgb_hub.predict(X_va)
    test_preds['lgb_huber'] += (proxy_test + m_lgb_hub.predict(X_test)) / kf.n_splits

    # 3. XGBoost L2
    m_xgb_l2 = XGBRegressor(
        objective='reg:squarederror',
        n_estimators=3000,
        learning_rate=0.015,
        max_depth=5,
        min_child_weight=15,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=42 + fold,
        n_jobs=-1,
        early_stopping_rounds=100
    )
    m_xgb_l2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    oof_preds['xgb_l2'][val_idx] = proxy_train[val_idx] + m_xgb_l2.predict(X_va)
    test_preds['xgb_l2'] += (proxy_test + m_xgb_l2.predict(X_test)) / kf.n_splits

    # 4. XGBoost Pseudo-Huber
    m_xgb_hub = XGBRegressor(
        objective='reg:pseudohubererror',
        huber_slope=6.0,
        n_estimators=3000,
        learning_rate=0.015,
        max_depth=5,
        min_child_weight=15,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=142 + fold,
        n_jobs=-1,
        early_stopping_rounds=100
    )
    m_xgb_hub.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    oof_preds['xgb_huber'][val_idx] = proxy_train[val_idx] + m_xgb_hub.predict(X_va)
    test_preds['xgb_huber'] += (proxy_test + m_xgb_hub.predict(X_test)) / kf.n_splits

    # 5. CatBoost L2
    m_cat_l2 = CatBoostRegressor(
        loss_function='RMSE',
        iterations=3500,
        learning_rate=0.025,
        depth=6,
        l2_leaf_reg=8.0,
        random_seed=42 + fold,
        verbose=False
    )
    m_cat_l2.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=100, verbose=False)
    oof_preds['cat_l2'][val_idx] = proxy_train[val_idx] + m_cat_l2.predict(X_va)
    test_preds['cat_l2'] += (proxy_test + m_cat_l2.predict(X_test)) / kf.n_splits

    # 6. CatBoost Huber
    m_cat_hub = CatBoostRegressor(
        loss_function='Huber:delta=6.0',
        iterations=3500,
        learning_rate=0.025,
        depth=6,
        l2_leaf_reg=8.0,
        random_seed=142 + fold,
        verbose=False
    )
    m_cat_hub.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=100, verbose=False)
    oof_preds['cat_huber'][val_idx] = proxy_train[val_idx] + m_cat_hub.predict(X_va)
    test_preds['cat_huber'] += (proxy_test + m_cat_hub.predict(X_test)) / kf.n_splits

# Stack with Ridge Regression
oof_matrix = np.column_stack([oof_preds[m] for m in model_names])
test_matrix = np.column_stack([test_preds[m] for m in model_names])

meta = RidgeCV(alphas=np.logspace(-2, 4, 50))
meta.fit(oof_matrix, y)
oof_blend = meta.predict(oof_matrix)
final_test_preds = meta.predict(test_matrix)

# Exact Post-Processing Rule for RatecodeID == 2.0 (JFK Flat Rate) with Zero-Tip Payment Types
# When RatecodeID == 2.0 and payment_type in ['Cash', 'UPI', 'unknown'] and trip_distance > 0,
# total_amount is deterministically sign * 70.50 + true_surcharges
rc2_zero_tip_train = (train['RatecodeID'] == 2.0) & (train['payment_type'].isin(['Cash', 'UPI', 'unknown'])) & (train['trip_distance'] > 1.0)
oof_blend_post = np.where(rc2_zero_tip_train, train_df['deterministic_proxy'], oof_blend)

rc2_zero_tip_test = (test['RatecodeID'] == 2.0) & (test['payment_type'].isin(['Cash', 'UPI', 'unknown'])) & (test['trip_distance'] > 1.0)
final_test_preds = np.where(rc2_zero_tip_test, test_df['deterministic_proxy'], final_test_preds)

for m in model_names:
    print(f"OOF RMSE [{m}]: {root_mean_squared_error(y, oof_preds[m]):.4f}")
print(f"OOF RMSE [Stacked Ensemble]: {root_mean_squared_error(y, oof_blend):.4f}")
print(f"OOF RMSE [With Exact Post-Processing]: {root_mean_squared_error(y, oof_blend_post):.4f}")

# Save Submission
sub = pd.DataFrame({
    'id': test['id'],
    'total_amount': np.round(final_test_preds, 2)
})
RESULTS.mkdir(parents=True, exist_ok=True)
sub.to_csv(RESULTS / 'submission_model4.csv', index=False)
print(f"Saved optimized {RESULTS / 'submission_model4.csv'}!")
