import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error
import lightgbm as lgb
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

# Paths are anchored to this project so the script works from any current directory.
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'

# 1. Load Data
train = pd.read_csv(DATA / 'train.csv')
test = pd.read_csv(DATA / 'test.csv')

def engineer_features(df):
    d = df.copy()

    # 1. Sign Normalization (Refunds have improvement_surcharge < 0)
    d['sign'] = np.where(d['improvement_surcharge'] < 0, -1.0, 1.0)

    d['extra_pos'] = d['sign'] * d['extra']
    d['tolls_pos'] = d['sign'] * d['tolls_amount']
    d['imp_pos'] = d['sign'] * d['improvement_surcharge']
    d['cong_pos'] = d['sign'] * d['congestion_surcharge'].fillna(0.0)
    d['air_pos'] = d['sign'] * d['Airport_fee'].fillna(0.0)

    # 2. Vendor 0 Surcharge Double-Counting Fix
    d['true_surcharges'] = np.where(
        d['VendorID'] == 0,
        d['extra_pos'] + d['tolls_pos'] + d['imp_pos'],
        d['extra_pos'] + d['tolls_pos'] + d['imp_pos'] + d['cong_pos'] + d['air_pos']
    )
    d['clean_extra'] = np.where(
        d['VendorID'] == 0,
        d['extra_pos'] - d['cong_pos'] - d['air_pos'],
        d['extra_pos']
    )
    d['has_lga_fee'] = (d['clean_extra'] >= 4.5).astype(int)
    d['tod_extra'] = np.where(d['clean_extra'] >= 4.5, d['clean_extra'] - 5.0, d['clean_extra'])

    # 3. De-noised Tip & Bayesian Tip Window
    rc = d['RatecodeID'].fillna(-1.0)
    zero_tip_mask = d['payment_type'].isin(['Cash', 'UPI', 'unknown']) | (rc == 99.0)
    d['zero_tip_flag'] = zero_tip_mask.astype(int)

    d['clean_tip'] = np.where(
        zero_tip_mask, 0.0,
        np.where(d['tip_amount'] >= 5.0, d['tip_amount'] - 2.5, d['tip_amount'] * 0.36)
    )
    d['tip_lower_bound'] = np.where(zero_tip_mask, 0.0, np.clip(d['tip_amount'] - 5.0, 0.0, None))

    # 4. Ratecode-Specific Base Fare Physics
    dist = d['trip_distance']
    dist_fare = np.select(
        [
            rc == 2.0,
            rc == 3.0,
            rc == 4.0,
            rc == 5.0,
            rc == 99.0,
            rc == -1.0
        ],
        [
            70.50,
            np.where(dist <= 0.05, 23.50, 23.50 + 4.05 * dist),
            np.where(dist <= 0.05, 8.00, 3.50 + 5.25 * dist),
            np.where(dist <= 0.50, 36.00, 6.00 + 5.00 * dist),
            np.where(dist <= 0.05, 38.00, 15.00 + 2.35 * dist),
            np.where(dist <= 0.05, 28.00, 5.50 + 3.35 * dist)
        ],
        default=np.where(dist <= 0.05, 14.00, 3.50 + 4.00 * dist)
    )

    d['dist_pre_tip'] = dist_fare + d['true_surcharges']

    # Shrink tip noise when 20% of pre_tip falls inside [tip_amount - 5, tip_amount]
    tip_20 = 0.20 * d['dist_pre_tip']
    in_win_20 = (~zero_tip_mask) & (tip_20 >= d['tip_amount'] - 5.0) & (tip_20 <= d['tip_amount'])
    d['in_win_20'] = in_win_20.astype(int)

    d['clean_tip'] = np.where(
        (rc == 2.0) & in_win_20,
        0.65 * tip_20 + 0.35 * d['clean_tip'],
        np.where(in_win_20, 0.15 * tip_20 + 0.85 * d['clean_tip'], d['clean_tip'])
    )

    d['dist_based_total'] = d['dist_pre_tip'] + d['clean_tip']

    # Tip-Implied Total (20% preset button inversion: 1.20 / 0.20 = 6.0, empirically 5.95)
    d['tip_implied_total'] = np.where(zero_tip_mask, 0.0, 5.95 * d['clean_tip'])
    d['tip_ratio_to_dist'] = np.where(zero_tip_mask, 0.0, d['clean_tip'] / np.maximum(d['dist_pre_tip'], 1.0))
    d['tip_vs_dist_gap'] = np.where(zero_tip_mask, 0.0, d['tip_implied_total'] - d['dist_based_total'])
    d['excess_guaranteed'] = np.where(
        zero_tip_mask, 0.0,
        np.maximum(0.0, 5.0 * d['tip_lower_bound'] - d['dist_pre_tip'])
    )

    # Exact Baseline Assignment:
    # - RC 4 & RC 5 with Credit Card tip > 12% of dist_pre_tip: follow 5.95 * clean_tip closely
    # - RC 1, 2, 3, 99, -1: anchor strictly to dist_based_total (never pollute RC 1 with raw tip multiplication)
    rc4_tipped = (rc == 4.0) & (~zero_tip_mask) & (d['tip_ratio_to_dist'] > 0.12)
    rc5_tipped = (rc == 5.0) & (~zero_tip_mask) & (d['tip_amount'] >= 5.0)

    d['baseline_pos'] = np.select(
        [
            rc == 2.0,
            rc4_tipped,
            rc5_tipped
        ],
        [
            d['dist_based_total'],
            0.75 * d['tip_implied_total'] + 0.25 * d['dist_based_total'],
            0.80 * d['tip_implied_total'] + 0.20 * d['dist_based_total']
        ],
        default=d['dist_based_total']
    )

    # 5. Kinematics & Temporal Features
    pu = pd.to_datetime(d['tpep_pickup_datetime'])
    do = pd.to_datetime(d['tpep_dropoff_datetime'])
    d['diff_sec'] = (do - pu).dt.total_seconds().clip(-7200, 14400)
    d['abs_diff_sec'] = d['diff_sec'].abs()
    d['duration_minus_expected'] = d['diff_sec'] - (280.0 * dist)

    mid = pu + pd.to_timedelta(d['diff_sec'] / 2.0, unit='s')
    d['mid_hour'] = mid.dt.hour + mid.dt.minute / 60.0
    d['mid_dow'] = mid.dt.dayofweek

    d['is_zero_dist'] = (dist <= 0.05).astype(int)
    d['RatecodeID'] = rc
    d['passenger_count'] = d['passenger_count'].fillna(-1.0)
    d['payment_type'] = d['payment_type'].astype('category')

    drop_cols = [
        'tpep_pickup_datetime', 'tpep_dropoff_datetime', 'store_and_fwd_flag',
        'extra', 'tolls_amount', 'improvement_surcharge', 'congestion_surcharge', 'Airport_fee'
    ]
    return d.drop(columns=drop_cols)

train_df = engineer_features(train)
test_df = engineer_features(test)

feature_cols = [c for c in train_df.columns if c not in ['id', 'total_amount', 'baseline_pos', 'sign']]
X = train_df[feature_cols]
X_test = test_df[feature_cols]

y_true = train_df['total_amount'].values
y_pos = train_df['sign'].values * y_true
y_resid = y_pos - train_df['baseline_pos'].values

# 10-Fold Cross-Validation (LightGBM + XGBoost + CatBoost)
kf = KFold(n_splits=10, shuffle=True, random_state=42)
oof_resid = np.zeros(len(train_df))
test_resid = np.zeros(len(test_df))

for fold, (trn_idx, val_idx) in enumerate(kf.split(X, y_resid)):
    # Filter corrupted meter outliers (|resid| > 35) in training folds only
    trn_mask = np.abs(y_resid[trn_idx]) <= 35.0
    X_tr, y_tr = X.iloc[trn_idx][trn_mask], y_resid[trn_idx][trn_mask]
    X_va, y_va = X.iloc[val_idx], y_resid[val_idx]

    # 1. LightGBM Huber
    m_lgb_hub = lgb.LGBMRegressor(
        objective='huber', alpha=3.5,
        n_estimators=3000, learning_rate=0.015,
        num_leaves=23, max_depth=5, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=2.0, reg_lambda=10.0,
        random_state=42 + fold, n_jobs=-1, verbose=-1
    )
    m_lgb_hub.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])

    # 2. LightGBM L2
    m_lgb_l2 = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=3000, learning_rate=0.015,
        num_leaves=15, max_depth=4, min_child_samples=25,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=3.0, reg_lambda=15.0,
        random_state=142 + fold, n_jobs=-1, verbose=-1
    )
    m_lgb_l2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])

    # Numeric copy for XGBoost & CatBoost
    X_tr_num, X_va_num, X_te_num = X_tr.copy(), X_va.copy(), X_test.copy()
    for df_tmp in [X_tr_num, X_va_num, X_te_num]:
        df_tmp['payment_type'] = df_tmp['payment_type'].cat.codes

    # 3. XGBoost Pseudo-Huber
    m_xgb = XGBRegressor(
        objective='reg:pseudohubererror', huber_slope=3.5,
        n_estimators=3000, learning_rate=0.015,
        max_depth=5, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=2.0, reg_lambda=10.0,
        random_state=42 + fold, n_jobs=-1, early_stopping_rounds=100
    )
    m_xgb.fit(X_tr_num, y_tr, eval_set=[(X_va_num, y_va)], verbose=False)

    # 4. CatBoost Huber
    m_cat = CatBoostRegressor(
        loss_function='Huber:delta=3.5',
        iterations=3000, learning_rate=0.025,
        depth=5, l2_leaf_reg=10.0,
        random_seed=42 + fold, verbose=False
    )
    m_cat.fit(X_tr_num, y_tr, eval_set=(X_va_num, y_va), early_stopping_rounds=100, verbose=False)

    oof_resid[val_idx] = (
        0.30 * m_lgb_hub.predict(X_va) +
        0.25 * m_lgb_l2.predict(X_va) +
        0.25 * m_xgb.predict(X_va_num) +
        0.20 * m_cat.predict(X_va_num)
    )

    test_resid += (
        0.30 * m_lgb_hub.predict(X_test) +
        0.25 * m_lgb_l2.predict(X_test) +
        0.25 * m_xgb.predict(X_te_num) +
        0.20 * m_cat.predict(X_te_num)
    ) / kf.n_splits

# Reconstruct signed predictions
oof_preds = train_df['sign'].values * (train_df['baseline_pos'].values + oof_resid)
final_preds = test_df['sign'].values * (test_df['baseline_pos'].values + test_resid)

# Exact Override for RatecodeID == 2.0 (JFK Flat Rate)
oof_preds = np.where(train_df['RatecodeID'] == 2.0, train_df['sign'].values * train_df['baseline_pos'].values, oof_preds)
final_preds = np.where(test_df['RatecodeID'] == 2.0, test_df['sign'].values * test_df['baseline_pos'].values, final_preds)

print(f"OOF RMSE: {root_mean_squared_error(y_true, oof_preds):.4f}")

sub = pd.DataFrame({
    'id': test['id'],
    'total_amount': np.round(final_preds, 2)
})
RESULTS.mkdir(parents=True, exist_ok=True)
sub.to_csv(RESULTS / 'submission_model7.csv', index=False)
print(f"Saved {RESULTS / 'submission_model7.csv'} successfully!")
