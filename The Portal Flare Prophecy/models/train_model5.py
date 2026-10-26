import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error
import lightgbm as lgb
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
train = pd.read_csv(DATA / 'train.csv')
test = pd.read_csv(DATA / 'test.csv')

def engineer_features(df):
    d = df.copy()

    # ---------------------------------------------------------
    # 1. SIGN NORMALIZATION (Fixes refund sign-flip corruption)
    # All refund trips (improvement_surcharge < 0) have negated fees & target.
    # Multiply signed fee columns by `sign` so all rows follow positive physics.
    # ---------------------------------------------------------
    d['sign'] = np.where(d['improvement_surcharge'] < 0, -1.0, 1.0)

    d['extra_pos'] = d['sign'] * d['extra']
    d['tolls_pos'] = d['sign'] * d['tolls_amount']
    d['imp_pos'] = d['sign'] * d['improvement_surcharge']
    d['cong_pos'] = d['sign'] * d['congestion_surcharge'].fillna(0.0)
    d['air_pos'] = d['sign'] * d['Airport_fee'].fillna(0.0)

    # ---------------------------------------------------------
    # 2. VENDOR 0 DOUBLE-COUNTING FIX
    # VendorID == 0 already bundles congestion & airport fees inside 'extra'
    # ---------------------------------------------------------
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

    # ---------------------------------------------------------
    # 3. DE-NOISED TIP & 20% CREDIT CARD INVERSE METER SENSOR
    # Non-CC trips AND Ratecode 99.0 always have $0.00 true tip
    # ---------------------------------------------------------
    rc = d['RatecodeID'].fillna(-1.0)
    zero_tip_mask = d['payment_type'].isin(['Cash', 'UPI', 'unknown']) | (rc == 99.0)
    d['zero_tip_flag'] = zero_tip_mask.astype(int)

    # Expected true tip under Uniform(0, 5) noise
    d['clean_tip'] = np.where(
        zero_tip_mask, 0.0,
        np.where(d['tip_amount'] >= 5.0, d['tip_amount'] - 2.5, d['tip_amount'] * 0.35)
    )
    d['tip_lower_bound'] = np.where(zero_tip_mask, 0.0, np.clip(d['tip_amount'] - 5.0, 0.0, None))

    # When a passenger tips 20% on Credit Card/Wallet, total_amount = 6.0 * true_tip
    d['tip_implied_total'] = np.where(zero_tip_mask, 0.0, 6.0 * d['clean_tip'])
    d['tip_implied_min_total'] = np.where(zero_tip_mask, 0.0, 6.0 * d['tip_lower_bound'])

    # ---------------------------------------------------------
    # 4. RATECODE-SPECIFIC BASE FARE PHYSICS
    # ---------------------------------------------------------
    dist = d['trip_distance']

    # Standard distance+surcharge total for each Ratecode regime:
    # RC 1: $3.50 base + $4.05/mi
    # RC 2: $70.50 flat JFK fare
    # RC 3: Newark ($20 surcharge + $3.50 base + $4.05/mi)
    # RC 4: Nassau/Westchester ($3.50 base + $5.40/mi)
    # RC 5: Negotiated fare (use tip_implied_total when tipped, else ~$45 + $3.50/mi)
    # RC 99: Contract rate ($15.00 + $2.35/mi, no tip)
    # RC -1 (Wallet): E-hail rate ($5.50 + $3.35/mi)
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
            np.where(dist <= 0.05, 3.50, 70.50),
            np.where(dist <= 0.05, 25.00, 23.50 + 4.05 * dist),
            np.where(dist <= 0.05, 10.00, 3.50 + 5.40 * dist),
            np.where(dist <= 0.05, 42.00, 15.00 + 4.20 * dist),
            np.where(dist <= 0.05, 38.00, 15.00 + 2.35 * dist),
            np.where(dist <= 0.05, 28.00, 5.50 + 3.35 * dist)
        ],
        default=np.where(dist <= 0.05, 18.00, 3.50 + 4.05 * dist)
    )

    d['dist_based_total'] = dist_fare + d['true_surcharges'] + d['clean_tip']

    # For RC 4 and RC 5 (and zero-distance tipped trips), when tip_amount >= 5.0,
    # 6.0 * clean_tip directly measures the true negotiated/double-rate total!
    has_strong_tip = (~zero_tip_mask) & (d['tip_amount'] >= 5.0)
    d['baseline_pos'] = np.where(
        has_strong_tip & (rc.isin([4.0, 5.0]) | (dist <= 0.05)),
        0.70 * d['tip_implied_total'] + 0.30 * d['dist_based_total'],
        d['dist_based_total']
    )

    # Difference between tip-implied total and distance-based total (traffic/surge sensor)
    d['tip_vs_dist_gap'] = np.where(zero_tip_mask, 0.0, d['tip_implied_total'] - d['dist_based_total'])

    # ---------------------------------------------------------
    # 5. TEMPORAL & KINEMATIC FEATURES
    # ---------------------------------------------------------
    pu = pd.to_datetime(d['tpep_pickup_datetime'])
    do = pd.to_datetime(d['tpep_dropoff_datetime'])
    d['diff_sec'] = (do - pu).dt.total_seconds().clip(-7200, 14400)
    d['abs_diff_sec'] = d['diff_sec'].abs()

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

# Positive target & residual
y_true = train_df['total_amount'].values
y_pos = train_df['sign'].values * y_true
y_resid = y_pos - train_df['baseline_pos'].values

# 10-Fold Cross Validation
kf = KFold(n_splits=10, shuffle=True, random_state=42)
oof_resid = np.zeros(len(train_df))
test_resid = np.zeros(len(test_df))

for fold, (trn_idx, val_idx) in enumerate(kf.split(X, y_resid)):
    X_tr, y_tr = X.iloc[trn_idx], y_resid[trn_idx]
    X_va, y_va = X.iloc[val_idx], y_resid[val_idx]

    # Model 1: LightGBM Huber (robust to meter anomalies)
    m_lgb_hub = lgb.LGBMRegressor(
        objective='huber', alpha=4.5,
        n_estimators=2500, learning_rate=0.015,
        num_leaves=23, max_depth=5, min_child_samples=15,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0,
        random_state=42 + fold, n_jobs=-1, verbose=-1
    )
    m_lgb_hub.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])

    # Model 2: LightGBM L2 (optimizes directly for RMSE)
    m_lgb_l2 = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=2500, learning_rate=0.015,
        num_leaves=15, max_depth=4, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=2.0, reg_lambda=10.0,
        random_state=142 + fold, n_jobs=-1, verbose=-1
    )
    m_lgb_l2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])

    # Model 3: XGBoost Pseudo-Huber
    X_tr_xgb, X_va_xgb, X_te_xgb = X_tr.copy(), X_va.copy(), X_test.copy()
    for df_tmp in [X_tr_xgb, X_va_xgb, X_te_xgb]:
        df_tmp['payment_type'] = df_tmp['payment_type'].cat.codes

    m_xgb = XGBRegressor(
        objective='reg:pseudohubererror', huber_slope=4.5,
        n_estimators=2500, learning_rate=0.015,
        max_depth=5, min_child_weight=15,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0,
        random_state=42 + fold, n_jobs=-1, early_stopping_rounds=100
    )
    m_xgb.fit(X_tr_xgb, y_tr, eval_set=[(X_va_xgb, y_va)], verbose=False)

    fold_val_pred = (
        0.40 * m_lgb_hub.predict(X_va) +
        0.30 * m_lgb_l2.predict(X_va) +
        0.30 * m_xgb.predict(X_va_xgb)
    )
    oof_resid[val_idx] = fold_val_pred

    test_resid += (
        0.40 * m_lgb_hub.predict(X_test) +
        0.30 * m_lgb_l2.predict(X_test) +
        0.30 * m_xgb.predict(X_te_xgb)
    ) / kf.n_splits

# Reconstruct signed predictions
oof_preds = train_df['sign'].values * (train_df['baseline_pos'].values + oof_resid)
final_preds = test_df['sign'].values * (test_df['baseline_pos'].values + test_resid)

# Exact Override: JFK Flat Rate (Ratecode 2) with zero-tip payment and distance > 0.5
rc2_exact_train = (train_df['RatecodeID'] == 2.0) & (train_df['zero_tip_flag'] == 1) & (train_df['trip_distance'] > 0.5)
oof_preds = np.where(rc2_exact_train, train_df['sign'].values * train_df['baseline_pos'].values, oof_preds)

rc2_exact_test = (test_df['RatecodeID'] == 2.0) & (test_df['zero_tip_flag'] == 1) & (test_df['trip_distance'] > 0.5)
final_preds = np.where(rc2_exact_test, test_df['sign'].values * test_df['baseline_pos'].values, final_preds)

print(f"Baseline Formula Alone OOF RMSE: {root_mean_squared_error(y_true, train_df['sign']*train_df['baseline_pos']):.4f}")
print(f"Improved Ensemble OOF RMSE:      {root_mean_squared_error(y_true, oof_preds):.4f}")

sub = pd.DataFrame({
    'id': test['id'],
    'total_amount': np.round(final_preds, 2)
})
RESULTS.mkdir(parents=True, exist_ok=True)
sub.to_csv(RESULTS / 'submission_model5.csv', index=False)
print(f"Saved {RESULTS / 'submission_model5.csv'} successfully!")
