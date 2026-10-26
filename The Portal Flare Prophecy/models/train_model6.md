# Portal Model 6: refined tip inference and fare rules

**Script:** [`train_model6.py`](train_model6.py)<br>
**Submission:** [`../results/submission_model6.csv`](../results/submission_model6.csv)

## What changed from Model 5

Model 6 keeps the fare-physics baseline and residual-ensemble structure but refines tip inference and the JFK treatment. It tests whether a recorded credit-card tip is consistent with a common 20% preset and uses the resulting bounded/noisy tip estimate to improve its baseline. It applies the flat JFK baseline to all Ratecode 2 trips after the learned residual is added.

## Feature engineering

The script moves refunds to a positive-fare working space, removes duplicate surcharge accounting for Vendor 0, and recovers the time-of-day component from the recorded extra. It distinguishes cash-like or unknown payments, where the tip is treated as zero, from credit-card observations that can provide information about the fare. Rate-specific formulas form a distance-based fare estimate, which is combined with surcharges and the inferred tip. Duration, time, distance, and categorical trip information remain available to the residual learners.

## Residual training

As in Model 5, the residual target is the signed fare minus the hand-built baseline in the positive-fare convention. Ten folds generate OOF estimates. LightGBM Huber and L2, XGBoost pseudo-Huber, and CatBoost Huber components are blended with fixed weights. Corrupted meter residuals are filtered from each training fold only. The exact JFK rule is applied after predictions are converted back to the original sign.

## Run and interpretation

Run from the Portal project root with `python models/train_model6.py`. The script reads `data/train.csv` and `data/test.csv` and writes `results/submission_model6.csv`. Project notes record OOF RMSE **5.1895** versus **6.0364** for its formula-only baseline on the same ten-fold setup. Keep those scores tied to that run and fold protocol; the prediction CSV does not contain the score.

## Code path

Inspect `engineer_features`, then the ten-fold learner loop, signed reconstruction, and exact Ratecode 2 override.
