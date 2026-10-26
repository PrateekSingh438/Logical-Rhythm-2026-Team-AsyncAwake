# Portal Model 4: stacked tree fare experiment

**Script:** [`train_model4.py`](train_model4.py)<br>
**Submission:** [`../results/submission_model4.csv`](../results/submission_model4.csv)

## Overview

Model 4 is the earlier fare-physics tree experiment. It builds fare and trip features directly from the taxi records, trains diverse tree learners with ten-fold cross-validation, and uses Ridge regression to combine out-of-fold predictions. It also applies a deterministic JFK flat-fare correction after the learned predictions are reconstructed.

## Fare-aware feature engineering

`build_features` normalizes refund signs so charges and totals can be modeled in a consistent positive-fare convention. It handles vendor-specific surcharge bundling to avoid counting congestion and airport fees twice. It estimates the clean time-of-day extra, separates known surcharges from uncertain fare components, and treats a recorded tip as a noisy observation rather than as an exact fare percentage. Rate code, distance, duration, payment type, location, and time features describe the remaining trip context.

## Cross-validation and stacking

The training loop generates out-of-fold predictions across ten folds for several tree-model families. The Ridge stack is trained on those held-out predictions, reducing the risk of learning from overfit in-sample component outputs. The final component models are fit across the training data and their predictions are passed through the same stack. An exact post-processing rule handles the known JFK flat-fare case.

## Run and limits

Run `python models/train_model4.py` from the project root. Inputs come from `data/`; the result is `results/submission_model4.csv`. This is an experimental submission. Its prediction file has no validation score embedded in it, so compare it only with a score produced using the same validation rows and metric.

## Code path

Start at `build_features`, then follow the fold training, out-of-fold blend fit, exact post-processing, and final submission-writing block near the end of the script.
