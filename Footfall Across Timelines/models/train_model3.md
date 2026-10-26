# Footfall Model 3: multiplicative seasonality and schedule features

**Script:** [`train_model3.py`](train_model3.py)<br>
**Submission:** [`../results/submission_model3.csv`](../results/submission_model3.csv)

## Model idea

Model 3 extends the origin-based forecast design with a multiplicative decomposition of attendance and explicit knowledge of each theatre's open/closed schedule. The prediction is easier to model after separating a theatre's typical level, its weekday pattern, and date-specific platform effects.

## Schedule and calendar decomposition

`build_schedule_table` combines historical visit dates with the test schedule. From that complete open-date grid it derives gaps between shows, recent open-day counts, and counts of theatres operating on each date. Comparing a date's open-theatre count with its normal weekday count exposes large holiday closures and reopening patterns.

At each forecast origin, `decompose_history_at_origin` uses only history through that origin. It estimates a shared date factor and theatre-by-weekday factors, iterating between them so that a closure-driven change in which theatres are open is not confused with a true platform-wide audience change. The time-decayed, capped history then feeds multi-scale attendance features and weekday priors.

## Predictors and fit

The forecast rows include the schedule signals, calendar position and horizon, theatre metadata, recent attendance and trends, theatre/weekday decomposition values, and booking-derived predictors. Training blocks are created from multiple historical origins. The pipeline compares historical priors with linear and gradient-boosted residual learners, including a log-scale component with smearing. Validation predictions are blended with non-negative weights.

## Evaluation and output

The script evaluates chronological windows, retrains on history available through the final origin, then predicts the provided test schedule. It checks the expected row count and identifiers before writing `results/submission_model3.csv`. The score should be compared with Model 2 only when both use the same windows and metric rows.

## Code path

Follow `build_schedule_table`, `decompose_history_at_origin`, `build_features_from_origin`, `build_clean_multi_origin_training_set`, and `train_and_evaluate_models`; `main()` coordinates validation, blending, and submission checks.
