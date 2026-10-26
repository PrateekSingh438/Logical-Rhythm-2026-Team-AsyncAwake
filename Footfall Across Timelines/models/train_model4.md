# Footfall Model 4: iterative calendar decomposition and robust blend

**Script:** [`train_model4.py`](train_model4.py)<br>
**Submission:** [`../results/submission_model4.csv`](../results/submission_model4.csv)<br>
**Latest local validation run:** ensemble RMSE 21.5486 across two chronological windows.

## Purpose

Model 4 estimates attendance through a structured prior and then blends several models that correct the prior. Its main design is an iterative multiplicative decomposition: observed attendance depends on the theatre's base popularity, its weekday shape, and a date-level platform factor. The decomposition is performed using only observations available through each forecast origin.

## Cleaning and schedule signals

The loader averages duplicate visits by theatre and date, constructs the combined historic/test open-date schedule, and merges BookNow/CinePOS theatre metadata and booking records. It calculates the gap to the previous and next show, whether a theatre was closed on adjacent dates, how many theatres are open, and the change from the typical open count for that weekday. Specific holiday and closure windows receive separate treatment.

## Three-step iterative decomposition

`iterative_decompose` caps extreme attendance per theatre using a non-anomaly 95th percentile. It estimates a platform-wide weekday pattern, then iterates three updates: (1) infer a date-specific platform multiplier from theatres' attendance relative to their baseline, (2) estimate each theatre's local level in overlapping 21-day blocks while shrinking toward its longer history, and (3) update the theatre-specific weekday shape with exponential time decay. Holiday dates use wider multiplier bounds because their movements are larger. The resulting cleaned history is the base for forecasting features.

## Forecast features and ensemble

`build_features` adds attendance summaries at several recency scales, weekday-specific medians and means, trend ratios, schedule and calendar fields, theatre attributes, and booking-to-attendance estimates for theatres with sparse history. Sparse estimates are shrunk toward platform or area/type priors. The learners include Ridge and HistGradientBoosting residual models, a log-ratio model with smearing, an absolute-error learner, and optional LightGBM, CatBoost, and XGBoost models.

## Validation and result

Two post-expansion 53-day validation windows are scored. The script fits non-negative blend weights on their combined predictions, then builds multiple-origin training data through 2024-01-06 and predicts the test rows. The latest run reported **21.5486 RMSE** and selected mostly CatBoost, Ridge residual, log-ratio HGB, HGB absolute-error, LightGBM, and a small composite-prior weight. The generated file has 37,185 predictions. This local score is protocol-specific and does not replace Model 2's current recommended status.

## Code path

Start at `main()`, then inspect `load_and_clean`, `iterative_decompose`, `build_features`, `build_train_blocks`, and `fit_and_predict`. The script writes the final CSV to `results/submission_model4.csv`; `KAGGLE_DATA_DIR` may point to a separate directory containing the input CSVs.
