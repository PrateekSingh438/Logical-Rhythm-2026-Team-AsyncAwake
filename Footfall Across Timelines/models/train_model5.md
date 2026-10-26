# Footfall Model 5: stronger attendance anchors and residual blend

**Script:** [`train_model5.py`](train_model5.py)<br>
**Latest local validation ensemble RMSE:** 21.2417<br>
**Submission:** [`../results/submission_model5.csv`](../results/submission_model5.csv)

## Purpose

Model 5 is the latest Footfall experiment. It improves the historical anchor used by Models 2–4 and trains residual learners to correct that anchor. It forecasts daily audience for each theatre/date row up to the test horizon while respecting the information cutoff at each forecast origin.

## Attendance anchors

The script starts by cleaning duplicate visits and aligning the weekday labels. It builds the known open-date schedule from the visits and test tables, then separates normal history from selected holiday anomalies. Per-theatre attendance is winsorized using a robust upper quantile. The anchor set combines a composite theatre prior with several weekday estimates: power-weighted history, direct recent-weekday means, and cleaned/deseasonalized weekday means. Shrinkage pulls sparse weekday estimates toward steadier theatre or platform values.

## Context and residual learners

The feature builder includes calendar and forecast-horizon terms, theatre metadata, gaps to the previous and next scheduled show, open-theatre counts and their weekday ratio, recent attendance levels and trends, and BookNow/CinePOS booking evidence. Where a theatre has little attendance history, booking-derived conversions and area/type group priors provide a fallback. Learners predict the error relative to the attendance anchor; the script also trains a log-ratio component and an absolute-error component to give the blend different loss behavior. Ridge, HistGradientBoosting, LightGBM, CatBoost, and XGBoost components are used when available.

## Validation, ensemble, and output

One chronological 53-day window (2023-09-23 through 2023-11-14) supplies validation predictions. A constrained optimizer selects non-negative blend weights, with a small regularization term to avoid unnecessarily concentrated weights. In the latest run the ensemble RMSE was **21.2417**, improving on the individual anchor and component scores printed during that run. The model then rebuilds training examples from multiple historical origins, fits the selected components through the final history date, and predicts the test schedule. The CSV has 37,185 rows and is written to `results/submission_model5.csv`.

Treat 21.2417 as a local validation result tied to this script's selected dates and preprocessing; it is not a leaderboard score. The other documented versions use different validation windows, so the lower number alone does not establish a better model. Model 2 remains the designated recommendation until a like-for-like comparison is run.

## Code path

Trace `load_data`, `clean_history_at_origin`, `build_features`, `build_train_blocks`, `fit_and_predict`, and `main()`. The default input directory is this project's `data/`; set `KAGGLE_DATA_DIR` only when the same input files live elsewhere.
