# Footfall Model 2: deseasonalized residual ensemble

**Script:** [`train_model2.py`](train_model2.py)<br>
**Status:** current recommended Footfall model.<br>
**Submission:** [`../results/submission_model2.csv`](../results/submission_model2.csv)<br>
**Recorded validation ensemble RMSE:** 21.3354 on the project's selected chronological validation windows.

## Why this version exists

Model 2 changes the training examples and historical features to better match the test period. Broad seasonal surges can distort recent averages, one unusually large attendance value can dominate a theatre's history, and theatres were added during the dataset period. The model addresses those effects before fitting its learners.

## History preparation

`prepare_deseasonalized_and_winsorized_history` estimates shared holiday effects and removes them when constructing baseline attendance features. It caps extreme per-theatre observations rather than discarding the affected rows. The cleaned history is then used to calculate weekday and rolling summaries. The model restricts training origins to the later, more stable theatre-coverage period so the model does not mistake the expansion in the number of theatres for normal attendance behavior.

## Forecast rows and predictors

Each training block is built as if a forecast were issued at a specific origin. Features include theatre and weekday history, rolling and exponentially weighted attendance summaries, calendar and horizon information, booking pace, theatre attributes, and smoothed fallbacks for theatres with sparse history. Booking records are cut off at the origin. The training builder also reuses a shared seasonal adjustment for the New Year interval so an unusual period does not create misleading recent-history statistics.

## Learners and ensemble

The script measures historical priors first, then trains residual and log-scale learners. Residual models estimate the correction to a strong attendance prior. Log1p models estimate a multiplicative change; a Duan smearing factor corrects the average when log predictions are converted back to counts. Ridge, HistGradientBoosting, LightGBM, CatBoost, and XGBoost components are used when installed. Validation predictions are blended with non-negative weights, and the chosen pipeline is retrained for the test schedule.

## Validation and output

Two chronological 53-day windows provide the validation predictions used for model comparison and blend fitting. The logged ensemble RMSE is **21.3354** and the submission contains 37,185 rows. Treat the score as specific to those dates and this validation protocol; it is not a public leaderboard score. The script verifies output identifiers and row count before writing `results/submission_model2.csv`.

## Code path

Read `main()`, `prepare_deseasonalized_and_winsorized_history`, `build_features_from_origin`, `build_clean_multi_origin_training_set`, `train_and_evaluate_models`, `optimize_ensemble_weights`, and `verify_and_save_submission` in that order.
