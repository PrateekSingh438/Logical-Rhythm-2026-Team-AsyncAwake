# Footfall Model 1: origin-aware multi-horizon ensemble

**Script:** [`train_model1.py`](train_model1.py)<br>
**Submission:** [`../results/submission_model1.csv`](../results/submission_model1.csv)

## Purpose

Model 1 is the first complete Footfall forecasting pipeline. For each test row it predicts the audience count for one theatre and show date. The forecast can be as far as 53 days ahead, so the feature builder reconstructs what could have been known at a historical forecast origin instead of treating the data as an ordinary shuffled regression table.

## Data and preparation

The script reads visit history, the test schedule, the sample submission, BookNow and CinePOS booking records, theatre metadata, the platform mapping between theatre identifiers, and date information from `data/`. It averages duplicate theatre/date visit rows, cleans the tables, and joins the booking and theatre sources through their identifiers. Before 2023-03-01, weekday labels are shifted to account for the calendar alignment change in the source data.

## Feature construction

`build_features_from_origin` receives a forecast origin and a block of future theatre/date rows. It computes time and weekday fields, forecast horizon, recent and historical attendance summaries, weekday-specific levels, bookings known by the origin, and theatre metadata. Booking features are restricted by both booking time and show date, so bookings made after the origin cannot leak into a training row. Empirical Bayes shrinkage pulls estimates from theatres with little history toward platform or group averages, which also gives a fallback for cold-start theatres.

The training builder creates examples at multiple forecast origins and lead times. This teaches the model how its accuracy changes as the horizon grows. The script also compares direct forecasts with a recursive day-by-day strategy; recursive forecasts feed their earlier predictions into later days and can accumulate error.

## Learning and evaluation

The pipeline first scores simple theatre, weekday, and composite historical baselines. It then trains several linear and tree learners and compares their predictions on chronological 53-day validation windows. A non-negative blend is fitted to validation predictions, and the selected learners are retrained using the available history. Keeping the validation dates in order makes the score closer to a real forecast than a random split.

## Output and limits

The final file is written to `results/submission_model1.csv`. Before saving, the script checks row count, identifier uniqueness, identifier order, and agreement with the sample submission. Model 2 later added stronger holiday adjustment, outlier control, and post-expansion training origins; Model 1 is retained as the baseline and experiment history.

## Code path

Start with `main()`, then follow `clean_and_prepare_tables`, `build_features_from_origin`, `build_multi_origin_training_set`, `train_and_evaluate_models`, `optimize_ensemble_weights`, and `verify_and_save_submission`.
