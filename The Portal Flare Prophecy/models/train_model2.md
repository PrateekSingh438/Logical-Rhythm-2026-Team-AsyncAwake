# Portal Model 2: fare formula with cross-fitted residual stacking

**Script:** [`train_model2.py`](train_model2.py)<br>
**Submission:** [`../results/submission_model2.csv`](../results/submission_model2.csv)

## Main idea

Model 2 starts with a rule-based meter estimate and trains models on the remaining error. `compute_physics_baseline_and_features` derives fare-related quantities from distance, trip duration, rate code, surcharges, tip information, and route context. For every training row, the residual is its observed fare minus that baseline.

## Fold-safe grouped information

The script forms smoothed group statistics for useful categories and interactions, including rate code, payment type, pickup/drop-off locations, and zone pairs. These target-derived statistics must be fitted without using a row's own target. `add_fold_target_encodings` and the fold model fit therefore keep the training-side grouping information separate from held-out rows.

## Residual learners and stack

Several tree families and a compact residual MLP estimate the error left by the baseline. Fold-held-out predictions are collected for training rows and combined by a regularized, non-negative ridge stack. This is stacking: the final combiner learns which component predictions are useful while seeing predictions generated without fitting that component on the same rows. Final test predictions average the fitted fold models and are added to the fare baseline.

## Run and interpretation

Run `python models/train_model2.py` from the project folder; the data and result paths are anchored to the project. The output is `results/submission_model2.csv`. The repository does not record a validation score on a clearly stated protocol for this version, so its CSV should be treated as predictions rather than evidence of a numeric ranking.

## Code path

Read `compute_physics_baseline_and_features`, `add_fold_target_encodings`, `fit_predict_mlp`, and `fit_predict_fold_models`, then follow `validate` or `train_submission` into the fold stack.
