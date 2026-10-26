# Portal Model 5: signed fare baseline and residual ensemble

**Script:** [`train_model5.py`](train_model5.py)<br>
**Status:** current team-designated Portal model.<br>
**Submission:** [`../results/submission_model5.csv`](../results/submission_model5.csv)

## Main idea

Model 5 encodes much of the taxi fare structure in a deterministic baseline, then learns a correction for the part that remains uncertain. This division lets the learners focus on meter deviations and data noise rather than rediscovering basic fare rules.

## Baseline and feature groups

`engineer_features` first infers the refund sign and moves charge components into a positive-fare convention. It accounts for Vendor 0's bundled congestion and airport fees, reconstructs a clean extra surcharge, and estimates a less noisy tip. A rate-code-specific fare formula estimates the distance fare, then known surcharges and the adjusted tip form a pre-tip or total baseline. Time, duration, trip-distance, rate-code, and payment features help explain the residual.

The exact fare rules distinguish standard metered trips, JFK flat fare, Newark, other special rate codes, negotiated fares, and unknown rate codes. The code also forms a JFK exact override after predictions have been reconstructed.

## Residual ensemble and validation

The signed target is converted into a positive-fare space. Each training target is the difference between that signed total and the engineered baseline. In ten-fold cross-validation, extreme training residuals are filtered within the training fold only. LightGBM Huber and L2 learners plus XGBoost and CatBoost Huber models estimate the residual, and their predictions are averaged with fixed weights. Each row's OOF prediction comes from a fold that excluded it; the test predictions average across folds.

## Output and comparison

Run `python models/train_model5.py` from the Portal project folder. The script prints an OOF RMSE, applies the exact JFK fare rule, and writes `results/submission_model5.csv`. The CSV contains test predictions, not the validation score. Keep the printed score with its fold setup when comparing it with Models 6 or 7. The project currently designates Model 5 as its recommended result.

## Code path

Read `engineer_features` in order, then the `KFold` loop, signed prediction reconstruction, JFK override, and output block.
