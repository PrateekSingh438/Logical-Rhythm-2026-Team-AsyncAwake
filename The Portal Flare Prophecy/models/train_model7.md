# Portal Model 7: refined fare baseline with four-model residual blend

**Script:** [`train_model7.py`](train_model7.py)<br>
**Latest local OOF RMSE:** **5.1579**<br>
**Submission:** [`../results/submission_model7.csv`](../results/submission_model7.csv)

## Model structure

Model 7 retains the signed fare-baseline design used in Models 5 and 6, then trains four complementary residual learners. Refund rows are mapped into a positive-fare space, and the predicted fare is mapped back to the original sign at the end. A rate-specific distance formula plus corrected surcharges and a cleaned tip produces the baseline; the machine-learning target is only the remaining residual.

## Feature and baseline construction

The feature builder accounts for surcharge bundling for Vendor 0, removes likely tip noise, and checks whether a tip-derived total is consistent with fare rules. It creates rate-code-specific distance fares, trip-duration and midpoint time fields, fare/tip ratios, fare-code indicators, and schedule information. The baseline uses the distance-based fare and surcharge estimate, with a stronger tip-derived anchor for selected special fare codes. Ratecode 2 receives an exact JFK flat-fare override after residual predictions are added.

## Learners and fold design

Ten shuffled folds create out-of-fold training predictions and average test predictions across folds. Each fold filters extreme residuals only from its training partition. The residual ensemble contains LightGBM Huber, LightGBM L2, XGBoost pseudo-Huber, and CatBoost Huber components, weighted 30%, 25%, 25%, and 20%. Their different loss functions and tree implementations provide a blend of robust and squared-error behavior.

## Result and run

The latest completed run reported OOF RMSE **5.1579** and generated 2,000 test predictions in `results/submission_model7.csv`. This score is from the script's ten-fold OOF setup; compare it with another model only when its rows, target, and validation procedure match. Run `python models/train_model7.py` from the project root. Paths are anchored to the script, so it reads `data/` and writes `results/` regardless of the current directory.

## Code path

Read `engineer_features`, the ten-fold training and ensemble loop, signed prediction reconstruction, the JFK override, and the final CSV-writing block.
