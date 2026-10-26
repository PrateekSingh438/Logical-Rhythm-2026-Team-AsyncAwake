# Portal Model 3: rate interactions and route-pair experiment

**Script:** [`train_model3.py`](train_model3.py)<br>
**Primary submission:** [`../results/submission_model3.csv`](../results/submission_model3.csv)

## What it changes

Model 3 builds on Model 1's neural fare pipeline. It adds explicit distance-by-rate-code and duration-by-rate-code features so the same trip distance can have different effects under different fare regimes. It can also add a categorical pickup/drop-off zone-pair feature. A route pair can capture repeated origin/destination patterns that are not represented by distance alone.

## Ablations and blends

The `--rate-only` switch removes the high-cardinality zone-pair category while retaining the rate interactions. This is an ablation: it isolates whether the route-pair feature adds useful signal. `--validate` evaluates a deterministic holdout and compares Model 3 with the Model 1 reference. A normal run averages multiple seeds and writes the Model 3 submission. If Model 1's file is present with matching IDs and row order, the script also creates separate blends so they do not replace either model's original predictions.

The checked-in blend files use several proportions of Model 1 and Model 3, including route-pair and rate-only candidates. Their scores are specific to the experiment recorded in the project notes; the noted four-fold comparison is not directly comparable with Models 5–7 unless the validation rows and protocol match.

## Output and implementation

The main output is `results/submission_model3.csv`. Optional run outputs have explicit `submission_model3_*` names. `prepare_v3` adds the interaction columns and category; the implementation delegates feature encoding, neural fitting, and rare-rate specialists to `train_model1.py`. The blend writer verifies that both submission ID sequences match before averaging.

## How to study it

Trace `prepare_v3`, `validate`, `train_submission`, and `write_blend_candidates`. Compare `--rate-only` against the full feature set to understand why an interaction should be retained only when its validation result supports it.
