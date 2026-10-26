# Portal Model 1: neural fare model with rate specialists

**Script:** [`train_model1.py`](train_model1.py)<br>
**Submission:** [`../results/submission_model1.csv`](../results/submission_model1.csv)

## Goal and prediction structure

The target is a taxi trip's `total_amount`. Model 1 builds numeric and categorical trip features, then asks a PyTorch tabular network to estimate the uncertain fare component. Known charge components are added back to reconstruct the total. This residual-style target keeps the neural network focused on fare behavior that is not already available in the input columns.

## Features and network

`make_features` derives pickup and drop-off time fields, trip duration, distance, and fare-relevant categorical values such as rate code, vendor, and payment type. Categorical values are encoded consistently across training and test rows and represented with learned embeddings inside `FareNet`; the model combines those category vectors with normalized numeric inputs. Multiple random-seed fits are averaged to reduce sensitivity to one initialization.

Ratecode 3 and 4 trips are relatively uncommon. `apply_rate_specialists` fits simpler rate-specific linear distance relationships using only the training rows for the current fit. Their predictions replace the neural residual for those sparse groups, where a small specialist is less prone to instability than a flexible network.

## Validation and run behavior

`--validate` evaluates a deterministic 80/20 holdout. The project notes record a 5.48 RMSE on 1,600 validation trips; this is a local holdout result, not a public leaderboard score. A normal run trains a three-seed ensemble using `data/train.csv` and `data/test.csv`, then writes `results/submission_model1.csv`.

## How to study the implementation

Follow `make_features`, `encode_categories`, `preprocess_numeric`, `FareNet`, and `fit_predict`. Then trace `apply_rate_specialists` into `validate` and `train_submission`. Compare its neural residual design with Model 2's formula-plus-tree stack and Model 5's explicit fare-physics baseline.
