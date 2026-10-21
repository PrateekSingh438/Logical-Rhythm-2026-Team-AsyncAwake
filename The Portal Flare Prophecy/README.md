# The Portal Flare Prophecy

Train a model to predict taxi `total_amount` from the provided trip records.

## Run

From this directory, run `python train_model.py --validate` to score a deterministic 80/20 holdout. Run `python train_model.py` to train a five-fold ensemble and write `submission.csv` with the required `id,total_amount` columns.

The model uses a PyTorch tabular network with categorical embeddings, trip and timestamp features, and an estimate of the unknown fare component. It adds the recorded tips, tolls, and surcharges back after predicting that component. Missing charge values are treated as zero in that sum and are also marked as missing features. Numeric inputs are median-imputed, clipped to training quantiles, and standardized.

## Validation

On the deterministic 80/20 split (1,600 validation rows), the mean-only baseline scored RMSE **28.34** and the model scored RMSE **9.34**. The raw records contain negative trip durations and extreme target outliers, so the score includes those records without filtering them out.
