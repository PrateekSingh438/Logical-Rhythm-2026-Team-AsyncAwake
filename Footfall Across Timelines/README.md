# Footfall Across Timelines

Forecast daily movie-theatre attendance using visit history, booking activity, theatre metadata, calendar information, and the known open-date schedule.

## Current recommendation

Model 2 remains the designated Footfall model. Its recorded ensemble validation RMSE is **21.3354** across two chronological 53-day windows. Model 5 is a newer experiment with RMSE **21.2417** on one 53-day validation window; the different validation setups do not support a direct ranking. See both guides for the details.

## Inputs and run command

Place the competition CSV files in `data/`. These datasets are local inputs and are not included in the GitHub publication. From this project folder, run:

```powershell
python models/train_model2.py
```

The model scripts read from `data/` and save predictions under `results/`. Set `KAGGLE_DATA_DIR` if the input files are stored elsewhere. Install NumPy, pandas, SciPy, and scikit-learn; LightGBM, CatBoost, and XGBoost are optional learners used when installed.

## Models and results

| Model | Script | Guide | Submission |
|---|---|---|---|
| 1 | [`models/train_model1.py`](models/train_model1.py) | [Detailed explanation](models/train_model1.md) | [`results/submission_model1.csv`](results/submission_model1.csv) |
| 2 | [`models/train_model2.py`](models/train_model2.py) | [Detailed explanation](models/train_model2.md) | [`results/submission_model2.csv`](results/submission_model2.csv) |
| 3 | [`models/train_model3.py`](models/train_model3.py) | [Detailed explanation](models/train_model3.md) | [`results/submission_model3.csv`](results/submission_model3.csv) |
| 4 | [`models/train_model4.py`](models/train_model4.py) | [Detailed explanation](models/train_model4.md) | [`results/submission_model4.csv`](results/submission_model4.csv) |
| 5 | [`models/train_model5.py`](models/train_model5.py) | [Detailed explanation](models/train_model5.md) | [`results/submission_model5.csv`](results/submission_model5.csv) |
