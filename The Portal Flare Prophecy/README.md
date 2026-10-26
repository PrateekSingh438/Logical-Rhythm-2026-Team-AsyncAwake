# The Portal Flare Prophecy

Predict taxi trip `total_amount` from trip records using fare rules, trip context, and residual machine-learning models.

## Current recommendation

Model 5 is the team-designated model. Its fare-physics baseline and residual ensemble are described in [the Model 5 guide](models/train_model5.md), and its saved predictions are in [`results/submission_model5.csv`](results/submission_model5.csv). Model 6 and Model 7 report their own ten-fold OOF scores, but compare numeric results only when target rows and validation procedures match.

## Inputs and run command

Place `train.csv` and `test.csv` in `data/`. The files are local inputs and are not part of the GitHub publication. From the project folder, run:

```powershell
python models/train_model5.py
```

Each script reads the project `data/` folder and writes its prediction file under `results/`.
The scripts use NumPy, pandas, and scikit-learn; Model 1 also uses PyTorch, while Models 2 and 4–7 use LightGBM, XGBoost, or CatBoost components.

## Models and results

| Model | Script | Guide | Submission |
|---|---|---|---|
| 1 | [`models/train_model1.py`](models/train_model1.py) | [Detailed explanation](models/train_model1.md) | [`results/submission_model1.csv`](results/submission_model1.csv) |
| 2 | [`models/train_model2.py`](models/train_model2.py) | [Detailed explanation](models/train_model2.md) | [`results/submission_model2.csv`](results/submission_model2.csv) |
| 3 | [`models/train_model3.py`](models/train_model3.py) | [Detailed explanation](models/train_model3.md) | [`results/submission_model3.csv`](results/submission_model3.csv) |
| 4 | [`models/train_model4.py`](models/train_model4.py) | [Detailed explanation](models/train_model4.md) | [`results/submission_model4.csv`](results/submission_model4.csv) |
| 5 | [`models/train_model5.py`](models/train_model5.py) | [Detailed explanation](models/train_model5.md) | [`results/submission_model5.csv`](results/submission_model5.csv) |
| 6 | [`models/train_model6.py`](models/train_model6.py) | [Detailed explanation](models/train_model6.md) | [`results/submission_model6.csv`](results/submission_model6.csv) |
| 7 | [`models/train_model7.py`](models/train_model7.py) | [Detailed explanation](models/train_model7.md) | [`results/submission_model7.csv`](results/submission_model7.csv) |

Model 3 also writes optional blend and rate-interaction variants with explicit `submission_model3_...` filenames.
