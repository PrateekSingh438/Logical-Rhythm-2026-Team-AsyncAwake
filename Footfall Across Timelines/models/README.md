# Footfall model guides

The Python files and guides use a numbered naming convention. Each guide explains the model's data preparation, forecast features, learning approach, validation, and output.

| Model | Script | Main approach |
|---|---|---|
| [1](train_model1.md) | `train_model1.py` | Origin-aware multi-horizon forecasts and a baseline/model blend |
| [2](train_model2.md) | `train_model2.py` | Deseasonalized, winsorized history and residual ensemble; designated recommendation |
| [3](train_model3.md) | `train_model3.py` | Multiplicative weekday decomposition and open-schedule features |
| [4](train_model4.md) | `train_model4.py` | Iterative calendar decomposition and robust learner blend |
| [5](train_model5.md) | `train_model5.py` | Stronger weekday anchors and regularized residual ensemble |
