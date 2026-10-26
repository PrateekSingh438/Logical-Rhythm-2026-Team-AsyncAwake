# Portal Flare model guides

Model scripts and their explanations follow the same numbered names. Each guide describes the fare decomposition, engineered features, learner design, validation method, and matching prediction output.

| Model | Script | Main approach |
|---|---|---|
| [1](train_model1.md) | `train_model1.py` | Neural residual fare estimator and rare-rate specialists |
| [2](train_model2.md) | `train_model2.py` | Fare formula, fold-safe residual learners, and stacking |
| [3](train_model3.md) | `train_model3.py` | Rate interactions, pickup/drop-off pair features, and blends |
| [4](train_model4.md) | `train_model4.py` | Ten-fold stacked tree experiment with fare rules |
| [5](train_model5.md) | `train_model5.py` | Signed fare baseline and residual ensemble; designated recommendation |
| [6](train_model6.md) | `train_model6.py` | Refined tip inference and exact JFK fare handling |
| [7](train_model7.md) | `train_model7.py` | Four-model robust residual blend with fare-rule overrides |
