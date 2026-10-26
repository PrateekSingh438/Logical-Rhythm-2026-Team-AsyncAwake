"""Train a small neural tabular model and write the taxi fare submission.

Run from this directory with:
    python models/train_model1.py --validate
    python models/train_model1.py

The first command reports a deterministic holdout RMSE. The second trains a
three-seed ensemble using data/train.csv and data/test.csv, then writes
results/submission_model1.csv.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TARGET = "total_amount"
COMPONENTS = [
    "tip_amount",
    "tolls_amount",
    "extra",
    "improvement_surcharge",
    "congestion_surcharge",
    "Airport_fee",
]
CATEGORICAL = [
    "VendorID",
    "passenger_count",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
]


def make_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return numeric and categorical features, preserving all rows."""
    numeric = pd.DataFrame(index=frame.index)
    for column in [
        "trip_distance",
        "extra",
        "tip_amount",
        "tolls_amount",
        "improvement_surcharge",
        "congestion_surcharge",
        "Airport_fee",
    ]:
        values = pd.to_numeric(frame[column], errors="coerce")
        numeric[column] = values
        numeric[f"{column}_missing"] = values.isna().astype(float)

    pickup = pd.to_datetime(frame["tpep_pickup_datetime"], errors="coerce")
    dropoff = pd.to_datetime(frame["tpep_dropoff_datetime"], errors="coerce")
    duration = (dropoff - pickup).dt.total_seconds() / 60.0
    for name, moment in (("pickup", pickup), ("dropoff", dropoff)):
        hour = moment.dt.hour.astype(float) + moment.dt.minute.astype(float) / 60.0
        numeric[f"{name}_hour"] = hour
        numeric[f"{name}_hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        numeric[f"{name}_hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        numeric[f"{name}_day"] = moment.dt.day.astype(float)
        numeric[f"{name}_weekday"] = moment.dt.dayofweek.astype(float)
        numeric[f"{name}_minute"] = moment.dt.minute.astype(float)

    numeric["duration_minutes"] = duration
    numeric["duration_abs_minutes"] = duration.abs()
    numeric["duration_negative"] = (duration < 0).astype(float)
    numeric["duration_log_abs"] = np.log1p(duration.abs())
    distance = pd.to_numeric(frame["trip_distance"], errors="coerce").clip(lower=0)
    numeric["distance_log"] = np.log1p(distance)
    numeric["distance_per_duration"] = (
        distance / (duration.abs().clip(lower=1.0) / 60.0)
    ).clip(upper=100)
    numeric["pickup_rush_hour"] = (
        ((pickup.dt.hour >= 7) & (pickup.dt.hour <= 10))
        | ((pickup.dt.hour >= 16) & (pickup.dt.hour <= 19))
    ).astype(float)
    numeric["pickup_weekend"] = (pickup.dt.dayofweek >= 5).astype(float)
    numeric["known_components_sum"] = frame[COMPONENTS].fillna(0).sum(axis=1)
    numeric["tip_per_mile"] = (
        pd.to_numeric(frame["tip_amount"], errors="coerce")
        / distance.clip(lower=0.1)
    ).clip(-100, 100)

    categorical = pd.DataFrame(index=frame.index)
    for column in CATEGORICAL:
        categorical[column] = frame[column].map(
            lambda value: "<MISSING>" if pd.isna(value) else str(value)
        )
    return numeric, categorical


def encode_categories(
    train_cats: pd.DataFrame, test_cats: pd.DataFrame
) -> tuple[np.ndarray, list[int]]:
    encoded = []
    sizes = []
    for column in train_cats.columns:
        values = pd.concat([train_cats[column], test_cats[column]], ignore_index=True)
        categories = sorted(values.unique().tolist())
        mapping = {value: index + 1 for index, value in enumerate(categories)}
        train_values = train_cats[column].map(mapping).fillna(0).to_numpy(dtype=np.int64)
        test_values = test_cats[column].map(mapping).fillna(0).to_numpy(dtype=np.int64)
        encoded.append(np.concatenate([train_values, test_values]))
        sizes.append(len(categories) + 1)
    return np.stack(encoded, axis=1), sizes


def preprocess_numeric(
    values: np.ndarray, fit_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Median-impute, clip extreme inputs, then standardize using fit rows."""
    train = values[fit_indices]
    medians = np.nanmedian(train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(values), values, medians)
    fit_filled = filled[fit_indices]
    lower = np.quantile(fit_filled, 0.005, axis=0)
    upper = np.quantile(fit_filled, 0.995, axis=0)
    clipped = np.clip(filled, lower, upper)
    means = clipped[fit_indices].mean(axis=0)
    scales = clipped[fit_indices].std(axis=0)
    scales = np.where(scales < 1e-6, 1.0, scales)
    return ((clipped - means) / scales).astype(np.float32), medians, lower, upper


class FareNet(nn.Module):
    def __init__(self, numeric_count: int, category_sizes: list[int]):
        super().__init__()
        embedding_sizes = [min(16, max(3, int(round(size**0.25 * 2)))) for size in category_sizes]
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, dim) for size, dim in zip(category_sizes, embedding_sizes)]
        )
        input_size = numeric_count + sum(embedding_sizes)
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(64, 1),
        )

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        embeds = [embedding(categorical[:, index]) for index, embedding in enumerate(self.embeddings)]
        return self.network(torch.cat([numeric, *embeds], dim=1)).squeeze(1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_predict(
    numeric: np.ndarray,
    categorical: np.ndarray,
    category_sizes: list[int],
    residual: np.ndarray,
    train_indices: np.ndarray,
    predict_indices: np.ndarray,
    seed: int,
    epochs: int = 140,
) -> np.ndarray:
    set_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    processed, _, _, _ = preprocess_numeric(numeric, train_indices)
    y_mean = float(residual[train_indices].mean())
    y_scale = float(residual[train_indices].std())
    if not np.isfinite(y_scale) or y_scale < 1e-6:
        y_scale = 1.0
    y_scaled = ((residual - y_mean) / y_scale).astype(np.float32)

    rng = np.random.default_rng(seed)
    train_order = rng.permutation(train_indices)
    cut = max(1, int(len(train_order) * 0.90))
    fit_rows, valid_rows = train_order[:cut], train_order[cut:]
    if not len(valid_rows):
        fit_rows, valid_rows = train_order[:-1], train_order[-1:]

    num_tensor = torch.from_numpy(processed)
    cat_tensor = torch.from_numpy(categorical.astype(np.int64))
    y_tensor = torch.from_numpy(y_scaled)
    loader = DataLoader(
        TensorDataset(num_tensor[fit_rows], cat_tensor[fit_rows], y_tensor[fit_rows]),
        batch_size=256,
        shuffle=True,
    )

    model = FareNet(numeric.shape[1], category_sizes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=2e-4)
    loss_fn = nn.MSELoss()
    best_score = float("inf")
    best_epoch = 0
    patience = 18
    for epoch in range(epochs):
        model.train()
        for x_num, x_cat, y_batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_num, x_cat), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(num_tensor[valid_rows], cat_tensor[valid_rows]).numpy()
        valid_rmse = float(np.sqrt(np.mean(((pred * y_scale + y_mean) - residual[valid_rows]) ** 2)))
        if valid_rmse < best_score:
            best_score = valid_rmse
            best_epoch = epoch + 1
        elif epoch + 1 - best_epoch >= patience:
            break

    # Refit with the selected epoch count on all fold rows, preserving the
    # fold-specific numeric scaling used above.
    model = FareNet(numeric.shape[1], category_sizes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=2e-4)
    full_loader = DataLoader(
        TensorDataset(num_tensor[train_indices], cat_tensor[train_indices], y_tensor[train_indices]),
        batch_size=256,
        shuffle=True,
    )
    for _ in range(max(1, best_epoch)):
        model.train()
        for x_num, x_cat, y_batch in full_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_num, x_cat), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = model(num_tensor[predict_indices], cat_tensor[predict_indices]).numpy()
    return predictions * y_scale + y_mean


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    return train, test


def prepare(train: pd.DataFrame, test: pd.DataFrame):
    train_numeric, train_cats = make_features(train)
    test_numeric, test_cats = make_features(test)
    columns = train_numeric.columns
    numeric = np.concatenate(
        [train_numeric.to_numpy(dtype=float), test_numeric[columns].to_numpy(dtype=float)], axis=0
    )
    categorical, category_sizes = encode_categories(train_cats, test_cats)
    known = train[COMPONENTS].fillna(0).sum(axis=1).to_numpy(dtype=float)
    residual = train[TARGET].to_numpy(dtype=float) - known
    return numeric, categorical, category_sizes, residual, known


def apply_rate_specialists(
    train: pd.DataFrame,
    prediction_rows: pd.DataFrame,
    residual: np.ndarray,
    train_indices: np.ndarray,
    residual_prediction: np.ndarray,
) -> np.ndarray:
    """Use rate-specific distance trends where the neural net has little data."""
    adjusted = residual_prediction.copy()
    rate_codes = pd.to_numeric(train["RatecodeID"], errors="coerce").to_numpy()
    prediction_codes = pd.to_numeric(prediction_rows["RatecodeID"], errors="coerce").to_numpy()
    distances = pd.to_numeric(train["trip_distance"], errors="coerce").fillna(0).clip(lower=0).to_numpy()
    prediction_distances = (
        pd.to_numeric(prediction_rows["trip_distance"], errors="coerce")
        .fillna(0)
        .clip(lower=0)
        .to_numpy()
    )

    for code in (3, 4):
        fit_rows = train_indices[rate_codes[train_indices] == code]
        predict_positions = np.flatnonzero(prediction_codes == code)
        if len(fit_rows) < 8 or len(predict_positions) == 0:
            continue
        design = np.column_stack([np.ones(len(fit_rows)), distances[fit_rows]])
        coefficients = np.linalg.lstsq(design, residual[fit_rows], rcond=None)[0]
        predict_design = np.column_stack(
            [np.ones(len(predict_positions)), prediction_distances[predict_positions]]
        )
        adjusted[predict_positions] = predict_design @ coefficients
    return adjusted


def validate() -> None:
    train, test = load_data()
    numeric, categorical, category_sizes, residual, known = prepare(train, test)
    n_train = len(train)
    indices = np.arange(n_train)
    rng = np.random.default_rng(2026)
    rng.shuffle(indices)
    split = int(n_train * 0.8)
    fit_indices, valid_indices = indices[:split], indices[split:]
    predictions = []
    actual = train[TARGET].to_numpy(dtype=float)[valid_indices]
    for seed in (2026, 2027, 2028):
        residual_pred = fit_predict(
            numeric,
            categorical,
            category_sizes,
            residual,
            fit_indices,
            valid_indices,
            seed=seed,
        )
        residual_pred = apply_rate_specialists(
            train,
            train.iloc[valid_indices],
            residual,
            fit_indices,
            residual_pred,
        )
        prediction = residual_pred + known[valid_indices]
        predictions.append(prediction)
        print(f"Seed {seed} RMSE: {np.sqrt(np.mean((prediction - actual) ** 2)):.4f}")
    prediction = np.mean(predictions, axis=0)
    rmse = float(np.sqrt(np.mean((prediction - actual) ** 2)))
    train_mean = float(train[TARGET].iloc[fit_indices].mean())
    baseline = float(np.sqrt(np.mean((train_mean - actual) ** 2)))
    print(f"Holdout rows: {len(valid_indices)}")
    print(f"Mean baseline RMSE: {baseline:.4f}")
    print(f"Model RMSE: {rmse:.4f}")


def train_submission(seeds: int = 3) -> None:
    train, test = load_data()
    numeric, categorical, category_sizes, residual, known = prepare(train, test)
    n_train = len(train)
    train_indices = np.arange(n_train)
    test_indices = np.arange(n_train, n_train + len(test))
    seed_predictions = []

    for offset in range(seeds):
        seed = 2026 + offset
        prediction = fit_predict(
            numeric,
            categorical,
            category_sizes,
            residual,
            train_indices,
            test_indices,
            seed=seed,
        )
        prediction = apply_rate_specialists(
            train,
            test,
            residual,
            train_indices,
            prediction,
        )
        seed_predictions.append(prediction)
        print(f"Completed seed {offset + 1}/{seeds}")

    residual_prediction = np.mean(seed_predictions, axis=0)
    total_prediction = residual_prediction + test[COMPONENTS].fillna(0).sum(axis=1).to_numpy(dtype=float)
    output = pd.DataFrame({"id": test["id"], TARGET: total_prediction})
    RESULTS.mkdir(parents=True, exist_ok=True)
    output.to_csv(RESULTS / "submission_model1.csv", index=False)
    print(f"Wrote {len(output)} predictions to {RESULTS / 'submission_model1.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="score a deterministic 80/20 holdout")
    parser.add_argument("--seeds", type=int, default=3, help="number of model seeds in the submission ensemble")
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        train_submission(seeds=max(1, args.seeds))


if __name__ == "__main__":
    main()
