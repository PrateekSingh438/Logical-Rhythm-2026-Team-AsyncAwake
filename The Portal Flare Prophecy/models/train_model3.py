"""Model 3: route-aware neural ensemble for taxi fare prediction.

Usage:
    python models/train_model3.py --validate
    python models/train_model3.py

Model 3 extends the proven Model 1 pipeline with rate-code interactions and a
pickup/dropoff-pair embedding. It writes submission_model3.csv so its output
can be compared with the current submission before promotion. When the current
submission_model1.csv exists, it also writes Model 1/Model 3 blend candidates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import train_model1 as base


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TARGET = "total_amount"


def prepare_v3(train: pd.DataFrame, test: pd.DataFrame, include_zone_pair: bool = True):
    """Add explicit ratecode/distance interactions and optionally route-pair categories."""
    train_num, train_cat = base.make_features(train)
    test_num, test_cat = base.make_features(test)

    train_rate = pd.to_numeric(train["RatecodeID"], errors="coerce")
    test_rate = pd.to_numeric(test["RatecodeID"], errors="coerce")
    train_dist = pd.to_numeric(train["trip_distance"], errors="coerce").fillna(0).clip(lower=0)
    test_dist = pd.to_numeric(test["trip_distance"], errors="coerce").fillna(0).clip(lower=0)
    train_dur = train_num["duration_abs_minutes"].fillna(0)
    test_dur = test_num["duration_abs_minutes"].fillna(0)

    for code in (1, 2, 3, 4, 5, 99):
        train_mask = train_rate.eq(code).astype(float)
        test_mask = test_rate.eq(code).astype(float)
        train_num[f"distance_rate_{code}"] = train_dist * train_mask
        test_num[f"distance_rate_{code}"] = test_dist * test_mask
        train_num[f"duration_rate_{code}"] = train_dur * train_mask
        test_num[f"duration_rate_{code}"] = test_dur * test_mask

    def route_key(frame: pd.DataFrame) -> pd.Series:
        pu = frame["PULocationID"].fillna(-1).astype(str)
        do = frame["DOLocationID"].fillna(-1).astype(str)
        return pu + "->" + do

    train_cat = train_cat.copy()
    test_cat = test_cat.copy()
    if include_zone_pair:
        train_cat["zone_pair"] = route_key(train)
        test_cat["zone_pair"] = route_key(test)

    columns = train_num.columns
    numeric = np.concatenate(
        [train_num.to_numpy(dtype=float), test_num[columns].to_numpy(dtype=float)], axis=0
    )
    categorical, category_sizes = base.encode_categories(train_cat, test_cat)
    known = train[base.COMPONENTS].fillna(0).sum(axis=1).to_numpy(dtype=float)
    residual = train[TARGET].to_numpy(dtype=float) - known
    return numeric, categorical, category_sizes, residual, known


def score(actual: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean((prediction - actual) ** 2)))


def write_blend_candidates(
    model_path: Path | None = None,
    blend_weights: tuple[float, ...] = (0.25, 0.50),
) -> None:
    """Create conservative Model 1/Model 3 blends without replacing either input."""
    reference_path = RESULTS / "submission_model1.csv"
    model3_path = model_path or (RESULTS / "submission_model3.csv")
    if not reference_path.exists() or not model3_path.exists():
        return

    reference = pd.read_csv(reference_path)
    model3 = pd.read_csv(model3_path)
    if not reference["id"].equals(model3["id"]):
        raise ValueError("Model 1 and Model 3 submission IDs or row order do not match")

    model_label = model3_path.stem.removeprefix("submission_")
    for weight in blend_weights:
        blended = (1.0 - weight) * reference[TARGET] + weight * model3[TARGET]
        output = pd.DataFrame({"id": reference["id"], TARGET: blended})
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / f"submission_{model_label}_blend{int(weight * 100)}.csv"
        output.to_csv(path, index=False)
        print(f"Wrote {len(output)} predictions to {path}")


def validate() -> None:
    train, test = base.load_data()
    numeric, categorical, sizes, residual, known = prepare_v3(train, test)
    reference_numeric, reference_categorical, reference_sizes, reference_residual, reference_known = base.prepare(train, test)
    indices = np.arange(len(train))
    np.random.default_rng(2026).shuffle(indices)
    split = int(len(indices) * 0.8)
    fit_rows, valid_rows = indices[:split], indices[split:]
    actual = train[TARGET].to_numpy(dtype=float)[valid_rows]
    predictions = []
    reference_predictions = []

    for seed in (2026, 2027, 2028):
        residual_pred = base.fit_predict(
            numeric, categorical, sizes, residual, fit_rows, valid_rows, seed=seed
        )
        residual_pred = base.apply_rate_specialists(
            train, train.iloc[valid_rows], residual, fit_rows, residual_pred
        )
        prediction = residual_pred + known[valid_rows]
        predictions.append(prediction)
        print(f"Model 3 seed {seed} RMSE: {score(actual, prediction):.4f}")

        reference_residual_pred = base.fit_predict(
            reference_numeric,
            reference_categorical,
            reference_sizes,
            reference_residual,
            fit_rows,
            valid_rows,
            seed=seed,
        )
        reference_residual_pred = base.apply_rate_specialists(
            train, train.iloc[valid_rows], reference_residual, fit_rows, reference_residual_pred
        )
        reference_predictions.append(reference_residual_pred + reference_known[valid_rows])

    prediction = np.mean(predictions, axis=0)
    reference_prediction = np.mean(reference_predictions, axis=0)
    print(f"Model 3 holdout rows: {len(valid_rows)}")
    print(f"Model 3 ensemble RMSE: {score(actual, prediction):.4f}")
    print(f"Reference Model 1 ensemble RMSE: {score(actual, reference_prediction):.4f}")
    for model3_weight in (0.25, 0.50, 0.75):
        blend = model3_weight * prediction + (1.0 - model3_weight) * reference_prediction
        print(f"Blend Model 3 weight {model3_weight:.2f} RMSE: {score(actual, blend):.4f}")


def train_submission(seeds: int = 3, include_zone_pair: bool = True) -> None:
    train, test = base.load_data()
    numeric, categorical, sizes, residual, known = prepare_v3(
        train, test, include_zone_pair=include_zone_pair
    )
    train_rows = np.arange(len(train))
    test_rows = np.arange(len(train), len(train) + len(test))
    predictions = []

    for offset in range(seeds):
        seed = 2026 + offset
        residual_pred = base.fit_predict(
            numeric, categorical, sizes, residual, train_rows, test_rows, seed=seed
        )
        residual_pred = base.apply_rate_specialists(
            train, test, residual, train_rows, residual_pred
        )
        predictions.append(residual_pred)
        print(f"Completed Model 3 seed {offset + 1}/{seeds}")

    prediction = np.mean(predictions, axis=0) + test[base.COMPONENTS].fillna(0).sum(axis=1).to_numpy(dtype=float)
    output = pd.DataFrame({"id": test["id"], TARGET: prediction})
    suffix = "" if include_zone_pair else "_rate_interactions"
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"submission_model3{suffix}.csv"
    output.to_csv(path, index=False)
    print(f"Wrote {len(output)} predictions to {path}")
    weights = (0.25, 0.50) if include_zone_pair else (0.40, 0.50, 0.60)
    write_blend_candidates(path, blend_weights=weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="score the deterministic 80/20 holdout")
    parser.add_argument("--seeds", type=int, default=3, help="number of models in the submission ensemble")
    parser.add_argument(
        "--rate-only",
        action="store_true",
        help="omit the high-cardinality zone-pair category and retain rate interactions",
    )
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        train_submission(seeds=max(1, args.seeds), include_zone_pair=not args.rate_only)


if __name__ == "__main__":
    main()
