"""Fit the model and write the artifacts used by the local web application."""

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
HISTORY_FEATURES = {
    "ege_mean": "ege_mean_2024",
    "ege_change": "ege_change_2024",
    "budget_count": "budget_count_2024",
    "bvi_share": "bvi_share_2024",
    "target_ege_mean": "ege_mean_2025",
}
FEATURES = ["ege_mean_2024", "ege_change_2024", "budget_count_2024", "bvi_share_2024"]
SCORE = "ege_mean_2025"
BASELINE = FEATURES[0]
COVERAGE = 0.80


def load_history(path):
    history = pd.read_csv(path, sep=";", encoding="utf-8-sig").rename(columns=HISTORY_FEATURES)
    if history.duplicated(["base_year", "university_name"]).any():
        raise ValueError("Повтор записи вуза в одном базовом году")
    if history[FEATURES + [SCORE]].isna().any().any():
        raise ValueError("В таблице переходов есть пропуски")
    if not history["target_year"].eq(history["base_year"] + 1).all():
        raise ValueError("Таблица должна содержать переходы между соседними годами")
    return history.sort_values(["base_year", "university_name"]).reset_index(drop=True)


def split_history(history):
    initial = history.loc[history["target_year"].eq(2023)]
    tune = history.loc[history["target_year"].eq(2024)]
    test = history.loc[history["target_year"].eq(2025)]
    selection, calibration = train_test_split(tune, test_size=0.5, random_state=42)
    return initial, selection, calibration, test


def model_candidates():
    return {
        "Ridge (α=1)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Ridge (α=30)": make_pipeline(StandardScaler(), Ridge(alpha=30.0)),
        "Huber (ε=1,35)": make_pipeline(
            StandardScaler(), HuberRegressor(epsilon=1.35, max_iter=1000)
        ),
        "Градиентный бустинг": make_pipeline(HistGradientBoostingRegressor(
            max_iter=90, max_leaf_nodes=7, min_samples_leaf=20,
            l2_regularization=1.0, early_stopping=False, random_state=42
        )),
    }


def change(frame):
    return frame[SCORE] - frame[BASELINE]


def predict_level(model, frame):
    return np.clip(frame[BASELINE].to_numpy() + model.predict(frame[FEATURES]), 0, 100)


def scores(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def train(history, raw_count):
    initial, selection, calibration, test = split_history(history)
    models = model_candidates()
    selection_results = [{
        "model": "Прошлогодний балл", **scores(selection[SCORE], selection[BASELINE])
    }]
    for name, model in models.items():
        model.fit(initial[FEATURES], change(initial))
        selection_results.append({
            "model": name, **scores(selection[SCORE], predict_level(model, selection))
        })

    best = min(selection_results[1:], key=lambda row: row["mae"])["model"]
    model = models[best]
    fitted = pd.concat([initial, selection], ignore_index=True)
    model.fit(fitted[FEATURES], change(fitted))
    errors = np.sort(np.abs(calibration[SCORE] - predict_level(model, calibration)))
    rank = min(len(errors), math.ceil((len(errors) + 1) * COVERAGE))
    radius = float(errors[rank - 1])

    predictions = test[["university_name", BASELINE, SCORE]].copy()
    predictions["prediction"] = predict_level(model, test)
    predictions["baseline"] = test[BASELINE]
    predictions["error"] = predictions["prediction"] - predictions[SCORE]
    predictions["absolute_error"] = predictions["error"].abs()
    predictions["lower"] = (predictions["prediction"] - radius).clip(0, 100)
    predictions["upper"] = (predictions["prediction"] + radius).clip(0, 100)
    covered = predictions[SCORE].between(predictions["lower"], predictions["upper"])
    baseline = scores(test[SCORE], test[BASELINE])
    metrics = {
        "model_name": best,
        "test": {
            **scores(test[SCORE], predictions["prediction"]),
            **{f"baseline_{key}": value for key, value in baseline.items()},
            "interval_coverage": float(covered.mean()),
        },
        "uncertainty_radius": radius,
        "nominal_coverage": COVERAGE,
        "n_initial_train": len(initial),
        "n_selection": len(selection),
        "n_train": len(fitted),
        "n_calibration": len(calibration),
        "n_test": len(test),
        "source_count": raw_count,
        "clean_count": len(test),
        "features": FEATURES,
        "feature_bounds": {
            key: [float(fitted[key].min()), float(fitted[key].max())] for key in FEATURES
        },
        "selection_results": selection_results,
    }
    return model, metrics, predictions


def save_artifacts(model, metrics, predictions, directory):
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "model.joblib")
    (directory / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    predictions.to_csv(directory / "test_predictions.csv", index=False,
                       float_format="%.8f", encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "monitoring_history.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    history = load_history(args.data)
    audit = json.loads(args.data.with_name("monitoring_audit.json").read_text(encoding="utf-8"))
    raw_count = audit["transitions"]["2024→2025"]["eligible_budget_ge_100"]
    model, metrics, predictions = train(history, raw_count)
    save_artifacts(model, metrics, predictions, args.output)
    test = history.loc[history["target_year"].eq(2025), ["university_name", SCORE, *FEATURES]]
    test.to_csv(ROOT / "data" / "usable.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
