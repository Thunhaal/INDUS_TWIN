from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from .vibration_intelligence import (
        BASE_DIR,
        MACHINE_IDS,
        MODEL_DIR,
        NUMERIC_FEATURE_CANDIDATES,
        load_telemetry_runs,
        model_input,
        run_overlap_reason,
        rolling_vibration_features,
    )
except ImportError:
    from vibration_intelligence import (
        BASE_DIR,
        MACHINE_IDS,
        MODEL_DIR,
        NUMERIC_FEATURE_CANDIDATES,
        load_telemetry_runs,
        model_input,
        run_overlap_reason,
        rolling_vibration_features,
    )


MODEL_PATH = MODEL_DIR / "maintenance_random_forest.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "maintenance_random_forest.json"
OUTPUT_PATH = BASE_DIR / "predictive_maintenance_output.csv"
REPORT_PATH = BASE_DIR / "predictive_maintenance_report.json"
PREDICTION_HORIZON_SAMPLES = 6
TELEMETRY_INTERVAL_SECONDS = 10
RANDOM_STATE = 73
ROLLING_FEATURES = (
    "rolling_vibration_mean_mm_s",
    "rolling_vibration_std_mm_s",
    "vibration_trend_mm_s_per_sample",
    "rolling_temperature_mean_c",
    "rolling_temperature_std_c",
    "temperature_trend_c_per_sample",
)


def _bool_values(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def current_maintenance_event(frame: pd.DataFrame) -> pd.Series:
    event = pd.Series(False, index=frame.index)
    if "state" in frame:
        event |= frame["state"].astype(str).str.upper().isin({"FAULT", "MAINTENANCE"})
    for column in ("faulted", "maintenance_required", "maintenance_mode"):
        if column in frame:
            event |= _bool_values(frame[column])
    return event


def add_temperature_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = rolling_vibration_features(frame)
    result["_original_order"] = np.arange(len(result))
    if "timestamp" in result:
        result["_sort_time"] = pd.to_numeric(result["timestamp"], errors="coerce")
    else:
        result["_sort_time"] = result["_original_order"]
    result = result.sort_values(
        ["source_run", "machine_id", "_sort_time", "_original_order"],
        kind="stable",
        na_position="last",
    )
    if "temperature_c" not in result:
        result["temperature_c"] = np.nan
    result["temperature_c"] = pd.to_numeric(result["temperature_c"], errors="coerce")
    groups = result.groupby(["source_run", "machine_id"], sort=False)["temperature_c"]
    result["rolling_temperature_mean_c"] = groups.transform(
        lambda values: values.rolling(8, min_periods=1).mean()
    )
    result["rolling_temperature_std_c"] = groups.transform(
        lambda values: values.rolling(8, min_periods=2).std(ddof=0)
    ).fillna(0.0)

    def slope(values: np.ndarray) -> float:
        if len(values) < 2:
            return 0.0
        positions = np.arange(len(values), dtype=float)
        centered = positions - positions.mean()
        return float(np.dot(centered, values - values.mean()) / np.dot(centered, centered))

    result["temperature_trend_c_per_sample"] = groups.transform(
        lambda values: values.rolling(8, min_periods=2).apply(slope, raw=True)
    ).fillna(0.0)
    return result.sort_values("_original_order", kind="stable").drop(
        columns=["_original_order", "_sort_time"]
    )


def future_event_target(frame: pd.DataFrame) -> pd.Series:
    ordered = frame.copy()
    ordered["_original_order"] = np.arange(len(ordered))
    ordered["_current_event"] = current_maintenance_event(ordered)
    if "timestamp" in ordered:
        ordered["_sort_time"] = pd.to_numeric(ordered["timestamp"], errors="coerce")
    else:
        ordered["_sort_time"] = ordered["_original_order"]
    ordered = ordered.sort_values(
        ["source_run", "machine_id", "_sort_time", "_original_order"],
        kind="stable",
        na_position="last",
    )
    targets = np.zeros(len(ordered), dtype=bool)
    for positions in ordered.groupby(["source_run", "machine_id"], sort=False).indices.values():
        events = ordered.iloc[positions]["_current_event"].to_numpy(dtype=bool)
        reverse_window = (
            pd.Series(events[::-1])
            .shift(1)
            .rolling(PREDICTION_HORIZON_SAMPLES, min_periods=1)
            .max()
            .fillna(0)
            .to_numpy(dtype=bool)
        )
        targets[positions] = reverse_window[::-1]
    ordered["maintenance_event_within_horizon"] = targets
    return ordered.sort_values("_original_order", kind="stable")[
        "maintenance_event_within_horizon"
    ].set_axis(frame.index)


def eligible_training_rows(frame: pd.DataFrame) -> pd.Series:
    eligible = frame["machine_id"].isin(MACHINE_IDS)
    if "vibration_mm_s" in frame:
        eligible &= pd.to_numeric(frame["vibration_mm_s"], errors="coerce").notna()
    if "state" in frame:
        eligible &= ~frame["state"].astype(str).str.upper().isin({"FAULT", "MAINTENANCE"})
    for column in ("faulted", "maintenance_required", "maintenance_mode"):
        if column in frame:
            eligible &= ~_bool_values(frame[column])
    return eligible


def feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical = [column for column in ("machine_id", "state") if column in frame]
    numeric = [column for column in NUMERIC_FEATURE_CANDIDATES if column in frame]
    if "vibration_mm_s" in frame and "vibration_mm_s" not in numeric:
        numeric.append("vibration_mm_s")
    numeric.extend(column for column in ROLLING_FEATURES if column in frame)
    if not numeric:
        raise ValueError("No numeric sensor features are available for maintenance training")
    return categorical, numeric


def make_model(categorical: list[str], numeric: list[str]) -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
            (
                "numeric",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                numeric,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    min_samples_leaf=3,
                    max_features=1.0,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def evaluate_independent_runs(
    frame: pd.DataFrame,
    eligible: pd.Series,
    target: pd.Series,
    categorical: list[str],
    numeric: list[str],
) -> dict[str, Any]:
    overlap = run_overlap_reason(frame)
    if overlap:
        return {"status": "skipped", "reason": overlap, "runs": []}
    run_ids = frame.loc[eligible, "source_run"].dropna().unique().tolist()
    if len(run_ids) < 2:
        return {
            "status": "skipped",
            "reason": "Fewer than two eligible telemetry runs are available.",
            "runs": [],
        }
    results = []
    for held_out in run_ids:
        train_mask = eligible & frame["source_run"].ne(held_out)
        test_mask = eligible & frame["source_run"].eq(held_out)
        y_train = target.loc[train_mask].astype(int)
        y_test = target.loc[test_mask].astype(int)
        if y_train.nunique() < 2 or y_test.empty:
            results.append(
                {"run": held_out, "status": "skipped", "reason": "Both classes are required."}
            )
            continue
        model = make_model(categorical, numeric)
        model.fit(model_input(frame.loc[train_mask], categorical, numeric), y_train)
        probabilities = model.predict_proba(
            model_input(frame.loc[test_mask], categorical, numeric)
        )[:, list(model.named_steps["classifier"].classes_).index(1)]
        predicted = probabilities >= 0.5
        result = {
            "run": held_out,
            "status": "evaluated",
            "rows": int(test_mask.sum()),
            "positive_rows": int(y_test.sum()),
            "precision_at_0_5": float(precision_score(y_test, predicted, zero_division=0)),
            "recall_at_0_5": float(recall_score(y_test, predicted, zero_division=0)),
            "f1_at_0_5": float(f1_score(y_test, predicted, zero_division=0)),
        }
        result["roc_auc"] = (
            float(roc_auc_score(y_test, probabilities)) if y_test.nunique() == 2 else None
        )
        results.append(result)
    return {"status": "completed", "reason": None, "runs": results}


def run(retrain: bool = False) -> dict[str, Any]:
    telemetry = load_telemetry_runs()
    if telemetry.empty:
        raise RuntimeError("No telemetry CSVs found for the seven factory machines.")
    features = add_temperature_features(telemetry)
    target = future_event_target(features).astype(bool)
    eligible = eligible_training_rows(features)

    if MODEL_PATH.exists() and MODEL_METADATA_PATH.exists() and not retrain:
        trained_now = False
        model = joblib.load(MODEL_PATH)
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        categorical = metadata["categorical_features"]
        numeric = metadata["numeric_features"]
        evaluation = metadata.get("independent_run_evaluation", {})
        training_rows = int(metadata.get("training_rows", 0))
        training_positive_rows = int(metadata.get("training_positive_rows", 0))
        trained_machines = metadata.get("training_machines", [])
    else:
        training = features.loc[eligible].copy()
        training_target = target.loc[eligible].astype(int)
        if len(training) < 30 or training_target.nunique() < 2:
            raise RuntimeError(
                "At least 30 eligible samples containing both future maintenance classes "
                "are required to train the predictive-maintenance model."
            )
        if int(training_target.sum()) < 5:
            raise RuntimeError(
                "At least five positive future fault/maintenance labels are required."
            )
        trained_now = True
        categorical, numeric = feature_columns(training)
        evaluation = evaluate_independent_runs(
            features, eligible, target, categorical, numeric
        )
        model = make_model(categorical, numeric)
        model.fit(model_input(training, categorical, numeric), training_target)
        training_rows = int(len(training))
        training_positive_rows = int(training_target.sum())
        trained_machines = sorted(training["machine_id"].unique().tolist())
        metadata = {
            "model": "RandomForestClassifier",
            "target": "fault or maintenance state in the next 6 telemetry snapshots",
            "prediction_horizon_seconds": (
                PREDICTION_HORIZON_SAMPLES * TELEMETRY_INTERVAL_SECONDS
            ),
            "categorical_features": categorical,
            "numeric_features": numeric,
            "training_rows": training_rows,
            "training_positive_rows": training_positive_rows,
            "training_machines": trained_machines,
            "independent_run_evaluation": evaluation,
            "voltage_current_available": {
                "voltage_v": "voltage_v" in numeric,
                "current_a": "current_a" in numeric,
            },
        }
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    probabilities_by_row = model.predict_proba(
        model_input(features, categorical, numeric)
    )
    positive_class_index = list(model.named_steps["classifier"].classes_).index(1)
    features["maintenance_event_within_60s"] = target
    features["maintenance_probability"] = probabilities_by_row[:, positive_class_index]
    features["maintenance_model_score"] = features["maintenance_probability"].clip(0.0, 1.0)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)

    report = {
        "model": "RandomForestClassifier",
        "status": "trained" if trained_now else "loaded",
        "prediction_horizon_seconds": (
            PREDICTION_HORIZON_SAMPLES * TELEMETRY_INTERVAL_SECONDS
        ),
        "telemetry_rows": int(len(features)),
        "training_rows": training_rows,
        "training_positive_rows": training_positive_rows,
        "training_machines": trained_machines,
        "categorical_features": categorical,
        "numeric_features": numeric,
        "voltage_current_available": {
            "voltage_v": "voltage_v" in numeric,
            "current_a": "current_a" in numeric,
        },
        "independent_run_evaluation": evaluation,
        "output": str(OUTPUT_PATH.relative_to(BASE_DIR.parent)),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Fit and save a new model using currently available labeled telemetry.",
    )
    args = parser.parse_args()
    print(json.dumps(run(retrain=args.retrain), indent=2))


if __name__ == "__main__":
    main()
