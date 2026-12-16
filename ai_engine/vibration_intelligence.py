from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
EXPERIMENTS_DIR = PROJECT_DIR / "experiments"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "vibration_random_forest.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "vibration_random_forest.json"
OUTPUT_PATH = BASE_DIR / "vibration_intelligence_output.csv"
ANALYSIS_PATH = BASE_DIR / "vibration_machine_analysis.csv"
REPORT_PATH = BASE_DIR / "vibration_model_report.json"

MACHINE_IDS = (
    "CNC_01",
    "CNC_02",
    "CNC_03",
    "COMP_01",
    "PUMP_01",
    "HVAC_01",
    "FURNACE_01",
)

CATEGORICAL_FEATURES = ("machine_id", "state")
NUMERIC_FEATURE_CANDIDATES = (
    "voltage_v",
    "current_a",
    "temperature_c",
    "rpm",
    "load_percent",
    "power_kw",
    "production_rate",
)
ROLLING_WINDOW = 8
RANDOM_STATE = 42

COLUMN_ALIASES = {
    "operating_state": "state",
    "temperature": "temperature_c",
    "vibration": "vibration_mm_s",
    "voltage": "voltage_v",
    "volts": "voltage_v",
    "current": "current_a",
    "amps": "current_a",
}


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in frame.columns
    ]
    for alias, canonical in COLUMN_ALIASES.items():
        if alias in frame.columns and canonical not in frame.columns:
            frame = frame.rename(columns={alias: canonical})
    return frame


def load_telemetry_runs() -> pd.DataFrame:
    sources = []
    live_path = DATA_DIR / "02_operations" / "machine_telemetry.csv"
    if live_path.exists():
        sources.append(live_path)
    if EXPERIMENTS_DIR.exists():
        sources.extend(sorted(EXPERIMENTS_DIR.glob("*/machine_telemetry.csv")))

    runs = []
    for path in sources:
        try:
            frame = normalize_columns(pd.read_csv(path))
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            print(f"Skipping unreadable telemetry {path}: {exc}")
            continue
        if "machine_id" not in frame or "vibration_mm_s" not in frame:
            print(f"Skipping telemetry without machine_id/vibration: {path}")
            continue
        frame["machine_id"] = frame["machine_id"].astype("string").str.strip()
        frame = frame[frame["machine_id"].isin(MACHINE_IDS)].copy()
        if frame.empty:
            continue
        frame["source_run"] = path.relative_to(PROJECT_DIR).as_posix()
        if "state" not in frame:
            frame["state"] = "UNKNOWN"
        else:
            frame["state"] = (
                frame["state"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
            )
        for column in NUMERIC_FEATURE_CANDIDATES + ("vibration_mm_s", "timestamp"):
            if column in frame:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        runs.append(frame)

    if not runs:
        return pd.DataFrame()
    return pd.concat(runs, ignore_index=True, sort=False)


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def healthy_training_rows(frame: pd.DataFrame) -> pd.Series:
    healthy = frame["vibration_mm_s"].notna()
    if "state" in frame:
        healthy &= frame["state"].astype(str).str.upper().isin({"RUNNING", "IDLE"})
    for column in (
        "faulted",
        "maintenance_mode",
        "maintenance_required",
        "anomaly",
        "manual_anomaly_active",
        "persistence_escalated",
    ):
        if column in frame:
            healthy &= ~_as_bool(frame[column])
    if "anomaly_type" in frame:
        healthy &= frame["anomaly_type"].fillna("NORMAL").astype(str).str.upper().isin(
            {"", "NORMAL", "NONE", "NAN"}
        )
    if "anomaly_severity" in frame:
        healthy &= frame["anomaly_severity"].fillna("NONE").astype(str).str.upper().isin(
            {"", "NONE", "NORMAL", "NAN"}
        )
    return healthy


def known_injection_rows(frame: pd.DataFrame) -> pd.Series:
    injected = pd.Series(False, index=frame.index)
    if "anomaly" in frame:
        injected |= _as_bool(frame["anomaly"])
    if "manual_anomaly_active" in frame:
        injected |= _as_bool(frame["manual_anomaly_active"])
    if "anomaly_type" in frame:
        injected |= frame["anomaly_type"].fillna("NORMAL").astype(str).str.upper().isin(
            {"HIGH_LOAD", "THERMAL_OVERLOAD", "VIBRATION_SPIKE", "POWER_SURGE"}
        )
    if "anomaly_source" in frame:
        injected |= frame["anomaly_source"].fillna("").astype(str).str.upper().eq("MANUAL")
    return injected


def feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical = [column for column in CATEGORICAL_FEATURES if column in frame]
    numeric = [column for column in NUMERIC_FEATURE_CANDIDATES if column in frame]
    if "machine_id" not in categorical:
        raise ValueError("machine_id is required for vibration model training")
    if not numeric:
        raise ValueError("No numeric operating features are available for training")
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
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=2,
                    max_features=1.0,
                    bootstrap=True,
                    oob_score=True,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def model_input(
    frame: pd.DataFrame,
    categorical: list[str],
    numeric: list[str],
) -> pd.DataFrame:
    inputs = frame.copy()
    for column in categorical:
        if column not in inputs:
            inputs[column] = "UNKNOWN"
        inputs[column] = inputs[column].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    for column in numeric:
        if column not in inputs:
            inputs[column] = np.nan
        inputs[column] = pd.to_numeric(inputs[column], errors="coerce")
    return inputs[categorical + numeric]


def run_overlap_reason(frame: pd.DataFrame) -> str | None:
    run_ids = frame["source_run"].dropna().unique().tolist()
    if len(run_ids) < 2:
        return "Fewer than two telemetry run files are available."
    for left_index, left_id in enumerate(run_ids):
        left = frame[frame["source_run"] == left_id]
        for right_id in run_ids[left_index + 1 :]:
            right = frame[frame["source_run"] == right_id]
            if "timestamp" in frame:
                left_keys = left[["machine_id", "timestamp"]].dropna().drop_duplicates()
                right_keys = right[["machine_id", "timestamp"]].dropna().drop_duplicates()
                overlap = left_keys.merge(right_keys, on=["machine_id", "timestamp"])
            else:
                left_keys = pd.util.hash_pandas_object(left.drop(columns="source_run"), index=False)
                right_keys = pd.util.hash_pandas_object(right.drop(columns="source_run"), index=False)
                overlap_count = len(set(left_keys).intersection(set(right_keys)))
                if overlap_count:
                    return f"Telemetry runs share {overlap_count} identical rows."
                continue
            if not overlap.empty:
                return (
                    f"Telemetry runs share {len(overlap)} machine/timestamp observations; "
                    "they are not independent holdout runs."
                )
    return None


def evaluate_independent_runs(
    frame: pd.DataFrame,
    healthy: pd.Series,
    categorical: list[str],
    numeric: list[str],
) -> dict[str, Any]:
    overlap = run_overlap_reason(frame)
    if overlap:
        return {"status": "skipped", "reason": overlap, "runs": []}

    results = []
    healthy_frame = frame.loc[healthy]
    run_ids = healthy_frame["source_run"].dropna().unique().tolist()
    if len(run_ids) < 2:
        return {
            "status": "skipped",
            "reason": "Fewer than two runs contain verified healthy observations.",
            "runs": [],
        }

    for held_out in run_ids:
        train = healthy_frame[healthy_frame["source_run"] != held_out]
        test = healthy_frame[healthy_frame["source_run"] == held_out]
        if len(train) < 20 or len(test) < 2:
            results.append(
                {"run": held_out, "status": "skipped", "reason": "Insufficient healthy rows."}
            )
            continue
        model = make_model(categorical, numeric)
        model.fit(model_input(train, categorical, numeric), train["vibration_mm_s"])
        predicted = model.predict(model_input(test, categorical, numeric))
        actual = test["vibration_mm_s"].to_numpy(dtype=float)
        results.append(
            {
                "run": held_out,
                "status": "evaluated",
                "healthy_rows": int(len(test)),
                "mae_mm_s": float(mean_absolute_error(actual, predicted)),
                "rmse_mm_s": float(mean_squared_error(actual, predicted) ** 0.5),
                "r2": float(r2_score(actual, predicted)) if len(test) > 1 else None,
            }
        )
    return {"status": "completed", "reason": None, "runs": results}


def _correlation(left: pd.Series, right: pd.Series, method: str) -> float | None:
    valid = pd.DataFrame({"left": left, "right": right}).apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    if len(valid) < 2 or valid["left"].nunique() < 2 or valid["right"].nunique() < 2:
        return None
    value = valid["left"].corr(valid["right"], method=method)
    return float(value) if pd.notna(value) else None


def machine_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for machine_id in MACHINE_IDS:
        machine = frame[frame["machine_id"] == machine_id]
        row: dict[str, Any] = {"machine_id": machine_id, "sample_count": int(len(machine))}
        for sensor, output in (
            ("current_a", "current"),
            ("voltage_v", "voltage"),
            ("temperature_c", "temperature"),
        ):
            if sensor in machine:
                paired = pd.DataFrame(
                    {
                        "sensor": pd.to_numeric(machine[sensor], errors="coerce"),
                        "vibration": pd.to_numeric(
                            machine["vibration_mm_s"], errors="coerce"
                        ),
                    }
                ).dropna()
                row[f"{output}_vibration_pearson"] = _correlation(
                    machine[sensor], machine["vibration_mm_s"], "pearson"
                )
                row[f"{output}_vibration_spearman"] = _correlation(
                    machine[sensor], machine["vibration_mm_s"], "spearman"
                )
                row[f"{output}_correlation_samples"] = int(len(paired))
            else:
                row[f"{output}_vibration_pearson"] = None
                row[f"{output}_vibration_spearman"] = None
                row[f"{output}_correlation_samples"] = 0
        rows.append(row)
    return pd.DataFrame(rows)


def rolling_vibration_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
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
    groups = result.groupby(["source_run", "machine_id"], sort=False)["vibration_mm_s"]
    result["rolling_vibration_mean_mm_s"] = groups.transform(
        lambda values: values.rolling(ROLLING_WINDOW, min_periods=1).mean()
    )
    result["rolling_vibration_std_mm_s"] = groups.transform(
        lambda values: values.rolling(ROLLING_WINDOW, min_periods=2).std(ddof=0)
    ).fillna(0.0)

    def slope(values: np.ndarray) -> float:
        if len(values) < 2:
            return 0.0
        positions = np.arange(len(values), dtype=float)
        centered = positions - positions.mean()
        return float(np.dot(centered, values - values.mean()) / np.dot(centered, centered))

    result["vibration_trend_mm_s_per_sample"] = groups.transform(
        lambda values: values.rolling(ROLLING_WINDOW, min_periods=2).apply(slope, raw=True)
    ).fillna(0.0)
    return result.sort_values("_original_order", kind="stable").drop(
        columns=["_original_order", "_sort_time"]
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if pd.isna(value):
        return None
    return value


def _fit_final_model(
    healthy_frame: pd.DataFrame,
    categorical: list[str],
    numeric: list[str],
) -> tuple[Pipeline, dict[str, Any]]:
    model = make_model(categorical, numeric)
    model.fit(
        model_input(healthy_frame, categorical, numeric),
        healthy_frame["vibration_mm_s"],
    )
    regressor = model.named_steps["regressor"]
    out_of_bag = np.asarray(regressor.oob_prediction_, dtype=float)
    actual = healthy_frame["vibration_mm_s"].to_numpy(dtype=float)
    calibration = {}
    for machine_id in MACHINE_IDS:
        machine_mask = healthy_frame["machine_id"].to_numpy() == machine_id
        valid = machine_mask & np.isfinite(out_of_bag) & np.isfinite(actual)
        residuals = actual[valid] - out_of_bag[valid]
        positive = residuals[residuals > 0]
        threshold = float(np.quantile(positive, 0.99)) if len(positive) else 0.0
        calibration[machine_id] = {
            "positive_residual_threshold_mm_s": max(threshold, 1e-6),
            "oob_rmse_mm_s": (
                float(np.sqrt(np.mean(np.square(residuals)))) if len(residuals) else None
            ),
            "oob_rows": int(len(residuals)),
        }
    return model, calibration


def run(retrain: bool = False) -> dict[str, Any]:
    telemetry = load_telemetry_runs()
    if telemetry.empty:
        raise RuntimeError("No telemetry CSVs found for the seven factory machines.")

    telemetry["vibration_mm_s"] = pd.to_numeric(
        telemetry["vibration_mm_s"], errors="coerce"
    )
    healthy = healthy_training_rows(telemetry)
    healthy_frame = telemetry.loc[healthy].copy()

    if MODEL_PATH.exists() and MODEL_METADATA_PATH.exists() and not retrain:
        trained_now = False
        model = joblib.load(MODEL_PATH)
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        categorical = metadata["categorical_features"]
        numeric = metadata["numeric_features"]
        calibration = metadata["residual_calibration"]
        training_report = metadata.get("independent_run_evaluation", {})
        trained_rows = int(metadata.get("training_rows", 0))
        trained_machines = metadata.get("training_machines", [])
    else:
        if len(healthy_frame) < 20:
            raise RuntimeError(
                f"Only {len(healthy_frame)} verified healthy vibration samples are available; "
                "at least 20 are required."
            )
        trained_now = True
        categorical, numeric = feature_columns(healthy_frame)
        training_report = evaluate_independent_runs(
            telemetry, healthy, categorical, numeric
        )
        model, calibration = _fit_final_model(healthy_frame, categorical, numeric)
        trained_rows = int(len(healthy_frame))
        trained_machines = sorted(healthy_frame["machine_id"].unique().tolist())
        metadata = {
            "model": "RandomForestRegressor",
            "target": "vibration_mm_s",
            "categorical_features": categorical,
            "numeric_features": numeric,
            "training_rows": trained_rows,
            "training_machines": trained_machines,
            "healthy_filter": "RUNNING/IDLE and all present anomaly/fault/maintenance labels clear",
            "independent_run_evaluation": training_report,
            "residual_calibration": calibration,
            "voltage_current_available": {
                "voltage_v": "voltage_v" in numeric,
                "current_a": "current_a" in numeric,
            },
        }
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        MODEL_METADATA_PATH.write_text(
            json.dumps(_json_safe(metadata), indent=2), encoding="utf-8"
        )

    scored = telemetry.copy()
    scored["predicted_vibration_mm_s"] = model.predict(
        model_input(scored, categorical, numeric)
    )
    scored["vibration_residual_mm_s"] = (
        scored["vibration_mm_s"] - scored["predicted_vibration_mm_s"]
    )
    scored["positive_vibration_residual_mm_s"] = scored[
        "vibration_residual_mm_s"
    ].clip(lower=0.0)
    scored["vibration_residual_threshold_mm_s"] = scored["machine_id"].map(
        {
            machine_id: calibration[machine_id]["positive_residual_threshold_mm_s"]
            for machine_id in MACHINE_IDS
        }
    )
    scored["vibration_anomaly_score"] = (
        scored["positive_vibration_residual_mm_s"]
        / scored["vibration_residual_threshold_mm_s"].replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)
    scored["positive_vibration_residual_alert"] = (
        scored["positive_vibration_residual_mm_s"]
        > scored["vibration_residual_threshold_mm_s"]
    )
    scored["known_anomaly_injection"] = known_injection_rows(scored)
    scored = rolling_vibration_features(scored)

    ANALYSIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    machine_analysis(scored).to_csv(ANALYSIS_PATH, index=False)
    scored.to_csv(OUTPUT_PATH, index=False)

    injection_rows = scored[scored["known_anomaly_injection"]]
    event_report = {
        "labeled_injection_rows": int(len(injection_rows)),
        "positive_residual_alert_rows": int(
            injection_rows["positive_vibration_residual_alert"].sum()
        ),
        "alert_rate": (
            float(injection_rows["positive_vibration_residual_alert"].mean())
            if len(injection_rows)
            else None
        ),
    }
    report = {
        "model": "RandomForestRegressor",
        "target": "vibration_mm_s",
        "status": "trained" if trained_now else "loaded",
        "telemetry_rows": int(len(scored)),
        "training_rows": trained_rows,
        "training_machines": trained_machines,
        "machine_coverage": {
            machine_id: int((scored["machine_id"] == machine_id).sum())
            for machine_id in MACHINE_IDS
        },
        "categorical_features": categorical,
        "numeric_features": numeric,
        "voltage_current_available": {
            "voltage_v": "voltage_v" in numeric,
            "current_a": "current_a" in numeric,
        },
        "independent_run_evaluation": training_report,
        "known_injection_evaluation": event_report,
        "outputs": {
            "scored_telemetry": str(OUTPUT_PATH.relative_to(PROJECT_DIR)),
            "machine_analysis": str(ANALYSIS_PATH.relative_to(PROJECT_DIR)),
            "model": str(MODEL_PATH.relative_to(PROJECT_DIR)),
        },
    }
    REPORT_PATH.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Fit and save a new model using currently available healthy telemetry.",
    )
    args = parser.parse_args()
    report = run(retrain=args.retrain)
    print(json.dumps(_json_safe(report), indent=2))


if __name__ == "__main__":
    main()
