from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
VIBRATION_OUTPUT = BASE_DIR / "vibration_intelligence_output.csv"
MAINTENANCE_OUTPUT = BASE_DIR / "predictive_maintenance_output.csv"
OUTPUT_PATH = BASE_DIR / "machine_health_output.csv"
REPORT_PATH = BASE_DIR / "health_score_fusion_report.json"
VIBRATION_WEIGHT = 0.5
MAINTENANCE_WEIGHT = 0.5


def _read_output(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"Required model output is missing: {path}")
    frame = pd.read_csv(path)
    required = {"source_run", "machine_id"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"Model output has no source_run/machine_id keys: {path}")
    return frame


def _add_snapshot_key(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["_snapshot_index"] = result.groupby(
        ["source_run", "machine_id"], sort=False, dropna=False
    ).cumcount()
    return result


def _risk_label(score: float) -> str:
    if score < 0.15:
        return "LOW"
    if score < 0.40:
        return "MEDIUM"
    if score < 0.70:
        return "HIGH"
    return "CRITICAL"


def run() -> dict[str, Any]:
    vibration = _add_snapshot_key(_read_output(VIBRATION_OUTPUT))
    maintenance = _add_snapshot_key(_read_output(MAINTENANCE_OUTPUT))
    keys = ["source_run", "machine_id", "_snapshot_index"]
    vibration_columns = keys + [
        column
        for column in (
            "timestamp",
            "predicted_vibration_mm_s",
            "vibration_residual_mm_s",
            "positive_vibration_residual_mm_s",
            "vibration_anomaly_score",
            "positive_vibration_residual_alert",
            "known_anomaly_injection",
            "rolling_vibration_mean_mm_s",
            "rolling_vibration_std_mm_s",
            "vibration_trend_mm_s_per_sample",
        )
        if column in vibration
    ]
    maintenance_columns = keys + [
        column
        for column in (
            "maintenance_probability",
            "maintenance_model_score",
            "maintenance_event_within_60s",
        )
        if column in maintenance
    ]
    if "vibration_anomaly_score" not in vibration_columns:
        raise RuntimeError("Vibration model output has no normalized anomaly score.")
    if "maintenance_model_score" not in maintenance_columns:
        raise RuntimeError("Predictive maintenance output has no model score.")

    merged = vibration[vibration_columns].merge(
        maintenance[maintenance_columns],
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        raise RuntimeError("The two model outputs have no aligned machine snapshots.")
    if "timestamp_x" in merged and "timestamp_y" in merged:
        timestamp_mismatch = (
            pd.to_numeric(merged["timestamp_x"], errors="coerce")
            != pd.to_numeric(merged["timestamp_y"], errors="coerce")
        )
        if timestamp_mismatch.fillna(False).any():
            raise RuntimeError("The model outputs are misaligned by timestamp.")
        merged = merged.rename(columns={"timestamp_x": "timestamp"}).drop(
            columns=["timestamp_y"]
        )
    elif "timestamp_x" in merged:
        merged = merged.rename(columns={"timestamp_x": "timestamp"})

    vibration_score = pd.to_numeric(merged["vibration_anomaly_score"], errors="coerce")
    maintenance_score = pd.to_numeric(merged["maintenance_model_score"], errors="coerce")
    available_weights = vibration_score.notna().astype(float) * VIBRATION_WEIGHT
    available_weights += maintenance_score.notna().astype(float) * MAINTENANCE_WEIGHT
    weighted_scores = (
        vibration_score.fillna(0.0) * VIBRATION_WEIGHT
        + maintenance_score.fillna(0.0) * MAINTENANCE_WEIGHT
    )
    merged["fused_health_risk_score"] = (
        weighted_scores / available_weights.replace(0.0, np.nan)
    ).clip(0.0, 1.0)
    merged["fused_health_label"] = merged["fused_health_risk_score"].map(
        lambda value: _risk_label(float(value)) if pd.notna(value) else "UNKNOWN"
    )
    merged["maintenance_review_recommended"] = (
        merged["fused_health_risk_score"] >= 0.40
    )
    merged = merged.drop(columns=["_snapshot_index"])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)

    latest = merged.sort_values("timestamp", kind="stable") if "timestamp" in merged else merged
    latest = latest.groupby("machine_id", as_index=False, sort=False).tail(1)
    report = {
        "fusion": "weighted_mean",
        "weights": {
            "vibration_residual_model": VIBRATION_WEIGHT,
            "predictive_maintenance_model": MAINTENANCE_WEIGHT,
        },
        "risk_bands": {
            "LOW": "< 0.15",
            "MEDIUM": "0.15 to < 0.40",
            "HIGH": "0.40 to < 0.70",
            "CRITICAL": ">= 0.70",
        },
        "maintenance_review_threshold": 0.40,
        "scored_rows": int(len(merged)),
        "latest_machines": int(latest["machine_id"].nunique()),
        "output": str(OUTPUT_PATH.name),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
