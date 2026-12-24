# Machine health output: detailed summary

**Source file:** `ai_engine/machine_health_output.csv`  
**Analysis date:** 2026-12-23  
**File size:** 6,540,566 bytes (about 6.54 MB)

## What this file contains

This CSV is the row-level output of the health-score fusion stage. Each row represents one scored machine snapshot. It combines vibration residual analysis with predictive maintenance scores from three input runs, matched by `source_run`, `machine_id`, and each machine's order within that run. Where both inputs contain a timestamp, the fusion code checks that the timestamps agree.

The fused score is a weighted mean: 50% vibration anomaly score and 50% predictive maintenance model score. If one score is absent, the available score is used on its own; the result is clipped to 0–1. Labels are assigned using these bands:

| Fused score | Label |
| --- | --- |
| `< 0.15` | LOW |
| `0.15 to < 0.40` | MEDIUM |
| `0.40 to < 0.70` | HIGH |
| `>= 0.70` | CRITICAL |

A maintenance review is recommended when the fused score is at least `0.40` (HIGH or CRITICAL). These rules are implemented in `ai_engine/health_score_fusion.py`.

## File size and coverage

- **26,558 rows** and **18 columns**.
- **Seven machines**, with exactly **3,794 rows each**: `CNC_01`, `CNC_02`, `CNC_03`, `COMP_01`, `FURNACE_01`, `HVAC_01`, and `PUMP_01`.
- Three source runs: **2,807 operational rows**, **11,942 grid-stress rows**, and **11,809 normal-run rows**.
- Timestamps are Unix epoch seconds. There are **two blank timestamp cells**, one in each historical experiment run; all other cells are populated.
- The output combines separate time ranges. The operational run spans **2026-12-23 07:35:05 to 15:15:45 UTC**. The grid-stress run spans **2026-09-25 05:50:51 to 2026-10-11 06:46:07 UTC**, and the normal run spans **2026-09-25 05:50:51 to 2026-10-11 06:42:48 UTC**. The historical runs overlap in calendar time. The file should not be interpreted as one continuous telemetry stream.

## Risk-label counts

| Label | Rows | Share |
| --- | ---: | ---: |
| LOW | 26,163 | 98.51% |
| MEDIUM | 143 | 0.54% |
| HIGH | 248 | 0.93% |
| CRITICAL | 4 | 0.02% |
| **Total** | **26,558** | **100%** |

Across the full file, **252 rows (0.95%)** recommend maintenance review. There are **87 positive vibration residual alerts (0.33%)**, **4 known anomaly-injection rows (0.02%)**, and **1,398 rows (5.26%)** labeled as having a maintenance/fault event within the next 60 seconds.

## Breakdown by source run

| Source | Rows | Rows per machine | LOW | MEDIUM | HIGH | CRITICAL | Review recommended | Vibration alerts | Injection rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `data/02_operations/machine_telemetry.csv` | 2,807 | 401 | 2,778 | 23 | 6 | 0 | 6 | 5 | 0 |
| `experiments/grid_stress/machine_telemetry.csv` | 11,942 | 1,706 | 11,730 | 68 | 142 | 2 | 144 | 61 | 2 |
| `experiments/normal/machine_telemetry.csv` | 11,809 | 1,687 | 11,655 | 52 | 100 | 2 | 102 | 21 | 2 |

The non-LOW labels and alerts are concentrated in the experiment runs. The operational run has six HIGH rows, six review recommendations, and five vibration alerts; it has no CRITICAL rows or injected anomalies.

## Column guide

| Columns | Meaning |
| --- | --- |
| `source_run`, `machine_id`, `timestamp` | Input-run identifier, machine identifier, and snapshot time (Unix seconds). |
| `predicted_vibration_mm_s` | Vibration estimate from the vibration model, in mm/s. |
| `vibration_residual_mm_s` | `vibration_mm_s - predicted_vibration_mm_s`; positive values mean observed vibration exceeded the estimate. |
| `positive_vibration_residual_mm_s` | Residual clipped at zero, so negative residuals become zero. |
| `vibration_anomaly_score` | Positive residual scaled by the calibrated machine threshold and clipped to `[0, 1]`. |
| `positive_vibration_residual_alert` | True when positive residual exceeds that machine's calibrated threshold. |
| `known_anomaly_injection` | Marks rows identified by the experiment as known injected anomalies. |
| `rolling_vibration_mean_mm_s`, `rolling_vibration_std_mm_s`, `vibration_trend_mm_s_per_sample` | Recent vibration mean, population standard deviation, and linear slope, calculated over an 8-sample window within each source run and machine. |
| `maintenance_probability`, `maintenance_model_score` | Predictive-maintenance model score in `[0, 1]`. These two columns are identical in this output. |
| `maintenance_event_within_60s` | Target/label indicating a fault or maintenance state in the next six telemetry snapshots (60 seconds at the model's 10-second interval); it is not the probability score. |
| `fused_health_risk_score`, `fused_health_label` | Combined score and its LOW/MEDIUM/HIGH/CRITICAL band. |
| `maintenance_review_recommended` | True when the fused score is at least `0.40`. |

## Score distribution

The median fused score is effectively zero (`3.46e-13`), and the 95th percentile is `0.0258`. The 99th percentile is `0.3150`, with a maximum of `0.9830`. The vibration anomaly score has a median near zero, a 99th percentile of `0.2364`, and a maximum of `1.0`. The maintenance score has a median of `0`, a 99th percentile of `0.1706`, and a maximum of `0.9660`.

These percentiles describe the mixed set of normal, stress, and operational input rows; the high maximum values do not describe the typical row. In particular, a fused MEDIUM label does not trigger a review under the configured `0.40` cutoff.

## Latest operational snapshot

The latest timestamp is **2026-12-23 15:15:45 UTC**. All seven machines have a row at that time:

| Machine | Label | Fused score | Maintenance score | Vibration anomaly score | Review? |
| --- | --- | ---: | ---: | ---: | --- |
| CNC_01 | LOW | 0.003970 | 0.007940 | 0.000000 | No |
| CNC_02 | LOW | 0.000000 | 0.000000 | 0.000000 | No |
| CNC_03 | MEDIUM | 0.224994 | 0.449988 | 0.000000 | No |
| COMP_01 | LOW | 0.000000 | 0.000000 | 0.000000 | No |
| FURNACE_01 | LOW | approximately 0 | 0.000000 | 0.000000 | No |
| HVAC_01 | LOW | approximately 0 | 0.000000 | 0.000000 | No |
| PUMP_01 | HIGH | 0.500000 | 0.000000 | 1.000000 | Yes |

At this snapshot, PUMP_01 is the only machine above the review threshold: its vibration anomaly score is 1.0, while its maintenance model score is 0. CNC_03 has the only MEDIUM label, but its fused score remains below the review cutoff.

## Interpretation notes

- The risk values are outputs of the configured models and fusion rule. They are useful for ranking and review in this dataset, but this CSV alone does not establish calibrated real-world failure probabilities or validate detection performance against field outcomes.
- `maintenance_event_within_60s` is a future-event target used for model training/evaluation. It should not be presented as a model prediction; use `maintenance_probability` or `maintenance_model_score` for the prediction.
- Rows from the normal and grid-stress experiments are scenario data, so aggregate label percentages depend on how many rows from each run are included. They do not represent a fleet-wide production incident rate.
- The two missing timestamps are in historical experiment rows. Their machine and run identifiers are present, but timeline-based consumers should handle these rows explicitly.
