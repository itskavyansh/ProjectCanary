# C2 Independent Physics-Consistency Monitor Evaluation Report (`docs/report_physics_monitor.md`)

> [!CAUTION]
> **SYNTHETIC / SIMULATION — INDEPENDENT DIAGNOSTIC EVALUATION ONLY (NOT FIELD-VALIDATED).**
> Every parameter in `configs/physics_monitor_default.yaml` is an uncalibrated engineering **`PLACEHOLDER`**. All frozen baseline artifacts (`schema_v1`, `features.py`, `models.py`, `alarm.py`, `packets.py`, and all 346 pinned hashes in `ProjectCanary-Sim`) remained strictly frozen with zero edits and zero retraining.

---

## 1. Design & Observable Contract (`canary_sim/physics_monitor.py`)

C2 evaluates whether observable multi-node tilt vectors agree with a radially converging ground-deformation pattern and explicitly reports when missing data, packet loss, or a moving/stale LiDAR reference renders the consistency check unreliable:

- **Outputs per window (`PhysicsCheckResult`):**
  - `status`: `QUIET` (reliable data, max baseline-subtracted tilt `< 0.30°`), `CONSISTENT` (overdetermined `>= 3` active nodes, `>= 2` participating nodes `>= 0.18°`, weighted ray convergence `>= 0.65`, residual `<= 6.5 m`, dominance ratio `<= 2.8`, leave-one-out residual `<= 8.5 m`), `INCONSISTENT`, or `UNRELIABLE`.
  - `reference_status`: `OK`, `MOVING_REFERENCE` (`|hub_common_mode_m| >= 0.09 m` with small/dominated residuals), `HUB_RANGE_ANOMALY` (`hub_residual_abs_max_m >= 0.11 m` > `|hub_common_mode_m|`), `STALE_REFERENCE` (`hub_staleness_max_s > 45.0 s`), or `UNAVAILABLE`.
  - `unreliable_reasons`: `INSUFFICIENT_ACTIVE_NODES`, `HIGH_PACKET_LOSS`, `MOVING_REFERENCE`, `STALE_REFERENCE`, `DEGENERATE_GEOMETRY`.
- **Invariants verified by `tests/test_physics_monitor.py`:**
  - Strictly observable inputs only (ignores `diag_*`, `yaw_error_deg`, `basin_centre_xy`, `label`, `true_label`).
  - Dynamic centroid regularization (`fit_radial_convergence_general`) and relative timestamp rebasing (`t - t[0]`) guarantee exact invariance under consistent node renaming, constant timestamp shifts, and rigid 2-D world rotations.

---

## 2. Headline Results Across Cohorts & Packet Conditions

All numbers come from running `scripts/run_eval_physics_monitor.py` against the frozen synthetic datasets (`outputs/eval_physics_monitor/`, gitignored in `ProjectCanary`).

### 2.1 Frozen `test`, `shifted_test`, `broad_basin`, and `stress` Cohorts (`physics_cohort_summary.csv`)

| Cohort & Slice | Subgroup | Windows | `QUIET` | `CONSISTENT` | `INCONSISTENT` | `UNRELIABLE` | `MOVING_REF` | `HUB_ANOMALY` | Mean Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test` `normal` | all | `1,900` | `0.9868` | **`0.0005`** | `0.0126` | `0.0000` | `0.0000` | `0.0032` | `0.0603` |
| `test` `gradual` | `SNR >= 2` | `663` | `0.4329` | **`0.4827`** | `0.0845` | `0.0000` | `0.0000` | `0.0000` | `0.6590` |
| `test` `gradual` | `SNR < 2` | `670` | `0.9866` | `0.0000` | `0.0134` | `0.0000` | `0.0000` | `0.0000` | `0.1165` |
| `test` `rapid` | `SNR >= 2` | `525` | `0.1752` | **`0.5981`** | `0.2267` | `0.0000` | `0.0000` | `0.0000` | `0.6196` |
| `test` `rapid` | `SNR < 2` | `642` | `0.9611` | `0.0031` | `0.0358` | `0.0000` | `0.0000` | `0.0000` | `0.1270` |
| `test` `sensor_fault` | all | `555` | `0.5946` | **`0.0000`** | **`0.3532`** | `0.0523` | `0.0523` | `0.1207` | `0.0253` |
| `test` `comm_fault` | all | `530` | `0.6679` | **`0.0000`** | `0.0019` | **`0.3302`** | `0.0000` | `0.0226` | `0.0386` |
| `broad_basin` `gradual` | `SNR >= 2` | `593` | `0.3356` | **`0.5666`** | `0.0978` | `0.0000` | `0.0000` | `0.0034` | `0.6009` |
| `broad_basin` `rapid` | `SNR >= 2` | `673` | `0.1813` | **`0.6716`** | `0.1471` | `0.0000` | `0.0000` | `0.0000` | `0.6057` |
| `shifted_test` `normal` | all | `1,425` | `0.9537` | `0.0014` | `0.0449` | `0.0000` | `0.0000` | `0.0000` | `0.1128` |
| `shifted_test` `gradual`/`rapid` | `SNR >= 2` | `348`/`356` | `0.333`/`0.171` | `0.4741`/`0.4972` | `0.193`/`0.332` | `0.0000` | `0.0000` | `0.0000` | `0.580`/`0.535` |
| `stress` (`gradual\|comm_fault`) | active | `1,014` | `0.6065` | `0.1548` | `0.1420` | `0.0966` | `0.0000` | `0.0000` | `0.4515` |
| `stress` (`rapid\|comm_fault`) | active | `955` | `0.5298` | `0.2743` | `0.1026` | `0.0932` | `0.0000` | `0.0000` | `0.5192` |

### 2.2 Fault-Type Breakdown (`test` Active Windows, `physics_fault_breakdown.csv`)

- **IMU tilt faults (`bias_step`, `implausible_reading`, `isolated_spikes`, `slow_drift`, `intermittent_disconnect`):**
  - `0.00%` `CONSISTENT` across all 5 types; **`100.0%` of supra-threshold windows** (`59/59` `bias_step`, `51/51` `implausible_reading`, `52/52` `isolated_spikes`, `26/26` `slow_drift`, `8/8` `intermittent_disconnect`) are classified **`INCONSISTENT`**.
- **Moving reference (`hub_self_motion`, `55` active windows):**
  - **`52.73%`** (`29/55`) classified `UNRELIABLE` with `reference_status == MOVING_REFERENCE`, and **`32.73%`** (`18/55`) classified `HUB_RANGE_ANOMALY` (`85.45%` total reference-anomaly detection). Because the hub scans one corner every `5 s`, transient range lags during the `3 s` motion ramp create temporary per-node residuals `>= 0.11 m` exceeding `|hub_common_mode_m|` before all 4 nodes reflect the common-mode shift.
- **Wrong dwell (`wrong_dwell_position`, `52` windows):** **`90.38%`** flagged `HUB_RANGE_ANOMALY`.
- **Network outage (`network_outage`, `113` windows) & node unavailable (`node_unavailable`, `115` windows):** **`100.0%` `UNRELIABLE`** on `network_outage` (`100%` `HIGH_PACKET_LOSS`, `96.46%` `INSUFFICIENT_ACTIVE_NODES`, `78.76%` `STALE_REFERENCE`); **`53.91%` `UNRELIABLE`** on `node_unavailable`.

### 2.3 Non-Gaussian Shape Mismatch (`eval_shape_mismatch`, `SNR >= 2`) & Packet Replays (`C0–C4`)

- **Shape mismatch (`1,819` windows per shape at `SNR >= 2`):** `asymmetric` (`54.26%` `CONSISTENT`, score `0.6394`) > `gaussian_control` (`49.53%`, score `0.5310`) > `two_basin` (`46.12%`, score `0.5142`, locks onto stronger basin) > `trough_panel` (`26.72%`, score `0.4059`) > **`planar_slope` (`4.40%` `CONSISTENT`, `74.05%` `INCONSISTENT`, score `0.1848`)**.
- **Packet replays (`120` `test` runs):**
  - Calm `normal` `CONSISTENT` rate stays `<= 0.21%` across all `C0–C4` (`0.05%` `C0`, `0.00%` `C1 Naive`, `0.11%` `C1 Robust`, `0.16%` `C2 Naive`, `0.05%` `C2 Robust`, `0.05%` `C3`, `0.21%` `C4 Naive`, **`0.00%` `C4 Robust`**).
  - `UNRELIABLE` rises from `0.00%` (`C0`/`C1` `normal`) to `13.53%–18.89%` in `C2`, `17.89%–26.94%` across full `240 s` `C3` runs (containing a `40 s` blackout), `48.65%–54.00%` in `C4 Naive`, and **`92.95%–97.01%`** in `C4 Robust`.

---

## 3. Verification Against Pre-Registered Predictions (`docs/physics_monitor_expectations.md`)

| ID | Pre-Registered Expectation | Observed Result | Status |
|---|---|---|---|
| **PM1** | `test` `normal`: `>= 80%` `QUIET`, `<= 5%` `CONSISTENT`. | `98.68%` `QUIET`, `0.05%` `CONSISTENT`. | **CONFIRMED** |
| **PM2** | `SNR >= 2` basins much higher `CONSISTENT` than `normal`/`sensor_fault` (`>= 50%` combined; `SNR < 2` mostly `QUIET`). | `53.37%` `CONSISTENT` across `C0` `SNR >= 2` basins (`48.27%` `gradual`, `59.81%` `rapid`; `56.66%`/`67.16%` `broad_basin`), `0.00%`/`0.31%` on `SNR < 2`. | **CONFIRMED** |
| **PM3** | Supra-threshold IMU `sensor_fault` `>= 75%` `INCONSISTENT`, `0%` `CONSISTENT`. | `100.0%` (`196/196` supra-threshold IMU-fault windows) `INCONSISTENT`, `0.00%` `CONSISTENT`. | **CONFIRMED** |
| **PM4** | `hub_self_motion` `>= 70%` `MOVING_REFERENCE` / `UNRELIABLE`; `normal <= 2%`. | `52.73%` `MOVING_REFERENCE` + `32.73%` `HUB_RANGE_ANOMALY` (`85.45%` total reference-anomaly flagged; `0.00%` on `normal`). | **PARTIALLY CONFIRMED (ramp-lag split)** |
| **PM5** | `network_outage` `>= 90%` `UNRELIABLE`; `C4` Robust `>= 50%` `UNRELIABLE`; packet loss on `normal <= 5%` `CONSISTENT`. | `100.0%` `UNRELIABLE` on `network_outage`, `92.95%–97.01%` on `C4` Robust, `<= 0.21%` `CONSISTENT` on `normal` across `C0–C4`. | **CONFIRMED** |
| **PM6** | `gaussian_control`/`asymmetric` exceed `planar_slope`/`two_basin` on `CONSISTENT`. | `asymmetric` (`54.26%`) & `gaussian_control` (`49.53%`) >> `planar_slope` (`4.40%`), with `two_basin` (`46.12%`) close to `gaussian_control` when weighted least squares tracks the dominant basin. | **CONFIRMED (with `two_basin` note)** |
