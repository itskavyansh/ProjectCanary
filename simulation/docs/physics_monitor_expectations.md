# Pre-Registered Expectations: C2 Independent Physics-Consistency Monitor (`SYNTHETIC / SIMULATION`)

> [!CAUTION]
> **SYNTHETIC / SIMULATION — PRE-REGISTERED HYPOTHESES (WRITTEN & COMMITTED ALONE BEFORE ANY C2 EVALUATION RUN).**
> Every parameter in `configs/physics_monitor_default.yaml` is an uncalibrated engineering **`PLACEHOLDER`** (no field rock-mechanics or hardware sensor calibration is asserted). All frozen baseline artifacts (`schema_v1`, `features.py`, `models.py`, `alarm.py`, `packets.py`, `outputs/datasets_v3/`, `outputs/eval_v3/`, `outputs/eval_packets/`, `outputs/eval_states/`) remain **100% frozen** with zero edits and zero retraining.

---

## 1. Observable Diagnostic Contract (`C2`)

C2 is an **independent physics-consistency diagnostic** (`canary_sim/physics_monitor.py`) that checks whether observable multi-node tilt vectors agree with a radially converging ground deformation pattern and explicitly reports when missing data, packet loss, or a moving/stale LiDAR reference makes that check unreliable.

1. **Zero Ground-Truth & Zero Misalignment Leakage:**
   - Consumes ONLY observable telemetry (`tilt_x_deg`, `tilt_y_deg`, `packet_received`, `lidar_new`, `lidar_range_change_m`) or observable frozen window features, plus known nominal installation geometry (`node_xy`, nominal `yaw_deg`).
   - Never accesses `diag_*`, `yaw_error_deg`, `basin_centre_xy`, `label`, `true_label`, or `injected_fault`.
2. **Consistency Status (`ConsistencyStatus`):**
   - `QUIET`: Reliable geometry/data, but max baseline-subtracted tilt magnitude is below `signal_noise_floor_deg` (`0.35°` `PLACEHOLDER`) — avoids flagging calm sensor noise as inconsistent.
   - `CONSISTENT`: Overdetermined active geometry (`>= 3` active nodes), supra-threshold tilt (`>= 0.35°`), `>= 2` participating nodes (`>= 0.20°`), weighted ray convergence alignment `>= 0.65`, orthogonal fit residual `<= 6.5 m`, single-node dominance ratio `<= 2.8`, and leave-one-out residual `<= 8.5 m` (when `>= 4` active nodes).
   - `INCONSISTENT`: Reliable geometry/data with supra-threshold tilt that fails radial convergence, single-node dominance, multi-node participation, or leave-one-out consistency.
   - `UNRELIABLE`: Data or reference conditions prevent a trustworthy physical consistency check (`< 3` active nodes, `comm_missing_frac_net >= 0.35`, degenerate ray geometry, or moving LiDAR reference confounding cross-sensor verification).
3. **Reference Integrity (`ReferenceStatus`) & Unreliability Reasons (`UnreliableReason`):**
   - `ReferenceStatus`: `OK`, `MOVING_REFERENCE`, `HUB_RANGE_ANOMALY`, `STALE_REFERENCE`, `UNAVAILABLE`.
   - `UnreliableReason`: `INSUFFICIENT_ACTIVE_NODES` (`< 3` active nodes, because a 2-node ray intersection is trivially underdetermined/zero-residual), `HIGH_PACKET_LOSS`, `MOVING_REFERENCE`, `STALE_REFERENCE`, `DEGENERATE_GEOMETRY`.
   - **LiDAR Physics Contract:** In `engine.py`, corner horizontal `(x, y)` coordinates are fixed, so modest vertical settlement (`s_max ~ 6 cm`) produces `< 1 mm` slant-range change — well below the `±3 cm` `PLACEHOLDER` LiDAR noise. Consequently, C2 uses LiDAR strictly as a **reference-integrity / moving-hub / large-displacement monitor** (`|hub_common_mode_m| >= 0.09 m` with small per-node residuals → `MOVING_REFERENCE`; `hub_residual_abs_max_m >= 0.11 m` → `HUB_RANGE_ANOMALY`; `hub_staleness_max_s > 25.0 s` → `STALE_REFERENCE`), never vetoing small-amplitude tilt basins for lack of a LiDAR range shift.

---

## 2. Pre-Registered Quantitative & Mechanistic Predictions (`PM1`–`PM6`)

| ID | Pre-Registered Prediction | Target Cohort / Verification |
|---|---|---|
| **PM1** | **Calm `normal` runs stay `QUIET` with minimal `CONSISTENT` false positives:** Across trainable `normal` windows on frozen `test`, `>= 80%` report `QUIET` and `<= 5%` report `CONSISTENT`. | `test` `normal` windows |
| **PM2** | **Supra-threshold Gaussian basins (`SNR >= 2`) report high `CONSISTENT`:** On active `gradual` and `rapid` windows with `snr_vs_imu_noise >= 2.0`, `CONSISTENT` rate is substantially higher than on `normal` (`<= 5%`) and on single-node IMU `sensor_fault` windows (`>= 50%` on `SNR >= 2` basins, while `SNR < 2` remains predominantly `QUIET` due to the `0.35°` noise floor). | `test` & `broad_basin` `gradual`/`rapid` split by `SNR >= 2` vs `< 2` |
| **PM3** | **Single-node IMU `sensor_fault` flagged `INCONSISTENT`, not `CONSISTENT`:** On active IMU tilt faults (`bias_step`, `slow_drift`, `isolated_spikes`, `implausible_reading`) with supra-threshold tilt (`status in {CONSISTENT, INCONSISTENT}`), `INCONSISTENT` rate substantially exceeds `CONSISTENT` rate (`>= 75%` of supra-threshold IMU-fault windows classified `INCONSISTENT` rather than `CONSISTENT`) via single-node dominance and leave-one-out checks. | `test` `sensor_fault` by `fault_types` |
| **PM4** | **Moving reference (`hub_self_motion`) detected & flagged `UNRELIABLE`:** On active `hub_self_motion` windows in `test`, `reference_status == MOVING_REFERENCE` (and `MOVING_REFERENCE` in `unreliable_reasons` / `status == UNRELIABLE`) triggers on `>= 70%` of active windows, while clean `normal` runs trigger `MOVING_REFERENCE` on `<= 2%` of windows. | `test` `sensor_fault` (`hub_self_motion`) vs `normal` |
| **PM5** | **Missing data / outages / packet loss trigger `UNRELIABLE` and never create `CONSISTENT`:** On `test` `comm_fault` (`network_outage` / `node_unavailable`) and packet-layer `C3` blackout windows, `UNRELIABLE` (`INSUFFICIENT_ACTIVE_NODES` / `HIGH_PACKET_LOSS`) triggers on `>= 90%` of outage windows; `C4` Robust heavy late-drops elevate `UNRELIABLE` sharply above `C0` (`>= 50%`); and packet loss alone on `normal` runs produces `<= 5%` (`~0%`) `CONSISTENT`. | `test` `comm_fault` & `C0–C4` packet replays |
| **PM6** | **Non-Gaussian shape-mismatch honesty (`eval_shape_mismatch`):** For supra-threshold (`SNR >= 2`) deformation shapes, `gaussian_control` and `asymmetric` maintain higher `CONSISTENT` rates than `planar_slope` (parallel rays do not converge to a nearby point) and `two_basin` (dual centres conflict with a single focal point), confirming C2 reflects the physical assumptions of single-basin radial convergence. | `eval_shape_mismatch` by `shape` |
