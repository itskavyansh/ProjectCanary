# Two-Node Configuration & C7 Recorded-Data Replay (`docs/two_node_and_c7_replay.md`)

> [!CAUTION]
> **SYNTHETIC / PLACEHOLDER THRESHOLDS — NOT HARDWARE-CALIBRATED.**
> The two-node configuration ([two_node_default.yaml](../configs/two_node_default.yaml)), synthetic generator, feature set, and replay adapter implement the **software infrastructure** now while calibration and field validation remain blocked on representative hardware telemetry logs.

---

## 1. Software Implemented vs Hardware-Blocked Scope

| Component | Status | Notes |
| --- | --- | --- |
| Two-node config ([two_node_default.yaml](../configs/two_node_default.yaml)) | Implemented (`PLACEHOLDER`) | Defines `NODE_01`/`NODE_02` baseline, windowing, and uncalibrated placeholder thresholds |
| Two-node synthetic generator & features ([two_node.py](../canary_sim/two_node.py)) | Implemented | Seeded simulator (`normal`, `gradual`, `rapid`, `abnormal_vibration`, `sensor_fault`, `comm_fault`, `gradual\|comm_fault`), swap- & shift-invariant features, decoupled diagnostics |
| C7 recorded-data replay adapter ([replay_adapter.py](../canary_sim/replay_adapter.py)) | Implemented | Reads `.json`, `.jsonl`, `.csv`, and DataFrames; normalizes `API.md` & simulation schemas; resamples causally without zero-filling gaps; routes 2-node or 4-node logs |
| CLI runner ([run_replay_recorded.py](../scripts/run_replay_recorded.py)) | Implemented | Exports `replay_summary.json`, `replay_features.csv`, `replay_diagnostics.csv` (and optional `replay_state_machine.csv`) |
| **Calibration against hardware** | **Blocked (requires hardware logs)** | Real MPU6050/HC-SR04/ADS1115 noise levels, confirmed field `distance` units, LoRa duty/loss cadence, and field-validated threshold tuning require recorded prototype logs |

---

## 2. Two-Node Geometric Identifiability Limitation

With 4 corner nodes (`NODE_01`–`NODE_04`), orthogonal-distance least squares across 4 downslope rays is **overdetermined** (when `>= 3` active nodes remain) and can distinguish a spatially converging basin from single-node IMU drift (`canary_sim/physics_monitor.py`).

With only **2 nodes (`NODE_01`, `NODE_02`)**, any two non-parallel vectors in 2-D fail to overdetermine a unique radial convergence focal point. Therefore:
- Every window diagnostic from `evaluate_two_node_window_diagnostics` explicitly emits `geometry_note = "UNDERDETERMINED_TWO_NODE_GEOMETRY"`.
- Cross-node corroboration is reported via `pair_dir_cos`, `pair_baseline_inward_cos`, signed/magnitude coherence, and `SINGLE_NODE_ANOMALY` ratio checks rather than claiming radial convergence fits.
- When 1 of 2 nodes drops (`SINGLE_NODE_ONLY`) or both nodes black out (`BLIND_BLACKOUT`), `two_node_motion_status` returns `UNRELIABLE` rather than fabricating `BOTH_NODES_ELEVATED`.

---

## 3. `API.md` Prototype Payload Mapping in `replay_adapter.py`

| Recorded / `API.md` Field | Replay Normalization Contract |
| --- | --- |
| `node_id` | Whitespace-trimmed non-blank ID (`NODE_01`, `NODE_02`, …) |
| `timestamp` / `created_at` / `time_s` | Parsed to numeric seconds; out-of-order & duplicate `(node_id, time_s)` rows audited in `audit`; rebased inside feature extraction |
| `tilt_x`, `tilt_y` (or `tilt_x_deg`, `tilt_y_deg`) | Mapped to degrees; masked to `NaN` when `mpu6050_status == "fault"` |
| `piezo_rms`, `piezo_peak`, `piezo_peak_to_peak` | Used natively when present; falls back to scalar `vibration` with `audit["piezo_source"] = "legacy_vibration_fallback"` |
| `distance` / `displacement` / `lidar_range_change_m` | `distance` scaled by `distance_input_unit` (default `cm -> m`) and lead-in baseline-subtracted per node; masked to `NaN` when `hc_sr04_status == "fault"` |
| `mpu6050_status`, `hc_sr04_status`, `ads1115_status` | `"fault"` raises hardware fault fraction -> `SENSOR_DEGRADED` and masks corrupted channels so sensor faults cannot masquerade as motion |
| Sampling gaps (`> max_gap_s`) | Marked `packet_received = 0` with `NaN` readings on the uniform grid (never zero-filled) |

---

## 4. Usage Example

```sh
cd simulation
python scripts/run_replay_recorded.py --input path/to/recorded.jsonl --out outputs/replay_check/ --topology auto --run-c8
```
