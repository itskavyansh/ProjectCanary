# B3–B5 Simulation Realism, Correlated Multi-Node Drift Check & Documented Failure Analysis (`docs/report_realism_and_failures.md`)

> [!CAUTION]
> **SYNTHETIC / SIMULATION — EXPERIMENTAL DIAGNOSTICS & PLACEHOLDER REALISM ONLY (NOT FIELD-VALIDATED).**
> Every parameter in [realism_b3_default.yaml](../configs/realism_b3_default.yaml) is an uncalibrated engineering **`PLACEHOLDER`** disabled by default (`enabled: false`). All frozen baseline artifacts (`schema_v1`, `engine.py`, `sensors.py`, `confounders.py`, `faults.py`, `features.py`, `models.py`, `alarm.py`, `packets.py`, `trained_models_v3.pkl`, and all 346 pinned hashes in `ProjectCanary-Sim`) remained strictly untouched (`bad_or_missing=0`).

---

## 1. Implemented Capabilities (`canary_sim/realism.py`)

1. **LiDAR Beam & Invalid Return Model (`apply_lidar_beam_realism`):**
   - Computes beam divergence spot radius (`range * beam_divergence_mrad * 1e-3`), local tilted-corner incidence angle, two-way Beer-Lambert dust extinction (`exp(-2 * k * R)`), and incidence-scaled range noise.
   - Marks low-SNR / over-grazing / over-range dwells `ev_valid = False` (`NaN` after `sensors.finalize`, never zero-filled) and injects stochastic dust/foreground clutter short-range echoes.
2. **IMU Thermal Drift Model (`apply_imu_thermal_drift`):**
   - Models lagged per-node enclosure warming ($\Delta T_{\text{amb}}$ filtered with first-order lag $\tau_k$), thermal bias sensitivity, scale-factor drift, and cross-axis coupling.
   - Also supports world-aligned common-mode drift along any fixed azimuth (`correlated_world_axis_deg`) for stress-testing correlated parallel drift vs converging basins.
3. **Richer Piezo Model (`apply_richer_piezo_model`):**
   - Adds cyclic distance-attenuated surface machinery hum, surface-wave arrival delay and $1 / (1 + d/d_0)^\alpha$ exponential ring-down knocks, and strict ADS1115 `±4.096 V` rail saturation clipping.
4. **Correlated Multi-Node Drift Check (`check_correlated_multi_node_drift`):**
   - Purely observable, node-permutation-invariant, and timestamp-shift-invariant check using active-node tilts (`>= 3` active nodes), `dir_pairwise_cos_mean`, `dir_circular_spread`, `dir_convergence_weighted_cos`, and `dir_convergence_residual_m`.
   - **Key geometric finding:** When 4 corner vectors are nearly parallel (`cos >= 0.85`, `spread <= 0.12`), small IMU noise can push `_fit_radial_convergence`'s clipped focal estimate `c_hat` out toward `[-100, 120] m` where orthogonal residuals drop below `3 m`, creating a false convergence illusion. Adding a strict parallel clause (`dir_pairwise_cos_mean >= 0.85` AND `dir_circular_spread <= 0.12`) alongside the residual-gated clause (`cos >= 0.70`, `spread <= 0.25`, `residual >= 6.5 m`) resolves this cleanly while firing on only `0.5%` of standard `gradual` basins and `0.7%` of `normal` runs in `features_train.csv`.

---

## 2. B3 Realism Stress Sweep (`realism_stress_summary.csv`)

Evaluated across `10` deterministic `normal` runs (`950` trainable windows) and `10` deterministic `gradual` basins (`peak_tilt_deg = 1.4°`, `666` active gradual windows) per arm:

| Realism Arm | `run_class` (`n`) | `v3_rf` Hazard/Recall | `v3_rf` `sensor_fault` | `c4_rf_vA` Hazard/Recall | `c4_rf_vA` `SENSOR_DEGRADED` | `c2` `CONSISTENT` | `c2` `INCONSISTENT` | LiDAR Invalid / Clutter |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_off` | `normal` (`950`) | 0.1347 | 0.0032 | 0.0232 | 0.0000 | **0.0000** | 0.0116 | 0 / 0 |
| `lidar_beam_only` | `normal` (`950`) | 0.1253 | 0.0663 | 0.0232 | 0.1421 | **0.0000** | 0.0116 | 0 / 13 |
| `imu_thermal_only` | `normal` (`950`) | 0.1063 | 0.0032 | 0.0126 | 0.0000 | **0.0000** | 0.0200 | 0 / 0 |
| `richer_piezo_only` | `normal` (`950`) | 0.1337 | 0.0032 | 0.0232 | 0.0000 | **0.0000** | 0.0116 | 0 / 0 |
| `all_b3_realism` | `normal` (`950`) | 0.0968 | 0.0726 | 0.0126 | 0.1432 | **0.0000** | 0.0200 | 0 / 13 |
| `baseline_off` | `gradual` (`666`) | 0.6517 | 0.0015 | 0.6982 | 0.0405 | 0.4474 | 0.2553 | 0 / 0 |
| `lidar_beam_only` | `gradual` (`666`) | 0.6381 | 0.0631 | 0.6982 | 0.1111 | 0.4474 | 0.2553 | 0 / 15 |
| `imu_thermal_only` | `gradual` (`666`) | 0.6276 | 0.0045 | 0.6111 | 0.0601 | 0.3769 | 0.3273 | 0 / 0 |
| `richer_piezo_only` | `gradual` (`666`) | 0.6532 | 0.0015 | 0.6952 | 0.0405 | 0.4474 | 0.2553 | 0 / 0 |
| `all_b3_realism` | `gradual` (`666`) | 0.6006 | 0.0841 | 0.6096 | 0.1306 | 0.3769 | 0.3273 | 0 / 15 |

- **Takeaways:**
  - `richer_piezo_only` stays strictly benign (`0` false physical hazards added on `normal`).
  - `lidar_beam_only` injects sparse foreground dust echoes (`13–15` across `10` runs) that `c4_rf_vA` (`0.1421`) and `v3_rf` (`0.0663`) flag as range/sensor anomalies without inflating false physical ground hazards.
  - `imu_thermal_only` causes a mild recall reduction on `1.4°` `gradual` basins (`-8.7 pp` in `c4_rf_vA`, `-2.4 pp` in `v3_rf`, `-7.1 pp` in `c2 CONSISTENT`) due to independent random-sign per-node thermal offsets perturbing radial vector coherence.

---

## 3. Correlated Multi-Node Parallel Drift Check (`correlated_drift_sweep.csv`)

Late windows (`t >= 120 s`) across `5` deterministic seeds per amplitude vs `5` converging `1.40°` gradual basins:

| Pattern (`n_windows`) | `v3_rf` False Hazard / Recall | `c4_rf_vA` Hazard / Recall | `c2` `CONSISTENT` | `c2` `INCONSISTENT` | `drift_check`: `PARALLEL_DRIFT_SUSPECTED` | `drift_check`: `CONVERGING_BASIN_LIKE` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `parallel_drift_0.10deg` (`235`) | 0.1362 | 0.0000 | **0.0000** | 0.0298 | 0.0596 | 0.0170 |
| `parallel_drift_0.25deg` (`235`) | 0.2894 | 0.0043 | **0.0000** | 0.1149 | 0.4638 | **0.0000** |
| `parallel_drift_0.50deg` (`235`) | 0.5617 | 0.0468 | **0.0000** | 0.7021 | **0.8894** | **0.0000** |
| `parallel_drift_0.80deg` (`235`) | 0.4894 | 0.2128 | **0.0000** | **0.9957** | **0.9957** | **0.0000** |
| `converging_gradual_basin_1.40deg` (`340`) | 0.7176 | 0.6735 | **0.5324** | 0.1559 | **0.0000** | **0.6676** |

- **Result:** Frozen `v3_rf` raises false physical hazard alarms on `56.2%` (`0.50°`) and `48.9%` (`0.80°`) of correlated parallel-drift windows. Meanwhile `c2` emits **`0.00%` `CONSISTENT`** (`70.2%–99.6%` `INCONSISTENT`), and `check_correlated_multi_node_drift` flags **`88.94%`–`99.57%` `PARALLEL_DRIFT_SUSPECTED`** with **`0.00%`** false parallel flags on the converging gradual basins. *(Caveat from `broad_basin`: very wide far-off-centre basins where all 4 rays become nearly co-directional across the 20 m square trigger the parallel-alignment heuristic on `11.1%` of `broad_basin` `SNR >= 2` windows.)*

---

## 4. Documented Failure Examples Catalogue (`F1–F6`, `failure_examples_catalogue.csv`)

Reproducible failure cases generated by [run_eval_realism_failures.py](../scripts/run_eval_realism_failures.py):

| ID | Failure Mode | Seed (`win_idx`, `t_start`) | True Label | `max_tilt` / `pw_cos` / `conv_res` / `hub_res` | `v3_rf` | `c4_rf_vA` (`ev\|sh\|nw`) | `c2` (`status(ref)`) | `drift_check` | Root Cause & Mitigation Boundary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F1** | Sub-noise gradual basin (`0.14°`) | `20261351` (`w72`, `180 s`) | `gradual` | `0.221°` / `0.643` / `14.48 m` / `0.029 m` | `normal` | `normal\|OK\|OK` | `QUIET(OK)` | `QUIET` | Tilt SNR `< 1` below `~0.19°` baseline IMU noise; physically indistinguishable from benign noise without lower-noise hardware. |
| **F2** | Correlated parallel 4-node drift (`0.80°`) | `20261340` (`w9`, `22.5 s`) | `normal` | `0.325°` / `0.947` / `13.57 m` / `0.012 m` | `normal` | `normal\|OK\|OK` | `QUIET(OK)` | **`PARALLEL_DRIFT_SUSPECTED`** | At higher amplitudes (`0.50°–0.80°`, late windows), `v3_rf` fires `48.9%–56.2%` false hazards; `c2` + `drift_check` expose the non-converging parallel pattern. |
| **F3** | LiDAR dust clutter false-short return | `20261352` (`w16`, `40.0 s`) | `normal` | `0.196°` / `-0.101` / `13.60 m` / `0.488 m` | `sensor_fault` | `normal\|SENSOR_DEGRADED\|OK` | `QUIET(HUB_RANGE_ANOMALY)` | `QUIET` | Foreground dust return creates `0.488 m` residual; isolated to `sensor_health` / `HUB_RANGE_ANOMALY` rather than triggering a physical hazard. |
| **F4** | Localized piezo ring-down + machinery hum | `20261353` (`w81`, `202.5 s`) | `normal` | `0.294°` / `-0.329` / `13.43 m` / `0.023 m` | `normal` | `normal\|OK\|OK` | `QUIET(OK)` | `MIXED_OR_SINGLE_NODE` | Benign localized knock peaks remain below the sustained `>= 3`-node `abnormal_vibration` margin. |
| **F5** | IMU bias step during weak gradual basin | `20261354` (`w31`, `77.5 s`) | `gradual` | `0.923°` / `0.727` / `5.26 m` / `0.039 m` | `gradual` | `gradual\|OK\|OK` | **`INCONSISTENT(OK)`** | `MIXED_OR_SINGLE_NODE` | `+0.5°` single-node bias skews the 4-ray vector geometry into `INCONSISTENT`, illustrating how concurrent IMU faults degrade geometric corroboration. |
| **F6** | Full blackout during rapid collapse | `20261355` (`w34`, `85.0 s`) | `rapid` | `0.000°` / `0.000` / `0.74 m` / `0.037 m` | `comm_fault` | `normal\|OK\|BLACKOUT` | **`UNRELIABLE(OK)`** | `UNRELIABLE` | Zero packets received (`comm_nodes_unavailable = 4`) makes physical ground state unobservable; C4 + C2 surface `BLIND_BLACKOUT` / `UNRELIABLE` and C8 holds any prior active hazard briefly before `UNKNOWN_ANOMALY`. |
