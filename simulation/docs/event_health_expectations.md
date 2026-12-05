# Pre-Registered Expectations for C4: Separate Physical Event and Health Outputs (`docs/event_health_expectations.md`)

> **SYNTHETIC / SIMULATION — PRE-REGISTRATION COMMITTED BEFORE C4 SCORING.**
> All parameters in `configs/event_health_default.yaml` are engineering `PLACEHOLDER` values fit/tuned strictly on `train`/`val` splits of frozen `datasets_v3`. Frozen `schema_v1`, `features.py`, `models.py`, `alarm.py`, `packets.py`, and `ProjectCanary-Sim` hashes remain untouched.

This document pre-registers quantitative and qualitative hypotheses (`EH1–EH6`) for the decoupled 3-head C4 architecture (`event_class`, `sensor_health`, `network_health`, plus `event_observability`) compared side-by-side against the frozen 6-class single-label baseline (`v3_threshold_rule`, `v3_logistic_regression`, `v3_random_forest`) before any C4 evaluation is executed.

---

## Pre-Registered Hypotheses

1. **`EH1` (Clean `test` non-regression and health fidelity):**
   - On single-condition `test` windows (all SNR and `SNR >= 2`), decoupled `c4_rf_vA` and `c4_rf_vB` preserve 4-class physical `event_macro_f1` (`normal`, `gradual`, `rapid`, `abnormal_vibration`) within `±0.03` of frozen `v3_random_forest` and keep `normal`-run physical false-hazard rate `<= v3_random_forest + 0.02`.
   - Simultaneously, C4 achieves `>= 0.70` `sensor_health` F1 (`SENSOR_DEGRADED` vs `OK` across clean `test`), `>= 0.90` `network_health` F1 (`NETWORK_DEGRADED`/`BLACKOUT` vs `OK` across clean `test`), and `<= 0.02` false `SENSOR_DEGRADED` / false `NETWORK_DEGRADED` rates on `normal` runs.

2. **`EH2` (Compound event + `comm_fault` unmasking on `stress`):**
   - On compound `stress` slices (`gradual|comm_fault`, `rapid|comm_fault`, `abnormal_vibration|comm_fault`), frozen single-label `v3_random_forest` and `v3_threshold_rule` overwrite physical events with `comm_fault` predictions.
   - Because C4 removes `comm_*`/`missing_frac`/`latency` from the physical event head and separates `network_health`, C4 eliminates `comm_fault` label overwriting (`0%` by construction), improves physical event recall on non-blackout (`event_observability != BLIND_BLACKOUT`) compound windows by `>= +15` percentage points over `v3_random_forest` (`>= +30` pp over `v3_threshold_rule`), and simultaneously flags `network_health != OK` on `>= 85%` of those compound windows.
   - On `network_outage` blackout windows (`comm_nodes_unavailable == 4`), C4 explicitly surfaces `event_observability == "BLIND_BLACKOUT"` and `network_health == "BLACKOUT"` on `100%` of windows rather than asserting `OBSERVABLE` normal.

3. **`EH3` (Compound event + `sensor_fault` separation on `stress`):**
   - On `gradual|sensor_fault`, `rapid|sensor_fault`, and `abnormal_vibration|sensor_fault`, C4 eliminates `sensor_fault` overwriting of the event output and improves joint `(event_class, sensor_health)` accuracy over frozen 6-class v3.
   - Separation is expected to be strongest on hub-LiDAR faults (`motor_stall`, `wrong_dwell_position`, `stale_readings`, `hub_self_motion` — where `X_event` is strictly hub-free) and `abnormal_vibration|sensor_fault`; severe single-node IMU tilt faults during low-SNR `gradual`/`rapid` remain intrinsically harder because the tilt channel itself is corrupted, and the evaluation report will commit to publishing the exact hub-vs-IMU breakdown.

4. **`EH4` (Dual-health detection on `sensor_fault|comm_fault`):**
   - On `sensor_fault|comm_fault` compound windows, any single-label 6-class v3 classifier achieves `0%` joint detection by construction.
   - C4 simultaneously detects both `sensor_health == SENSOR_DEGRADED` and `network_health != OK` while keeping physical `event_class == normal` (low false physical hazard rate).

5. **`EH5` (Packet-layer `C0–C4` unmasking & non-creation of hazards):**
   - Across `C1`–`C4` (`naive` and `robust`) replays of the 120 frozen `test` run specs, C4 eliminates `gradual`/`rapid` → `comm_fault` hijacking, improves physical event recall on `C2` (`15%` bursty loss) and `C3` (`30%` loss + 1-node blackout), scales `network_health != OK` monotonically with packet severity (`C0 <= C1 < C2 < C3 <= C4`), keeps `normal`-run false physical hazard rate `<= 0.03` and false `SENSOR_DEGRADED` `<= 0.02` across `C0–C4`, and surfaces `PARTIAL_COVERAGE` / `BLIND_BLACKOUT` on `C4` Robust.

6. **`EH6` (Variant B ablation & metamorphic invariants):**
   - Variant B (`c4_rf_vB`, adding `train`-only 1-node/2-node dropout augmentation for the physical event head) stays within `±0.02` clean `test` macro-F1 of Variant A (`c4_rf_vA`) and matches or improves event recall under partial packet loss (`C2`/`C3` and `stress` `*|comm_fault`) without inflating `normal` false alerts.
   - All 3 heads (`event_class`, `sensor_health`, `network_health`) and probabilities are strictly invariant under all 24 node-ID permutations and constant timestamp shifts, and all `fit_*` functions reject forbidden evaluation splits (`test`, `shifted_test`, `stress`, `broad_basin`) and `diag_*` columns.
