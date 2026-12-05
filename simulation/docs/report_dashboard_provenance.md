# Dashboard Provenance, Side-by-Side Version Comparison & Evidence Boundaries (B7–B8 / C12–C13)

**SYNTHETIC / SIMULATION — NOT VALIDATED ON REAL DATA.**
Simulated decision support, not a safety interlock.

## 1. Scope

Unit 6 completes the dashboard provenance and version-comparison deliverables without altering the default `/simulation` two-example judge demo (`src/pages/SimulationDemo.tsx`) or any of the 19 frozen `public/sim/*.json` artifacts:

- **Exporter:** [export_provenance_and_versions.py](../scripts/export_provenance_and_versions.py) (read-only; verifies frozen model SHA-256 digests before and after building; zero `.fit()` calls).
- **Artifact:** [provenance_and_versions.json](../../public/sim/provenance_and_versions.json) (`86,776` bytes, keeping total `public/sim/*.json` at `1,906,699` bytes under the `2 MB` cap).
- **Dashboard Route:** [SimulationProvenanceSection.tsx](../../src/pages/SimulationProvenanceSection.tsx), wired as the 6th tab (`/simulation/provenance`) in [SimulationStudy.tsx](../../src/pages/SimulationStudy.tsx).

## 2. Cryptographic Provenance Coverage

`provenance_and_versions.json` records SHA-256 digests and exact byte sizes across:

1. **15 Product Configs** (`simulation/configs/*.yaml` and `noise_profile.json`).
2. **5 Frozen Model & Operating-Point Artifacts** (`eval_v3/trained_models_v3.pkl`, `eval_v3/operating_points_v3.pkl`, `eval_v3/eval_v3_configs.json`, `eval/trained_models.pkl`, `eval_v2/operating_points_v2.pkl`).
3. **7 Frozen v3 Dataset Artifacts** (`datasets_v3/manifest.csv` plus the 6 split feature CSVs).
4. **6 Stage 3 Evaluation Reports + 346-File Frozen Diagnostics Manifest** (`outputs/eval_states_diagnostics/metadata.json`).

## 3. Side-by-Side Version Evidence Summary

All comparison rows are read verbatim from saved evaluation CSVs:

- **v2 vs. v3 Features** (`eval_v3/v2_vs_v3_all_snr_comparison.csv`, `v2_vs_v3_snr_gt_2_comparison.csv`): Adding 10 radial-convergence & coherence features lifts RF `broad_basin` (`k=3, m=3`) exact run detection from `0.425` to `0.725` (`+0.300`) and cuts `shifted_test` (`SNR >= 2`, `k=1`) `gradual <-> sensor_fault` confusions from `172` to `108` (`51` vs `102` under `k=3, m=3`).
- **v3 vs. Stage 3 C4 Decoupled** (`simulation/outputs/eval_event_health/*.csv`): C4 eliminates `comm_fault` overwrites of active ground hazards (`comm_mask_rate_on_events = 0.0000` vs `0.8528` on v3 RF under `C4 robust`), lifting `C4 robust` 4-class `event_macro_f1` from `0.4505` to `0.6167` (`c4_rf_vB`), while shared IMU-channel corruption still degrades `gradual` recall under simultaneous `gradual|sensor_fault`.
- **v3 Baseline vs. Experimental C8** (`eval_states/headline.csv`, marked experimental and **not** deployed on `/simulation`): On `C0 test`, C8 reduces false ALERTs from `6.4015` to `0.6401` per sensor-hour (while raising `3.2007` false WATCH/sensor-hour), paired with a `-25.0 pp` detection drop (`80.0%` / `32 of 40` runs -> `55.0%` / `22 of 40` runs) and longer delay (`48.19 s` -> `64.01 s`).
- **C2 Physics Monitor & B3–B5 Drift/Realism** (`simulation/outputs/eval_physics_monitor/physics_cohort_summary.csv`, `simulation/outputs/eval_realism_failures/*.csv`): Under `0.50 deg` / `0.80 deg` synthetic parallel 4-node drift, frozen `v3 RF` emits `56.17%` / `48.94%` false hazards, while C2 maintains `0.0000` `CONSISTENT` (`70.21%` / `99.57%` `INCONSISTENT`) and the B4 parallel-drift check flags `88.94%` / `99.57%` (`0.0000` false parallel flags on `1.40 deg` converging basins).

## 4. Evidence Boundaries & Open Hardware Gate

The dashboard explicitly distinguishes frozen closed-world synthetic evaluations (`v2`, `v3`), Stage 3 synthetic diagnostics (`Packets`, `C2`, `C4`, experimental `C8`, optional `B3–B5`), uncalibrated bench noise baselines (`NODE_01..NODE_03` only), and **C7 two-node recorded-data replay**, which remains blocked on representative multi-condition hardware logs before field calibration.
