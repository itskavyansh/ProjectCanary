# C0 diagnostic replay plan

**SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock.**

This is a retrospective diagnostic pass over the known C8 result in 30e19fe83405206d1cf4b0114164f1a14da0e380 and [the prior report](report_states.md). Use the same 120 C0 flag-off runs, decision rules, defaults, baseline, label bounds, and scoring. The run will record this plan commit and UTC start time. There is no fitting, tuning, threshold sweep, or counterfactual.

## Frozen inputs

The following paths are relative to the standalone checkout. Hashes are SHA-256.

- `outputs/eval_states/metadata.json` — `57205c7ee7847ebe6804ce3e351dd7c0fa38d10272c66709700466e26a1e0298`. Its `frozen_sha256` map pins all 340 frozen artifacts, including the packet defaults. Verify all entries before and after. Its code hashes identify the original policy, baseline adapter, and scorer.
- `outputs/datasets_v3/features_test.csv` — `d9ff552db1a859d9172dfc3ce9209ba665c44944e7467ea2fadf1762920dbbf6`.
- `outputs/datasets_v3/features_train.csv` — `9308b0b8250759e43ff8f67b99eecbb870d53a72c2afc45e382baad282ae4a40`.
- `outputs/datasets_v3/labels_test.csv` — `25326451d3e03605f5f80083cf6294193637fd48e6a9378f58f45f24b8b9e0d3`.
- `outputs/datasets_v3/manifest.csv` — `4553387eaa27d9d895b02ac94b447d1d66ae4759c9a3ccf54de2e1dcb02d0d3a`.
- `outputs/eval_v3/trained_models_v3.pkl` — `9183b4bb7f0ddd0706c69ad464a7ea6075b068340822dd7b76c618bda34108a3`.
- `outputs/eval_v3/operating_points_v3.pkl` — `1045d81399f5fa16a6158d16032e75ef85ca2016f6ed2cf471c958fdc2e439be`.
- `outputs/eval_unknown/detector_thresholds.json` — `87d401a0f5920bef1c61d96bb1c578eaefdf748cd28c0c49827ee120e8862844`.
- `configs/state_machine_default.yaml` — `230110c4d00167136c01729062d2c345eb26901570e30f10489a06c9dcb0a556`.
- Prior result references under `outputs/eval_states/` include `headline.csv` (`a9a7c8d8f0d80bf45260b2de9ebcfde8dd00f07192a3604202685ff0458969ee`), `hazard_runs.csv` (`691300337c2c9183b24ea65f7853ea8046c90fb27cf6d2b79f72de3820153fcd`), `state_metrics.csv` (`b7fa8d2a5bec77159b8bd271ff7870b12c5fce7f640aa7996613ed8229431ec8`), and `state_transitions.csv` (`46d61e97be7d960a9d942a469f39b5bdbbeeee4f6af7fa0165497808e386f1fc`). The runner will preserve all prior outputs and stop before replay if a pinned input is missing or differs.

## Evidence and scoring

Write under `outputs/eval_states_diagnostics/`. The window trace records run and window keys, window close, frozen alarm state, raw prediction and score, freshness, corner availability, eligible source IDs, quorum, hub support, each ALERT-entry predicate, entry counter before and after, required count, prior and resulting states, modifiers, and actual constraints. Use N/A when a predicate is bypassed. Only scoring joins labels on run and window. The ten-run summary includes the baseline ALERT timestamps inside the event, gate failure counts and timestamps inside that event, simultaneous blockers, the longest qualifying streak, and any persistence-only timestamps.

Reconcile against the saved per-run outcomes, C8 change points and counts. Expect 22 detections by both policies, 10 baseline-only, none C8-only, eight neither, and 40 baseline versus four C8 false ALERT starts over 6.2485833 sensor hours. Stop interpretation if reconciliation fails.

Count a failed predicate as evidence for its window. Record simultaneous failures independently. Attribute an entire run to one gate only when a full trace shows it blocked every relevant opportunity with adequate evidence. Leave other runs unresolved as single-gate attributions and report observed blockers. Verify the score failure in `sim_test_gradual_2026112213`. No inference about how many detections a policy change would recover.
