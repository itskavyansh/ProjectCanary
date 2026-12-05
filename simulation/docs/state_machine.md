# C8 state machine

**SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock.**

C8 consumes the frozen v3 random forest's predicted class and score, its persisted episode operating-point class, the frozen Robust Mahalanobis flag, and observable source availability and packet diagnostics. The machine accepts one chronological observation per window and returns the primary state, zero or more modifiers, the eligible source IDs, and a reason. Each run starts with a fresh machine. The primary states are `NORMAL`, `WATCH`, `ALERT` and `UNKNOWN_ANOMALY`. `SENSOR_DEGRADED` and `NETWORK_DEGRADED` can accompany any primary state. A plain `NORMAL` with degraded flags still indicates degraded observation quality.

## Transitions

- WATCH requires consecutive qualifying gradual or rapid predictions. ALERT requires a higher score, the frozen persisted hazard alarm, and its own consecutive qualifying windows. Both require a quorum of available, eligible corners or a fresh hub with a source-level supporting prediction. A detected source-level `sensor_fault` excludes that source. A network-level `sensor_fault` raises the modifier and supplies no current hazard evidence.
- Lower score thresholds hold WATCH and ALERT when signals are near the entry thresholds. Sustained WATCH evidence can lower ALERT to WATCH after the minimum dwell. A clean recovery to NORMAL requires the configured consecutive clean windows and minimum dwell. Fresh clean windows also clear latched modifiers after their recovery count.
- Staleness is explicit elapsed packet age, or loss of corner quorum or severe missingness without a supporting hub. Degraded links with still-usable data can continue to provide qualifying evidence. During staleness, both entry counters reset and an already raised hazard remains active with `NETWORK_DEGRADED`. The timeout is measured from the first stale window close. At expiry C8 records `stale_timeout`, moves to `UNKNOWN_ANOMALY`, and retains the last hazard. A stale stream with no prior active hazard goes directly to `UNKNOWN_ANOMALY`. Fresh data resumes evaluation and recovery. A single fresh window ends a continuous stale episode.
- The anomaly flag alone can elevate NORMAL to UNKNOWN_ANOMALY. It supplies no WATCH or ALERT evidence. An already active hazard can persist for the normal recovery, dwell, and staleness rules.

The frozen evaluation stream has global class and score and per-corner availability. Where node classifications are absent, two available corners act as an eligibility proxy for the aggregate result. Availability does not establish independent agreement or hardware health. Node and hub predictions can be supplied if a frozen upstream source provides them. The frozen evaluation does not have those predictions, so it cannot measure the real-world benefit of source-specific corroboration. No run truth, fault injection plan, or true-centre diagnostics enter a state decision.

All state-machine configuration values are PLACEHOLDERS. The checked-in defaults are fixed engineering assumptions. Any threshold selection belongs on validation runs only. The six-class models, feature extraction, frozen operating point, unknown detector threshold and packet defaults remain inherited.

## Local evaluation

From the standalone checkout, run `python -B scripts/run_eval_states.py`. In the integrated simulation checkout use `--data-root` pointing to the local standalone checkout that holds the frozen datasets and model files. The runner uses those local artifacts, reproduces the packet arms in memory, and writes under its own `outputs/eval_states/`. The replay consumes frozen window features at their logical close times and counts late drops by gateway receive time. This simulation has no deployed event-time or gateway processing deadline guarantee.
