# C8 state machine expectations

**SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock.**

Pre-registration for the frozen random forest and its v3 episode operating point (3-of-3 for activation). C8 consumes causal, chronological observations. Ground truth is joined only after decisions are made, for scoring.

- On flag-off test and shifted test, expect C8 to have a combined WATCH/ALERT boundary transition rate within 0.5–1.5x of baseline ALERT boundary transitions. Expect modifier-inclusive transitions to be higher under harsh links, especially C2 and C4. Count both so a change in modifier status cannot hide volatility.
- On blackout windows following a raised hazard, expect 100% retention up to the staleness timeout, zero transitions to NORMAL during the blackout, and zero unplanned cancellations. Timeout to UNKNOWN_ANOMALY is an explicit expiry, separately counted alongside any broader loss of hazard state.
- Expect at least some misses around sudden onset during blackout (particularly C3), weak gradual events, and combined faults. Holding protects previously raised hazards. Source availability can only screen the network-level prediction for eligibility, and cannot prove independent corroboration. Expect added ALERT persistence to delay some detections.
- Count ALERT detection against gradual and rapid event windows, plus delay from onset to the decision window close. Count false WATCH and ALERT episodes outside event windows and report sensor-time rates before slow-process rates. Report whole-run state occupancy and condition on observable blackout for the comm-loss metrics. Score stress sensor and network flags independently against their frozen evaluation intervals.
- Use run-bootstrap 95% intervals with seed 20261117 and exact intervals for zero counts. Treat repeated windows as dependent and use run-level opportunities for exact zero event-risk bounds. Report absent opportunities as undefined.
- Keep the frozen packet defaults, frozen six-class models, and their operating points intact. Run C0 as the single flag-off arm and C1–C4 in both committed gateway modes. Use fixed engineering placeholders for C8 and do not optimize against evaluation splits.
