"""C0 evidence. SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import pandas as pd

from scripts.run_eval_states import (
    BANNER, KEYS, SEED, build_frozen_outputs, load_config, load_replay_inputs, score_cohort, sha256,
)

PLAN = "docs/state_machine_diagnostic_plan.md"
C0 = dict(cohort="test", condition="C0", mode="flag_off")
REFERENCES = {
    "metadata.json": "57205c7ee7847ebe6804ce3e351dd7c0fa38d10272c66709700466e26a1e0298",
    "headline.csv": "a9a7c8d8f0d80bf45260b2de9ebcfde8dd00f07192a3604202685ff0458969ee",
    "hazard_runs.csv": "691300337c2c9183b24ea65f7853ea8046c90fb27cf6d2b79f72de3820153fcd",
    "state_metrics.csv": "b7fa8d2a5bec77159b8bd271ff7870b12c5fce7f640aa7996613ed8229431ec8",
    "state_transitions.csv": "46d61e97be7d960a9d942a469f39b5bdbbeeee4f6af7fa0165497808e386f1fc",
}
GATES = ("fresh_pass", "raw_hazard_pass", "score_pass", "quorum_pass", "baseline_hazard_pass",
         "persistence_pass", "entry_state_pass")


def verify_hashes(root, expected):
    for rel, digest in expected.items():
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing original artifact: {path}")
        if sha256(path) != digest:
            raise ValueError(f"Original artifact hash differs: {path}")


def plan_commit(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    commit = git("log", "-1", "--diff-filter=A", "--format=%H", "--", PLAN)
    if not commit or git("diff-tree", "--no-commit-id", "--name-only", "-r", commit) != PLAN:
        raise ValueError("Expected a reachable diagnostic plan committed alone")
    if git("status", "--porcelain", "--", PLAN):
        raise ValueError("The diagnostic plan differs from the committed version")
    return commit


def read_c0(path):
    data = pd.read_csv(path, keep_default_na=False, na_values=[""])
    return data[(data.cohort == C0["cohort"]) & (data.condition == C0["condition"])
                & (data.gateway_mode == C0["mode"])].reset_index(drop=True)


def compare(saved, replayed):
    actual = pd.DataFrame(replayed)[saved.columns].replace("", float("nan"))
    pd.testing.assert_frame_equal(actual, saved, check_dtype=False,
                                  check_exact=False, rtol=1e-7, atol=1e-8)


def summarize(run_id, event_windows):
    failed = {gate: [] for gate in GATES}
    simultaneous, persistence_only, baseline_alerts, qualified = [], [], [], []
    longest = streak = 0
    for window in event_windows:
        time = window["time_s"]
        blockers = [gate for gate in GATES if window[gate] is False]
        for gate in blockers:
            failed[gate].append(time)
        if len(blockers) > 1:
            simultaneous.append({"time_s": time, "gates": blockers})
        if window["qualifying_window"]:
            qualified.append(time)
            streak += 1
            longest = max(longest, streak)
            if window["persistence_pass"] is False and window["prior_state"] != "ALERT":
                persistence_only.append(time)
        else:
            streak = 0
        if window["baseline_alert"]:
            baseline_alerts.append(time)
    # This is direct trace evidence: the raw score requirement failed at every event close.
    # It does not estimate what a modified policy would do.
    score_throughout = len(failed["score_pass"]) == len(event_windows)
    baseline_times = set(baseline_alerts)
    return {
        "banner": BANNER, "simulation_id": run_id, "hazard_class": event_windows[0]["hazard_class"],
        "event_windows": len(event_windows), "baseline_alert_windows": len(baseline_alerts),
        "baseline_alert_times_s": json.dumps(baseline_alerts),
        **{f"{gate}_fail_windows": len(times) for gate, times in failed.items()},
        **{f"{gate}_fail_on_baseline_alert": len(baseline_times.intersection(times))
           for gate, times in failed.items()},
        **{f"{gate}_fail_times_s": json.dumps(times) for gate, times in failed.items()},
        "longest_qualifying_streak": longest, "qualifying_times_s": json.dumps(qualified),
        "persistence_only": bool(persistence_only), "persistence_only_times_s": json.dumps(persistence_only),
        "simultaneous_windows": len(simultaneous), "simultaneous_blockers": json.dumps(simultaneous),
        "run_attribution": "score failed every event window" if score_throughout else "no isolated run-level cause",
    }


def run_diagnostics(root: Path):
    out = root / "outputs/eval_states_diagnostics"
    if out.exists():
        raise FileExistsError(f"Diagnostic output already exists: {out}")
    references = {f"outputs/eval_states/{name}": digest for name, digest in REFERENCES.items()}
    verify_hashes(root, references)
    prior = root / "outputs/eval_states"
    reference = json.loads((prior / "metadata.json").read_text(encoding="utf-8"))
    expected = {**reference["frozen_sha256"], **references,
                "configs/state_machine_default.yaml": reference["state_config_sha256"]}
    if (len(reference["frozen_sha256"]) != 340 or reference["seed"] != SEED
            or reference["bootstrap_replicates"] != 1000):
        raise ValueError("Unexpected frozen C8 evaluation metadata")
    commit = plan_commit(root)
    verify_hashes(root, expected)
    started_at = datetime.now(timezone.utc).isoformat()

    datasets, manifest, model, op, stats, threshold = load_replay_inputs(root)
    features = pd.read_csv(datasets / "features_test.csv",
                           usecols=[*KEYS, "t_start", "t_end", *model.feature_cols])
    labels = pd.read_csv(datasets / "labels_test.csv")
    frame = build_frozen_outputs(features, model, op, stats, threshold).assign(late_drops=0)
    manifest = manifest[manifest.split == "test"]
    if not (set(frame.simulation_id) == set(labels.simulation_id) == set(manifest.simulation_id)
            and len(manifest) == 120 and len(frame) == len(labels) == 11400):
        raise ValueError("C0 run or window population differs from the frozen evaluation")

    trace, by_key, event_windows = [], {}, {}

    def collect(row):
        trace.append(row)
        by_key[row["simulation_id"], row["window_idx"]] = row

    def score_trace(run_id, truth, decisions):
        # Only this scorer joins event labels. The dictionary expansion leaves the policy trace unchanged.
        windows = []
        for label, baseline in zip(truth.itertuples(index=False), decisions[1], strict=True):
            if max(label.overlap_gradual, label.overlap_rapid) >= .5:
                windows.append(dict(
                    by_key[run_id, label.window_idx],
                    hazard_class="gradual" if label.overlap_gradual >= .5 else "rapid",
                    baseline_alert=baseline.state == "ALERT",
                ))
        event_windows[run_id] = windows

    config = load_config(root / "configs/state_machine_default.yaml")
    metrics, _, changes, _, runs = score_cohort(
        frame, labels, manifest, config,
        1000, SEED, **C0, trace_sink=collect, scored_sink=score_trace,
    )
    compare(read_c0(prior / "state_metrics.csv"), metrics)
    compare(read_c0(prior / "state_transitions.csv"), changes)
    compare(read_c0(prior / "hazard_runs.csv"), runs)
    outcomes = {}
    for row in runs:
        outcomes.setdefault(row["simulation_id"], {})[row["method"]] = row["detected"]
    paired = Counter((row["baseline"], row["c8"]) for row in outcomes.values())
    if dict(paired) != {(True, True): 22, (True, False): 10, (False, False): 8}:
        raise ValueError(f"C0 paired counts did not reconcile: {paired}")
    false_alerts = {row["method"]: row for row in metrics if row["metric"] == "false_alert_sensor_h"}
    if {k: v["numerator"] for k, v in false_alerts.items()} != {"baseline": 40, "c8": 4}:
        raise ValueError("C0 false ALERT counts did not reconcile")
    summary = [summarize(run, event_windows[run]) for run, hit in outcomes.items()
               if hit["baseline"] and not hit["c8"]]
    audit_run = next(row for row in summary if row["simulation_id"] == "sim_test_gradual_2026112213")
    audit_scores = [row["model_score"] for row in event_windows[audit_run["simulation_id"]]
                    if row["raw_hazard_pass"] and row["baseline_alert"]]
    if not audit_scores or max(audit_scores) >= config.alert_enter_score:
        raise ValueError("Previously observed score failure did not reconcile")

    verify_hashes(root, expected)
    out.mkdir()
    trace_df = pd.DataFrame(trace)
    for column in ("node_availability", "available_sources", "eligible_sources"):
        trace_df[column] = trace_df[column].map(json.dumps)
    trace_df.to_csv(out / "policy_trace.csv", index=False, na_rep="N/A")
    pd.DataFrame(summary).to_csv(out / "baseline_only_misses.csv", index=False)
    metadata = dict(
        banner=BANNER, plan_commit=commit, replay_started_utc=started_at, **C0, seed=SEED,
        frozen_count=len(reference["frozen_sha256"]), inputs_sha256=expected,
        window_count=len(trace), c8_change_points_compared=len(changes),
        bootstrap_replicates=1000, audit_run_max_raw_hazard_score=max(audit_scores),
        paired=dict(both=22, baseline_only=10, c8_only=0, neither=8),
        false_alerts={method: {"episodes": int(row["numerator"]), "sensor_hours": float(row["denominator"])}
                      for method, row in false_alerts.items()},
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"C0 reconciled: {len(trace)} windows, {len(changes)} change points, 340 frozen hashes. {out}")
