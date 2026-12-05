"""Replay frozen v3 outputs. SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from canary_sim import alarm, confounders, dataset, engine, evaluate, labels, packets, sensors
from canary_sim.state_evaluation import aggregate, paired_difference, score_run
from canary_sim.state_machine import (
    BANNER, CORNERS, HAZARD_CLASSES, Decision, NodeObservation,
    Observation, State, StateMachine, load_config,
)
from scripts import export_explainer_sample as explainer
from scripts.run_eval_packets import generate_condition_test_features

KEYS = ["simulation_id", "window_idx"]
MISSING = [f"{node}_missing_frac" for node in CORNERS]
SEED = 20261117
BASELINE_MODIFIERS = {
    "sensor_fault": State.SENSOR_DEGRADED,
    "comm_fault": State.NETWORK_DEGRADED,
}


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def frozen_hashes(root: Path) -> dict[str, str]:
    frozen = {}
    for folder in ("canary_sim", "configs", "outputs", "scripts"):
        for path in sorted((root / folder).rglob("*")):
            rel = path.relative_to(root)
            if (path.is_file() and "__pycache__" not in rel.parts and "eval_states" not in rel.parts
                    and path.name not in {"state_machine.py", "state_evaluation.py",
                                          "state_machine_default.yaml", "run_eval_states.py"}):
                frozen[rel.as_posix()] = sha256(path)
    return frozen


def build_frozen_outputs(obs: pd.DataFrame, model, op, unknown_stats: dict, unknown_threshold: float) -> pd.DataFrame:
    """Whitelist model inputs and compute inherited predictions without touching scoring labels."""
    frame = obs[[*KEYS, "t_start", "t_end", *model.feature_cols]].copy()
    frame = frame.sort_values(["simulation_id", "t_start"], kind="stable").reset_index(drop=True)
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate observable window keys")
    probabilities = model.predict_proba(frame)
    choices = probabilities.argmax(axis=1)
    classes = list(model.pipeline.classes_)
    op_preds = op.predict_window(frame)
    frame["predicted_class"] = np.asarray(classes)[choices]
    frame["model_score"] = probabilities[np.arange(len(frame)), choices]
    frame["alarm_state"], _ = alarm.apply_persistence_df(frame, op_preds, k=3, m=3)
    unknown = np.zeros(len(frame), dtype=bool)
    for _, run in frame.groupby("simulation_id", sort=False):
        _, _, unknown[run.index] = explainer._score_unknown_anomaly_run(
            run, model.feature_cols, unknown_stats, unknown_threshold, k=3, m=3
        )
    frame["unknown_anomaly"] = unknown
    return frame[[*KEYS, "t_start", "t_end", *MISSING, "comm_missing_frac_net",
                  "hub_staleness_max_s", "predicted_class", "model_score", "alarm_state", "unknown_anomaly"]]


def replay_run(run: pd.DataFrame, config, *, trace_sink=None) -> tuple[list[Decision], list[Decision]]:
    machine = StateMachine(config)
    c8, baseline = [], []
    last_hazard = None
    prior_receipt = None
    for row in run.itertuples(index=False):
        has_receipt = any(getattr(row, col) < 1 for col in MISSING)
        if has_receipt or prior_receipt is None:
            prior_receipt = row.t_end
        obs = Observation(
            time_s=row.t_end,
            predicted_class=row.predicted_class,
            model_score=row.model_score,
            alarm_state=row.alarm_state,
            unknown_anomaly=row.unknown_anomaly,
            nodes=tuple(NodeObservation(node, 1 - getattr(row, col)) for node, col in zip(CORNERS, MISSING)),
            missing_fraction=row.comm_missing_frac_net,
            late_drops=int(row.late_drops),
            staleness_s=row.t_end - prior_receipt,
            hub_staleness_s=row.hub_staleness_max_s,
        )
        trace = {} if trace_sink is not None else None
        current = machine.step(obs, trace=trace)
        if trace is not None:
            trace_sink(dict(
                banner=BANNER, simulation_id=row.simulation_id, window_idx=row.window_idx,
                time_s=row.t_end, **trace, state=current.state,
                flags="|".join(sorted(current.flags)), reason=current.reason,
            ))
        c8.append(current)
        baseline_state = State.ALERT if row.alarm_state in HAZARD_CLASSES else State.NORMAL
        if baseline_state == State.ALERT:
            last_hazard = State.ALERT
        flag = BASELINE_MODIFIERS.get(row.alarm_state)
        baseline_flags = frozenset({flag}) if flag is not None else frozenset()
        baseline.append(Decision(row.t_end, baseline_state, baseline_flags, current.stale,
                                 False, last_hazard, "baseline", ()))
    return c8, baseline


def score_cohort(frame, truth, manifest, config, n_boot, seed, cohort, condition, mode, *,
                 trace_sink=None, scored_sink=None):
    """Run the machine before joining the evaluation-only reference."""
    truth_runs = dict(tuple(truth.groupby("simulation_id", sort=False)))
    run_meta = manifest.set_index("simulation_id")
    by_method = {"c8": [], "baseline": []}
    log = []
    stress_groups = {}
    hazard_runs = []
    for run_id, run in frame.groupby("simulation_id", sort=False):
        decisions = replay_run(run, config, trace_sink=trace_sink)
        truth_run = truth_runs[run_id].sort_values("window_idx", kind="stable")
        np.testing.assert_array_equal(run.window_idx, truth_run.window_idx)
        np.testing.assert_allclose(run.t_end, truth_run.t_end)
        meta = run_meta.loc[run_id]
        if scored_sink is not None:
            scored_sink(run_id, truth_run, decisions)
        for method, series in zip(by_method, decisions):
            scores = score_run(series, truth_run, meta.duration_s, meta.compression_factor)
            by_method[method].append(scores)
            if cohort == "stress":
                stress_groups.setdefault((meta.conditions, method), []).append(scores)
            if scores["hazard_detected"][1]:
                event = truth_run.overlap_gradual.ge(.5) | truth_run.overlap_rapid.ge(.5)
                first_event_idx = int(np.flatnonzero(event)[0])
                delay, detected = scores["detection_delay_s"]
                hazard_runs.append({
                    "method": method, "simulation_id": run_id,
                    "hazard_class": "gradual" if truth_run.overlap_gradual.ge(.5).any() else "rapid",
                    "first_event_window_stale": series[first_event_idx].stale,
                    "detected": bool(detected), "delay_sensor_s": delay if detected else None,
                })
        for index, decision in enumerate(decisions[0]):
            prior = decisions[0][index - 1] if index else None
            if (prior is None or (decision.state, decision.flags, decision.stale, decision.held_hazard) !=
                    (prior.state, prior.flags, prior.stale, prior.held_hazard)):
                log.append({
                    "banner": BANNER, "cohort": cohort, "condition": condition,
                    "gateway_mode": mode, "simulation_id": run_id, "time_s": decision.time_s,
                    "state": decision.state, "flags": "|".join(sorted(decision.flags)),
                    "stale": decision.stale, "held_hazard": decision.held_hazard,
                    "last_hazard": decision.last_hazard, "reason": decision.reason,
                })
    context = dict(banner=BANNER, cohort=cohort, condition=condition, gateway_mode=mode)
    metrics = [dict(context, method=method, **row)
               for method, runs in by_method.items() for row in aggregate(runs, n_boot, seed)]
    diffs = [dict(context, **row)
             for row in paired_difference(by_method["c8"], by_method["baseline"], n_boot, seed)]
    compounds = [dict(context, conditions=combo, method=method, **row)
                 for (combo, method), runs in stress_groups.items()
                 for row in aggregate(runs, n_boot, seed)
                 if row["metric"].startswith(("flag_", "time_in_"))]
    return metrics, diffs, log, compounds, [dict(context, **row) for row in hazard_runs]


def replay_packet_arm(job):
    root, ref = job
    condition, mode = ref["condition"], ref["gateway_mode"]
    configs = root / "configs"
    scenario = engine.load_config(configs / "scenario_default.yaml")
    sensor = sensors.load_sensor_config(configs / "sensor_default.yaml")
    conf = confounders.load_confounder_config(configs / "confounder_default.yaml")
    ds = dataset.load_dataset_config(configs / "dataset_default.yaml")
    profile = sensors.load_noise_profile(configs / "noise_profile.json")
    base = packets.load_packet_config(configs / "packets_default.yaml")
    assert base["enabled"] is False
    specs = [row for row in dataset.build_run_specs(ds, scenario) if row["split"] == "test"]
    print(f"Replaying packets {condition}/{mode}", flush=True)
    cfg = packets.resolve_condition_config(base, condition, mode)
    late_arrivals = []
    original = packets.GatewayReceiver.process_corner_stream

    def capture(gateway, arrivals):
        accepted, diagnostics = original(gateway, arrivals)
        late_arrivals.append(np.sort([rx for _, _, rx in diagnostics["late_dropped_slots"]]))
        return accepted, diagnostics

    with patch.object(packets.GatewayReceiver, "process_corner_stream", capture):
        man, truth, feat, run_diag, win_diag = generate_condition_test_features(
            specs, scenario, sensor, conf, ds, profile, cfg
        )
    assert int(run_diag.late_dropped.sum()) == ref["late_dropped_total"]
    assert sum(map(len, late_arrivals)) == ref["late_dropped_total"]
    assert int(run_diag.accepted_packets_corner.sum()) == round(ref["accepted_packets_per_run"] * ref["n_runs"])
    late = []
    for (_, group), times in zip(win_diag.groupby("simulation_id", sort=False), late_arrivals, strict=True):
        counts = (np.searchsorted(times, group.t_end, side="right")
                  - np.searchsorted(times, group.t_start, side="right"))
        late.extend(counts)
    return condition, mode, man, truth, feat, win_diag[KEYS].assign(late_drops=late)


def packet_replay(root, packet_reference, workers):
    """Recreate committed full-test packet arms using the unchanged gateway and inputs."""
    packet_ref = packet_reference[packet_reference.condition != "C0"]
    assert set(zip(packet_ref.condition, packet_ref.gateway_mode)) == {
        (cond, mode) for cond in ("C1", "C2", "C3", "C4") for mode in ("naive", "robust")
    } and len(packet_ref) == 8
    jobs = [(root, row) for row in packet_ref.to_dict("records")]
    if workers == 1:
        yield from map(replay_packet_arm, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(replay_packet_arm, jobs)


def verify_packet_alarm(frame, truth, reference, condition, mode):
    joined = frame[KEYS + ["alarm_state"]].merge(truth[KEYS + ["label"]], on=KEYS, validate="one_to_one")
    valid = labels.trainable(joined)
    cm = evaluate.confusion_matrix_from_labels(joined.loc[valid, "label"], joined.loc[valid, "alarm_state"])
    score = evaluate.metrics_from_cm(cm, evaluate.CLASS_LIST)["macro_f1"]
    expected = reference.loc[(reference.condition == condition) & (reference.gateway_mode == mode),
                             "alarm_macro_f1"].item()
    np.testing.assert_allclose(score, expected, rtol=0, atol=0.000051)


def make_plots(metrics, out):
    items = [
        ("hazard_detected", "Detected hazard runs"),
        ("false_alert_sensor_h", "False ALERT episodes per sensor hour"),
        ("hazard_transitions_sensor_h", "WATCH/ALERT transitions per sensor hour"),
        ("event_post_hazard_retained", "Hazard retained during event blackout after hazard"),
    ]
    for metric, name in items:
        fig, ax = plt.subplots(figsize=(11, 4.7))
        sub = metrics[metrics.metric == metric]
        for index, (method, series) in enumerate(sub.groupby("method", sort=False)):
            x = np.arange(len(series)) + (index - 0.5) * 0.22
            y = series.value.to_numpy()
            err = np.maximum(0, np.vstack([y - series.ci95_low, series.ci95_high - y]))
            ax.errorbar(x, y, yerr=err, fmt="o", capsize=3, label=method)
        ticks = [f"{r.condition}/{r.gateway_mode}" if r.condition != "native" else r.cohort
                 for r in sub[sub.method == "c8"].itertuples(index=False)]
        ax.set_xticks(range(len(ticks)), ticks, rotation=32, ha="right")
        ax.set_ylabel(name)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.suptitle(BANNER, weight="bold", color="red")
        fig.tight_layout()
        fig.savefig(out / f"{metric}.png", dpi=140)
        plt.close(fig)


def load_replay_inputs(root):
    datasets = root / "outputs/datasets_v3"
    models = root / "outputs/eval_v3"
    manifest = pd.read_csv(datasets / "manifest.csv",
                           usecols=["simulation_id", "split", "duration_s", "compression_factor", "conditions"])
    model = pickle.loads((models / "trained_models_v3.pkl").read_bytes())["random_forest"]
    op = pickle.loads((models / "operating_points_v3.pkl").read_bytes())["episode_fa_le_1"]["random_forest"]
    train = pd.read_csv(datasets / "features_train.csv", usecols=["split", "label", *model.feature_cols])
    stats = explainer._compute_mahalanobis_stats_from_train_normal(train, model.feature_cols)
    unk = json.loads((root / "outputs/eval_unknown/detector_thresholds.json").read_text(encoding="utf-8"))
    unknown_threshold = unk["detectors"]["robust_mahalanobis"]["threshold"]
    return datasets, manifest, model, op, stats, unknown_threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Local standalone frozen simulation checkout")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--packet-workers", type=int, default=1)
    parser.add_argument("--trace-c0", action="store_true", help="Reconcile and trace the frozen C0 replay")
    args = parser.parse_args()
    if args.trace_c0:
        if args.data_root.resolve() != ROOT or args.n_boot != 1000 or args.packet_workers != 1:
            parser.error("--trace-c0 requires the original checkout and fixed replay settings")
        from scripts.run_eval_states_diagnostics import run_diagnostics

        run_diagnostics(ROOT)
        return
    if args.n_boot < 1 or args.packet_workers < 1:
        parser.error("--n-boot and --packet-workers must be positive")
    root = args.data_root.resolve()
    out = ROOT / "outputs/eval_states"
    cfg_file = ROOT / "configs/state_machine_default.yaml"
    config = load_config(cfg_file)
    print(BANNER, flush=True)
    frozen = frozen_hashes(root)
    packet_dir = root / "outputs/eval_packets"
    metadata = json.loads((packet_dir / "metadata.json").read_text(encoding="utf-8"))
    for name, expected in metadata["extra"]["frozen_sha256"].items():
        if name.startswith("outputs/") and frozen.get(name) != expected:
            raise ValueError(f"Frozen output does not match the packet evaluation: {name}")
    for name in ("packets", "scenario", "sensor", "confounder", "dataset"):
        name_path = f"configs/{name}_default.yaml"
        assert frozen[name_path] == metadata["configs"][name]["sha256"], name_path
    packet_diagnostics = pd.read_csv(packet_dir / "gateway_diagnostics_summary.csv")
    ref = pd.read_csv(packet_dir / "packet_eval_headline.csv")
    ref = ref[(ref.model == "random_forest") & (ref.regime == "episode_fa<=1 (k=3,m=3)")]
    datasets, manifest, model, op, stats, unknown_threshold = load_replay_inputs(root)

    metrics, differences, logs, compounds, hazard_runs = [], [], [], [], []

    def add(cohort, condition, mode, man, truth, feat, drops=None):
        print(f"Scoring {cohort}/{condition}/{mode}", flush=True)
        frame = build_frozen_outputs(feat, model, op, stats, unknown_threshold)
        if condition != "native":
            verify_packet_alarm(frame, truth, ref, condition, mode)
        frame = (frame.assign(late_drops=0) if drops is None
                 else frame.merge(drops, on=KEYS, validate="one_to_one"))
        group_metrics, paired, transitions, flags, runs = score_cohort(
            frame, truth, man, config, args.n_boot, SEED, cohort, condition, mode
        )
        metrics.extend(group_metrics)
        differences.extend(paired)
        logs.extend(transitions)
        compounds.extend(flags)
        hazard_runs.extend(runs)

    try:
        for split in ("test", "shifted_test", "stress"):
            feat = pd.read_csv(datasets / f"features_{split}.csv", usecols=[*KEYS, "t_start", "t_end", *model.feature_cols])
            truth = pd.read_csv(datasets / f"labels_{split}.csv")
            cond, mode = ("C0", "flag_off") if split == "test" else ("native", "flag_off")
            add(split, cond, mode, manifest[manifest.split == split], truth, feat)
        for cond, mode, man, truth, feat, drops in packet_replay(root, packet_diagnostics, args.packet_workers):
            add("test", cond, mode, man, truth, feat, drops)
    finally:
        if frozen != frozen_hashes(root):
            raise RuntimeError("Frozen inputs changed during C8 evaluation")

    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(metrics)
    frame.to_csv(out / "state_metrics.csv", index=False, float_format="%.8g")
    pd.DataFrame(differences).to_csv(out / "paired_differences.csv", index=False, float_format="%.8g")
    pd.DataFrame(logs).to_csv(out / "state_transitions.csv", index=False)
    pd.DataFrame(compounds).to_csv(out / "stress_flags_by_compound.csv", index=False, float_format="%.8g")
    pd.DataFrame(hazard_runs).to_csv(out / "hazard_runs.csv", index=False, float_format="%.8g")
    head = frame.pivot(index=["banner", "cohort", "condition", "gateway_mode", "method"],
                       columns="metric", values="value").reset_index()
    head[["banner", "cohort", "condition", "gateway_mode", "method", "hazard_detected", "hazard_missed",
          "detection_delay_s", "false_alert_sensor_h", "false_alert_slow_h", "false_watch_sensor_h",
          "false_watch_slow_h", "hazard_transitions_sensor_h", "transitions_sensor_h", "event_windows_held_in_loss",
          "event_post_hazard_retained", "event_post_hazard_lost", "event_post_hazard_cancelled",
          "false_normal_post_hazard_blackout"]].to_csv(out / "headline.csv", index=False, float_format="%.8g")
    make_plots(frame, out)
    (out / "metadata.json").write_text(json.dumps({
        "banner": BANNER, "seed": SEED, "bootstrap_replicates": args.n_boot,
        "state_config_sha256": sha256(cfg_file), "frozen_sha256": frozen,
        "c8_code_sha256": {rel: sha256(ROOT / rel) for rel in (
            "canary_sim/state_machine.py", "canary_sim/state_evaluation.py", "scripts/run_eval_states.py"
        )},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(frozen)} frozen file hashes. Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
