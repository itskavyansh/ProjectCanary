"""C8 tests. SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock."""
from dataclasses import fields, replace
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from canary_sim.state_machine import BANNER, CORNERS, NodeObservation, Observation, State, StateMachine, load_config
from canary_sim.state_evaluation import aggregate, paired_difference, score_run
from scripts import export_explainer_sample as explainer
from scripts.run_eval_states import MISSING, build_frozen_outputs, replay_run, sha256

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs/state_machine_default.yaml")
NODES = tuple(NodeObservation(node, 1.0) for node in CORNERS)


def reading(t, cls="normal", score=.80, alarm="normal", **values):
    base = Observation(t, cls, score, alarm, False, NODES, 0.0)
    return replace(base, **values)


def blackout(t):
    return reading(t, late_drops=4, missing_fraction=1, nodes=())


def alert(machine):
    assert machine.step(reading(0, "gradual", alarm="gradual")).state == State.NORMAL
    assert machine.step(reading(2.5, "gradual", alarm="gradual")).state == State.ALERT


def test_watch_persistence_hysteresis_clean_recovery_and_dwell():
    machine = StateMachine(CFG)
    assert machine.step(reading(0, "rapid")).state == State.NORMAL
    assert machine.step(reading(2.5)).state == State.NORMAL
    assert machine.step(reading(5, "rapid")).state == State.NORMAL
    assert machine.step(reading(7.5, "rapid")).state == State.WATCH
    for t in (10, 12.5, 15):
        assert machine.step(reading(t, "rapid", .40)).state == State.WATCH
    assert machine.step(reading(17.5)).state == State.WATCH
    assert machine.step(reading(20)).state == State.WATCH
    assert machine.step(reading(22.5)).state == State.NORMAL

    machine = StateMachine(CFG)
    machine.step(reading(0, "rapid"))
    assert machine.step(reading(2.5, "rapid")).state == State.WATCH
    for t in (5, 7.5, 10):
        assert machine.step(reading(t)).state == State.WATCH
    assert machine.step(reading(12.5)).reason == "clean_recovery"


def test_watch_alert_and_alert_watch_hysteresis():
    machine = StateMachine(CFG)
    machine.step(reading(0, "gradual"))
    assert machine.step(reading(2.5, "gradual")).state == State.WATCH
    assert machine.step(reading(5, "gradual", alarm="gradual")).state == State.WATCH
    assert machine.step(reading(7.5, "gradual", alarm="gradual")).state == State.ALERT
    for t in (10, 12.5, 15):
        assert machine.step(reading(t, "gradual", .50, "gradual")).state == State.ALERT
    for t in (17.5, 20):
        assert machine.step(reading(t, "gradual", .40, "gradual")).state == State.ALERT
    assert machine.step(reading(22.5, "gradual", .40, "gradual")).state == State.WATCH


def test_alert_can_recover_to_normal():
    machine = StateMachine(CFG)
    alert(machine)
    for t in (5, 7.5, 10):
        assert machine.step(reading(t)).state == State.ALERT
    assert machine.step(reading(12.5)).state == State.NORMAL


@pytest.mark.parametrize("alarm,expected", [("normal", State.WATCH), ("rapid", State.ALERT)])
def test_hazard_holds_through_loss_and_expires_to_unknown(alarm, expected):
    machine = StateMachine(CFG)
    machine.step(reading(0, "rapid", alarm=alarm))
    assert machine.step(reading(2.5, "rapid", alarm=alarm)).state == expected
    for t in (5, 7.5, 15, 34.999):
        decision = machine.step(blackout(t))
        assert decision.state == expected and decision.held_hazard
        assert decision.flags == {State.NETWORK_DEGRADED}
    expired = machine.step(blackout(35))
    assert expired.state == State.UNKNOWN_ANOMALY
    assert expired.last_hazard == expected
    assert expired.reason == "stale_timeout"
    assert not expired.held_hazard
    assert machine.step(blackout(40)).last_hazard == expected
    # Modifier first needs clean samples. Primary recovery needs a clean, non-degraded streak.
    for t in (42.5, 45, 47.5, 50):
        assert machine.step(reading(t)).state == State.UNKNOWN_ANOMALY
    assert machine.step(reading(52.5)).state == State.NORMAL


def test_fresh_return_preserves_hazard_until_clean_recovery():
    machine = StateMachine(CFG)
    alert(machine)
    assert machine.step(blackout(5)).held_hazard
    assert machine.step(reading(7.5, "rapid", alarm="rapid")).state == State.ALERT
    assert machine.step(reading(10, "rapid", alarm="rapid")).flags == {State.NETWORK_DEGRADED}
    assert not machine.step(reading(12.5, "rapid", alarm="rapid")).flags


def test_faulty_node_excluded_and_can_coexist_with_alert():
    nodes = (NodeObservation(CORNERS[0], 1, "sensor_fault"),
             NodeObservation(CORNERS[1], 1, "gradual"), NodeObservation(CORNERS[2], 1, "gradual"))
    machine = StateMachine(CFG)
    for t in (0, 2.5):
        decision = machine.step(reading(t, "gradual", alarm="gradual", nodes=nodes, late_drops=4))
    assert decision.state == State.ALERT
    assert decision.flags == {State.SENSOR_DEGRADED, State.NETWORK_DEGRADED}
    assert decision.eligible_sources == CORNERS[1:3]

    machine = StateMachine(CFG)
    for t in (0, 2.5, 5, 7.5):
        decision = machine.step(reading(t, "gradual", alarm="gradual", nodes=nodes[:2]))
        assert decision.state == State.NORMAL
        assert decision.eligible_sources == (CORNERS[1],)


def test_healthy_hub_can_support_alert_by_itself_and_stale_hub_cannot():
    machine = StateMachine(CFG)
    for t in (0, 2.5):
        decision = machine.step(reading(t, "gradual", alarm="gradual", nodes=(),
                                        missing_fraction=1, hub_predicted_class="gradual", hub_staleness_s=4))
    assert decision.state == State.ALERT
    assert decision.eligible_sources == ("HUB",)
    weak = machine.step(reading(5, "gradual", alarm="gradual", nodes=(),
                                missing_fraction=1, hub_predicted_class="gradual", hub_staleness_s=26))
    assert weak.stale and weak.held_hazard


def test_unlocalized_sensor_fault_flags_without_fabricating_sources():
    machine = StateMachine(CFG)
    for t in (0, 2.5):
        fault = machine.step(reading(t, "sensor_fault", alarm="rapid"))
    assert fault.state == State.NORMAL
    assert fault.flags == {State.SENSOR_DEGRADED}
    assert machine.step(reading(5)).flags == {State.SENSOR_DEGRADED}
    assert machine.step(reading(7.5)).flags == {State.SENSOR_DEGRADED}
    assert not machine.step(reading(10)).flags


def test_unknown_alone_cannot_raise_watch_or_alert_but_hazard_can_follow():
    machine = StateMachine(CFG)
    for t in (0, 2.5, 5, 7.5):
        result = machine.step(reading(t, unknown_anomaly=True, alarm="gradual"))
        assert result.state == State.UNKNOWN_ANOMALY
    assert machine.step(reading(10, "rapid")).state == State.UNKNOWN_ANOMALY
    assert machine.step(reading(12.5, "rapid")).state == State.WATCH

    machine = StateMachine(CFG)
    assert machine.step(blackout(0)).state == State.UNKNOWN_ANOMALY
    for t in (2.5, 5):
        result = machine.step(reading(t, "rapid", alarm="rapid"))
    assert result.state == State.ALERT


def test_explicit_staleness_and_validation():
    machine = StateMachine(CFG)
    alert(machine)
    assert machine.step(reading(5, staleness_s=11)).held_hazard
    with pytest.raises(ValueError, match="strictly increasing"):
        machine.step(reading(5))
    with pytest.raises(ValueError, match="distinct"):
        machine.step(reading(7.5, nodes=(NODES[0], NODES[0])))
    with pytest.raises(ValueError, match="hysteresis"):
        replace(CFG, watch_hold_score=CFG.watch_enter_score)


def test_decision_contract_and_replay_ignore_truth():
    assert not {"label", "fault_type", "true_label", "injected_fault"} & {f.name for f in fields(Observation)}
    observable = pd.DataFrame({
        "t_end": [5., 7.5, 10.], "predicted_class": ["gradual"] * 3,
        "model_score": [.8] * 3, "alarm_state": ["gradual"] * 3,
        "unknown_anomaly": [False] * 3, "comm_missing_frac_net": [0.] * 3,
        "late_drops": [0] * 3, "hub_staleness_max_s": [30.] * 3,
        **{column: [0.] * 3 for column in MISSING},
    })
    control = replay_run(observable, CFG)
    poisoned = observable.assign(true_label="rapid", label="normal", injected_fault="all nodes")
    assert replay_run(poisoned, CFG) == control
    assert all(item.banner == BANNER for item in control[0])


def test_seeded_run_bootstrap_and_exact_bounds():
    runs = [{"rate_sensor_h": (0, 0.25), "detection": (0, 1)},
            {"rate_sensor_h": (0, 0.25), "detection": (1, 1)},
            {"rate_sensor_h": (0, 0.50), "detection": (1, 1)}]
    a = aggregate(runs, 400, 20261117)
    b = aggregate(runs, 400, 20261117)
    pd.testing.assert_frame_equal(pd.DataFrame(a), pd.DataFrame(b))
    assert a[0]["zero_exact_run_risk_high"] == pytest.approx(1 - .025 ** (1/3))
    assert a[0]["zero_exact_poisson_rate_high"] == pytest.approx(-np.log(.025))
    assert all(row["value"] == row["ci95_low"] == row["ci95_high"] == 0
               for row in paired_difference(runs, runs, 400, 20261117))


def test_scoring_distinguishes_timeout_from_cancellation():
    machine = StateMachine(replace(CFG, stale_hold_s=5))
    decisions = [
        machine.step(reading(0, "rapid", alarm="rapid")),
        machine.step(reading(2.5, "rapid", alarm="rapid")),
        machine.step(blackout(5)), machine.step(blackout(7.5)), machine.step(blackout(10)),
    ]
    truth = pd.DataFrame({
        "t_start": [-5, -2.5, 0, 2.5, 5], "t_end": [0, 2.5, 5, 7.5, 10],
        "t_rel_event_start_s": [-2.5, 0, 2.5, 5, 7.5], "overlap_rapid": [0, 0, 1, 1, 1],
        "overlap_gradual": [0] * 5, "overlap_sensor_fault": [0] * 5, "overlap_comm_fault": [0, 0, 1, 1, 1],
    })
    scores = score_run(decisions, truth, 10, 1)
    assert scores["event_post_hazard_retained"] == (2, 3)
    assert scores["event_post_hazard_lost"] == (1, 3)
    assert scores["event_post_hazard_cancelled"] == (0, 3)
    assert scores["false_normal_post_hazard_blackout"] == (0, 3)
    assert scores["post_hazard_timeout"] == (1, 3)


def test_frozen_outputs_replay_reproduces_without_truth_or_artifact_changes():
    outputs = ROOT / "outputs"
    data = outputs / "datasets_v3"
    models = outputs / "eval_v3"
    paths = (
        data / "features_train.csv", data / "features_test.csv",
        models / "trained_models_v3.pkl", models / "operating_points_v3.pkl",
        outputs / "eval_unknown/detector_thresholds.json",
        ROOT / "configs/packets_default.yaml",
    )
    if not all(path.is_file() for path in paths):
        pytest.skip("Local standalone frozen outputs are required")
    before = {path: sha256(path) for path in paths}
    model = pickle.loads(paths[2].read_bytes())["random_forest"]
    op = pickle.loads(paths[3].read_bytes())["episode_fa_le_1"]["random_forest"]
    train = pd.read_csv(paths[0], usecols=["split", "label", *model.feature_cols])
    stats = explainer._compute_mahalanobis_stats_from_train_normal(train, model.feature_cols)
    threshold = json.loads(paths[4].read_text())["detectors"]["robust_mahalanobis"]["threshold"]
    sample = pd.read_csv(paths[1], nrows=95)
    a = build_frozen_outputs(sample, model, op, stats, threshold)
    b = build_frozen_outputs(sample.assign(label="bogus", true_label="bogus", injected_fault="bogus"),
                             model, op, stats, threshold)
    pd.testing.assert_frame_equal(a, b)
    assert replay_run(a.assign(late_drops=0), CFG) == replay_run(b.assign(late_drops=0), CFG)
    assert before == {path: sha256(path) for path in paths}


def test_compound_delay_uses_hazard_onset_instead_of_earlier_fault():
    machine = StateMachine(CFG)
    decisions = [
        machine.step(reading(5)),
        machine.step(reading(7.5, "rapid", alarm="rapid")),
        machine.step(reading(10, "rapid", alarm="rapid")),
    ]
    truth = pd.DataFrame({
        "t_start": [0, 2.5, 5], "t_end": [5, 7.5, 10],
        "t_rel_event_start_s": [1.5, 4, 6.5], "overlap_rapid": [0, .3, .8],
        "overlap_gradual": [0] * 3, "overlap_sensor_fault": [1, 0, 0],
        "overlap_comm_fault": [0] * 3,
    })
    scores = score_run(decisions, truth, 10, 1)
    assert scores["detection_delay_s"] == (4, 1)
    assert scores["false_alert_sensor_h"][1] == pytest.approx(6 / 3600)


def test_blackout_cannot_bank_hazard_evidence_for_reentry():
    machine = StateMachine(CFG)
    for t in (0, 2.5, 5):
        result = machine.step(reading(t, "rapid", alarm="rapid", missing_fraction=1, nodes=()))
        assert result.state == State.UNKNOWN_ANOMALY
    assert machine.step(reading(7.5, "rapid", alarm="rapid")).state == State.UNKNOWN_ANOMALY
    assert machine.step(reading(10, "rapid", alarm="rapid")).state == State.ALERT


def test_trace_on_off_decision_parity():
    observations = [
        reading(0, "gradual", alarm="gradual"),
        reading(2.5, "gradual", alarm="gradual"),
        blackout(5), blackout(35), reading(37.5), reading(40), reading(42.5),
    ]
    traced, untraced = StateMachine(CFG), StateMachine(CFG)
    for obs in observations:
        trace = {}
        assert traced.step(obs, trace=trace) == untraced.step(obs)
        if obs.missing_fraction:
            assert trace["constraint"] == "stale_path"
            assert trace["fresh_pass"] is False
            assert trace["raw_hazard_pass"] is trace["score_pass"] is trace["persistence_pass"] is None
            assert trace["counter_after"] == 0


def test_trace_preserves_simultaneous_failed_predicates():
    machine = StateMachine(CFG)
    nodes = tuple(NodeObservation(node.node_id, 1.0, "sensor_fault") for node in NODES)
    trace = {}
    machine.step(reading(0, score=.40, nodes=nodes), trace=trace)
    assert trace["fresh_pass"] is True
    assert all(trace[key] is False for key in (
        "raw_hazard_pass", "score_pass", "quorum_pass", "baseline_hazard_pass",
        "qualifying_window", "persistence_pass",
    ))
    assert trace["entry_state_pass"] is None


def test_trace_identifies_persistence_only_block():
    machine = StateMachine(CFG)
    trace = {}
    machine.step(reading(0, "gradual", alarm="gradual"), trace=trace)
    assert all(trace[key] is True for key in (
        "fresh_pass", "raw_hazard_pass", "score_pass", "quorum_pass", "baseline_hazard_pass",
        "qualifying_window",
    ))
    assert trace["persistence_pass"] is False
    assert (trace["counter_before"], trace["counter_after"], trace["counter_required"]) == (0, 1, 2)
    next_trace = {}
    assert machine.step(reading(2.5, "gradual", alarm="gradual"), trace=next_trace).state == State.ALERT
    assert next_trace["persistence_pass"] is next_trace["entry_state_pass"] is True


def test_replay_trace_excludes_truth_and_injected_fields():
    observable = pd.DataFrame({
        "simulation_id": ["sample"], "window_idx": [0], "t_end": [5.],
        "predicted_class": ["gradual"], "model_score": [.8], "alarm_state": ["gradual"],
        "unknown_anomaly": [False], "comm_missing_frac_net": [0.], "late_drops": [0],
        "hub_staleness_max_s": [30.], **{col: [0.] for col in MISSING},
    })
    clean, dirty = [], []
    a = replay_run(observable, CFG, trace_sink=clean.append)
    b = replay_run(observable.assign(label="poison", true_label="poison", injected_fault="poison",
                                     overlap_gradual=1, fault_type="poison"), CFG, trace_sink=dirty.append)
    assert a == b and clean == dirty
    assert not {"label", "true_label", "injected_fault", "overlap_gradual", "fault_type"} & clean[0].keys()
