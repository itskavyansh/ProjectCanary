"""C8. SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path

import yaml

BANNER = "SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock."
HAZARD_CLASSES = frozenset({"gradual", "rapid"})
CORNERS = ("NODE_01", "NODE_02", "NODE_03", "NODE_04")


class State(StrEnum):
    NORMAL = "NORMAL"
    WATCH = "WATCH"
    ALERT = "ALERT"
    SENSOR_DEGRADED = "SENSOR_DEGRADED"
    NETWORK_DEGRADED = "NETWORK_DEGRADED"
    UNKNOWN_ANOMALY = "UNKNOWN_ANOMALY"


HAZARD_STATES = frozenset({State.WATCH, State.ALERT})


@dataclass(frozen=True)
class Config:
    watch_windows: int
    alert_windows: int
    recovery_windows: int
    min_dwell_s: float
    stale_hold_s: float
    stale_input_s: float
    watch_enter_score: float
    watch_hold_score: float
    alert_enter_score: float
    alert_hold_score: float
    min_node_availability: float
    min_healthy_nodes: int
    network_missing_fraction: float
    blackout_missing_fraction: float
    network_late_drops: int
    hub_max_staleness_s: float

    def __post_init__(self) -> None:
        counts = (self.watch_windows, self.alert_windows, self.recovery_windows,
                  self.min_healthy_nodes, self.network_late_drops)
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError("Window, source and late-drop counts must be positive integers")
        if not 2 <= self.min_healthy_nodes <= len(CORNERS):
            raise ValueError("Quorum must require two to four corners")
        times = (self.min_dwell_s, self.stale_hold_s, self.stale_input_s, self.hub_max_staleness_s)
        if any(not isfinite(t) or t <= 0 for t in times):
            raise ValueError("Time thresholds must be positive and finite")
        if not (0 <= self.watch_hold_score < self.watch_enter_score <= self.alert_enter_score <= 1
                and self.watch_hold_score <= self.alert_hold_score < self.alert_enter_score):
            raise ValueError("Score thresholds must provide hysteresis")
        if not (0 < self.min_node_availability <= 1
                and 0 < self.network_missing_fraction <= self.blackout_missing_fraction <= 1):
            raise ValueError("Invalid source availability or missing fraction thresholds")


def load_config(path: str | Path) -> Config:
    with Path(path).open(encoding="utf-8") as source:
        return Config(**yaml.safe_load(source))


@dataclass(frozen=True)
class NodeObservation:
    node_id: str
    availability: float
    # Optional source-scoped frozen classifier result, when upstream provides one.
    predicted_class: str | None = None


@dataclass(frozen=True)
class Observation:
    time_s: float
    predicted_class: str
    model_score: float
    alarm_state: str
    unknown_anomaly: bool
    nodes: tuple[NodeObservation, ...]
    missing_fraction: float
    late_drops: int = 0
    staleness_s: float = 0.0
    hub_predicted_class: str | None = None
    hub_staleness_s: float | None = None


@dataclass(frozen=True)
class Decision:
    time_s: float
    state: State
    flags: frozenset[State]
    stale: bool
    held_hazard: bool
    last_hazard: State | None
    reason: str
    eligible_sources: tuple[str, ...]
    banner: str = BANNER


class StateMachine:
    """Chronological reducer for one run. A new instance starts each run."""

    def __init__(self, config: Config):
        self.config = config
        self.state = State.NORMAL
        self._entered = 0.0
        self._last_time = float("-inf")
        self._stale_since: float | None = None
        self._last_hazard: State | None = None
        self._watch = self._alert = self._clean = self._downgrade = 0
        self._sensor = self._network = False
        self._sensor_clean = self._network_clean = 0

    def step(self, obs: Observation, *, trace: dict | None = None) -> Decision:
        cfg = self.config
        now = obs.time_s
        if not isfinite(now) or now < 0 or now <= self._last_time:
            raise ValueError("Observations require nonnegative, strictly increasing timestamps")
        ids = {node.node_id for node in obs.nodes}
        if len(ids) != len(obs.nodes) or not ids.issubset(CORNERS):
            raise ValueError("Corner nodes must have distinct registered IDs")
        fractions = [obs.model_score, obs.missing_fraction, *(node.availability for node in obs.nodes)]
        if any(not 0 <= value <= 1 for value in fractions):
            raise ValueError("Scores, missing fractions and availability must be in [0, 1]")
        if (type(obs.late_drops) is not int or obs.late_drops < 0 or not isfinite(obs.staleness_s)
                or obs.staleness_s < 0 or (obs.hub_staleness_s is not None
                and (not isfinite(obs.hub_staleness_s) or obs.hub_staleness_s < 0))):
            raise ValueError("Invalid late drops or staleness")
        self._last_time = now

        available = tuple(node for node in obs.nodes if node.availability >= cfg.min_node_availability)
        hub_fresh = obs.hub_staleness_s is not None and obs.hub_staleness_s <= cfg.hub_max_staleness_s
        hub_support = hub_fresh and obs.hub_predicted_class in HAZARD_CLASSES
        stale = (obs.staleness_s >= cfg.stale_input_s
                 or ((len(available) < cfg.min_healthy_nodes
                      or obs.missing_fraction >= cfg.blackout_missing_fraction) and not hub_support))
        sensor_bad = (obs.predicted_class == "sensor_fault" or obs.alarm_state == "sensor_fault"
                      or obs.hub_predicted_class == "sensor_fault"
                      or any(node.predicted_class == "sensor_fault" for node in obs.nodes))
        network_bad = (stale or obs.predicted_class == "comm_fault" or obs.alarm_state == "comm_fault"
                       or obs.missing_fraction >= cfg.network_missing_fraction
                       or obs.late_drops >= cfg.network_late_drops)
        self._sensor, self._sensor_clean = self._modifier(self._sensor, self._sensor_clean, sensor_bad, stale)
        self._network, self._network_clean = self._modifier(self._network, self._network_clean, network_bad, stale)
        flags = frozenset(
            flag for active, flag in ((self._sensor, State.SENSOR_DEGRADED),
                                      (self._network, State.NETWORK_DEGRADED)) if active
        )

        eligible = tuple(node.node_id for node in available
                         if node.predicted_class is None or node.predicted_class in HAZARD_CLASSES)
        quorum = len(eligible) >= cfg.min_healthy_nodes or hub_support
        if hub_support:
            eligible += ("HUB",)
        if trace is not None:
            trace.update(
                prior_state=self.state, baseline_alarm_state=obs.alarm_state,
                raw_predicted_class=obs.predicted_class, model_score=obs.model_score,
                fresh_pass=not stale, staleness_s=obs.staleness_s, missing_fraction=obs.missing_fraction,
                node_availability={node.node_id: node.availability for node in obs.nodes},
                available_sources=tuple(node.node_id for node in available),
                eligible_sources=eligible, source_quorum=quorum, hub_fresh=hub_fresh,
                hub_support=hub_support, hub_staleness_s=obs.hub_staleness_s,
                raw_hazard_pass=None, score_pass=None, quorum_pass=None, baseline_hazard_pass=None,
                qualifying_window=None, persistence_pass=None, entry_state_pass=None,
                counter_required=cfg.alert_windows, counter_before=self._alert, constraint=None,
            )
        if stale:
            if self._stale_since is None:
                self._stale_since = now
            self._watch = self._alert = self._clean = self._downgrade = 0
            if trace is not None:
                trace.update(counter_after=self._alert, constraint="stale_path")
            if self.state in HAZARD_STATES and now - self._stale_since < cfg.stale_hold_s:
                return Decision(now, self.state, flags, True, True, self._last_hazard, "stale_hold", eligible)
            reason = "stale_timeout" if self.state in HAZARD_STATES else "stale_without_hazard"
            self._set_state(State.UNKNOWN_ANOMALY, now)
            return Decision(now, self.state, flags, True, False, self._last_hazard, reason, eligible)

        self._stale_since = None
        reason = self._step_fresh(obs, quorum, bool(flags), trace)
        return Decision(now, self.state, flags, False, False, self._last_hazard, reason, eligible)

    def _modifier(self, active: bool, clean: int, bad: bool, stale: bool) -> tuple[bool, int]:
        if bad:
            return True, 0
        if stale:
            return active, 0
        clean = clean + 1 if active else 0
        return active and clean < self.config.recovery_windows, clean

    def _set_state(self, state: State, now: float) -> None:
        if state != self.state:
            self.state = state
            self._entered = now
            self._clean = self._downgrade = 0
            if state in HAZARD_STATES:
                self._last_hazard = state

    def _step_fresh(self, obs: Observation, quorum: bool, degraded: bool, trace: dict | None) -> str:
        cfg = self.config
        now = obs.time_s
        raw_hazard = obs.predicted_class in HAZARD_CLASSES
        hazard = quorum and raw_hazard
        score = obs.model_score if hazard else 0.0
        persisted = obs.alarm_state in HAZARD_CLASSES
        watch = score >= cfg.watch_enter_score and hazard
        # A failed raw hazard or quorum already excludes ALERT, independently of the score.
        score_pass = obs.model_score >= cfg.alert_enter_score
        alert = score_pass and hazard and persisted
        watch_hold = score >= cfg.watch_hold_score and hazard
        alert_hold = score >= cfg.alert_hold_score and hazard and persisted
        clean = not (watch_hold or persisted or obs.unknown_anomaly or degraded)
        self._watch = self._watch + 1 if watch else 0
        self._alert = self._alert + 1 if alert else 0
        self._clean = self._clean + 1 if clean else 0
        self._downgrade = self._downgrade + 1 if watch_hold and not alert_hold else 0
        dwell_met = now - self._entered >= cfg.min_dwell_s

        persistence_pass = self._alert >= cfg.alert_windows
        entry_state_pass = self.state != State.ALERT if persistence_pass else None
        if trace is not None:
            trace.update(
                raw_hazard_pass=raw_hazard, score_pass=score_pass, quorum_pass=quorum,
                baseline_hazard_pass=persisted, qualifying_window=alert, persistence_pass=persistence_pass,
                entry_state_pass=entry_state_pass, counter_after=self._alert,
                constraint="already_alert" if entry_state_pass is False else None,
            )
        if persistence_pass and entry_state_pass:
            self._set_state(State.ALERT, now)
            return "alert_persistence"
        if self.state in (State.NORMAL, State.UNKNOWN_ANOMALY) and self._watch >= cfg.watch_windows:
            self._set_state(State.WATCH, now)
            return "watch_persistence"
        if self.state == State.NORMAL and obs.unknown_anomaly:
            self._set_state(State.UNKNOWN_ANOMALY, now)
            return "unknown_flag"
        if dwell_met and self._clean >= cfg.recovery_windows and self.state != State.NORMAL:
            self._set_state(State.NORMAL, now)
            return "clean_recovery"
        if dwell_met and self.state == State.ALERT and self._downgrade >= cfg.recovery_windows:
            self._set_state(State.WATCH, now)
            return "watch_hysteresis"
        return "unchanged"
