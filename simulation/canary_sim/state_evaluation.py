"""C8 scoring. SYNTHETIC / SIMULATION. Simulated decision support, not a safety interlock."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .state_machine import State


def _starts(active: np.ndarray) -> np.ndarray:
    return active & ~np.r_[False, active[:-1]]


def score_run(decisions, labels, duration_s: float, compression: float) -> dict:
    """Return per-run numerators and denominators after all decisions are complete."""
    n = len(decisions)
    if len(labels) != n or not n:
        raise ValueError("Expected matching, nonempty decisions and scoring windows")
    ends = np.asarray([d.time_s for d in decisions])
    state = np.asarray([d.state.value for d in decisions])
    stale = np.asarray([d.stale for d in decisions])
    alert = state == State.ALERT
    watch = state == State.WATCH
    hazard = alert | watch
    sigs = [(d.state, d.flags) for d in decisions]
    overlap = np.maximum(labels.overlap_gradual.to_numpy(), labels.overlap_rapid.to_numpy())
    is_event = overlap >= 0.5
    saw_event = bool(is_event.any())
    onset = duration_s
    if saw_event:
        # Frozen basins persist to run end. The earliest touching window contains onset.
        first_touch = int(np.flatnonzero(overlap > 0)[0])
        width = ends[first_touch] - float(labels.t_start.iloc[first_touch])
        onset = float(ends[first_touch] - width * overlap[first_touch])
    hits = ends[alert & is_event]
    detected = bool(len(hits))
    delay = max(0.0, float(hits[0] - onset)) if detected else 0.0
    eligibility = overlap == 0
    normal_hours = onset / 3600
    hours = duration_s / 3600
    exceeded = np.asarray([d.reason == "stale_timeout" for d in decisions])

    after_hazard = np.zeros(n, dtype=bool)
    previous_hazard = False
    for index, is_stale in enumerate(stale):
        if not is_stale:
            previous_hazard = hazard[index]
        after_hazard[index] = is_stale and previous_hazard

    event_loss = is_event & stale
    post_hazard = after_hazard & is_event
    hold = hazard & event_loss
    normal = state == State.NORMAL
    ph_count = int(after_hazard.sum())
    holds = after_hazard & hazard
    cancelled = after_hazard & normal
    lost = after_hazard & ~hazard
    hazard_labels = np.where(hazard, state, "")
    metrics = {
        "hazard_detected": (int(detected), int(saw_event)),
        "hazard_missed": (int(saw_event and not detected), int(saw_event)),
        "detection_delay_s": (delay, int(detected)),
        "false_alert_sensor_h": (int((_starts(alert) & eligibility).sum()), normal_hours),
        "false_alert_slow_h": (int((_starts(alert) & eligibility).sum()), normal_hours * compression),
        "false_watch_sensor_h": (int((_starts(watch) & eligibility).sum()), normal_hours),
        "false_watch_slow_h": (int((_starts(watch) & eligibility).sum()), normal_hours * compression),
        "transitions_sensor_h": (
            sum(a != b for a, b in zip([(State.NORMAL, frozenset()), *sigs[:-1]], sigs)), hours
        ),
        "hazard_transitions_sensor_h": (
            int((hazard_labels != np.concatenate(([""], hazard_labels[:-1]))).sum()),
            hours,
        ),
        "event_windows_held_in_loss": (int(hold.sum()), int(event_loss.sum())),
        "event_post_hazard_retained": (int((holds & is_event).sum()), int(post_hazard.sum())),
        "event_post_hazard_lost": (int((lost & is_event).sum()), int(post_hazard.sum())),
        "event_post_hazard_cancelled": (int((cancelled & is_event).sum()), int(post_hazard.sum())),
        "post_hazard_lost": (int(lost.sum()), ph_count),
        "post_hazard_cancelled": (int(cancelled.sum()), ph_count),
        "post_hazard_timeout": (int((exceeded & after_hazard).sum()), ph_count),
        "false_normal_post_hazard_blackout": (int(cancelled.sum()), ph_count),
    }
    # First window owns the initial 5 s. Overlapping windows own only their new hop.
    widths = np.diff(np.r_[0.0, ends])
    for value in State:
        if value in (State.SENSOR_DEGRADED, State.NETWORK_DEGRADED):
            present = np.asarray([value in d.flags for d in decisions])
        else:
            present = state == value
        metrics[f"time_in_{value.value.lower()}"] = (float(widths[present].sum()), duration_s)
        reference = {
            State.ALERT: is_event,
            State.WATCH: is_event,
            State.SENSOR_DEGRADED: labels.overlap_sensor_fault.ge(0.5).to_numpy(),
            State.NETWORK_DEGRADED: labels.overlap_comm_fault.ge(0.5).to_numpy(),
        }.get(value)
        if reference is not None:
            matched = int((present & reference).sum())
            metrics[f"flag_{value.value.lower()}_recall"] = (matched, int(reference.sum()))
            metrics[f"flag_{value.value.lower()}_precision"] = (matched, int(present.sum()))
            metrics[f"flag_{value.value.lower()}_run_hit"] = (
                int(bool(matched)), int(reference.any())
            )
    metrics["flag_any_hazard_recall"] = (int((hazard & is_event).sum()), int(is_event.sum()))
    metrics["flag_hazard_and_sensor_overlap"] = (
        sum(h and State.SENSOR_DEGRADED in d.flags for h, d in zip(hazard, decisions)), n
    )
    metrics["flag_hazard_and_network_overlap"] = (
        sum(h and State.NETWORK_DEGRADED in d.flags for h, d in zip(hazard, decisions)), n
    )
    return metrics


def aggregate(runs: list[dict], n_boot: int, seed: int) -> list[dict]:
    """Percentile CI over whole runs, with exact zero-event bounds."""
    if not runs or n_boot < 1:
        raise ValueError("Aggregation requires runs and a positive bootstrap count")
    picks = np.random.default_rng(seed).integers(len(runs), size=(n_boot, len(runs)))
    rows = []
    for name in runs[0]:
        num, den = np.asarray([run[name] for run in runs], dtype=float).T
        total_num, total_den = num.sum(), den.sum()
        eligible = int((den > 0).sum())
        pt = total_num / total_den if total_den else np.nan
        if total_den:
            boot_num, boot_den = num[picks].sum(axis=1), den[picks].sum(axis=1)
            valid = boot_den > 0
            lo, hi = (np.quantile(boot_num[valid] / boot_den[valid], [0.025, 0.975])
                      if valid.any() else (np.nan, np.nan))
        else:
            lo = hi = np.nan
        exact_run_hi = exact_rate_hi = np.nan
        if eligible and total_num == 0 and name != "detection_delay_s":
            exact_run_hi = -math.expm1(math.log(0.025) / eligible)
            if name.endswith("_h"):
                exact_rate_hi = -math.log(0.025) / total_den
        rows.append({
            "metric": name, "numerator": total_num, "denominator": total_den,
            "value": pt, "ci95_low": lo, "ci95_high": hi, "eligible_runs": eligible,
            "zero_exact_run_risk_low": 0.0 if math.isfinite(exact_run_hi) else np.nan,
            "zero_exact_run_risk_high": exact_run_hi,
            "zero_exact_poisson_rate_low": 0.0 if math.isfinite(exact_rate_hi) else np.nan,
            "zero_exact_poisson_rate_high": exact_rate_hi,
        })
    return rows


def paired_difference(c8: list[dict], baseline: list[dict], n_boot: int, seed: int) -> list[dict]:
    """C8 minus baseline, resampling the same run IDs on both sides."""
    picks = np.random.default_rng(seed).integers(len(c8), size=(n_boot, len(c8)))
    rows = []
    for metric in c8[0]:
        lhs = np.asarray([run[metric] for run in c8], dtype=float)
        rhs = np.asarray([run[metric] for run in baseline], dtype=float)
        ln, ld = lhs.sum(axis=0)
        rn, rd = rhs.sum(axis=0)
        if not ld or not rd:
            continue
        bln, bld = lhs[picks].sum(axis=1).T
        brn, brd = rhs[picks].sum(axis=1).T
        both = (bld > 0) & (brd > 0)
        lo, hi = (np.quantile(bln[both] / bld[both] - brn[both] / brd[both], [.025, .975])
                  if both.any() else (np.nan, np.nan))
        rows.append({"metric": metric, "value": ln / ld - rn / rd, "ci95_low": lo, "ci95_high": hi})
    return rows
