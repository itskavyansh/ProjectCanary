"""C2 Independent Physics-Consistency Monitor (SYNTHETIC / SIMULATION).

Checks whether observable multi-node tilt vectors agree with a radially converging
ground deformation pattern and explicitly reports when missing data, packet loss,
or a moving/stale LiDAR reference makes the consistency check unreliable.

Strict invariants:
- Purely observable inputs only: never reads `diag_*`, `yaw_error_deg`, `basin_centre_xy`,
  `label`, `true_label`, or `fault_flags`.
- Leaves frozen `features.py`, `models.py`, `alarm.py`, and all 346 pinned hashes untouched.
- Parameterized by arbitrary `node_xy` and nominal `yaw_deg` (invariant to consistent node
  renaming, constant timestamp shifts, and rigid world-frame rotations).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from . import node_geometry as ng
from .windows import make_windows, sample_slice

BANNER = "SYNTHETIC / SIMULATION. Independent physics-consistency diagnostic, not field-validated."


class ConsistencyStatus(StrEnum):
    QUIET = "QUIET"
    CONSISTENT = "CONSISTENT"
    INCONSISTENT = "INCONSISTENT"
    UNRELIABLE = "UNRELIABLE"


class ReferenceStatus(StrEnum):
    OK = "OK"
    MOVING_REFERENCE = "MOVING_REFERENCE"
    HUB_RANGE_ANOMALY = "HUB_RANGE_ANOMALY"
    STALE_REFERENCE = "STALE_REFERENCE"
    UNAVAILABLE = "UNAVAILABLE"


class UnreliableReason(StrEnum):
    INSUFFICIENT_ACTIVE_NODES = "INSUFFICIENT_ACTIVE_NODES"
    HIGH_PACKET_LOSS = "HIGH_PACKET_LOSS"
    MOVING_REFERENCE = "MOVING_REFERENCE"
    STALE_REFERENCE = "STALE_REFERENCE"
    DEGENERATE_GEOMETRY = "DEGENERATE_GEOMETRY"


@dataclass(frozen=True)
class PhysicsMonitorConfig:
    banner: str = BANNER
    min_active_nodes: int = 3
    max_node_missing_frac: float = 0.60
    max_net_missing_frac: float = 0.35
    signal_noise_floor_deg: float = 0.30
    participating_tilt_deg: float = 0.18
    min_participating_nodes: int = 2
    consistent_weighted_cos_min: float = 0.65
    consistent_residual_m_max: float = 6.5
    max_single_node_dominance_ratio: float = 2.8
    loo_residual_max_m: float = 8.5
    hub_common_mode_moving_ref_m: float = 0.09
    hub_residual_fault_m: float = 0.11
    hub_max_staleness_s: float = 45.0
    lead_in_s: float = 30.0
    trailing_windows: int = 12
    reg_lambda: float = 1e-3

    def __post_init__(self) -> None:
        if self.min_active_nodes < 3:
            raise ValueError("min_active_nodes must be >= 3 for an overdetermined 2D check.")
        if not (0.0 <= self.max_node_missing_frac <= 1.0 and 0.0 < self.max_net_missing_frac <= 1.0):
            raise ValueError("Missingness thresholds must be in [0, 1].")
        if self.signal_noise_floor_deg < 0.0 or self.participating_tilt_deg < 0.0:
            raise ValueError("Tilt floor thresholds must be non-negative.")
        if self.trailing_windows < 1 or self.reg_lambda <= 0.0:
            raise ValueError("trailing_windows >= 1 and reg_lambda > 0 required.")


@dataclass(frozen=True)
class PhysicsCheckResult:
    window_idx: int
    t_start: float
    t_end: float
    status: ConsistencyStatus
    reference_status: ReferenceStatus
    unreliable_reasons: frozenset[UnreliableReason]
    consistency_score: float
    n_active_nodes: int
    n_participating_nodes: int
    convergence_align_cos: float
    convergence_weighted_cos: float
    convergence_residual_m: float
    leave_one_out_residual_m: float
    estimated_centre_x_m: float
    estimated_centre_y_m: float
    single_node_dominance_ratio: float
    max_tilt_change_deg: float
    hub_common_mode_m: float
    hub_residual_abs_max_m: float
    hub_staleness_max_s: float
    banner: str = BANNER


def load_physics_monitor_config(path: str | Path) -> PhysicsMonitorConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return PhysicsMonitorConfig(**raw)


def fit_radial_convergence_general(
    node_xy: np.ndarray,
    dip_wx: np.ndarray,
    dip_wy: np.ndarray,
    active_mask: np.ndarray | None = None,
    reg_lambda: float = 1e-3,
    max_radius_m: float = 110.0,
) -> tuple[float, float, float, float, float, bool]:
    """Fit 2-D convergence centre c_hat dynamically from active world-frame downslope vectors.

    Computes the regularisation anchor dynamically as the centroid of active `node_xy` and
    clips `||c_hat - centroid|| <= max_radius_m` radially so results are strictly invariant to
    node permutations, global translations, and rigid 2-D rotations.

    Returns:
        `(mean_align_cos, weighted_align_cos, fit_residual_m, cx, cy, degenerate)`
    """
    xy = np.asarray(node_xy, dtype=float)
    wx = np.asarray(dip_wx, dtype=float)
    wy = np.asarray(dip_wy, dtype=float)
    m = np.hypot(wx, wy)
    valid = np.isfinite(m) & (m > 1e-6)
    if active_mask is not None:
        valid = valid & np.asarray(active_mask, dtype=bool)
    if int(valid.sum()) < 2:
        cen = xy[active_mask].mean(axis=0) if (active_mask is not None and np.any(active_mask)) else xy.mean(axis=0)
        return 0.0, 0.0, 20.0, float(cen[0]), float(cen[1]), True

    cen = xy[valid].mean(axis=0)
    px = xy[:, 0] - cen[0]
    py = xy[:, 1] - cen[1]

    u_x = np.where(valid, wx / np.maximum(m, 1e-12), 0.0)
    u_y = np.where(valid, wy / np.maximum(m, 1e-12), 0.0)
    n_x = -u_y
    n_y = u_x
    w = np.where(valid, m**2, 0.0)
    w_sum = float(w.sum())
    if w_sum < 1e-12:
        return 0.0, 0.0, 20.0, float(cen[0]), float(cen[1]), True
    w_norm = w / w_sum

    a00 = float(np.sum(w_norm * n_x * n_x)) + reg_lambda
    a01 = float(np.sum(w_norm * n_x * n_y))
    a11 = float(np.sum(w_norm * n_y * n_y)) + reg_lambda
    p_dot_n = px * n_x + py * n_y
    b0 = float(np.sum(w_norm * p_dot_n * n_x))
    b1 = float(np.sum(w_norm * p_dot_n * n_y))

    det = a00 * a11 - a01 * a01
    if abs(det) < 1e-12:
        return 0.0, 0.0, 20.0, float(cen[0]), float(cen[1]), True

    dcx = (a11 * b0 - a01 * b1) / det
    dcy = (a00 * b1 - a01 * b0) / det
    rad = float(math.hypot(dcx, dcy))
    if rad > max_radius_m:
        scale = max_radius_m / rad
        dcx *= scale
        dcy *= scale
    cx = float(cen[0] + dcx)
    cy = float(cen[1] + dcy)

    dx = cx - xy[:, 0]
    dy = cy - xy[:, 1]
    dist = np.hypot(dx, dy)
    cos_k = np.where(
        valid & (dist > 1e-6),
        np.clip((dx * u_x + dy * u_y) / np.maximum(dist, 1e-6), -1.0, 1.0),
        0.0,
    )
    mean_align_cos = float(np.mean(cos_k[valid]))
    weighted_align_cos = float(np.sum(w_norm[valid] * cos_k[valid]))

    perp_d = np.abs(dx * n_x + dy * n_y)
    ray_d = np.where(cos_k >= 0.0, perp_d, dist)
    fit_res_m = float(np.sqrt(np.sum(w_norm[valid] * (ray_d[valid] ** 2))))
    return mean_align_cos, weighted_align_cos, min(fit_res_m, 50.0), cx, cy, False


def _assess_reference_status(
    hub_cm: float,
    hub_res_max: float,
    hub_stale_max: float,
    has_lidar_any: bool,
    cfg: PhysicsMonitorConfig,
) -> ReferenceStatus:
    if not has_lidar_any and hub_stale_max > cfg.hub_max_staleness_s:
        return ReferenceStatus.UNAVAILABLE
    abs_cm = abs(float(hub_cm))
    if hub_res_max >= cfg.hub_residual_fault_m and hub_res_max > abs_cm:
        return ReferenceStatus.HUB_RANGE_ANOMALY
    if abs_cm >= cfg.hub_common_mode_moving_ref_m and (
        hub_res_max < cfg.hub_residual_fault_m or abs_cm >= 1.5 * hub_res_max
    ):
        return ReferenceStatus.MOVING_REFERENCE
    if hub_stale_max > cfg.hub_max_staleness_s:
        return ReferenceStatus.STALE_REFERENCE
    return ReferenceStatus.OK


def _compute_consistency_score(
    weighted_cos: float,
    fit_res_m: float,
    dominance_ratio: float,
    n_participating: int,
    cfg: PhysicsMonitorConfig,
) -> float:
    cos_term = float(np.clip((weighted_cos + 1.0) * 0.5, 0.0, 1.0))
    res_term = float(math.exp(-max(0.0, fit_res_m) / max(cfg.consistent_residual_m_max, 1e-6)))
    dom_excess = max(0.0, dominance_ratio - cfg.max_single_node_dominance_ratio)
    dom_term = float(math.exp(-dom_excess / max(cfg.max_single_node_dominance_ratio, 1e-6)))
    part_term = 1.0 if n_participating >= cfg.min_participating_nodes else 0.35
    return float(np.clip(cos_term * res_term * dom_term * part_term, 0.0, 1.0))


def _decide_window(
    *,
    w_idx: int,
    t0: float,
    t1: float,
    n_active: int,
    net_missing_frac: float,
    mags_active: np.ndarray,
    mean_cos: float,
    wt_cos: float,
    fit_res_m: float,
    loo_res_m: float,
    cx: float,
    cy: float,
    degenerate: bool,
    hub_cm: float,
    hub_res_max: float,
    hub_stale_max: float,
    has_lidar_any: bool,
    cfg: PhysicsMonitorConfig,
) -> PhysicsCheckResult:
    ref_status = _assess_reference_status(hub_cm, hub_res_max, hub_stale_max, has_lidar_any, cfg)
    reasons: set[UnreliableReason] = set()
    if n_active < cfg.min_active_nodes:
        reasons.add(UnreliableReason.INSUFFICIENT_ACTIVE_NODES)
    if net_missing_frac >= cfg.max_net_missing_frac - 1e-9:
        reasons.add(UnreliableReason.HIGH_PACKET_LOSS)
    if ref_status == ReferenceStatus.MOVING_REFERENCE:
        reasons.add(UnreliableReason.MOVING_REFERENCE)
    if ref_status in (ReferenceStatus.STALE_REFERENCE, ReferenceStatus.UNAVAILABLE):
        reasons.add(UnreliableReason.STALE_REFERENCE)

    if len(mags_active) > 0:
        sorted_mags = np.sort(mags_active)[::-1]
        max_mag = float(sorted_mags[0])
        second_mag = float(sorted_mags[1]) if len(sorted_mags) > 1 else 0.0
        n_part = int(np.sum(sorted_mags >= cfg.participating_tilt_deg))
    else:
        max_mag = 0.0
        second_mag = 0.0
        n_part = 0
    dom_ratio = float(max_mag / max(second_mag, 0.15))

    # Hard unreliability triggers: insufficient active geometry, heavy network loss, or moving reference
    hard_unreliable = (
        (n_active < cfg.min_active_nodes)
        or (net_missing_frac >= cfg.max_net_missing_frac - 1e-9)
        or (ref_status == ReferenceStatus.MOVING_REFERENCE)
    )

    if hard_unreliable:
        return PhysicsCheckResult(
            window_idx=w_idx,
            t_start=float(t0),
            t_end=float(t1),
            status=ConsistencyStatus.UNRELIABLE,
            reference_status=ref_status,
            unreliable_reasons=frozenset(reasons),
            consistency_score=float("nan"),
            n_active_nodes=int(n_active),
            n_participating_nodes=int(n_part),
            convergence_align_cos=float(mean_cos),
            convergence_weighted_cos=float(wt_cos),
            convergence_residual_m=float(fit_res_m),
            leave_one_out_residual_m=float(loo_res_m),
            estimated_centre_x_m=float(cx),
            estimated_centre_y_m=float(cy),
            single_node_dominance_ratio=round(dom_ratio, 6),
            max_tilt_change_deg=round(max_mag, 6),
            hub_common_mode_m=round(float(hub_cm), 6),
            hub_residual_abs_max_m=round(float(hub_res_max), 6),
            hub_staleness_max_s=round(float(hub_stale_max), 3),
        )

    if max_mag < cfg.signal_noise_floor_deg:
        return PhysicsCheckResult(
            window_idx=w_idx,
            t_start=float(t0),
            t_end=float(t1),
            status=ConsistencyStatus.QUIET,
            reference_status=ref_status,
            unreliable_reasons=frozenset(reasons),
            consistency_score=float("nan"),
            n_active_nodes=int(n_active),
            n_participating_nodes=int(n_part),
            convergence_align_cos=float(mean_cos),
            convergence_weighted_cos=float(wt_cos),
            convergence_residual_m=float(fit_res_m),
            leave_one_out_residual_m=float(loo_res_m),
            estimated_centre_x_m=float(cx),
            estimated_centre_y_m=float(cy),
            single_node_dominance_ratio=round(dom_ratio, 6),
            max_tilt_change_deg=round(max_mag, 6),
            hub_common_mode_m=round(float(hub_cm), 6),
            hub_residual_abs_max_m=round(float(hub_res_max), 6),
            hub_staleness_max_s=round(float(hub_stale_max), 3),
        )

    if degenerate:
        reasons.add(UnreliableReason.DEGENERATE_GEOMETRY)
        return PhysicsCheckResult(
            window_idx=w_idx,
            t_start=float(t0),
            t_end=float(t1),
            status=ConsistencyStatus.UNRELIABLE,
            reference_status=ref_status,
            unreliable_reasons=frozenset(reasons),
            consistency_score=float("nan"),
            n_active_nodes=int(n_active),
            n_participating_nodes=int(n_part),
            convergence_align_cos=float(mean_cos),
            convergence_weighted_cos=float(wt_cos),
            convergence_residual_m=float(fit_res_m),
            leave_one_out_residual_m=float(loo_res_m),
            estimated_centre_x_m=float(cx),
            estimated_centre_y_m=float(cy),
            single_node_dominance_ratio=round(dom_ratio, 6),
            max_tilt_change_deg=round(max_mag, 6),
            hub_common_mode_m=round(float(hub_cm), 6),
            hub_residual_abs_max_m=round(float(hub_res_max), 6),
            hub_staleness_max_s=round(float(hub_stale_max), 3),
        )

    score = _compute_consistency_score(wt_cos, fit_res_m, dom_ratio, n_part, cfg)
    loo_ok = True if n_active < 4 else (loo_res_m <= cfg.loo_residual_max_m)
    is_consistent = (
        (n_part >= cfg.min_participating_nodes)
        and (wt_cos >= cfg.consistent_weighted_cos_min)
        and (fit_res_m <= cfg.consistent_residual_m_max)
        and (dom_ratio <= cfg.max_single_node_dominance_ratio)
        and loo_ok
    )
    status = ConsistencyStatus.CONSISTENT if is_consistent else ConsistencyStatus.INCONSISTENT
    return PhysicsCheckResult(
        window_idx=w_idx,
        t_start=float(t0),
        t_end=float(t1),
        status=status,
        reference_status=ref_status,
        unreliable_reasons=frozenset(reasons),
        consistency_score=round(score, 6),
        n_active_nodes=int(n_active),
        n_participating_nodes=int(n_part),
        convergence_align_cos=round(float(mean_cos), 6),
        convergence_weighted_cos=round(float(wt_cos), 6),
        convergence_residual_m=round(float(fit_res_m), 6),
        leave_one_out_residual_m=round(float(loo_res_m), 6),
        estimated_centre_x_m=round(float(cx), 6),
        estimated_centre_y_m=round(float(cy), 6),
        single_node_dominance_ratio=round(dom_ratio, 6),
        max_tilt_change_deg=round(max_mag, 6),
        hub_common_mode_m=round(float(hub_cm), 6),
        hub_residual_abs_max_m=round(float(hub_res_max), 6),
        hub_staleness_max_s=round(float(hub_stale_max), 3),
    )


def results_to_dataframe(results: list[PhysicsCheckResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "window_idx": r.window_idx,
            "t_start": r.t_start,
            "t_end": r.t_end,
            "status": str(r.status),
            "reference_status": str(r.reference_status),
            "unreliable_reasons": "|".join(sorted(str(x) for x in r.unreliable_reasons)),
            "consistency_score": r.consistency_score,
            "n_active_nodes": r.n_active_nodes,
            "n_participating_nodes": r.n_participating_nodes,
            "convergence_align_cos": r.convergence_align_cos,
            "convergence_weighted_cos": r.convergence_weighted_cos,
            "convergence_residual_m": r.convergence_residual_m,
            "leave_one_out_residual_m": r.leave_one_out_residual_m,
            "estimated_centre_x_m": r.estimated_centre_x_m,
            "estimated_centre_y_m": r.estimated_centre_y_m,
            "single_node_dominance_ratio": r.single_node_dominance_ratio,
            "max_tilt_change_deg": r.max_tilt_change_deg,
            "hub_common_mode_m": r.hub_common_mode_m,
            "hub_residual_abs_max_m": r.hub_residual_abs_max_m,
            "hub_staleness_max_s": r.hub_staleness_max_s,
            "banner": r.banner,
        })
    return pd.DataFrame(rows)


def evaluate_telemetry_physics(
    tele_df: pd.DataFrame,
    cfg: PhysicsMonitorConfig | None = None,
    node_xy: Mapping[str, tuple[float, float]] | None = None,
    mountings: Mapping[str, Mapping[str, Any]] | None = None,
    win_s: float = 5.0,
    overlap: float = 0.5,
) -> pd.DataFrame:
    """Evaluate C2 independent physics-consistency diagnostics directly on observable telemetry.

    Invariant to consistent node renaming, constant timestamp shifts, and rigid 2-D rotation.
    """
    cfg = cfg or PhysicsMonitorConfig()
    xy_map = dict(ng.NODE_XY if node_xy is None else node_xy)
    node_ids = sorted(xy_map.keys())
    n_nodes = len(node_ids)
    if n_nodes < 3:
        raise ValueError(f"At least 3 corner nodes required for overdetermined C2 monitor, got {n_nodes}.")

    d = tele_df[tele_df["node_id"].isin(node_ids)]
    tx_df = d.pivot(index="time_s", columns="node_id", values="tilt_x_deg")[node_ids]
    ty_df = d.pivot(index="time_s", columns="node_id", values="tilt_y_deg")[node_ids]
    t = tx_df.index.to_numpy(dtype=float)
    tx = tx_df.to_numpy(dtype=float)
    ty = ty_df.to_numpy(dtype=float)

    has_full = "packet_received" in d.columns and "lidar_new" in d.columns and "lidar_range_change_m" in d.columns
    if has_full:
        rcv = d.pivot(index="time_s", columns="node_id", values="packet_received")[node_ids].to_numpy(dtype=float)
        lnew = d.pivot(index="time_s", columns="node_id", values="lidar_new")[node_ids].to_numpy(dtype=float)
        lrng = d.pivot(index="time_s", columns="node_id", values="lidar_range_change_m")[node_ids].to_numpy(dtype=float)
    else:
        rcv = np.isfinite(tx).astype(float)
        lnew = np.zeros_like(tx)
        lrng = np.full_like(tx, np.nan)

    # Rebase time relative to run start so constant timestamp shifts produce identical windows & baselines
    t_origin = float(t[0]) if len(t) > 0 else 0.0
    t_rel = t - t_origin
    dt = float(np.median(np.diff(t_rel))) if len(t_rel) > 1 else 1.0
    duration_s = float(t_rel[-1] + dt) if len(t_rel) > 0 else float(win_s)

    lead_mask = t_rel < min(cfg.lead_in_s, duration_s * 0.25)
    if not lead_mask.any():
        lead_mask = np.ones(len(t_rel), dtype=bool)
    tx0 = np.nanmedian(tx[lead_mask], axis=0)
    ty0 = np.nanmedian(ty[lead_mask], axis=0)
    tx0 = np.where(np.isfinite(tx0), tx0, 0.0)
    ty0 = np.where(np.isfinite(ty0), ty0, 0.0)
    dtx = tx - tx0[None, :]
    dty = ty - ty0[None, :]

    node_xy_arr = np.array([xy_map[n] for n in node_ids], dtype=float)
    # Nominal installation yaw ONLY (`yaw_deg`, never `yaw_error_deg`)
    nom_yaw_rad = np.array(
        [float(np.deg2rad(mountings[n].get("yaw_deg", 0.0))) if (mountings and n in mountings) else 0.0 for n in node_ids],
        dtype=float,
    )
    c_nom = np.cos(nom_yaw_rad)
    s_nom = np.sin(nom_yaw_rad)

    wins = make_windows(duration_s, win_s, overlap)
    win_wx = np.zeros((len(wins), n_nodes), dtype=float)
    win_wy = np.zeros((len(wins), n_nodes), dtype=float)
    win_active = np.zeros((len(wins), n_nodes), dtype=bool)

    last_lidar_val = np.full(n_nodes, np.nan)
    last_lidar_t = np.full(n_nodes, np.nan)
    scan_ptr = 0
    results: list[PhysicsCheckResult] = []
    N = int(cfg.trailing_windows)

    for w_idx, (t0, t1) in enumerate(wins):
        end_idx = int(np.searchsorted(t_rel, t1 - 1e-9))
        while scan_ptr < end_idx:
            for k in range(n_nodes):
                if lnew[scan_ptr, k] > 0.5 and np.isfinite(lrng[scan_ptr, k]):
                    last_lidar_val[k] = lrng[scan_ptr, k]
                    last_lidar_t[k] = t_rel[scan_ptr]
            scan_ptr += 1

        sl = sample_slice(t_rel, t0, t1)
        rcv_seg = rcv[sl]
        dtx_seg = dtx[sl]
        dty_seg = dty[sl]

        miss_fracs = np.zeros(n_nodes, dtype=float)
        cur_mags = np.zeros(n_nodes, dtype=float)
        for k in range(n_nodes):
            rk = rcv_seg[:, k]
            miss = (rk < 0.5) | ~np.isfinite(rk)
            mf = float(np.mean(miss)) if len(miss) else 1.0
            miss_fracs[k] = mf
            finite_k = np.isfinite(dtx_seg[:, k]) & np.isfinite(dty_seg[:, k])
            if mf <= cfg.max_node_missing_frac + 1e-9 and finite_k.any():
                vx = float(np.nanmean(dtx_seg[:, k]))
                vy = float(np.nanmean(dty_seg[:, k]))
                w_dx = float(c_nom[k] * vy - s_nom[k] * (-vx))
                w_dy = float(s_nom[k] * vy + c_nom[k] * (-vx))
                win_wx[w_idx, k] = w_dx
                win_wy[w_idx, k] = w_dy
                win_active[w_idx, k] = True
                cur_mags[k] = float(math.hypot(w_dx, w_dy))

        active_now = win_active[w_idx]
        n_active = int(active_now.sum())
        net_miss = float(np.mean(miss_fracs))

        # Causal trailing mean over active observations per node
        i0 = max(0, w_idx - N + 1)
        wx_bar = np.zeros(n_nodes, dtype=float)
        wy_bar = np.zeros(n_nodes, dtype=float)
        for k in range(n_nodes):
            if not active_now[k]:
                continue
            act_hist = win_active[i0 : w_idx + 1, k]
            if act_hist.any():
                wx_bar[k] = float(np.mean(win_wx[i0 : w_idx + 1, k][act_hist]))
                wy_bar[k] = float(np.mean(win_wy[i0 : w_idx + 1, k][act_hist]))

        mean_cos, wt_cos, fit_res, cx, cy, degen = fit_radial_convergence_general(
            node_xy_arr, wx_bar, wy_bar, active_mask=active_now, reg_lambda=cfg.reg_lambda
        )

        # Leave-one-out residual after dropping the largest-magnitude active node
        loo_res = fit_res
        if n_active >= 4:
            act_indices = np.flatnonzero(active_now)
            top_k = int(act_indices[np.argmax(cur_mags[act_indices])])
            loo_mask = active_now.copy()
            loo_mask[top_k] = False
            _, _, loo_res, _, _, _ = fit_radial_convergence_general(
                node_xy_arr, wx_bar, wy_bar, active_mask=loo_mask, reg_lambda=cfg.reg_lambda
            )

        avail_lidar = np.isfinite(last_lidar_val)
        if avail_lidar.any():
            hub_cm = float(np.nanmean(last_lidar_val[avail_lidar]))
            hub_res_max = float(np.max(np.abs(last_lidar_val[avail_lidar] - hub_cm)))
            hub_stale_max = float(max(t1 - last_lidar_t[k] if avail_lidar[k] else t1 for k in range(n_nodes)))
        else:
            hub_cm = 0.0
            hub_res_max = 0.0
            hub_stale_max = float(t1)

        res = _decide_window(
            w_idx=w_idx,
            t0=t_origin + float(t0),
            t1=t_origin + float(t1),
            n_active=n_active,
            net_missing_frac=net_miss,
            mags_active=cur_mags[active_now],
            mean_cos=mean_cos,
            wt_cos=wt_cos,
            fit_res_m=fit_res,
            loo_res_m=loo_res,
            cx=cx,
            cy=cy,
            degenerate=degen,
            hub_cm=hub_cm,
            hub_res_max=hub_res_max,
            hub_stale_max=hub_stale_max,
            has_lidar_any=bool(avail_lidar.any()),
            cfg=cfg,
        )
        results.append(res)

    return results_to_dataframe(results)


def evaluate_features_physics(
    feat_df: pd.DataFrame,
    cfg: PhysicsMonitorConfig | None = None,
    node_ids: tuple[str, ...] = ng.NODE_IDS,
) -> pd.DataFrame:
    """Observable adapter evaluating C2 physics-consistency on frozen 81-feature tables.

    Strips `diag_*`, `overlap_*`, and truth label columns immediately before computation.
    """
    cfg = cfg or PhysicsMonitorConfig()
    # Guard against ground-truth / diagnostic leakage: retain strictly observable columns only
    obs_cols = {"simulation_id", "window_idx", "t_start", "t_end"}
    req_nodes = list(node_ids)
    for n in req_nodes:
        obs_cols.update({f"{n}_mean", f"{n}_missing_frac"})
    obs_cols.update({
        "comm_missing_frac_net",
        "dir_convergence_align_cos",
        "dir_convergence_weighted_cos",
        "dir_convergence_residual_m",
        "hub_common_mode_m",
        "hub_residual_abs_max_m",
        "hub_staleness_max_s",
    })
    missing_cols = sorted(obs_cols - set(feat_df.columns))
    if missing_cols:
        raise ValueError(f"Feature DataFrame missing required observable columns: {missing_cols}")

    work = feat_df[sorted(obs_cols)].copy()
    m_cols = [f"{n}_mean" for n in req_nodes]
    ms_cols = [f"{n}_missing_frac" for n in req_nodes]

    # Compute observable per-run lead-in baseline tilt magnitude using relative window time
    t_start_arr = work["t_start"].to_numpy(dtype=float)
    t_end_arr = work["t_end"].to_numpy(dtype=float)
    sim_ids = work["simulation_id"].to_numpy(dtype=object)
    m_mat = work[m_cols].to_numpy(dtype=float)
    ms_mat = work[ms_cols].to_numpy(dtype=float)

    base_by_run: dict[Any, np.ndarray] = {}
    for sid in pd.unique(sim_ids):
        rmask = sim_ids == sid
        t0_run = float(np.min(t_start_arr[rmask]))
        lead = rmask & ((t_end_arr - t0_run) <= cfg.lead_in_s + 1e-9)
        if not lead.any():
            lead = rmask
        base_by_run[sid] = np.nanmedian(m_mat[lead], axis=0)

    out_rows = []
    net_miss_arr = work["comm_missing_frac_net"].to_numpy(dtype=float)
    al_mean_arr = work["dir_convergence_align_cos"].to_numpy(dtype=float)
    wt_cos_arr = work["dir_convergence_weighted_cos"].to_numpy(dtype=float)
    fit_res_arr = work["dir_convergence_residual_m"].to_numpy(dtype=float)
    hub_cm_arr = work["hub_common_mode_m"].to_numpy(dtype=float)
    hub_res_arr = work["hub_residual_abs_max_m"].to_numpy(dtype=float)
    hub_stale_arr = work["hub_staleness_max_s"].to_numpy(dtype=float)
    win_idx_arr = work["window_idx"].to_numpy(dtype=int)

    for i in range(len(work)):
        sid = sim_ids[i]
        base_vec = base_by_run[sid]
        active_mask = ms_mat[i] <= cfg.max_node_missing_frac + 1e-9
        n_active = int(active_mask.sum())
        delta_mags = np.abs(m_mat[i] - base_vec)
        has_lidar = not (abs(hub_cm_arr[i]) < 1e-12 and abs(hub_res_arr[i]) < 1e-12 and hub_stale_arr[i] >= t_end_arr[i] - 1e-6)
        degen = bool(n_active >= 2 and abs(wt_cos_arr[i]) < 1e-12 and abs(fit_res_arr[i] - 20.0) < 1e-9)

        res = _decide_window(
            w_idx=int(win_idx_arr[i]),
            t0=float(t_start_arr[i]),
            t1=float(t_end_arr[i]),
            n_active=n_active,
            net_missing_frac=float(net_miss_arr[i]),
            mags_active=delta_mags[active_mask],
            mean_cos=float(al_mean_arr[i]),
            wt_cos=float(wt_cos_arr[i]),
            fit_res_m=float(fit_res_arr[i]),
            loo_res_m=float(fit_res_arr[i]),
            cx=float("nan"),
            cy=float("nan"),
            degenerate=degen,
            hub_cm=float(hub_cm_arr[i]),
            hub_res_max=float(hub_res_arr[i]),
            hub_stale_max=float(hub_stale_arr[i]),
            has_lidar_any=has_lidar,
            cfg=cfg,
        )
        out_rows.append((sid, res))

    df_out = results_to_dataframe([r for _, r in out_rows])
    df_out.insert(0, "simulation_id", [sid for sid, _ in out_rows])
    return df_out
