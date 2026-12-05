"""Two-Node Simulation, Feature Set, and Diagnostics (SYNTHETIC / SIMULATION).

Provides an isolated two-node configuration, synthetic generator, permutation-
and timestamp-shift-invariant feature set, and decoupled diagnostic monitor
matching the two-node prototype topology (`NODE_01`, `NODE_02`).

Design constraints:
- Does NOT touch or mutate frozen 4-node artifacts (`schema.py`, `engine.py`,
  `features.py`, `models.py`, `alarm.py`, `packets.py`).
- Explicitly reports `geometry_note = "UNDERDETERMINED_TWO_NODE_GEOMETRY"`
  because 2 nodes cannot overdetermine a 2-D radial convergence focal point.
- Uses placeholder engineering thresholds requiring hardware-log calibration.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import engine, node_geometry as ng
from .windows import make_windows, sample_slice

BANNER = (
    "SYNTHETIC / SIMULATION — UNCALIBRATED TWO-NODE PLACEHOLDER. "
    "Underdetermined 2-node geometry; requires hardware-log calibration."
)
DEFAULT_TWO_NODE_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "two_node_default.yaml"
TWO_NODE_IDS: tuple[str, str] = ("NODE_01", "NODE_02")
UNDERDETERMINED_NOTE = "UNDERDETERMINED_TWO_NODE_GEOMETRY"

TWO_NODE_FEATURE_COLUMNS: tuple[str, ...] = (
    "tilt_mean_max",
    "tilt_mean_min",
    "tilt_mean_pair_mean",
    "tilt_mean_max_over_min",
    "tilt_mean_diff",
    "tilt_std_max",
    "tilt_std_min",
    "tilt_std_max_over_min",
    "tilt_abs_slope_max",
    "tilt_abs_slope_min",
    "long_slope_abs_max",
    "long_slope_abs_min",
    "pair_dir_cos",
    "pair_baseline_inward_cos",
    "pair_mag_coherence",
    "pair_signed_coherence_mean",
    "pair_trailing_mag_coherence",
    "pair_trailing_signed_coherence",
    "piezo_rms_max",
    "piezo_rms_min",
    "piezo_rms_pair_mean",
    "piezo_peak_max",
    "piezo_p2p_max",
    "piezo_impulse_total",
    "piezo_nodes_with_impulse",
    "range_change_abs_max_m",
    "range_change_common_mode_m",
    "range_change_diff_m",
    "range_staleness_max_s",
    "comm_missing_frac_net",
    "comm_missing_frac_max",
    "comm_missing_frac_min",
    "comm_nodes_unavailable",
    "comm_max_burst_len",
    "comm_latency_mean_s",
    "comm_latency_max_s",
    "hw_imu_fault_frac",
    "hw_range_fault_frac",
    "hw_adc_fault_frac",
    "active_imu_nodes",
    "active_imu_std_min",
    "active_imu_std_max",
    "active_imu_mean_max",
    "active_imu_mean_min",
    "node_stuck_count",
)


def load_two_node_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_TWO_NODE_CONFIG_PATH
    with p.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _slope_nan(t: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 2:
        return 0.0
    tc = t[ok] - t[ok].mean()
    denom = float((tc**2).sum())
    if denom < 1e-12:
        return 0.0
    return float((tc * (y[ok] - y[ok].mean())).sum() / denom)


def _pair_corr(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return 0.0
    a = x[ok] - x[ok].mean()
    b = y[ok] - y[ok].mean()
    den = float(np.sqrt((a**2).sum() * (b**2).sum()))
    return float((a * b).sum() / den) if den > 1e-12 else 0.0


def _max_run_true(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def simulate_two_node_run(
    seed: int,
    run_class: str = "normal",
    cfg: dict[str, Any] | None = None,
    *,
    sensor_fault_subtype: str = "bias_step",
    comm_fault_subtype: str = "node_unavailable",
    drop_nodes: tuple[str, ...] | set[str] | None = None,
    drop_prob: float = 0.0,
    event_start_s: float = 75.0,
    fault_start_s: float = 95.0,
    fault_end_s: float = 165.0,
    peak_tilt_deg: float = 1.2,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a deterministic seeded 2-node synthetic telemetry DataFrame.

    Supported `run_class`: `normal`, `gradual`, `rapid`, `abnormal_vibration`,
    `sensor_fault`, `comm_fault`, `gradual|comm_fault`.
    """
    cfg = cfg or load_two_node_config()
    nodes = tuple(cfg["topology"]["nodes"])
    node_xy = {nid: tuple(cfg["topology"]["node_xy"][nid]) for nid in nodes}
    baseline_m = float(cfg["topology"].get("baseline_m", 20.0))

    rcfg = cfg["run"]
    duration_s = float(rcfg["duration_s"])
    fs = float(rcfg["sample_rate_hz"])
    ncfg = cfg["simulation_noise_placeholder"]
    imu_sd = float(ncfg["imu_noise_sd_deg"])
    pz_rms_base = float(ncfg["piezo_rms_base"])
    pz_pk_base = float(ncfg["piezo_peak_base"])
    rng_sd = float(ncfg["range_noise_sd_m"])
    sweep_period_s = float(ncfg["range_sweep_period_s"])
    base_lat = float(ncfg["base_latency_s"])

    rng = np.random.default_rng(int(seed))
    mountings = {
        nid: {
            "yaw_deg": float(rng.uniform(0.0, 360.0)),
            "yaw_error_deg": float(rng.normal(0.0, 1.0)),
        }
        for nid in nodes
    }
    times = np.arange(0.0, duration_s, 1.0 / fs)
    n_t = len(times)

    # Synthetic deformation bowl near midpoint between nodes
    has_basin = any(tok in run_class for tok in ("gradual", "rapid"))
    tau = 95.0 if "gradual" in run_class else 10.0
    cx = 0.5 * (node_xy[nodes[0]][0] + node_xy[nodes[1]][0]) + float(rng.uniform(-3.0, 3.0))
    cy = 0.5 * (node_xy[nodes[0]][1] + node_xy[nodes[1]][1]) + float(rng.uniform(-3.0, 3.0))
    sigma = 0.7 * baseline_m
    s_max = float(np.tan(np.deg2rad(peak_tilt_deg)) * sigma / np.exp(-0.5))
    params = {"x0": cx, "y0": cy, "sx": sigma, "sy": sigma, "theta_deg": float(rng.uniform(0.0, 180.0))}

    tx = rng.normal(0.0, imu_sd, size=(n_t, 2))
    ty = rng.normal(0.0, imu_sd, size=(n_t, 2))
    pz_rms = np.abs(rng.normal(pz_rms_base, 0.002, size=(n_t, 2)))
    pz_pk = np.abs(rng.normal(pz_pk_base, 0.004, size=(n_t, 2)))
    pz_p2p = pz_pk * 1.6
    rng_m = rng.normal(0.0, rng_sd, size=(n_t, 2))
    pkt_rcv = np.ones((n_t, 2), dtype=int)
    arr_t = times[:, None] + base_lat + np.abs(rng.normal(0.0, 0.03, size=(n_t, 2)))
    imu_fault = np.zeros((n_t, 2), dtype=bool)
    rng_fault = np.zeros((n_t, 2), dtype=bool)
    adc_fault = np.zeros((n_t, 2), dtype=bool)

    if has_basin:
        s_t = engine.s_of_t(times, s_max, event_start_s, tau)
        for k, nid in enumerate(nodes):
            gx, gy = engine.slopes(node_xy[nid][0], node_xy[nid][1], s_t, params)
            psi = np.deg2rad(mountings[nid]["yaw_deg"] + mountings[nid]["yaw_error_deg"])
            gxl, gyl = ng.world_to_sensor_slopes(gx, gy, psi)
            dt_x, dt_y = ng.slopes_to_tilt_deg(gxl, gyl)
            tx[:, k] += dt_x
            ty[:, k] += dt_y
            rng_m[:, k] += engine.settlement(node_xy[nid][0], node_xy[nid][1], s_t, params)

    if "abnormal_vibration" in run_class:
        vmask = (times >= fault_start_s) & (times < fault_end_s)
        pz_rms[vmask, :] += 0.11
        pz_pk[vmask, :] += 0.20
        pz_p2p[vmask, :] += 0.35

    fmask = (times >= fault_start_s) & (times < fault_end_s)
    if "sensor_fault" in run_class:
        target_k = int(rng.integers(0, 2))
        if sensor_fault_subtype == "bias_step":
            tx[fmask, target_k] += 0.75
        elif sensor_fault_subtype == "stuck_at":
            idx0 = int(np.argmax(fmask))
            tx[fmask, target_k] = float(tx[idx0, target_k])
            ty[fmask, target_k] = float(ty[idx0, target_k])
        elif sensor_fault_subtype == "implausible_reading":
            tx[fmask, target_k] = 135.0
        elif sensor_fault_subtype == "hw_fault_flag":
            imu_fault[fmask, target_k] = True
            tx[fmask, target_k] = np.nan
            ty[fmask, target_k] = np.nan

    drop_set = set(drop_nodes or ())
    if "comm_fault" in run_class:
        if comm_fault_subtype == "network_outage":
            pkt_rcv[fmask, :] = 0
        elif comm_fault_subtype == "node_unavailable":
            pkt_rcv[fmask, 1] = 0
        else:
            pkt_rcv[fmask, :] = (rng.random((int(fmask.sum()), 2)) >= 0.35).astype(int)

    if drop_set or drop_prob > 0.0:
        for k, nid in enumerate(nodes):
            if nid in drop_set:
                pkt_rcv[fmask, k] = 0
        if drop_prob > 0.0:
            pkt_rcv &= (rng.random((n_t, 2)) >= drop_prob).astype(int)

    step_rng = max(1, int(round(sweep_period_s * fs)))
    rows = []
    for i_t, t_s in enumerate(times):
        dwell_k = (i_t // step_rng) % 2
        is_dwell = (i_t % step_rng) == 0
        for k, nid in enumerate(nodes):
            ok = bool(pkt_rcv[i_t, k])
            r_new = 1 if (is_dwell and dwell_k == k and ok) else 0
            rows.append(
                {
                    "simulation_id": f"sim_2node_{run_class}_{seed}",
                    "time_s": float(t_s),
                    "node_id": nid,
                    "packet_received": int(ok),
                    "arrival_time_s": float(arr_t[i_t, k]) if ok else np.nan,
                    "tilt_x_deg": float(tx[i_t, k]) if ok else np.nan,
                    "tilt_y_deg": float(ty[i_t, k]) if ok else np.nan,
                    "piezo_peak": float(pz_pk[i_t, k]) if ok else np.nan,
                    "piezo_rms": float(pz_rms[i_t, k]) if ok else np.nan,
                    "piezo_peak_to_peak": float(pz_p2p[i_t, k]) if ok else np.nan,
                    "range_change_m": float(rng_m[i_t, k]) if r_new else np.nan,
                    "range_new": int(r_new),
                    "mpu6050_fault": bool(imu_fault[i_t, k]) if ok else False,
                    "range_sensor_fault": bool(rng_fault[i_t, k]) if ok else False,
                    "ads1115_fault": bool(adc_fault[i_t, k]) if ok else False,
                }
            )

    meta = {
        "banner": BANNER,
        "seed": int(seed),
        "run_class": run_class,
        "topology": "two_node",
        "geometry_note": UNDERDETERMINED_NOTE,
        "nodes": list(nodes),
        "node_xy": node_xy,
        "mountings": mountings,
    }
    return pd.DataFrame(rows), meta


def extract_two_node_features(
    tele: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    *,
    node_xy: dict[str, tuple[float, float]] | None = None,
    mountings: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Extract permutation-invariant and timestamp-shift-invariant 2-node window features."""
    cfg = cfg or load_two_node_config()
    nodes_found = sorted(str(n) for n in tele["node_id"].dropna().unique())
    if len(nodes_found) != 2:
        raise ValueError(f"extract_two_node_features expects 2 distinct nodes, got {nodes_found}")
    nodes = tuple(nodes_found)

    if node_xy is not None:
        xy = {n: tuple(node_xy[n]) for n in nodes}
    elif all(n in cfg["topology"]["node_xy"] for n in nodes):
        xy = {n: tuple(cfg["topology"]["node_xy"][n]) for n in nodes}
    else:
        xy = {nodes[0]: (0.0, 0.0), nodes[1]: (float(cfg["topology"].get("baseline_m", 20.0)), 0.0)}

    # Pivot uniformly by (time_s, node_id)
    d = tele.sort_values(["time_s", "node_id"]).copy()
    t = d.pivot(index="time_s", columns="node_id", values="tilt_x_deg")[list(nodes)].index.to_numpy(dtype=float)
    t_origin = float(t[0])
    t_rel = t - t_origin
    dt = float(np.median(np.diff(t_rel))) if len(t_rel) > 1 else 1.0
    duration_s = float(t_rel[-1] + dt)

    def _mat(col: str, default: float = np.nan) -> np.ndarray:
        if col not in d.columns:
            return np.full((len(t), 2), default, dtype=float)
        return d.pivot(index="time_s", columns="node_id", values=col)[list(nodes)].to_numpy(dtype=float)

    tx = _mat("tilt_x_deg")
    ty = _mat("tilt_y_deg")
    pk = _mat("piezo_peak", 0.0)
    rms = _mat("piezo_rms", 0.0)
    p2p = _mat("piezo_peak_to_peak", 0.0)
    rcv = _mat("packet_received", 1.0)
    arr = _mat("arrival_time_s") - t_origin
    rnew = _mat("range_new", 0.0)
    rchg = _mat("range_change_m")
    hw_imu = _mat("mpu6050_fault", 0.0)
    hw_rng = _mat("range_sensor_fault", 0.0)
    hw_adc = _mat("ads1115_fault", 0.0)

    rcfg = cfg["run"]
    win_s = float(rcfg["window_s"])
    overlap = float(rcfg["overlap"])
    n_lh = max(2, int(rcfg["long_horizon_windows"]))
    lead_in_s = float(rcfg["lead_in_s"])
    imp_thresh = float(cfg["thresholds"]["piezo_impulse_peak"])
    act_lim = float(cfg["thresholds"]["active_node_max_missing_frac"])

    # Lead-in baseline subtraction using relative times (exact time-shift invariant)
    lead_mask = t_rel < min(lead_in_s, duration_s * 0.25)
    if not lead_mask.any():
        lead_mask = np.ones(len(t_rel), dtype=bool)
    tx0 = np.where(np.isfinite(np.nanmedian(tx[lead_mask], axis=0)), np.nanmedian(tx[lead_mask], axis=0), 0.0)
    ty0 = np.where(np.isfinite(np.nanmedian(ty[lead_mask], axis=0)), np.nanmedian(ty[lead_mask], axis=0), 0.0)
    dtx = tx - tx0[None, :]
    dty = ty - ty0[None, :]
    mag = np.hypot(tx, ty)

    # Nominal mounting yaw rotation into world frame
    nom_yaw_rad = np.array(
        [float(np.deg2rad(mountings[n].get("yaw_deg", 0.0))) if (mountings and n in mountings) else 0.0 for n in nodes],
        dtype=float,
    )
    c_nom, s_nom = np.cos(nom_yaw_rad), np.sin(nom_yaw_rad)

    # Symmetric inward baseline unit vectors: node 0 toward node 1, node 1 toward node 0
    v01 = np.array([xy[nodes[1]][0] - xy[nodes[0]][0], xy[nodes[1]][1] - xy[nodes[0]][1]], dtype=float)
    norm_01 = max(float(np.hypot(v01[0], v01[1])), 1e-9)
    inward = np.array([v01 / norm_01, -v01 / norm_01], dtype=float)

    wins = make_windows(duration_s, win_s, overlap)
    rows: list[dict[str, Any]] = []
    last_rng_val = np.full(2, np.nan)
    last_rng_t = np.full(2, np.nan)
    scan_ptr = 0
    win_wx = np.zeros((len(wins), 2), dtype=float)
    win_wy = np.zeros((len(wins), 2), dtype=float)

    sim_id = str(tele["simulation_id"].iloc[0]) if "simulation_id" in tele.columns else "recorded_replay"

    for w_idx, (rt0, rt1) in enumerate(wins):
        end_idx = int(np.searchsorted(t_rel, rt1 - 1e-9))
        while scan_ptr < end_idx:
            for k in range(2):
                if rnew[scan_ptr, k] > 0.5 and np.isfinite(rchg[scan_ptr, k]):
                    last_rng_val[k] = rchg[scan_ptr, k]
                    last_rng_t[k] = t_rel[scan_ptr]
            scan_ptr += 1

        sl = sample_slice(t_rel, rt0, rt1)
        ts_rel = t_rel[sl]
        m_seg = mag[sl]
        m_mean = np.array([float(np.nanmean(m_seg[:, k])) if np.isfinite(m_seg[:, k]).any() else 0.0 for k in range(2)])
        m_std = np.array([float(np.nanstd(m_seg[:, k], ddof=1)) if np.isfinite(m_seg[:, k]).sum() >= 2 else 0.0 for k in range(2)])
        m_slp = np.array([abs(_slope_nan(ts_rel, m_seg[:, k])) for k in range(2)])

        # World-frame downslope tilt vectors for both nodes
        dtx_seg, dty_seg = dtx[sl], dty[sl]
        w_dx = np.zeros(2, dtype=float)
        w_dy = np.zeros(2, dtype=float)
        for k in range(2):
            vx = float(np.nanmean(dtx_seg[:, k])) if np.isfinite(dtx_seg[:, k]).any() else 0.0
            vy = float(np.nanmean(dty_seg[:, k])) if np.isfinite(dty_seg[:, k]).any() else 0.0
            w_dx[k] = float(c_nom[k] * vy - s_nom[k] * (-vx))
            w_dy[k] = float(s_nom[k] * vy + c_nom[k] * (-vx))
            win_wx[w_idx, k] = w_dx[k]
            win_wy[w_idx, k] = w_dy[k]

        norms = np.hypot(w_dx, w_dy)
        if np.all(norms > 1e-9):
            pair_dir_cos = float(np.clip((w_dx[0] * w_dx[1] + w_dy[0] * w_dy[1]) / (norms[0] * norms[1]), -1.0, 1.0))
        else:
            pair_dir_cos = 0.0
        w_sq = np.where(norms > 1e-6, norms**2, 0.0)
        if w_sq.sum() > 1e-12:
            cos_in = np.where(norms > 1e-6, (w_dx * inward[:, 0] + w_dy * inward[:, 1]) / np.maximum(norms, 1e-12), 0.0)
            pair_inward_cos = float(np.sum(w_sq * cos_in) / w_sq.sum())
        else:
            pair_inward_cos = 0.0

        # Piezo stats
        pk_seg, rms_seg, p2p_seg = pk[sl], rms[sl], p2p[sl]
        pz_pk = np.array([float(np.nanmax(pk_seg[:, k])) if np.isfinite(pk_seg[:, k]).any() else 0.0 for k in range(2)])
        pz_rms = np.array([float(np.nanmean(rms_seg[:, k])) if np.isfinite(rms_seg[:, k]).any() else 0.0 for k in range(2)])
        pz_p2p = np.array([float(np.nanmax(p2p_seg[:, k])) if np.isfinite(p2p_seg[:, k]).any() else 0.0 for k in range(2)])
        pz_imp = np.array([int(np.sum(np.isfinite(pk_seg[:, k]) & (pk_seg[:, k] > imp_thresh))) for k in range(2)])

        # Range stats (time-shift-invariant relative staleness; mask offline nodes so comm loss doesn't fake stale sensor)
        avail_r = np.isfinite(last_rng_val)
        r_vals = np.where(avail_r, last_rng_val, 0.0)
        r_cm = float(np.mean(last_rng_val[avail_r])) if avail_r.any() else 0.0
        r_stale = np.array([float(rt1 - last_rng_t[k]) if avail_r[k] else float(rt1) for k in range(2)])

        # Comm + hardware flags
        rcv_seg = rcv[sl]
        miss_mat = (rcv_seg < 0.5) | ~np.isfinite(rcv_seg)
        mf = np.mean(miss_mat, axis=0) if len(miss_mat) else np.ones(2, dtype=float)
        bursts = [_max_run_true(miss_mat[:, k]) for k in range(2)]
        lat = arr[sl] - ts_rel[:, None]
        lat_ok = np.isfinite(lat) & (rcv_seg >= 0.5)
        lat_mean = float(np.mean(lat[lat_ok])) if lat_ok.any() else win_s
        lat_max = float(np.max(lat[lat_ok])) if lat_ok.any() else win_s

        active = mf < act_lim
        n_act = int(np.sum(active))
        range_stale_active_max = float(np.max(r_stale[active])) if n_act >= 1 else 0.0
        if n_act >= 1:
            act_means = m_mean[active]
            act_stds = m_std[active]
            act_mean_max = float(np.max(act_means))
            act_mean_min = float(np.min(act_means))
            act_std_max = float(np.max(act_stds))
            act_std_min = float(np.min(act_stds))
        else:
            act_mean_max = np.nan
            act_mean_min = np.nan
            act_std_max = np.nan
            act_std_min = np.nan
        stuck_cnt = int(np.sum(active & (m_std <= float(cfg["thresholds"]["stuck_std_deg"]))))

        m_sort = np.sort(m_mean)[::-1]
        s_sort = np.sort(m_std)[::-1]
        pz_sort = np.sort(pz_rms)[::-1]
        mf_sort = np.sort(mf)[::-1]

        rows.append(
            {
                "simulation_id": sim_id,
                "window_idx": w_idx,
                "t_start": float(t_origin + rt0),
                "t_end": float(t_origin + rt1),
                "t_mid": float(t_origin + 0.5 * (rt0 + rt1)),
                "rel_t_mid": float(0.5 * (rt0 + rt1)),
                "tilt_mean_max": float(m_sort[0]),
                "tilt_mean_min": float(m_sort[1]),
                "tilt_mean_pair_mean": float(np.mean(m_sort)),
                "tilt_mean_max_over_min": float(m_sort[0] / max(m_sort[1], 0.15)),
                "tilt_mean_diff": float(m_sort[0] - m_sort[1]),
                "tilt_std_max": float(s_sort[0]),
                "tilt_std_min": float(s_sort[1]),
                "tilt_std_max_over_min": float(s_sort[0] / max(s_sort[1], 0.05)),
                "tilt_abs_slope_max": float(np.max(m_slp)),
                "tilt_abs_slope_min": float(np.min(m_slp)),
                "long_slope_abs_max": 0.0,
                "long_slope_abs_min": 0.0,
                "pair_dir_cos": pair_dir_cos,
                "pair_baseline_inward_cos": pair_inward_cos,
                "pair_mag_coherence": _pair_corr(m_seg[:, 0], m_seg[:, 1]),
                "pair_signed_coherence_mean": 0.5 * (_pair_corr(dtx_seg[:, 0], dtx_seg[:, 1]) + _pair_corr(dty_seg[:, 0], dty_seg[:, 1])),
                "pair_trailing_mag_coherence": 0.0,
                "pair_trailing_signed_coherence": 0.0,
                "piezo_rms_max": float(pz_sort[0]),
                "piezo_rms_min": float(pz_sort[1]),
                "piezo_rms_pair_mean": float(np.mean(pz_sort)),
                "piezo_peak_max": float(np.max(pz_pk)),
                "piezo_p2p_max": float(np.max(pz_p2p)),
                "piezo_impulse_total": int(np.sum(pz_imp)),
                "piezo_nodes_with_impulse": int(np.sum(pz_imp > 0)),
                "range_change_abs_max_m": float(np.max(np.abs(r_vals))),
                "range_change_common_mode_m": r_cm,
                "range_change_diff_m": float(abs(r_vals[0] - r_vals[1])) if avail_r.all() else 0.0,
                "range_staleness_max_s": range_stale_active_max,
                "comm_missing_frac_net": float(np.mean(mf)),
                "comm_missing_frac_max": float(mf_sort[0]),
                "comm_missing_frac_min": float(mf_sort[1]),
                "comm_nodes_unavailable": int(np.sum(mf >= 1.0 - 1e-9)),
                "comm_max_burst_len": int(max(bursts)),
                "comm_latency_mean_s": lat_mean,
                "comm_latency_max_s": lat_max,
                "hw_imu_fault_frac": float(np.mean(hw_imu[sl] > 0.5)) if len(ts_rel) else 0.0,
                "hw_range_fault_frac": float(np.mean(hw_rng[sl] > 0.5)) if len(ts_rel) else 0.0,
                "hw_adc_fault_frac": float(np.mean(hw_adc[sl] > 0.5)) if len(ts_rel) else 0.0,
                "active_imu_nodes": int(n_act),
                "active_imu_std_min": act_std_min,
                "active_imu_std_max": act_std_max,
                "active_imu_mean_max": act_mean_max,
                "active_imu_mean_min": act_mean_min,
                "node_stuck_count": int(stuck_cnt),
                "_raw_mean_0": float(m_mean[0]),
                "_raw_mean_1": float(m_mean[1]),
            }
        )

    df = pd.DataFrame(rows)
    rel_mids = df["rel_t_mid"].to_numpy(dtype=float)
    raw_means = df[["_raw_mean_0", "_raw_mean_1"]].to_numpy(dtype=float)
    lh_0 = np.zeros(len(df), dtype=float)
    lh_1 = np.zeros(len(df), dtype=float)
    tr_mag = np.zeros(len(df), dtype=float)
    tr_sig = np.zeros(len(df), dtype=float)

    for i in range(len(df)):
        i0 = max(0, i - n_lh + 1)
        lh_0[i] = abs(_slope_nan(rel_mids[i0 : i + 1], raw_means[i0 : i + 1, 0]))
        lh_1[i] = abs(_slope_nan(rel_mids[i0 : i + 1], raw_means[i0 : i + 1, 1]))
        if i - i0 + 1 >= 3:
            tr_mag[i] = _pair_corr(raw_means[i0 : i + 1, 0], raw_means[i0 : i + 1, 1])
            tr_sig[i] = 0.5 * (_pair_corr(win_wx[i0 : i + 1, 0], win_wx[i0 : i + 1, 1]) + _pair_corr(win_wy[i0 : i + 1, 0], win_wy[i0 : i + 1, 1]))

    df["long_slope_abs_max"] = np.maximum(lh_0, lh_1)
    df["long_slope_abs_min"] = np.minimum(lh_0, lh_1)
    df["pair_trailing_mag_coherence"] = tr_mag
    df["pair_trailing_signed_coherence"] = tr_sig
    return df.drop(columns=["_raw_mean_0", "_raw_mean_1", "rel_t_mid"])


def evaluate_two_node_window_diagnostics(
    feat_df: pd.DataFrame, cfg: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Evaluate decoupled 2-node motion, sensor health, network health, and observability."""
    cfg = cfg or load_two_node_config()
    th = cfg["thresholds"]
    quiet_th = float(th["quiet_tilt_deg"])
    elev_th = float(th["elevated_tilt_deg"])
    ratio_th = float(th["single_node_ratio"])
    implaus_th = float(th["implausible_tilt_deg"])
    pz_th = float(th["piezo_rms_elevated"])
    rng_th = float(th["range_change_anomaly_m"])
    stale_th = float(th["range_max_staleness_s"])
    hi_loss = float(th["high_loss_threshold"])
    blk_loss = float(th["blackout_missing_frac"])

    rows = []
    for _, r in feat_df.iterrows():
        n_act = int(r["active_imu_nodes"])
        miss_net = float(r["comm_missing_frac_net"])
        unavail = int(r["comm_nodes_unavailable"])
        burst = int(r["comm_max_burst_len"])
        lat_max = float(r["comm_latency_max_s"])

        is_blackout = (unavail >= 2) or (miss_net >= blk_loss)
        if is_blackout:
            obs = "BLIND_BLACKOUT"
            net_health = "BLACKOUT"
        elif (unavail >= 1) or (n_act <= 1) or (miss_net >= hi_loss):
            obs = "SINGLE_NODE_ONLY"
            net_health = "NETWORK_DEGRADED"
        elif (miss_net >= 0.12) or (burst >= 2) or (lat_max >= 3.0):
            obs = "OBSERVABLE"
            net_health = "NETWORK_DEGRADED"
        else:
            obs = "OBSERVABLE"
            net_health = "OK"

        # Sensor health (explicitly suppresses staleness during total blackout)
        sh_reasons: list[str] = []
        if float(r["hw_imu_fault_frac"]) > 0.0:
            sh_reasons.append("HW_IMU_FAULT_FLAG")
        if float(r["hw_range_fault_frac"]) > 0.0:
            sh_reasons.append("HW_RANGE_FAULT_FLAG")
        if float(r["hw_adc_fault_frac"]) > 0.0:
            sh_reasons.append("HW_ADC_FAULT_FLAG")
        if int(r["node_stuck_count"]) >= 1:
            sh_reasons.append("IMU_STUCK_AT")
        act_max = float(r["active_imu_mean_max"]) if np.isfinite(r["active_imu_mean_max"]) else 0.0
        act_min = float(r["active_imu_mean_min"]) if np.isfinite(r["active_imu_mean_min"]) else 0.0
        if n_act >= 1 and act_max >= implaus_th:
            sh_reasons.append("IMU_IMPLAUSIBLE_READING")
        single_node_excursion = (
            n_act >= 2
            and act_max >= elev_th
            and (act_max / max(act_min, 0.15)) >= ratio_th
        )
        if single_node_excursion:
            sh_reasons.append("SINGLE_NODE_TILT_EXCURSION")
        if float(r["range_change_abs_max_m"]) >= rng_th:
            sh_reasons.append("RANGE_CHANGE_ANOMALY")
        if (not is_blackout) and float(r["range_staleness_max_s"]) >= stale_th:
            sh_reasons.append("RANGE_STALE_READING")

        sensor_health = "SENSOR_DEGRADED" if sh_reasons else "OK"

        # Physical motion assessment honoring 2-node underdetermination & partial-loss safety
        if is_blackout or n_act < 2:
            motion = "UNRELIABLE"
        elif float(r["piezo_rms_pair_mean"]) >= pz_th or (
            int(r["piezo_nodes_with_impulse"]) >= 2 and float(r["piezo_rms_max"]) >= pz_th
        ):
            motion = "VIBRATION_ELEVATED"
        elif single_node_excursion or (int(r["node_stuck_count"]) >= 1) or (float(r["hw_imu_fault_frac"]) > 0.0):
            motion = "SINGLE_NODE_ANOMALY"
        elif (act_max >= elev_th) and (act_min >= quiet_th):
            motion = "BOTH_NODES_ELEVATED"
        else:
            motion = "QUIET"

        rows.append(
            {
                "simulation_id": r["simulation_id"],
                "window_idx": int(r["window_idx"]),
                "t_start": float(r["t_start"]),
                "t_end": float(r["t_end"]),
                "two_node_motion_status": motion,
                "geometry_note": UNDERDETERMINED_NOTE,
                "event_observability": obs,
                "sensor_health": sensor_health,
                "sensor_health_reasons": "|".join(sh_reasons),
                "network_health": net_health,
                "banner": BANNER,
            }
        )
    return pd.DataFrame(rows)
