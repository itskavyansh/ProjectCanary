"""B3–B4 Optional Simulation Realism Extensions & Correlated Drift Check (SYNTHETIC / SIMULATION).

Provides opt-in realism perturbations on top of `canary_sim.sensors.Buffers` and an
observable multi-node correlated parallel-drift diagnostic without modifying any frozen
simulator, feature, or model file.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import node_geometry as ng, sensors as S

DEFAULT_REALISM_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "realism_b3_default.yaml"
NODES = S.NODES


def load_realism_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_REALISM_CONFIG_PATH
    with p.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _node_tilt_at_state(buf: S.Buffers, ev_idx: int, node_k: int) -> tuple[float, float]:
    si = int(buf.ev_si[ev_idx])
    return float(buf.state.tilt_x[si, node_k]), float(buf.state.tilt_y[si, node_k])


def apply_lidar_beam_realism(buf: S.Buffers, seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply beam spot broadening, grazing-incidence / dust attenuation dropouts, and clutter returns."""
    lcfg = cfg["lidar_beam"]
    div_mrad = float(lcfg["beam_divergence_mrad"])
    max_inc_deg = float(lcfg["max_incidence_angle_deg"])
    dust_ext = float(lcfg["dust_extinction_per_m"])
    min_snr = float(lcfg["min_snr_dropout_threshold"])
    clutter_p = float(lcfg["clutter_prob"])
    clutter_lo, clutter_hi = [float(x) for x in lcfg["clutter_short_bias_m_range"]]
    inc_noise_gain = float(lcfg.get("incidence_noise_gain", 0.5))
    max_range_m = float(buf.cfg.get("lidar", {}).get("max_range_m", 40.0))

    r = S.rng_for(seed, 310)
    n_invalid = 0
    n_clutter = 0
    max_spot_m = 0.0

    for j in range(len(buf.ev_t)):
        if not buf.ev_valid[j]:
            continue
        k = int(buf.ev_meas[j]) if hasattr(buf, "ev_meas") else int(buf.ev_aim[j])
        rng_m = float(buf.ev_true[j])
        spot_m = rng_m * div_mrad * 1e-3
        if spot_m > max_spot_m:
            max_spot_m = spot_m

        # Effective beam incidence angle against tilted corner reflector
        tx_deg, ty_deg = _node_tilt_at_state(buf, j, k)
        node_tilt_deg = float(math.hypot(tx_deg, ty_deg))
        # Hub->corner elevation angle plus node local slope
        hub_p = buf.state.hub_pos[int(buf.ev_si[j])]
        node_p = buf.state.node_pos[int(buf.ev_si[j]), k]
        horiz = max(float(math.hypot(node_p[0] - hub_p[0], node_p[1] - hub_p[1])), 1e-6)
        elev_deg = abs(math.degrees(math.atan2(node_p[2] - hub_p[2], horiz)))
        inc_deg = min(89.0, elev_deg + node_tilt_deg)
        cos_inc = max(math.cos(math.radians(inc_deg)), 1e-4)

        trans = math.exp(-2.0 * dust_ext * rng_m)
        signal_factor = cos_inc * trans

        if inc_deg > max_inc_deg or rng_m > max_range_m:
            buf.ev_valid[j] = False
            n_invalid += 1
            continue
        if signal_factor < min_snr:
            drop_prob = min(0.95, max(0.0, (min_snr - signal_factor) / max(min_snr, 1e-6)))
            if r.random() < drop_prob:
                buf.ev_valid[j] = False
                n_invalid += 1
                continue

        # Incidence angle widens return noise slightly
        buf.ev_noise[j] *= 1.0 + inc_noise_gain * (1.0 / max(cos_inc, 0.35) - 1.0)

        # Dust / foreground clutter causes false short-range return
        if clutter_p > 0.0 and r.random() < clutter_p:
            short_m = float(r.uniform(clutter_lo, clutter_hi))
            buf.ev_add[j] -= min(short_m, max(0.05, rng_m - 0.5))
            n_clutter += 1

    buf.confounders.append(
        {
            "type": "realism:lidar_beam",
            "node": "HUB",
            "start_s": 0.0,
            "end_s": float(buf.state.duration_s),
            "params": {
                "n_invalid_returns": n_invalid,
                "n_clutter_returns": n_clutter,
                "max_spot_radius_m": round(max_spot_m, 5),
            },
        }
    )
    return {"n_invalid_returns": n_invalid, "n_clutter_returns": n_clutter, "max_spot_radius_m": max_spot_m}


def apply_imu_thermal_drift(
    buf: S.Buffers,
    seed: int,
    cfg: dict[str, Any],
    *,
    mountings: dict[str, dict[str, float]] | None = None,
    correlated_world_axis_deg: float | None = None,
    override_peak_deg: float | None = None,
) -> dict[str, Any]:
    """Add smooth lagged IMU thermal bias + scale + cross-axis drift (or coherent world-axis drift)."""
    tcfg = cfg["imu_thermal_drift"]
    d_lo, d_hi = [float(x) for x in tcfg["ambient_delta_c_range"]]
    bias_tc = float(tcfg["bias_tc_deg_per_c"])
    scale_tc = float(tcfg["scale_tc_per_c"])
    cross_k = float(tcfg["cross_axis_coupling"])
    lag_lo, lag_hi = [float(x) for x in tcfg["enclosure_lag_s_range"]]

    r0 = S.rng_for(seed, 311)
    delta_c_peak = float(r0.uniform(d_lo, d_hi))
    T = max(float(buf.state.duration_s), 1.0)
    u = np.clip(buf.t / T, 0.0, 1.0)
    smooth = u * u * (3.0 - 2.0 * u)
    dt_amb = delta_c_peak * smooth * (0.55 + 0.45 * np.sin(math.pi * u))
    dt_step = float(buf.window_s)

    if correlated_world_axis_deg is not None:
        ang_w = math.radians(float(correlated_world_axis_deg))
        peak_deg = float(override_peak_deg if override_peak_deg is not None else (bias_tc * delta_c_peak))
        norm_shape = dt_amb / max(float(np.max(dt_amb)), 1e-9)
        wx_vec = peak_deg * math.cos(ang_w) * norm_shape
        wy_vec = peak_deg * math.sin(ang_w) * norm_shape
        for k, nid in enumerate(NODES):
            psi = 0.0
            if mountings and nid in mountings:
                psi = math.radians(float(mountings[nid].get("yaw_deg", 0.0)))
            c_p, s_p = math.cos(psi), math.sin(psi)
            # Invert extract_window_features world downslope rotation:
            # w_dx = c*vy - s*(-vx), w_dy = s*vy + c*(-vx) => vy = c*wx + s*wy, vx = s*wx - c*wy
            buf.tilt_x[:, k] += s_p * wx_vec - c_p * wy_vec
            buf.tilt_y[:, k] += c_p * wx_vec + s_p * wy_vec
        buf.confounders.append(
            {
                "type": "realism:correlated_world_drift",
                "node": "ALL",
                "start_s": 0.0,
                "end_s": float(buf.state.duration_s),
                "params": {"world_axis_deg": float(correlated_world_axis_deg), "peak_deg": peak_deg},
            }
        )
        return {"delta_c_peak": delta_c_peak, "correlated_peak_deg": peak_deg}

    max_drift = 0.0
    for k, nid in enumerate(NODES):
        rk = S.rng_for(seed, 312, k)
        tau_k = float(rk.uniform(lag_lo, lag_hi))
        alpha = min(1.0, dt_step / max(tau_k, dt_step))
        dt_node = np.zeros_like(dt_amb)
        for i in range(1, len(dt_amb)):
            dt_node[i] = dt_node[i - 1] + alpha * (dt_amb[i] - dt_node[i - 1])

        sx_sign = 1.0 if rk.random() < 0.5 else -1.0
        sy_sign = 1.0 if rk.random() < 0.5 else -1.0
        tx_orig = buf.tilt_x[:, k].copy()
        ty_orig = buf.tilt_y[:, k].copy()
        dx_add = (sx_sign * bias_tc * rk.uniform(0.7, 1.3)) * dt_node + (scale_tc * dt_node) * tx_orig + cross_k * (bias_tc * dt_node)
        dy_add = (sy_sign * bias_tc * rk.uniform(0.7, 1.3)) * dt_node + (scale_tc * dt_node) * ty_orig - cross_k * (bias_tc * dt_node)
        buf.tilt_x[:, k] += dx_add
        buf.tilt_y[:, k] += dy_add
        max_drift = max(max_drift, float(np.max(np.hypot(dx_add, dy_add))))

    buf.confounders.append(
        {
            "type": "realism:imu_thermal_drift",
            "node": "ALL",
            "start_s": 0.0,
            "end_s": float(buf.state.duration_s),
            "params": {"delta_c_peak": round(delta_c_peak, 3), "max_tilt_drift_deg": round(max_drift, 5)},
        }
    )
    return {"delta_c_peak": delta_c_peak, "max_tilt_drift_deg": max_drift}


def apply_richer_piezo_model(
    buf: S.Buffers,
    seed: int,
    cfg: dict[str, Any],
    *,
    source_xy: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Add cyclic machinery hum, distance-attenuated ring-down transients, and ADS1115 rail clipping."""
    pcfg = cfg["richer_piezo"]
    hum_rms = float(pcfg["machinery_hum_rms"])
    hum_period = max(float(pcfg["machinery_period_s"]), 1.0)
    tau_s = max(float(pcfg["ringdown_tau_s"]), 0.2)
    ev_lo, ev_hi = [int(x) for x in pcfg["ringdown_events_range"]]
    pk_lo, pk_hi = [float(x) for x in pcfg["ringdown_peak_range"]]
    wave_speed = max(float(pcfg["wave_speed_m_s"]), 1.0)
    alpha = float(pcfg["attenuation_alpha"])
    adc_max = float(pcfg["adc_full_scale_v"])

    r = S.rng_for(seed, 313)
    src = source_xy if source_xy is not None else (float(r.uniform(-5.0, 25.0)), float(r.uniform(-5.0, 25.0)))
    all_w = np.arange(buf.W)

    # 1. Slow cyclic machinery hum modulated smoothly across time and attenuated by distance
    env_hum = 0.5 * (1.0 + np.sin(2.0 * math.pi * buf.t / hum_period))
    for k, nid in enumerate(NODES):
        nx, ny = ng.NODE_XY[nid]
        dist_m = float(math.hypot(nx - src[0], ny - src[1]))
        atten = 1.0 / ((1.0 + dist_m / 10.0) ** alpha)
        hum_k = hum_rms * atten * env_hum
        S.add_piezo_energy(buf, k, all_w, hum_k, 1.5 * hum_k)

    # 2. Damped ring-down impulses from localized point source with acoustic attenuation & propagation delay
    n_events = int(r.integers(ev_lo, ev_hi + 1)) if ev_hi >= ev_lo else 0
    for _ in range(n_events):
        t0 = float(r.uniform(0.10, 0.85) * buf.state.duration_s)
        pk0 = float(r.uniform(pk_lo, pk_hi))
        for k, nid in enumerate(NODES):
            nx, ny = ng.NODE_XY[nid]
            dist_m = float(math.hypot(nx - src[0], ny - src[1]))
            t_arr = t0 + dist_m / wave_speed
            atten = 1.0 / ((1.0 + dist_m / 8.0) ** alpha)
            mask = buf.t >= t_arr
            if not mask.any():
                continue
            w_idx = np.nonzero(mask)[0]
            decay = np.exp(-(buf.t[w_idx] - t_arr) / tau_s)
            active_decay = decay >= 0.05
            w_idx = w_idx[active_decay]
            if len(w_idx) == 0:
                continue
            pk_w = pk0 * atten * decay[active_decay]
            rms_w = 0.35 * pk_w
            S.add_piezo_energy(buf, k, w_idx, rms_w, pk_w)

    # 3. Hardware ADS1115 saturation rail clipping
    buf.pz_rms[:] = np.clip(buf.pz_rms, 0.0, adc_max)
    buf.pz_peak[:] = np.clip(buf.pz_peak, 0.0, adc_max)
    buf.pz_p2p[:] = np.clip(buf.pz_p2p, 0.0, 2.0 * adc_max)

    buf.confounders.append(
        {
            "type": "realism:richer_piezo",
            "node": "ALL",
            "start_s": 0.0,
            "end_s": float(buf.state.duration_s),
            "params": {"n_ringdown_events": n_events, "source_xy": [round(src[0], 2), round(src[1], 2)]},
        }
    )
    return {"n_ringdown_events": n_events, "source_xy": src}


def apply_b3_realism(buf: S.Buffers, seed: int, cfg: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    """Apply enabled B3 realism modules deterministically without changing baseline when disabled."""
    cfg = cfg or load_realism_config()
    if not bool(cfg.get("enabled", False)):
        return {"enabled": False}
    res_lidar = apply_lidar_beam_realism(buf, seed, cfg)
    res_imu = apply_imu_thermal_drift(buf, seed, cfg, **kwargs)
    res_piezo = apply_richer_piezo_model(buf, seed, cfg)
    return {"enabled": True, "lidar": res_lidar, "imu": res_imu, "piezo": res_piezo}


def check_correlated_multi_node_drift(feat_df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Distinguish correlated parallel multi-node drift from radially converging basins.

    Purely observable, invariant to corner node renaming and constant timestamp shifts.
    """
    cfg = cfg or load_realism_config()
    cc = cfg["correlated_drift_check"]
    min_tilt = float(cc["min_tilt_deg"])
    strict_cos_min = float(cc.get("strict_parallel_cos_min", 0.85))
    strict_max_spread = float(cc.get("strict_max_circular_spread", 0.12))
    par_cos_min = float(cc["parallel_cos_min"])
    max_spread = float(cc["max_circular_spread"])
    min_conv_res = float(cc["min_convergence_residual_m"])

    # Active nodes per window (fallback to packet missing_frac < 0.80)
    ms_mat = feat_df[[f"{n}_missing_frac" for n in NODES]].to_numpy(dtype=float)
    m_mat = feat_df[[f"{n}_mean" for n in NODES]].to_numpy(dtype=float)
    act = ms_mat < 0.80
    n_act = np.sum(act, axis=1)
    m_act = np.sort(np.where(act, m_mat, -np.inf), axis=1)[:, ::-1]
    t_max = np.where(n_act >= 1, np.maximum(m_act[:, 0], 0.0), 0.0)
    t_3rd = np.where(n_act >= 3, np.maximum(m_act[:, 2], 0.0), 0.0)

    pw_cos = feat_df["dir_pairwise_cos_mean"].to_numpy(dtype=float)
    spread = feat_df["dir_circular_spread"].to_numpy(dtype=float)
    conv_wcos = feat_df["dir_convergence_weighted_cos"].to_numpy(dtype=float)
    conv_res = feat_df["dir_convergence_residual_m"].to_numpy(dtype=float)
    net_miss = feat_df["comm_missing_frac_net"].to_numpy(dtype=float)

    rows = []
    for i in range(len(feat_df)):
        is_strict_parallel = (pw_cos[i] >= strict_cos_min) and (spread[i] <= strict_max_spread)
        is_residual_parallel = (pw_cos[i] >= par_cos_min) and (spread[i] <= max_spread) and (conv_res[i] >= min_conv_res)
        if n_act[i] < 3 or net_miss[i] >= 0.30:
            st = "UNRELIABLE"
        elif t_max[i] < min_tilt:
            st = "QUIET"
        elif (t_3rd[i] >= 0.5 * min_tilt) and (is_strict_parallel or is_residual_parallel):
            st = "PARALLEL_DRIFT_SUSPECTED"
        elif (t_3rd[i] >= 0.4 * min_tilt) and (conv_wcos[i] >= 0.65) and (conv_res[i] < min_conv_res):
            st = "CONVERGING_BASIN_LIKE"
        else:
            st = "MIXED_OR_SINGLE_NODE"

        rows.append(
            {
                "simulation_id": feat_df["simulation_id"].iloc[i] if "simulation_id" in feat_df.columns else "sim",
                "window_idx": int(feat_df["window_idx"].iloc[i]),
                "drift_check_status": st,
                "active_nodes": int(n_act[i]),
                "tilt_max_deg": round(float(t_max[i]), 4),
                "parallel_alignment_score": round(float(pw_cos[i]), 4),
                "circular_spread": round(float(spread[i]), 4),
                "convergence_residual_m": round(float(conv_res[i]), 4),
            }
        )
    return pd.DataFrame(rows)
