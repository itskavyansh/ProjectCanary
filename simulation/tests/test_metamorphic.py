"""Automated C6 Metamorphic Test Suite (SYNTHETIC / SIMULATION).

Protects C2 (physics_monitor), C4 (event_health), C8 (state_machine),
LoRa packet-layer reception (`packets`), window feature extraction (`features`),
and synthetic run generation (`dataset`) against invariance and safety regressions:

1. All 24 consistent node-ID permutations (C2 & C4 exact invariance).
2. End-to-end 90/180/270 deg D4 square rotations through raw telemetry ->
   `features.extract_window_features` -> C2 & C4.
3. Node-ID permutation / ordering invariance in C8 `StateMachine`.
4. Constant positive timestamp shifts across C2, C4, C8, `GatewayReceiver`, and
   rebased `features.extract_window_features`.
5. Identical-seed reproducibility across `dataset.generate_one_run` (C0 & C2
   packets), C2, C4, and C8 (plus non-identity across distinct seeds).
6. Packet-loss safety invariant: packet loss / dropouts alone cannot create
   coherent radial convergence, false physical hazards, or false `WATCH`/`ALERT`.
7. Arbitrary rigid 2-D world rotations (`+37`, `+143`, `-65` deg) in C2.
8. Zero leakage: corrupting `diag_*`, labels, and truth fields cannot change
   C2 or C4 outputs.
"""
from __future__ import annotations

import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    confounders as cf,
    dataset as ds,
    engine,
    event_health as eh,
    features as F,
    node_geometry as ng,
    packets as P,
    physics_monitor as pm,
    sensors as S,
    state_machine as sm,
)

C2_CFG = pm.load_physics_monitor_config(ROOT / "configs" / "physics_monitor_default.yaml")
C4_CFG = eh.load_event_health_config(ROOT / "configs" / "event_health_default.yaml")
C8_CFG = sm.load_config(ROOT / "configs" / "state_machine_default.yaml")
NODES = tuple(ng.NODE_IDS)

FEATURE_NODE_SUFFIXES = (
    "mean",
    "std",
    "slope",
    "tilt_angle_rad",
    "piezo_peak_max",
    "piezo_rms_mean",
    "piezo_p2p_max",
    "piezo_impulse_count",
    "lidar_range_change_m",
    "lidar_residual_m",
    "lidar_staleness_s",
    "missing_frac",
    "long_slope_deg_s",
)


# ---------------------------------------------------------------------------
# Compact Fixtures & Builders (self-contained, no gitignored outputs needed)
# ---------------------------------------------------------------------------
def _converging_dips(
    node_xy: dict[str, tuple[float, float]],
    centre: tuple[float, float],
    mags: dict[str, float],
) -> dict[str, tuple[float, float]]:
    out = {}
    for nid, (nx, ny) in node_xy.items():
        dx, dy = centre[0] - nx, centre[1] - ny
        dist = float(np.hypot(dx, dy))
        out[nid] = (mags[nid] * dx / dist, mags[nid] * dy / dist)
    return out


def _make_clean_telemetry(
    node_xy: dict[str, tuple[float, float]],
    dip_world_by_node: dict[str, tuple[float, float]],
    *,
    mountings: dict[str, dict] | None = None,
    duration_s: float = 60.0,
    dt_s: float = 1.0,
    t_offset_s: float = 0.0,
    event_start_s: float = 35.0,
    drop_nodes: set[str] | None = None,
    random_drop_prob: float = 0.0,
    drop_seed: int = 20261201,
    imu_noise_sd_deg: float = 0.0,
) -> pd.DataFrame:
    node_ids = sorted(node_xy.keys())
    drop_nodes = drop_nodes or set()
    rng = np.random.default_rng(drop_seed)
    rows = []
    times = np.arange(0.0, duration_s, dt_s) + t_offset_s
    step_5s = max(1, int(round(5.0 / dt_s)))
    for idx_t, t in enumerate(times):
        t_rel = t - t_offset_s
        in_event = t_rel >= event_start_s
        dwell_slot = idx_t // step_5s
        is_dwell_tick = (idx_t % step_5s) == 0
        for k, nid in enumerate(node_ids):
            psi = 0.0
            if mountings and nid in mountings:
                psi = float(np.deg2rad(mountings[nid].get("yaw_deg", 0.0)))
            wx, wy = dip_world_by_node[nid] if in_event else (0.0, 0.0)
            c_p, s_p = np.cos(psi), np.sin(psi)
            vy = c_p * wx + s_p * wy
            vx = s_p * wx - c_p * wy
            if imu_noise_sd_deg > 0.0:
                vx += float(rng.normal(0.0, imu_noise_sd_deg))
                vy += float(rng.normal(0.0, imu_noise_sd_deg))

            dropped = (nid in drop_nodes and in_event) or (
                random_drop_prob > 0.0 and rng.random() < random_drop_prob
            )
            lidar_new = 1 if (is_dwell_tick and (dwell_slot % len(node_ids) == k)) else 0
            lidar_chg = 0.0 if lidar_new else np.nan
            if dropped and idx_t >= len(node_ids):
                lidar_new = 0
                lidar_chg = np.nan

            rows.append(
                {
                    "simulation_id": "meta_synth_run",
                    "time_s": float(t),
                    "node_id": nid,
                    "packet_received": 0 if dropped else 1,
                    "arrival_time_s": np.nan if dropped else float(t + 0.30),
                    "tilt_x_deg": np.nan if dropped else float(vx),
                    "tilt_y_deg": np.nan if dropped else float(vy),
                    "piezo_peak": np.nan if dropped else 0.01,
                    "piezo_rms": np.nan if dropped else 0.007,
                    "piezo_peak_to_peak": np.nan if dropped else 0.015,
                    "hub_link_up": 1,
                    "lidar_new": lidar_new,
                    "lidar_range_change_m": lidar_chg,
                }
            )
    return pd.DataFrame(rows)


def _permute_features_df(df: pd.DataFrame, perm: tuple[str, str, str, str]) -> pd.DataFrame:
    out = df.copy()
    for new_n, old_n in zip(NODES, perm):
        for suf in FEATURE_NODE_SUFFIXES:
            src_col = f"{old_n}_{suf}"
            if src_col in df.columns:
                out[f"{new_n}_{suf}"] = df[src_col]
    return out


def _rotate_xy_about_centre(
    xy: tuple[float, float], angle_deg: float, centre: tuple[float, float] = (10.0, 10.0)
) -> tuple[float, float]:
    th = np.deg2rad(angle_deg)
    dx, dy = xy[0] - centre[0], xy[1] - centre[1]
    return (
        float(centre[0] + np.cos(th) * dx - np.sin(th) * dy),
        float(centre[1] + np.sin(th) * dx + np.cos(th) * dy),
    )


def _rotate_vec(vec: tuple[float, float], angle_deg: float) -> tuple[float, float]:
    th = np.deg2rad(angle_deg)
    return (
        float(np.cos(th) * vec[0] - np.sin(th) * vec[1]),
        float(np.sin(th) * vec[0] + np.cos(th) * vec[1]),
    )


def _make_feature_row(
    *,
    split: str = "train",
    run_class: str = "normal",
    label: str = "normal",
    label_set: str = "",
    means: tuple[float, float, float, float] = (0.20, 0.18, 0.17, 0.15),
    stds: tuple[float, float, float, float] = (0.14, 0.14, 0.13, 0.14),
    slopes: tuple[float, float, float, float] = (0.01, -0.01, 0.01, 0.00),
    lslopes: tuple[float, float, float, float] = (0.001, 0.001, 0.001, 0.001),
    piezo_rms: tuple[float, float, float, float] = (0.01, 0.01, 0.01, 0.01),
    piezo_peak: tuple[float, float, float, float] = (0.02, 0.02, 0.02, 0.02),
    piezo_imp: tuple[int, int, int, int] = (0, 0, 0, 0),
    lidar_range: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    lidar_res: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    lidar_stale: tuple[float, float, float, float] = (5.0, 10.0, 15.0, 20.0),
    miss_fracs: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    comm_burst: int = 0,
    comm_lat_mean: float = 0.05,
    comm_lat_max: float = 0.08,
    conv_wcos: float = 0.10,
    conv_res: float = 12.0,
    coh: float = 0.05,
) -> dict:
    row = {
        "simulation_id": f"sim_meta_{split}_{run_class}",
        "split": split,
        "run_class": run_class,
        "window_idx": 0,
        "t_start": 0.0,
        "t_end": 5.0,
        "t_mid": 2.5,
        "label": label,
        "label_set": label_set,
        "t_rel_event_start_s": 0.0,
        "coherence": coh,
        "dir_pairwise_cos_mean": 0.0,
        "dir_pairwise_cos_min": -0.2,
        "dir_circular_spread": 0.6,
        "dir_win_convergence_align_cos": conv_wcos,
        "dir_win_convergence_weighted_cos": conv_wcos,
        "dir_win_convergence_residual_m": conv_res,
        "dir_convergence_align_cos": conv_wcos,
        "dir_convergence_weighted_cos": conv_wcos,
        "dir_convergence_residual_m": conv_res,
        "coherence_signed_tx": coh,
        "coherence_signed_ty": coh,
        "coherence_signed_mean": coh,
        "coherence_trailing_wx": coh,
        "coherence_trailing_wy": coh,
        "coherence_trailing_signed_mean": coh,
        "coherence_trailing_mag": coh,
        "piezo_impulse_total": int(sum(piezo_imp)),
        "piezo_nodes_with_impulse": int(sum(1 for x in piezo_imp if x > 0)),
        "piezo_rms_network_mean": float(np.mean(piezo_rms)),
        "hub_common_mode_m": float(np.mean(lidar_range)),
        "hub_residual_abs_max_m": float(np.max(np.abs(lidar_res))),
        "hub_staleness_max_s": float(np.max(lidar_stale)),
        "comm_missing_frac_net": float(np.mean(miss_fracs)),
        "comm_max_burst_len": int(comm_burst),
        "comm_nodes_unavailable": int(sum(1 for m in miss_fracs if m >= 1.0 - 1e-9)),
        "comm_latency_mean_s": float(comm_lat_mean),
        "comm_latency_max_s": float(comm_lat_max),
        "long_slope_max_deg_s": float(np.max(np.abs(lslopes))),
    }
    for k, n in enumerate(NODES):
        row[f"{n}_mean"] = float(means[k])
        row[f"{n}_std"] = float(stds[k])
        row[f"{n}_slope"] = float(slopes[k])
        row[f"{n}_tilt_angle_rad"] = float(0.1 * (k + 1))
        row[f"{n}_piezo_peak_max"] = float(piezo_peak[k])
        row[f"{n}_piezo_rms_mean"] = float(piezo_rms[k])
        row[f"{n}_piezo_p2p_max"] = float(piezo_peak[k] * 1.6)
        row[f"{n}_piezo_impulse_count"] = int(piezo_imp[k])
        row[f"{n}_lidar_range_change_m"] = float(lidar_range[k])
        row[f"{n}_lidar_residual_m"] = float(lidar_res[k])
        row[f"{n}_lidar_staleness_s"] = float(lidar_stale[k])
        row[f"{n}_missing_frac"] = float(miss_fracs[k])
        row[f"{n}_long_slope_deg_s"] = float(lslopes[k])
        row[f"diag_{n}_angle_to_true_centre_deg"] = 45.0
    row["diag_mean_angle_to_true_centre_deg"] = 45.0
    return row


def _build_split(split: str, seed: int, n_per_class: int = 18) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    def _jit(t, sd):
        return tuple(float(v + rng.normal(0.0, sd)) for v in t)

    for i in range(n_per_class):
        norm_sd = float(rng.uniform(0.035, 0.15))
        stale_t = tuple(float(rng.uniform(0.5, 20.0)) for _ in range(4))
        rows.append(
            _make_feature_row(
                split=split,
                run_class="normal",
                label="normal",
                means=tuple(np.abs(_jit((0.20, 0.18, 0.17, 0.15), 0.03))),
                stds=tuple(np.abs(_jit((norm_sd, norm_sd, norm_sd, norm_sd), 0.01))),
                lidar_stale=stale_t,
                conv_wcos=float(rng.uniform(-0.2, 0.96)),
                conv_res=float(rng.uniform(1.0, 14.0)),
            )
        )
        rows.append(
            _make_feature_row(
                split=split,
                run_class="gradual",
                label="gradual",
                means=tuple(np.abs(_jit((0.75, 0.62, 0.50, 0.42), 0.04))),
                lslopes=_jit((0.032, 0.025, 0.020, 0.015), 0.003),
                conv_wcos=0.92,
                conv_res=1.5,
                coh=0.65,
            )
        )
        rows.append(
            _make_feature_row(
                split=split,
                run_class="rapid",
                label="rapid",
                means=tuple(np.abs(_jit((1.10, 0.85, 0.60, 0.48), 0.05))),
                stds=tuple(np.abs(_jit((0.22, 0.18, 0.16, 0.15), 0.015))),
                slopes=_jit((0.28, 0.22, 0.15, 0.12), 0.02),
                lslopes=_jit((0.06, 0.05, 0.04, 0.03), 0.005),
                conv_wcos=0.90,
                conv_res=2.0,
                coh=0.70,
            )
        )
        rows.append(
            _make_feature_row(
                split=split,
                run_class="abnormal_vibration",
                label="abnormal_vibration",
                means=tuple(np.abs(_jit((0.28, 0.25, 0.23, 0.20), 0.03))),
                piezo_rms=(0.14, 0.13, 0.12, 0.03),
                piezo_peak=(0.25, 0.22, 0.20, 0.05),
                piezo_imp=(4, 3, 3, 0),
            )
        )
        if i % 2 == 0:
            rows.append(_make_feature_row(split=split, run_class="sensor_fault", label="sensor_fault", lidar_range=(0.30, 0.30, 0.30, 0.30)))
        else:
            rows.append(_make_feature_row(split=split, run_class="sensor_fault", label="sensor_fault", stds=(0.0, 0.14, 0.14, 0.14)))
        if i % 3 == 0:
            rows.append(
                _make_feature_row(
                    split=split,
                    run_class="comm_fault",
                    label="comm_fault",
                    means=(0.0, 0.0, 0.0, 0.0),
                    stds=(0.0, 0.0, 0.0, 0.0),
                    miss_fracs=(1.0, 1.0, 1.0, 1.0),
                    comm_burst=20,
                    comm_lat_mean=5.0,
                    comm_lat_max=5.0,
                )
            )
        else:
            rows.append(
                _make_feature_row(
                    split=split,
                    run_class="comm_fault",
                    label="comm_fault",
                    means=(0.0, 0.19, 0.18, 0.17),
                    stds=(0.0, 0.14, 0.14, 0.14),
                    miss_fracs=(1.0, 0.05, 0.05, 0.05),
                    comm_burst=20,
                    comm_lat_mean=1.2,
                    comm_lat_max=5.0,
                )
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def c4_models_and_cfg():
    cfg = {
        **C4_CFG,
        "models": {
            **C4_CFG["models"],
            "rf_n_estimators": 20,
            "rf_max_depth_grid": [10],
            "rf_min_samples_leaf_grid": [1],
            "lr_c_grid": [1.0],
            "health_threshold_grid": [0.50, 0.60],
        },
    }
    tr = _build_split("train", seed=101, n_per_class=18)
    va = _build_split("val", seed=202, n_per_class=10)
    models = {
        "c4_rule": eh.fit_decoupled_rule(tr, va, cfg),
        "c4_lr": eh.fit_decoupled_lr(tr, va, cfg),
        "c4_rf_vA": eh.fit_decoupled_rf(tr, va, cfg, augment_missingness=False),
        "c4_rf_vB": eh.fit_decoupled_rf(tr, va, cfg, augment_missingness=True),
    }
    return cfg, tr, va, models


@pytest.fixture(scope="module")
def sim_configs():
    return {
        "scen": engine.load_config(ROOT / "configs" / "scenario_default.yaml"),
        "sens": S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml"),
        "conf": cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml"),
        "ds": ds.load_dataset_config(ROOT / "configs" / "dataset_default.yaml"),
        "profile": S.load_noise_profile(ROOT / "configs" / "noise_profile.json"),
        "pkt": P.load_packet_config(ROOT / "configs" / "packets_default.yaml"),
    }


# ---------------------------------------------------------------------------
# 1. Exhaustive 24-Permutation Node-ID Renaming (C2 & C4)
# ---------------------------------------------------------------------------
def test_node_renaming_all_24_permutations_c2_and_c4(c4_models_and_cfg, sim_configs):
    # Part A: C2 telemetry monitor across ALL 24 node-ID permutations
    mags = {"NODE_01": 0.45, "NODE_02": 0.85, "NODE_03": 0.55, "NODE_04": 0.35}
    dips = _converging_dips(ng.NODE_XY, (23.0, -3.0), mags)
    mounts = {nid: {"yaw_deg": 27.0 * i} for i, nid in enumerate(NODES)}
    tele_base = _make_clean_telemetry(ng.NODE_XY, dips, mountings=mounts)
    res_base = pm.evaluate_telemetry_physics(tele_base, C2_CFG, node_xy=ng.NODE_XY, mountings=mounts)

    for perm in itertools.permutations(NODES):
        # old node NODES[k] becomes perm[k]
        old_to_new = dict(zip(NODES, perm))
        tele_ren = tele_base.copy()
        tele_ren["node_id"] = tele_ren["node_id"].map(old_to_new)
        xy_ren = {old_to_new[k]: v for k, v in ng.NODE_XY.items()}
        mnt_ren = {old_to_new[k]: v for k, v in mounts.items()}
        res_ren = pm.evaluate_telemetry_physics(tele_ren, C2_CFG, node_xy=xy_ren, mountings=mnt_ren)

        assert list(res_ren["status"]) == list(res_base["status"])
        assert list(res_ren["reference_status"]) == list(res_base["reference_status"])
        assert list(res_ren["unreliable_reasons"]) == list(res_base["unreliable_reasons"])
        assert np.allclose(res_ren["consistency_score"].fillna(-1.0), res_base["consistency_score"].fillna(-1.0), atol=1e-12)
        assert np.allclose(res_ren["convergence_weighted_cos"], res_base["convergence_weighted_cos"], atol=1e-12)
        assert np.allclose(res_ren["convergence_residual_m"], res_base["convergence_residual_m"], atol=1e-12)

    # Part B: C4 all 4 models across ALL 24 permutations on a generated gradual run
    _, _, _, models = c4_models_and_cfg
    spec = {
        "simulation_id": "sim_c6_perm_gradual",
        "seed": 20261177,
        "split": "test",
        "run_class": "gradual",
        "broad_basin_subset": False,
        "shifted_noise": False,
    }
    _, _, fdf = ds.generate_one_run(
        spec, sim_configs["scen"], sim_configs["sens"], sim_configs["conf"], sim_configs["ds"], sim_configs["profile"]
    )
    baselines = {mname: mdl.predict(fdf) for mname, mdl in models.items()}

    for perm in itertools.permutations(NODES):
        fdf_perm = _permute_features_df(fdf, perm)
        for mname, mdl in models.items():
            pd.testing.assert_frame_equal(mdl.predict(fdf_perm), baselines[mname])


# ---------------------------------------------------------------------------
# 2. End-to-End D4 Square Rotations Through features.py -> C2 & C4
# ---------------------------------------------------------------------------
def test_end_to_end_d4_square_rotations_preserve_features_c2_and_c4(c4_models_and_cfg):
    _, _, _, models = c4_models_and_cfg
    mags = {"NODE_01": 0.42, "NODE_02": 0.80, "NODE_03": 0.56, "NODE_04": 0.36}
    centre_base = (24.0, -4.0)
    dips_base = _converging_dips(ng.NODE_XY, centre_base, mags)
    mounts_base = {nid: {"yaw_deg": 19.0 * (i + 1)} for i, nid in enumerate(NODES)}
    tele_base = _make_clean_telemetry(ng.NODE_XY, dips_base, mountings=mounts_base)
    fdf_base = F.extract_window_features(tele_base, basin_centre_xy=centre_base, mountings=mounts_base)
    fdf_base["simulation_id"] = "d4_test"
    c2_base = pm.evaluate_features_physics(fdf_base, C2_CFG)
    c4_rf_base = models["c4_rf_vA"].predict(fdf_base)
    c4_rule_base = models["c4_rule"].predict(fdf_base)

    # Cyclic node maps corresponding to 90, 180, 270 deg CCW rotations of the square about (10, 10)
    # NODE_01(0,0) -> NODE_02(20,0) -> NODE_03(20,20) -> NODE_04(0,20)
    cyc_order = ("NODE_01", "NODE_02", "NODE_03", "NODE_04")
    for step_k, deg in ((1, 90.0), (2, 180.0), (3, 270.0)):
        old_to_new = {cyc_order[i]: cyc_order[(i + step_k) % 4] for i in range(4)}
        rows_rot = []
        for r in tele_base.to_dict("records"):
            nid_new = old_to_new[r["node_id"]]
            rows_rot.append({**r, "node_id": nid_new})
        tele_rot = pd.DataFrame(rows_rot).sort_values(["time_s", "node_id"]).reset_index(drop=True)
        mounts_rot = {old_to_new[k]: {"yaw_deg": v["yaw_deg"] + deg} for k, v in mounts_base.items()}
        centre_rot = _rotate_xy_about_centre(centre_base, deg)

        fdf_rot = F.extract_window_features(tele_rot, basin_centre_xy=centre_rot, mountings=mounts_rot)
        fdf_rot["simulation_id"] = "d4_test"
        for col in (
            "dir_convergence_weighted_cos",
            "dir_convergence_residual_m",
            "dir_pairwise_cos_mean",
            "dir_circular_spread",
            "coherence",
        ):
            assert np.allclose(fdf_rot[col], fdf_base[col], atol=1e-9), f"Mismatch in {col} at {deg} deg"

        c2_rot = pm.evaluate_features_physics(fdf_rot, C2_CFG)
        assert list(c2_rot["status"]) == list(c2_base["status"])
        assert np.allclose(c2_rot["consistency_score"].fillna(-1.0), c2_base["consistency_score"].fillna(-1.0), atol=1e-9)

        # C4 event features match up to floating rounding of rotated directions; discrete labels stay identical
        x_ev_base = eh.build_event_features(fdf_base)
        x_ev_rot = eh.build_event_features(fdf_rot)
        assert np.allclose(x_ev_rot.to_numpy(dtype=float), x_ev_base.to_numpy(dtype=float), atol=1e-9)
        assert list(models["c4_rf_vA"].predict(fdf_rot)["event_class"]) == list(c4_rf_base["event_class"])
        assert list(models["c4_rule"].predict(fdf_rot)["event_class"]) == list(c4_rule_base["event_class"])


# ---------------------------------------------------------------------------
# 3. C8 StateMachine Node-Renaming & Ordering Invariance
# ---------------------------------------------------------------------------
def test_node_renaming_invariance_c8_state_machine():
    def _run_trace(perm: tuple[str, str, str, str], reverse_order: bool) -> list[tuple]:
        machine = sm.StateMachine(C8_CFG)
        # Step sequence exercising NORMAL -> WATCH -> ALERT, stale_hold, and clean_recovery
        steps_spec = [
            (0.0, "normal", 0.10, "normal", (1.0, 1.0, 1.0, 1.0), 0.0, 0, 0.1),
            (2.5, "gradual", 0.72, "normal", (1.0, 1.0, 0.9, 1.0), 0.02, 0, 0.1),
            (5.0, "gradual", 0.76, "gradual", (1.0, 1.0, 0.9, 1.0), 0.02, 0, 0.1),
            (7.5, "rapid", 0.90, "rapid", (1.0, 1.0, 0.9, 1.0), 0.02, 0, 0.1),
            (10.0, "rapid", 0.92, "rapid", (1.0, 1.0, 0.9, 1.0), 0.02, 0, 0.1),
            (12.5, "rapid", 0.94, "rapid", (1.0, 1.0, 0.9, 1.0), 0.02, 0, 0.1),
            # Short blackout hold
            (15.0, "normal", 0.0, "normal", (0.0, 0.0, 0.0, 0.0), 1.0, 0, 3.0),
            # Clean recovery after dwell
            (40.0, "normal", 0.05, "normal", (1.0, 1.0, 1.0, 1.0), 0.0, 0, 0.1),
            (42.5, "normal", 0.05, "normal", (1.0, 1.0, 1.0, 1.0), 0.0, 0, 0.1),
            (45.0, "normal", 0.05, "normal", (1.0, 1.0, 1.0, 1.0), 0.0, 0, 0.1),
            (47.5, "normal", 0.05, "normal", (1.0, 1.0, 1.0, 1.0), 0.0, 0, 0.1),
        ]
        trace_out = []
        for t_s, pcls, score, alarm, avails, miss, late, stale_s in steps_spec:
            node_obs = [sm.NodeObservation(node_id=perm[k], availability=avails[k]) for k in range(4)]
            if reverse_order:
                node_obs = list(reversed(node_obs))
            dec = machine.step(
                sm.Observation(
                    time_s=t_s,
                    predicted_class=pcls,
                    model_score=score,
                    alarm_state=alarm,
                    unknown_anomaly=False,
                    nodes=tuple(node_obs),
                    missing_fraction=miss,
                    late_drops=late,
                    staleness_s=stale_s,
                )
            )
            trace_out.append((dec.state, dec.flags, dec.stale, dec.held_hazard, dec.last_hazard, dec.reason, len(dec.eligible_sources)))
        return trace_out

    base = _run_trace(NODES, reverse_order=False)
    for perm in (
        ("NODE_04", "NODE_03", "NODE_02", "NODE_01"),
        ("NODE_02", "NODE_04", "NODE_01", "NODE_03"),
    ):
        assert _run_trace(perm, reverse_order=True) == base


# ---------------------------------------------------------------------------
# 4. Constant Positive Timestamp Shifts (C2, C4, C8, GatewayReceiver, features.py)
# ---------------------------------------------------------------------------
def test_constant_timestamp_shifts_preserve_c2_c4_c8_packets_and_rebased_features(c4_models_and_cfg):
    _, _, _, models = c4_models_and_cfg
    mags = {"NODE_01": 0.45, "NODE_02": 0.85, "NODE_03": 0.55, "NODE_04": 0.35}
    dips = _converging_dips(ng.NODE_XY, (22.0, 12.0), mags)
    mounts = {nid: {"yaw_deg": 20.0 * i} for i, nid in enumerate(NODES)}

    # A. C2 telemetry physics invariance under +1800 s and +86400 s shifts
    tele_0 = _make_clean_telemetry(ng.NODE_XY, dips, mountings=mounts, t_offset_s=0.0)
    res_0 = pm.evaluate_telemetry_physics(tele_0, C2_CFG, mountings=mounts)
    for shift_s in (1800.0, 86400.0):
        tele_s = _make_clean_telemetry(ng.NODE_XY, dips, mountings=mounts, t_offset_s=shift_s)
        res_s = pm.evaluate_telemetry_physics(tele_s, C2_CFG, mountings=mounts)
        assert list(res_s["status"]) == list(res_0["status"])
        assert list(res_s["reference_status"]) == list(res_0["reference_status"])
        assert list(res_s["unreliable_reasons"]) == list(res_0["unreliable_reasons"])
        assert np.allclose(res_s["consistency_score"].fillna(-1.0), res_0["consistency_score"].fillna(-1.0), atol=1e-12)
        assert np.allclose(res_s["convergence_residual_m"], res_0["convergence_residual_m"], atol=1e-12)

    # B. features.extract_window_features rebase contract: t -> t + 7200 then rebase (t - t.min())
    fdf_0 = F.extract_window_features(tele_0, mountings=mounts)
    tele_rebased = tele_0.copy()
    tele_rebased["time_s"] = tele_rebased["time_s"] + 7200.0
    tele_rebased["arrival_time_s"] = tele_rebased["arrival_time_s"] + 7200.0
    tele_rebased["time_s"] = tele_rebased["time_s"] - tele_rebased["time_s"].min()
    tele_rebased["arrival_time_s"] = tele_rebased["arrival_time_s"] - 7200.0
    fdf_rebased = F.extract_window_features(tele_rebased, mountings=mounts)
    pd.testing.assert_frame_equal(fdf_rebased, fdf_0)

    # C. C4 invariance under window timestamp shift (+86400 s)
    fdf_shift = fdf_0.copy()
    for col in ("t_start", "t_end", "t_mid"):
        fdf_shift[col] = fdf_shift[col] + 86400.0
    for mdl in models.values():
        pd.testing.assert_frame_equal(mdl.predict(fdf_shift), mdl.predict(fdf_0))

    # D. C8 StateMachine invariance under +7200 s / +86400 s shift
    def _run_c8_offset(offset_s: float) -> list[tuple]:
        machine = sm.StateMachine(C8_CFG)
        obs_list = [
            (0.0, "normal", 0.1, "normal", 0.0, 0, 0.1),
            (2.5, "gradual", 0.72, "normal", 0.0, 0, 0.1),
            (5.0, "gradual", 0.75, "gradual", 0.0, 0, 0.1),
            (7.5, "rapid", 0.88, "rapid", 0.0, 0, 0.1),
            (10.0, "rapid", 0.90, "rapid", 0.0, 0, 0.1),
            (12.5, "rapid", 0.91, "rapid", 0.0, 0, 0.1),
        ]
        out = []
        nodes = tuple(sm.NodeObservation(n, 1.0) for n in NODES)
        for dt_s, pcls, sc, al, ms, ld, st in obs_list:
            dec = machine.step(sm.Observation(dt_s + offset_s, pcls, sc, al, False, nodes, ms, ld, st))
            out.append((dec.state, dec.flags, dec.stale, dec.held_hazard, dec.last_hazard, dec.reason, dec.eligible_sources))
        return out

    assert _run_c8_offset(7200.0) == _run_c8_offset(0.0)
    assert _run_c8_offset(86400.0) == _run_c8_offset(0.0)

    # E. GatewayReceiver node-clock offset invariance (+86400 s node clock shift + epoch rebase)
    def _mk_pkt(seq: int, node_t_s: float, tilt_deg: float) -> bytes:
        return P.CornerPacket.from_engineering(
            node_name="NODE_01",
            seq_num=seq,
            node_time_s=node_t_s,
            tilt_x_deg=tilt_deg,
            tilt_y_deg=0.0,
            piezo_rms_v=0.01,
            piezo_peak_v=0.02,
            piezo_event_count=1,
            health_flags=P.FLAG_SELF_TEST_OK,
        ).pack()

    def _run_gw(node_clock_offset_s: float, gw_epoch_s: float):
        stream = [
            (gw_epoch_s + 0.30, _mk_pkt(65534, node_clock_offset_s + 0.0, 0.15)),
            (gw_epoch_s + 2.30, _mk_pkt(0, node_clock_offset_s + 2.0, 0.35)),
            (gw_epoch_s + 2.60, _mk_pkt(65535, node_clock_offset_s + 1.0, 0.25)),
            (gw_epoch_s + 2.80, _mk_pkt(0, node_clock_offset_s + 2.0, 0.35)),  # dup
            (gw_epoch_s + 4.30, _mk_pkt(2, node_clock_offset_s + 4.0, 0.55)),
            (gw_epoch_s + 7.60, _mk_pkt(3, node_clock_offset_s + 5.0, 0.65)),  # late drop (>5+2.2)
        ]
        rebased = [(rx - gw_epoch_s, raw) for rx, raw in stream]
        gw = P.GatewayReceiver(mode="robust", period_s=1.0, reorder_timeout_s=2.2, ref_min_latency_s=0.30, epoch_offset_s=gw_epoch_s)
        return gw.process_corner_stream(rebased)

    acc_a, diag_a = _run_gw(100.0, 3600.0)
    acc_b, diag_b = _run_gw(86500.0, 86400.0)
    assert [f.seq_num for f in acc_a] == [f.seq_num for f in acc_b] == [65534, 65535, 0, 2]
    assert [f.slot_idx for f in acc_a] == [f.slot_idx for f in acc_b]
    assert np.allclose([f.tilt_x_deg for f in acc_a], [f.tilt_x_deg for f in acc_b], atol=1e-9)
    assert diag_a["late_dropped"] == diag_b["late_dropped"] == 1
    assert diag_a["duplicates_seen"] == diag_b["duplicates_seen"] == 1


# ---------------------------------------------------------------------------
# 5. Identical-Seed Reproducibility Across Pipeline, Packets, C2, C4, C8
# ---------------------------------------------------------------------------
def test_identical_seed_reproducibility_across_pipeline_packets_c2_c4_c8(sim_configs):
    c2_pkt = P.resolve_condition_config(sim_configs["pkt"], "C2", "robust")
    spec_a = {
        "simulation_id": "sim_c6_seed_1",
        "seed": 20261255,
        "split": "test",
        "run_class": "rapid",
        "broad_basin_subset": False,
        "shifted_noise": False,
    }
    spec_diff = {**spec_a, "simulation_id": "sim_c6_seed_2", "seed": 20261256}

    for pcfg in (None, c2_pkt):
        _, lbl1, fdf1 = ds.generate_one_run(
            spec_a, sim_configs["scen"], sim_configs["sens"], sim_configs["conf"], sim_configs["ds"], sim_configs["profile"], packet_cfg=pcfg
        )
        _, lbl2, fdf2 = ds.generate_one_run(
            spec_a, sim_configs["scen"], sim_configs["sens"], sim_configs["conf"], sim_configs["ds"], sim_configs["profile"], packet_cfg=pcfg
        )
        _, _, fdf_diff = ds.generate_one_run(
            spec_diff, sim_configs["scen"], sim_configs["sens"], sim_configs["conf"], sim_configs["ds"], sim_configs["profile"], packet_cfg=pcfg
        )
        pd.testing.assert_frame_equal(lbl1, lbl2)
        pd.testing.assert_frame_equal(fdf1, fdf2)
        assert not fdf1[F.feature_columns(fdf1)].equals(fdf_diff[F.feature_columns(fdf_diff)])

        # C2 bit-identical on repeated features
        pd.testing.assert_frame_equal(pm.evaluate_features_physics(fdf1, C2_CFG), pm.evaluate_features_physics(fdf2, C2_CFG))

    # C4 identical-seed determinism across two independent fits
    cfg_small = {
        **C4_CFG,
        "models": {**C4_CFG["models"], "rf_n_estimators": 20, "rf_max_depth_grid": [8], "rf_min_samples_leaf_grid": [1], "lr_c_grid": [1.0]},
    }
    tr = _build_split("train", seed=301, n_per_class=14)
    va = _build_split("val", seed=401, n_per_class=8)
    m_v1 = eh.fit_decoupled_rf(tr, va, cfg_small, augment_missingness=True)
    m_v2 = eh.fit_decoupled_rf(tr, va, cfg_small, augment_missingness=True)
    pd.testing.assert_frame_equal(m_v1.predict(va), m_v2.predict(va))


# ---------------------------------------------------------------------------
# 6. Packet Loss Alone Cannot Create Coherent Tilt or Physical Hazards
# ---------------------------------------------------------------------------
def test_packet_loss_alone_cannot_create_coherent_tilt_or_hazards(c4_models_and_cfg, sim_configs):
    _, _, _, models = c4_models_and_cfg

    # Part A: Metamorphic safety on calm baseline: adding 1/2/3/4-node drops or random loss cannot create hazards/faults
    zeros = {n: (0.0, 0.0) for n in NODES}
    tele_clean = _make_clean_telemetry(ng.NODE_XY, zeros, dt_s=0.1, imu_noise_sd_deg=0.11, drop_seed=20261201)
    fdf_clean = F.extract_window_features(tele_clean)
    late_mask = fdf_clean["t_start"] >= 40.0
    clean_preds = {mname: mdl.predict(fdf_clean)[late_mask] for mname, mdl in models.items()}
    for mname in ("c4_rule", "c4_rf_vA", "c4_rf_vB"):
        cp = clean_preds[mname]
        assert (cp["event_class"] == "normal").all(), f"Clean baseline not normal for {mname}"
        assert (cp["sensor_health"] == eh.SensorHealthStatus.OK).all(), f"Clean baseline not OK for {mname}"

    rng_loss = np.random.default_rng(20261209)
    loss_masks = {}
    t_arr = tele_clean["time_s"].to_numpy()
    n_arr = tele_clean["node_id"].to_numpy()
    for cname, drops in (
        ("drop_1", {"NODE_04"}),
        ("drop_2", {"NODE_03", "NODE_04"}),
        ("drop_3", {"NODE_02", "NODE_03", "NODE_04"}),
        ("blackout_4", set(NODES)),
    ):
        loss_masks[cname] = (t_arr >= 35.0) & np.isin(n_arr, list(drops))
    loss_masks["rand_50pct"] = (t_arr >= 35.0) & (rng_loss.random(len(tele_clean)) < 0.50)
    loss_masks["rand_80pct"] = (t_arr >= 35.0) & (rng_loss.random(len(tele_clean)) < 0.80)

    for cname, dmask in loss_masks.items():
        tele_loss = tele_clean.copy()
        tele_loss.loc[dmask, "packet_received"] = 0
        for col in ("arrival_time_s", "tilt_x_deg", "tilt_y_deg", "piezo_peak", "piezo_rms", "piezo_peak_to_peak"):
            tele_loss.loc[dmask, col] = np.nan
        if cname == "blackout_4":
            tele_loss.loc[dmask, "hub_link_up"] = 0
            tele_loss.loc[dmask, "lidar_new"] = 0
            tele_loss.loc[dmask, "lidar_range_change_m"] = np.nan

        c2_out = pm.evaluate_telemetry_physics(tele_loss, C2_CFG)
        late = c2_out[c2_out["t_start"] >= 40.0]
        assert not (c2_out["status"] == pm.ConsistencyStatus.CONSISTENT).any(), f"False CONSISTENT in {cname}"
        if cname in ("drop_2", "drop_3", "blackout_4"):
            assert (late["status"] == pm.ConsistencyStatus.UNRELIABLE).all(), f"Expected UNRELIABLE in {cname}"

        fdf_loss = F.extract_window_features(tele_loss)
        for mname, mdl in models.items():
            pred_late = mdl.predict(fdf_loss)[late_mask]
            base_late = clean_preds[mname]
            was_normal = (base_late["event_class"] == "normal").to_numpy()
            was_ok = (base_late["sensor_health"] == eh.SensorHealthStatus.OK).to_numpy()
            # Tree & rule C4 models must never turn normal -> hazard or OK -> SENSOR_DEGRADED under packet loss
            if mname != "c4_lr":
                assert (pred_late.loc[was_normal, "event_class"] == "normal").all(), f"{mname} fabricated hazard under {cname}"
                assert (pred_late.loc[was_ok, "sensor_health"] == eh.SensorHealthStatus.OK).all(), f"{mname} fabricated sensor fault under {cname}"
            if cname == "blackout_4":
                assert (pred_late["network_health"] == eh.NetworkHealthStatus.BLACKOUT).all()
                assert (pred_late["event_observability"] == eh.EventObservability.BLIND_BLACKOUT).all()
            elif cname in ("drop_2", "drop_3"):
                assert (pred_late["network_health"] == eh.NetworkHealthStatus.NETWORK_DEGRADED).all()

    # Part B: Real normal runs (with confounders) replayed through C0..C4 (naive & robust)
    arms = [("C0", P.resolve_condition_config(sim_configs["pkt"], "C0"))] + [
        (f"{c}_{m}", P.resolve_condition_config(sim_configs["pkt"], c, m))
        for c in ("C1", "C2", "C3", "C4")
        for m in ("naive", "robust")
    ]
    normal_specs = [
        {
            "simulation_id": f"sim_c6_norm_{seed}",
            "seed": seed,
            "split": "test",
            "run_class": "normal",
            "broad_basin_subset": False,
            "shifted_noise": False,
        }
        for seed in (20261141, 20261142, 20261143)
    ]
    for arm_name, pcfg in arms:
        frames = [
            ds.generate_one_run(sp, sim_configs["scen"], sim_configs["sens"], sim_configs["conf"], sim_configs["ds"], sim_configs["profile"], packet_cfg=pcfg)[2]
            for sp in normal_specs
        ]
        all_f = pd.concat(frames, ignore_index=True)
        c2_norm = pm.evaluate_features_physics(all_f, C2_CFG)
        assert float((c2_norm["status"] == pm.ConsistencyStatus.CONSISTENT).mean()) <= 0.01, f"C2 CONSISTENT inflated in {arm_name}"

    # Part C: C8 StateMachine under heavy packet loss / blackout never escalates NORMAL -> WATCH/ALERT
    machine = sm.StateMachine(C8_CFG)
    for k in range(15):
        t_s = k * 2.5
        av = (0.0, 0.0, 0.0, 0.0) if k >= 3 else (0.1, 0.1, 0.1, 0.1)
        dec = machine.step(
            sm.Observation(
                time_s=t_s,
                predicted_class="normal",
                model_score=0.05,
                alarm_state="normal",
                unknown_anomaly=False,
                nodes=tuple(sm.NodeObservation(NODES[i], av[i]) for i in range(4)),
                missing_fraction=0.95 if k >= 3 else 0.70,
                late_drops=4,
                staleness_s=2.5 if k >= 3 else 0.2,
            )
        )
        assert dec.state not in sm.HAZARD_STATES


# ---------------------------------------------------------------------------
# 7. Arbitrary Rigid 2-D World Rotation Invariance (C2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("angle_deg", [37.0, 143.0, -65.0])
def test_rigid_world_rotation_invariance_c2(angle_deg: float):
    mags = {"NODE_01": 0.48, "NODE_02": 0.90, "NODE_03": 0.54, "NODE_04": 0.34}
    dips = _converging_dips(ng.NODE_XY, (25.0, -5.0), mags)
    mounts = {nid: {"yaw_deg": 40.0 * i} for i, nid in enumerate(NODES)}
    tele_base = _make_clean_telemetry(ng.NODE_XY, dips, mountings=mounts)
    res_base = pm.evaluate_telemetry_physics(tele_base, C2_CFG, node_xy=ng.NODE_XY, mountings=mounts)

    xy_rot = {k: _rotate_vec(v, angle_deg) for k, v in ng.NODE_XY.items()}
    dips_rot = {k: _rotate_vec(v, angle_deg) for k, v in dips.items()}
    mnt_rot = {k: {"yaw_deg": v["yaw_deg"] + angle_deg} for k, v in mounts.items()}
    tele_rot = _make_clean_telemetry(xy_rot, dips_rot, mountings=mnt_rot)
    res_rot = pm.evaluate_telemetry_physics(tele_rot, C2_CFG, node_xy=xy_rot, mountings=mnt_rot)

    assert list(res_rot["status"]) == list(res_base["status"])
    assert list(res_rot["reference_status"]) == list(res_base["reference_status"])
    assert np.allclose(res_rot["consistency_score"].fillna(-1.0), res_base["consistency_score"].fillna(-1.0), atol=1e-9)
    assert np.allclose(res_rot["convergence_residual_m"], res_base["convergence_residual_m"], atol=1e-9)


# ---------------------------------------------------------------------------
# 8. Zero Leakage: Diagnostic & Truth Fields Ignored by C2 and C4
# ---------------------------------------------------------------------------
def test_zero_leakage_diagnostic_and_truth_fields_ignored(c4_models_and_cfg, sim_configs):
    _, _, _, models = c4_models_and_cfg
    spec = {
        "simulation_id": "sim_c6_leak_check",
        "seed": 20261199,
        "split": "test",
        "run_class": "gradual",
        "broad_basin_subset": False,
        "shifted_noise": False,
    }
    _, _, fdf = ds.generate_one_run(
        spec, sim_configs["scen"], sim_configs["sens"], sim_configs["conf"], sim_configs["ds"], sim_configs["profile"]
    )
    fdf_corrupt = fdf.copy()
    for col in fdf_corrupt.columns:
        if col.startswith("diag_"):
            fdf_corrupt[col] = 999.0
    fdf_corrupt["label"] = "comm_fault"
    fdf_corrupt["label_set"] = "sensor_fault|comm_fault"
    fdf_corrupt["run_class"] = "normal"

    pd.testing.assert_frame_equal(
        pm.evaluate_features_physics(fdf_corrupt, C2_CFG),
        pm.evaluate_features_physics(fdf, C2_CFG),
    )
    for mdl in models.values():
        pd.testing.assert_frame_equal(mdl.predict(fdf_corrupt), mdl.predict(fdf))

    # C2 telemetry monitor ignores non-observable truth columns if attached
    dips = _converging_dips(ng.NODE_XY, (22.0, 12.0), {"NODE_01": 0.45, "NODE_02": 0.85, "NODE_03": 0.55, "NODE_04": 0.35})
    tele = _make_clean_telemetry(ng.NODE_XY, dips)
    tele_corrupt = tele.copy()
    tele_corrupt["true_tilt_x_deg"] = 99.0
    tele_corrupt["yaw_error_deg"] = 180.0
    tele_corrupt["active_class"] = "rapid"
    pd.testing.assert_frame_equal(
        pm.evaluate_telemetry_physics(tele_corrupt, C2_CFG),
        pm.evaluate_telemetry_physics(tele, C2_CFG),
    )
