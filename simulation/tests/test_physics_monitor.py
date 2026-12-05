"""Unit tests for C2 independent physics-consistency monitor (SYNTHETIC / SIMULATION)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    confounders as cf,
    dataset as ds,
    engine,
    features as F,
    node_geometry as ng,
    physics_monitor as pm,
    sensors as S,
)

CFG = pm.load_physics_monitor_config(ROOT / "configs" / "physics_monitor_default.yaml")


def _make_synthetic_telemetry(
    node_xy: dict[str, tuple[float, float]],
    dip_world_by_node: dict[str, tuple[float, float]],
    *,
    mountings: dict[str, dict] | None = None,
    duration_s: float = 60.0,
    t_offset_s: float = 0.0,
    event_start_s: float = 35.0,
    drop_nodes: set[str] | None = None,
    net_loss_all: bool = False,
    hub_cm_m: float = 0.0,
    hub_res_node: str | None = None,
    hub_stale: bool = False,
) -> pd.DataFrame:
    """Build deterministic observable telemetry with exact world-frame tilt vectors after `event_start_s`."""
    node_ids = sorted(node_xy.keys())
    drop_nodes = drop_nodes or set()
    rows = []
    times = np.arange(0.0, duration_s, 1.0) + t_offset_s
    for idx_t, t in enumerate(times):
        t_rel = t - t_offset_s
        in_event = t_rel >= event_start_s
        for k, nid in enumerate(node_ids):
            psi = 0.0
            if mountings and nid in mountings:
                psi = float(np.deg2rad(mountings[nid].get("yaw_deg", 0.0)))
            if in_event:
                wx, wy = dip_world_by_node[nid]
            else:
                wx, wy = (0.0, 0.0)
            # Invert world rotation: w_dx = c*vy - s*(-vx), w_dy = s*vy + c*(-vx)
            c_p, s_p = np.cos(psi), np.sin(psi)
            vy = c_p * wx + s_p * wy
            vx = s_p * wx - c_p * wy

            dropped = net_loss_all or (in_event and nid in drop_nodes)
            lidar_new = 0
            lidar_chg = np.nan
            if not hub_stale and (idx_t % len(node_ids) == k) and t_rel < (duration_s - 5.0 if not hub_stale else 0.0):
                lidar_new = 1
                if in_event:
                    lidar_chg = hub_cm_m + (0.35 if hub_res_node == nid else 0.0)
                else:
                    lidar_chg = 0.0
            elif not hub_stale and idx_t < len(node_ids):
                lidar_new = 1
                lidar_chg = 0.0

            rows.append({
                "simulation_id": "synth_c2_test",
                "time_s": float(t),
                "node_id": nid,
                "packet_received": 0 if dropped else 1,
                "arrival_time_s": np.nan if dropped else float(t + 0.3),
                "tilt_x_deg": np.nan if dropped else float(vx),
                "tilt_y_deg": np.nan if dropped else float(vy),
                "piezo_peak": np.nan if dropped else 0.01,
                "piezo_rms": np.nan if dropped else 0.007,
                "piezo_peak_to_peak": np.nan if dropped else 0.015,
                "hub_link_up": 0 if net_loss_all else 1,
                "lidar_new": lidar_new,
                "lidar_range_change_m": lidar_chg,
            })
    return pd.DataFrame(rows)


def _converging_dips(node_xy: dict[str, tuple[float, float]], centre: tuple[float, float], mags: dict[str, float]):
    out = {}
    for nid, (nx, ny) in node_xy.items():
        dx, dy = centre[0] - nx, centre[1] - ny
        dist = float(np.hypot(dx, dy))
        out[nid] = (mags[nid] * dx / dist, mags[nid] * dy / dist)
    return out


def test_consistent_offcentre_basin_and_three_node_fit():
    mags = {"NODE_01": 0.45, "NODE_02": 0.85, "NODE_03": 0.55, "NODE_04": 0.35}
    dips = _converging_dips(ng.NODE_XY, (24.0, -4.0), mags)
    mounts = {nid: {"yaw_deg": 35.0 * i} for i, nid in enumerate(sorted(ng.NODE_XY))}
    tele = _make_synthetic_telemetry(ng.NODE_XY, dips, mountings=mounts)
    res = pm.evaluate_telemetry_physics(tele, CFG, mountings=mounts)

    late = res[res["t_start"] >= 40.0]
    assert (late["status"] == pm.ConsistencyStatus.CONSISTENT).all()
    assert (late["reference_status"] == pm.ReferenceStatus.OK).all()
    assert (late["consistency_score"] > 0.80).all()
    assert np.allclose(late["estimated_centre_x_m"], 24.0, atol=0.5)
    assert np.allclose(late["estimated_centre_y_m"], -4.0, atol=0.5)

    # Dropping 1 corner node (3 active nodes remain) still remains overdetermined and CONSISTENT
    tele_3 = _make_synthetic_telemetry(ng.NODE_XY, dips, mountings=mounts, drop_nodes={"NODE_04"})
    res_3 = pm.evaluate_telemetry_physics(tele_3, CFG, mountings=mounts)
    late_3 = res_3[res_3["t_start"] >= 40.0]
    assert (late_3["n_active_nodes"] == 3).all()
    assert (late_3["status"] == pm.ConsistencyStatus.CONSISTENT).all()


def test_single_node_fault_and_inconsistent_patterns():
    # Single-node IMU bias step while other 3 nodes are near zero -> INCONSISTENT
    dips_1 = {"NODE_01": (0.01, -0.01), "NODE_02": (1.20, -0.70), "NODE_03": (0.01, 0.02), "NODE_04": (-0.01, 0.01)}
    tele_1 = _make_synthetic_telemetry(ng.NODE_XY, dips_1)
    res_1 = pm.evaluate_telemetry_physics(tele_1, CFG)
    late_1 = res_1[res_1["t_start"] >= 40.0]
    assert (late_1["status"] == pm.ConsistencyStatus.INCONSISTENT).all()

    # Outward-pointing divergent vectors across all 4 nodes -> INCONSISTENT
    dips_div = _converging_dips(ng.NODE_XY, (10.0, 10.0), {"NODE_01": -0.6, "NODE_02": -0.6, "NODE_03": -0.6, "NODE_04": -0.6})
    tele_div = _make_synthetic_telemetry(ng.NODE_XY, dips_div)
    res_div = pm.evaluate_telemetry_physics(tele_div, CFG)
    assert (res_div[res_div["t_start"] >= 40.0]["status"] == pm.ConsistencyStatus.INCONSISTENT).all()


def test_unreliable_under_two_node_loss_blackout_moving_reference_and_stale_lidar():
    mags = {"NODE_01": 0.6, "NODE_02": 0.6, "NODE_03": 0.6, "NODE_04": 0.6}
    dips = _converging_dips(ng.NODE_XY, (10.0, 10.0), mags)

    # 2-node dropout leaves only 2 active nodes (<3) -> UNRELIABLE + INSUFFICIENT_ACTIVE_NODES
    tele_2 = _make_synthetic_telemetry(ng.NODE_XY, dips, drop_nodes={"NODE_03", "NODE_04"})
    res_2 = pm.evaluate_telemetry_physics(tele_2, CFG)
    late_2 = res_2[res_2["t_start"] >= 40.0]
    assert (late_2["status"] == pm.ConsistencyStatus.UNRELIABLE).all()
    assert late_2["consistency_score"].isna().all()
    assert late_2["unreliable_reasons"].str.contains(pm.UnreliableReason.INSUFFICIENT_ACTIVE_NODES).all()

    # Hub self-motion -> MOVING_REFERENCE and UNRELIABLE
    quiet_dips = {n: (0.01, 0.01) for n in ng.NODE_IDS}
    tele_hub = _make_synthetic_telemetry(ng.NODE_XY, quiet_dips, hub_cm_m=0.30)
    res_hub = pm.evaluate_telemetry_physics(tele_hub, CFG)
    late_hub = res_hub[res_hub["t_start"] >= 45.0]
    assert (late_hub["reference_status"] == pm.ReferenceStatus.MOVING_REFERENCE).all()
    assert (late_hub["status"] == pm.ConsistencyStatus.UNRELIABLE).all()
    assert late_hub["unreliable_reasons"].str.contains(pm.UnreliableReason.MOVING_REFERENCE).all()

    # Wrong dwell position on 1 node -> HUB_RANGE_ANOMALY (not MOVING_REFERENCE)
    tele_res = _make_synthetic_telemetry(ng.NODE_XY, quiet_dips, hub_cm_m=0.10, hub_res_node="NODE_02")
    res_anom = pm.evaluate_telemetry_physics(tele_res, CFG)
    assert (res_anom[res_anom["t_start"] >= 45.0]["reference_status"] == pm.ReferenceStatus.HUB_RANGE_ANOMALY).all()

    # Stale LiDAR (> 45 s) -> STALE_REFERENCE reason recorded
    tele_stale = _make_synthetic_telemetry(ng.NODE_XY, dips, duration_s=80.0, event_start_s=55.0, hub_stale=True)
    res_stale = pm.evaluate_telemetry_physics(tele_stale, CFG)
    assert (res_stale[res_stale["t_end"] > 50.0]["reference_status"] == pm.ReferenceStatus.UNAVAILABLE).any()
    assert res_stale["unreliable_reasons"].str.contains(pm.UnreliableReason.STALE_REFERENCE).any()


def test_quiet_calm_baseline_zero_leakage_renaming_rotation_and_time_shift():
    scen = engine.load_config(ROOT / "configs" / "scenario_default.yaml")
    sens = S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml")
    conf = cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml")
    prof = S.load_noise_profile(ROOT / "configs" / "noise_profile.json")
    dsc = ds.load_dataset_config(ROOT / "configs" / "dataset_default.yaml")

    # Calm normal run should be overwhelmingly QUIET and never CONSISTENT
    sp_norm = next(s for s in ds.build_run_specs(dsc, scen) if s["split"] == "test" and s["run_class"] == "normal")
    _, _, feat_norm = ds.generate_one_run(sp_norm, scen, sens, conf, dsc, prof)
    res_feat = pm.evaluate_features_physics(feat_norm, CFG)
    assert (res_feat["status"] == pm.ConsistencyStatus.QUIET).mean() >= 0.90
    assert (res_feat["status"] == pm.ConsistencyStatus.CONSISTENT).sum() == 0

    # Zero leakage when poisoning truth columns
    poisoned = feat_norm.assign(
        label="rapid", diag_mean_angle_to_true_centre_deg=0.0, overlap_gradual=1.0, true_label="rapid"
    )
    pd.testing.assert_frame_equal(res_feat, pm.evaluate_features_physics(poisoned, CFG))

    # Consistent node renaming + timestamp shift + global rigid rotation invariance on telemetry
    mags = {"NODE_01": 0.4, "NODE_02": 0.8, "NODE_03": 0.5, "NODE_04": 0.3}
    dips = _converging_dips(ng.NODE_XY, (16.0, 6.0), mags)
    mounts = {nid: {"yaw_deg": 25.0 * i, "yaw_error_deg": 99.0} for i, nid in enumerate(ng.NODE_IDS)}
    tele_a = _make_synthetic_telemetry(ng.NODE_XY, dips, mountings=mounts)
    out_a = pm.evaluate_telemetry_physics(tele_a, CFG, node_xy=ng.NODE_XY, mountings=mounts)

    # Rename nodes & shift timestamps by +3600 s
    rename = {"NODE_01": "C_ALPHA", "NODE_02": "C_BETA", "NODE_03": "C_GAMMA", "NODE_04": "C_DELTA"}
    xy_ren = {rename[k]: v for k, v in ng.NODE_XY.items()}
    dips_ren = {rename[k]: v for k, v in dips.items()}
    mnt_ren = {rename[k]: v for k, v in mounts.items()}
    tele_ren = _make_synthetic_telemetry(xy_ren, dips_ren, mountings=mnt_ren, t_offset_s=3600.0)
    out_ren = pm.evaluate_telemetry_physics(tele_ren, CFG, node_xy=xy_ren, mountings=mnt_ren)
    assert list(out_a["status"]) == list(out_ren["status"])
    assert np.allclose(out_a["consistency_score"].fillna(-1), out_ren["consistency_score"].fillna(-1), atol=1e-12)
    assert np.allclose(out_a["convergence_residual_m"], out_ren["convergence_residual_m"], atol=1e-12)

    # Rotate world coordinates + nominal yaw by +37 deg
    th = np.deg2rad(37.0)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy_rot = {k: tuple((rot @ np.array(v)).tolist()) for k, v in ng.NODE_XY.items()}
    dips_rot = {k: tuple((rot @ np.array(v)).tolist()) for k, v in dips.items()}
    mnt_rot = {k: {**v, "yaw_deg": v["yaw_deg"] + 37.0} for k, v in mounts.items()}
    tele_rot = _make_synthetic_telemetry(xy_rot, dips_rot, mountings=mnt_rot)
    out_rot = pm.evaluate_telemetry_physics(tele_rot, CFG, node_xy=xy_rot, mountings=mnt_rot)
    assert list(out_a["status"]) == list(out_rot["status"])
    assert np.allclose(out_a["consistency_score"].fillna(-1), out_rot["consistency_score"].fillna(-1), atol=1e-9)
    assert np.allclose(out_a["convergence_residual_m"], out_rot["convergence_residual_m"], atol=1e-9)


def test_preregistration_committed_alone_before_eval_physics_monitor():
    prereg_rel = "docs/physics_monitor_expectations.md"
    assert (ROOT / prereg_rel).is_file()
    repo_root = ROOT.parent if (ROOT.parent / ".git").exists() else ROOT
    git_rel = f"simulation/{prereg_rel}" if repo_root != ROOT else prereg_rel
    if not (repo_root / ".git").exists():
        pytest.skip("Git repository root not found")

    res = subprocess.run(
        ["git", "log", "--diff-filter=A", "-n", "1", "--format=%H", "--", git_rel],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    commit_hash = res.stdout.strip()
    if not commit_hash:
        pytest.skip("Pre-registration file not yet committed")
    files_res = subprocess.run(
        ["git", "show", "--name-only", "--format=", commit_hash],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    touched = [ln.strip() for ln in files_res.stdout.splitlines() if ln.strip()]
    assert touched == [git_rel]
