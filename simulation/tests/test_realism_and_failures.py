"""Tests for B3-B5 simulation realism extensions and correlated multi-node drift check."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    confounders as cf,
    engine,
    features as F,
    node_geometry as ng,
    physics_monitor as pm,
    realism as rl,
    sensors as S,
)

RCFG = rl.load_realism_config()
SCEN_CFG = engine.load_config(ROOT / "configs" / "scenario_default.yaml")
SENS_CFG = S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml")
CONF_CFG = cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml")
PROFILE = S.load_noise_profile(ROOT / "configs" / "noise_profile.json")


def _make_buf(seed: int = 20261301, mode: str = "gradual", null_field: bool = True, peak_tilt_deg: float = 1.4):
    st_df, meta = engine.run_scenario(
        SCEN_CFG, seed=seed, mode=mode, peak_tilt_deg=peak_tilt_deg if not null_field else None, null_field=null_field
    )
    st_df["simulation_id"] = f"test_b3_{seed}"
    st = S.load_state(st_df)
    if null_field:
        st.lead_in_end_s = 30.0
    buf = S.build_buffers(st, seed, SENS_CFG, PROFILE)
    return buf, meta


def test_b3_disabled_is_exact_noop_and_deterministic_when_enabled():
    buf_off, _ = _make_buf(seed=10, null_field=True)
    buf_base, _ = _make_buf(seed=10, null_field=True)
    res_off = rl.apply_b3_realism(buf_off, seed=10, cfg=RCFG)
    assert res_off == {"enabled": False}
    t_off, _ = S.finalize(buf_off)
    t_base, _ = S.finalize(buf_base)
    pd.testing.assert_frame_equal(t_off, t_base)

    cfg_on = copy.deepcopy(RCFG)
    cfg_on["enabled"] = True
    b1, _ = _make_buf(seed=11, null_field=True)
    b2, _ = _make_buf(seed=11, null_field=True)
    r1 = rl.apply_b3_realism(b1, seed=11, cfg=cfg_on)
    r2 = rl.apply_b3_realism(b2, seed=11, cfg=cfg_on)
    assert r1 == r2
    pd.testing.assert_frame_equal(S.finalize(b1)[0], S.finalize(b2)[0])


def test_lidar_beam_invalid_returns_and_clutter_realism():
    heavy = copy.deepcopy(RCFG)
    heavy["lidar_beam"]["dust_extinction_per_m"] = 0.055
    heavy["lidar_beam"]["clutter_prob"] = 0.25

    buf, _ = _make_buf(seed=21, null_field=True)
    res = rl.apply_lidar_beam_realism(buf, seed=21, cfg=heavy)
    assert res["n_invalid_returns"] > 0
    assert res["n_clutter_returns"] > 0
    assert res["max_spot_radius_m"] > 0.0
    assert not bool(buf.ev_valid.all())
    assert float(buf.ev_add.min()) < -0.15

    # Invalid returns propagate as NaN (not 0.0) after sensors.finalize
    tele, _ = S.finalize(buf)
    rng_vals = S.lidar_ranges(buf)
    assert np.isnan(rng_vals[~buf.ev_valid]).all()
    assert len(tele) == buf.W * 4


def test_imu_thermal_drift_and_correlated_world_axis_drift():
    # 1. Thermal drift adds smooth tilt ramp without touching state timeline
    buf_th, _ = _make_buf(seed=31, null_field=True)
    buf_clean, _ = _make_buf(seed=31, null_field=True)
    info = rl.apply_imu_thermal_drift(buf_th, seed=31, cfg=RCFG)
    assert info["max_tilt_drift_deg"] > 0.05
    assert np.max(np.abs(buf_th.tilt_x[-10:] - buf_clean.tilt_x[-10:])) > 0.02

    # 2. Correlated multi-node parallel drift vs converging basin
    buf_par, meta_par = _make_buf(seed=32, null_field=True)
    rl.apply_imu_thermal_drift(
        buf_par,
        seed=32,
        cfg=RCFG,
        mountings=meta_par["mountings"],
        correlated_world_axis_deg=40.0,
        override_peak_deg=0.75,
    )
    tele_par, _ = S.finalize(buf_par)
    fdf_par = F.extract_window_features(tele_par, mountings=meta_par["mountings"])
    dc_par = rl.check_correlated_multi_node_drift(fdf_par, RCFG)
    late_par = dc_par[fdf_par["t_start"] >= 150.0]
    assert (late_par["drift_check_status"] == "PARALLEL_DRIFT_SUSPECTED").all()
    assert (late_par["parallel_alignment_score"] >= 0.70).all()

    # Converging gradual basin (SNR >> 2) must be recognized as CONVERGING_BASIN_LIKE, not parallel drift
    buf_bas, meta_bas = _make_buf(seed=33, mode="gradual", null_field=False, peak_tilt_deg=1.6)
    tele_bas, _ = S.finalize(buf_bas)
    fdf_bas = F.extract_window_features(tele_bas, mountings=meta_bas["mountings"])
    dc_bas = rl.check_correlated_multi_node_drift(fdf_bas, RCFG)
    late_bas = dc_bas[fdf_bas["t_start"] >= 180.0]
    assert (late_bas["drift_check_status"] == "CONVERGING_BASIN_LIKE").any()
    assert not (late_bas["drift_check_status"] == "PARALLEL_DRIFT_SUSPECTED").any()


def test_richer_piezo_ringdown_attenuation_and_adc_clipping():
    buf, _ = _make_buf(seed=41, null_field=True)
    # Place source right at NODE_01 (0, 0) so NODE_01 attenuates less than far corner NODE_03 (20, 20)
    near_cfg = copy.deepcopy(RCFG)
    near_cfg["richer_piezo"]["ringdown_events_range"] = [2, 2]
    near_cfg["richer_piezo"]["ringdown_peak_range"] = [0.25, 0.25]
    res = rl.apply_richer_piezo_model(buf, seed=41, cfg=near_cfg, source_xy=(0.0, 0.0))
    assert res["n_ringdown_events"] == 2
    assert float(buf.pz_peak[:, 0].max()) > float(buf.pz_peak[:, 2].max())
    assert float(buf.pz_peak.max()) <= near_cfg["richer_piezo"]["adc_full_scale_v"] + 1e-12

    # Inject huge energy -> rail clamping strictly holds at adc_full_scale_v = 4.096 V
    buf.pz_rms[10, 0] = 10.0
    buf.pz_peak[10, 0] = 12.0
    rl.apply_richer_piezo_model(buf, seed=42, cfg=near_cfg)
    assert float(buf.pz_rms[10, 0]) <= 4.096 + 1e-12
    assert float(buf.pz_peak[10, 0]) <= 4.096 + 1e-12


def test_correlated_drift_check_permutation_and_time_shift_invariance():
    buf, meta = _make_buf(seed=51, null_field=True)
    rl.apply_imu_thermal_drift(
        buf, seed=51, cfg=RCFG, mountings=meta["mountings"], correlated_world_axis_deg=70.0, override_peak_deg=0.65
    )
    tele, _ = S.finalize(buf)
    fdf = F.extract_window_features(tele, mountings=meta["mountings"])
    dc_orig = rl.check_correlated_multi_node_drift(fdf, RCFG)

    # Permute per-node columns & shift window timestamps by +3600 s
    fdf_perm = fdf.copy()
    perm = ("NODE_03", "NODE_01", "NODE_04", "NODE_02")
    for new_n, old_n in zip(S.NODES, perm):
        for col_suf in ("mean", "missing_frac"):
            fdf_perm[f"{new_n}_{col_suf}"] = fdf[f"{old_n}_{col_suf}"]
    for tcol in ("t_start", "t_end", "t_mid"):
        fdf_perm[tcol] = fdf_perm[tcol] + 3600.0

    dc_perm = rl.check_correlated_multi_node_drift(fdf_perm, RCFG)
    pd.testing.assert_frame_equal(dc_perm, dc_orig)
