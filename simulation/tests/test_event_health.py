"""Unit and invariance tests for C4 Separate Event & Health Outputs (`canary_sim/event_health.py`)."""
from __future__ import annotations

import itertools
from pathlib import Path
import subprocess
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
    models as M,
    sensors as S,
)

CFG = eh.load_event_health_config()


def _make_base_feature_row(
    *,
    split: str = "test",
    run_class: str = "normal",
    label: str = "normal",
    label_set: str = "",
    means: tuple[float, float, float, float] = (0.20, 0.18, 0.17, 0.16),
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
        "simulation_id": f"sim_{split}_{run_class}",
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
    for k, n in enumerate(eh.NODES):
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


def _build_synthetic_split(split: str, rng_seed: int, n_per_class: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    rows = []

    def _jitter(tup, sd):
        return tuple(float(v + rng.normal(0.0, sd)) for v in tup)

    for _ in range(n_per_class):
        rows.append(
            _make_base_feature_row(
                split=split,
                run_class="normal",
                label="normal",
                means=tuple(np.abs(_jitter((0.20, 0.18, 0.17, 0.15), 0.02))),
                stds=tuple(np.abs(_jitter((0.14, 0.14, 0.14, 0.14), 0.01))),
            )
        )
        rows.append(
            _make_base_feature_row(
                split=split,
                run_class="gradual",
                label="gradual",
                means=tuple(np.abs(_jitter((0.75, 0.62, 0.50, 0.42), 0.04))),
                stds=tuple(np.abs(_jitter((0.15, 0.15, 0.14, 0.14), 0.01))),
                slopes=_jitter((0.02, 0.02, 0.01, 0.01), 0.005),
                lslopes=_jitter((0.025, 0.020, 0.015, 0.012), 0.003),
                conv_wcos=0.92,
                conv_res=1.5,
                coh=0.65,
            )
        )
        rows.append(
            _make_base_feature_row(
                split=split,
                run_class="rapid",
                label="rapid",
                means=tuple(np.abs(_jitter((1.10, 0.85, 0.60, 0.48), 0.05))),
                stds=tuple(np.abs(_jitter((0.22, 0.18, 0.16, 0.15), 0.015))),
                slopes=_jitter((0.28, 0.22, 0.15, 0.12), 0.02),
                lslopes=_jitter((0.06, 0.05, 0.04, 0.03), 0.005),
                conv_wcos=0.90,
                conv_res=2.0,
                coh=0.70,
            )
        )
        rows.append(
            _make_base_feature_row(
                split=split,
                run_class="abnormal_vibration",
                label="abnormal_vibration",
                means=tuple(np.abs(_jitter((0.28, 0.25, 0.23, 0.20), 0.03))),
                piezo_rms=(0.14, 0.13, 0.12, 0.03),
                piezo_peak=(0.25, 0.22, 0.20, 0.05),
                piezo_imp=(4, 3, 3, 0),
            )
        )
        # Hub sensor fault + stuck IMU mixed cleanly
        if len(rows) % 2 == 0:
            rows.append(
                _make_base_feature_row(
                    split=split,
                    run_class="sensor_fault",
                    label="sensor_fault",
                    lidar_range=(0.30, 0.30, 0.30, 0.30),
                )
            )
        else:
            rows.append(
                _make_base_feature_row(
                    split=split,
                    run_class="sensor_fault",
                    label="sensor_fault",
                    stds=(0.0, 0.14, 0.14, 0.14),
                )
            )
        rows.append(
            _make_base_feature_row(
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


def test_ground_truth_decomposition_and_compound_labels():
    df = pd.DataFrame(
        [
            {"label": "normal", "label_set": ""},
            {"label": "gradual", "label_set": "gradual|comm_fault"},
            {"label": "rapid", "label_set": "rapid|sensor_fault"},
            {"label": "abnormal_vibration", "label_set": "abnormal_vibration|comm_fault"},
            {"label": "sensor_fault", "label_set": "sensor_fault|comm_fault"},
            {"label": "transition", "label_set": ""},
        ]
    )
    gt = eh.decompose_ground_truth(df)
    assert list(gt["y_event"]) == ["normal", "gradual", "rapid", "abnormal_vibration", "normal", "transition"]
    assert list(gt["y_sensor_health"]) == [
        eh.SensorHealthStatus.OK,
        eh.SensorHealthStatus.OK,
        eh.SensorHealthStatus.SENSOR_DEGRADED,
        eh.SensorHealthStatus.OK,
        eh.SensorHealthStatus.SENSOR_DEGRADED,
        eh.SensorHealthStatus.OK,
    ]
    assert list(gt["y_network_health"]) == [
        eh.NetworkHealthStatus.OK,
        eh.NetworkHealthStatus.NETWORK_DEGRADED,
        eh.NetworkHealthStatus.OK,
        eh.NetworkHealthStatus.NETWORK_DEGRADED,
        eh.NetworkHealthStatus.NETWORK_DEGRADED,
        eh.NetworkHealthStatus.OK,
    ]


def test_feature_decoupling_and_active_imu_masks():
    # Static check: no comm/hub/diag columns in EVENT_FEATURE_COLUMNS
    for col in eh.EVENT_FEATURE_COLUMNS:
        assert not col.startswith(("comm_", "hub_", "diag_"))
        assert "missing_frac" not in col and "lidar" not in col

    clean_row = pd.DataFrame([_make_base_feature_row()])
    comm_perturbed = pd.DataFrame(
        [
            _make_base_feature_row(
                lidar_range=(0.45, 0.45, 0.45, 0.45),
                lidar_res=(0.0, 0.5, 0.0, 0.0),
                miss_fracs=(0.40, 0.35, 0.25, 0.10),
                comm_burst=12,
                comm_lat_max=5.0,
            )
        ]
    )
    # Physical event features must be bit-identical under pure comm/hub perturbations
    pd.testing.assert_frame_equal(eh.build_event_features(clean_row), eh.build_event_features(comm_perturbed))

    # Full blackout must yield 0 active stuck nodes, calm std fallback (0.15), BLIND_BLACKOUT
    blackout_row = pd.DataFrame(
        [
            _make_base_feature_row(
                means=(0.0, 0.0, 0.0, 0.0),
                stds=(0.0, 0.0, 0.0, 0.0),
                miss_fracs=(1.0, 1.0, 1.0, 1.0),
                comm_burst=20,
                comm_lat_mean=5.0,
                comm_lat_max=5.0,
            )
        ]
    )
    sh_blk = eh.build_sensor_health_features(blackout_row)
    assert float(sh_blk["node_stuck_count"].iloc[0]) == 0.0
    assert np.isnan(sh_blk["active_imu_std_min"].iloc[0])
    assert list(eh.compute_event_observability(blackout_row, CFG)) == [eh.EventObservability.BLIND_BLACKOUT]


def test_decoupled_models_fit_predict_and_unmask_compound_cases():
    tr = _build_synthetic_split("train", rng_seed=11, n_per_class=28)
    va = _build_synthetic_split("val", rng_seed=22, n_per_class=16)

    models = {
        "c4_rule": eh.fit_decoupled_rule(tr, va, CFG),
        "c4_lr": eh.fit_decoupled_lr(tr, va, CFG),
        "c4_rf_vA": eh.fit_decoupled_rf(tr, va, CFG, augment_missingness=False),
        "c4_rf_vB": eh.fit_decoupled_rf(tr, va, CFG, augment_missingness=True),
    }

    compound_cases = pd.DataFrame(
        [
            # 1) gradual + comm_fault (node 4 lost, 3 strong actively ramping nodes remaining)
            _make_base_feature_row(
                run_class="gradual",
                label="gradual",
                label_set="gradual|comm_fault",
                means=(0.76, 0.64, 0.52, 0.0),
                stds=(0.15, 0.15, 0.14, 0.0),
                lslopes=(0.035, 0.028, 0.022, 0.0),
                miss_fracs=(0.0, 0.0, 0.0, 1.0),
                comm_burst=20,
                conv_wcos=0.92,
                conv_res=1.5,
                coh=0.65,
            ),
            # 2) abnormal_vibration + hub sensor fault
            _make_base_feature_row(
                run_class="abnormal_vibration",
                label="abnormal_vibration",
                label_set="abnormal_vibration|sensor_fault",
                piezo_rms=(0.14, 0.13, 0.12, 0.03),
                piezo_peak=(0.25, 0.22, 0.20, 0.05),
                piezo_imp=(4, 3, 3, 0),
                lidar_range=(0.30, 0.30, 0.30, 0.30),
            ),
            # 3) sensor_fault + comm_fault (dual health, physical normal)
            _make_base_feature_row(
                run_class="sensor_fault",
                label="sensor_fault",
                label_set="sensor_fault|comm_fault",
                lidar_range=(0.32, 0.32, 0.32, 0.32),
                miss_fracs=(0.50, 0.45, 0.40, 0.40),
                comm_burst=8,
                comm_lat_max=5.0,
            ),
            # 4) full network_outage blackout on calm baseline
            _make_base_feature_row(
                run_class="comm_fault",
                label="comm_fault",
                means=(0.0, 0.0, 0.0, 0.0),
                stds=(0.0, 0.0, 0.0, 0.0),
                miss_fracs=(1.0, 1.0, 1.0, 1.0),
                comm_burst=20,
                comm_lat_mean=5.0,
                comm_lat_max=5.0,
            ),
        ]
    )

    for mname, model in models.items():
        out = model.predict(compound_cases)
        # Case 1: gradual unmasked + comm flagged + PARTIAL_COVERAGE
        assert out.iloc[0]["event_class"] == "gradual", f"{mname} failed gradual|comm_fault"
        assert out.iloc[0]["network_health"] == eh.NetworkHealthStatus.NETWORK_DEGRADED
        assert out.iloc[0]["event_observability"] == eh.EventObservability.PARTIAL_COVERAGE
        assert out.iloc[0]["sensor_health"] == eh.SensorHealthStatus.OK

        # Case 2: abnormal_vibration + sensor_fault unmasked together
        assert out.iloc[1]["event_class"] == "abnormal_vibration", f"{mname} failed abn_vib|sensor_fault"
        assert out.iloc[1]["sensor_health"] == eh.SensorHealthStatus.SENSOR_DEGRADED

        # Case 3: dual fault keeps event normal while flagging BOTH health heads
        assert out.iloc[2]["event_class"] == "normal", f"{mname} false hazard on sensor_fault|comm_fault"
        assert out.iloc[2]["sensor_health"] == eh.SensorHealthStatus.SENSOR_DEGRADED
        assert out.iloc[2]["network_health"] == eh.NetworkHealthStatus.NETWORK_DEGRADED

        # Case 4: blackout gives BLIND_BLACKOUT + BLACKOUT without fabricating hazard or stuck sensor
        assert out.iloc[3]["event_class"] == "normal"
        assert out.iloc[3]["sensor_health"] == eh.SensorHealthStatus.OK
        assert out.iloc[3]["network_health"] == eh.NetworkHealthStatus.BLACKOUT
        assert out.iloc[3]["event_observability"] == eh.EventObservability.BLIND_BLACKOUT


def test_strict_leakage_guards_and_deterministic_seeds():
    tr = _build_synthetic_split("train", rng_seed=11, n_per_class=16)
    va = _build_synthetic_split("val", rng_seed=22, n_per_class=10)
    bad = _build_synthetic_split("test", rng_seed=33, n_per_class=6)

    for fit_fn in (eh.fit_decoupled_rule, eh.fit_decoupled_lr, eh.fit_decoupled_rf):
        with pytest.raises(ValueError, match="forbidden split"):
            fit_fn(pd.concat([tr, bad], ignore_index=True), va, CFG)
        with pytest.raises(ValueError, match="forbidden split"):
            fit_fn(tr, bad, CFG)

    # diag_* perturbation cannot affect C4 training or predictions
    m1 = eh.fit_decoupled_rf(tr, va, CFG, augment_missingness=True)
    m2 = eh.fit_decoupled_rf(tr, va, CFG, augment_missingness=True)
    va_diag_corrupt = va.copy()
    va_diag_corrupt["diag_mean_angle_to_true_centre_deg"] = 179.9
    pd.testing.assert_frame_equal(m1.predict(va), m2.predict(va_diag_corrupt))


def test_permutation_and_time_shift_invariance():
    tr = _build_synthetic_split("train", rng_seed=11, n_per_class=20)
    va = _build_synthetic_split("val", rng_seed=22, n_per_class=12)
    models = [
        eh.fit_decoupled_rule(tr, va, CFG),
        eh.fit_decoupled_lr(tr, va, CFG),
        eh.fit_decoupled_rf(tr, va, CFG, augment_missingness=False),
    ]

    scen_cfg = engine.load_config(ROOT / "configs" / "scenario_default.yaml")
    sens_cfg = S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml")
    conf_cfg = cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml")
    ds_cfg = ds.load_dataset_config(ROOT / "configs" / "dataset_default.yaml")
    profile = S.load_noise_profile(ROOT / "configs" / "noise_profile.json")
    spec = {
        "simulation_id": "sim_c4_inv_test",
        "seed": 20261188,
        "split": "test",
        "run_class": "gradual",
        "broad_basin_subset": False,
        "shifted_noise": False,
    }
    _, _, fdf = ds.generate_one_run(spec, scen_cfg, sens_cfg, conf_cfg, ds_cfg, profile)

    # Constant timestamp shift + node-ID permutations across NODE_01..NODE_04
    perm = ("NODE_03", "NODE_01", "NODE_04", "NODE_02")
    fdf_perm = fdf.copy()
    suffixes = (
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
    for new_node, old_node in zip(eh.NODES, perm):
        for suf in suffixes:
            fdf_perm[f"{new_node}_{suf}"] = fdf[f"{old_node}_{suf}"]
    fdf_perm["t_start"] = fdf_perm["t_start"] + 3600.0
    fdf_perm["t_end"] = fdf_perm["t_end"] + 3600.0
    fdf_perm["t_mid"] = fdf_perm["t_mid"] + 3600.0

    for mdl in models:
        out_orig = mdl.predict(fdf)
        out_perm = mdl.predict(fdf_perm)
        pd.testing.assert_frame_equal(out_orig, out_perm)


def test_preregistration_committed_alone_before_eval_event_health():
    prereg_rel = "docs/event_health_expectations.md"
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
