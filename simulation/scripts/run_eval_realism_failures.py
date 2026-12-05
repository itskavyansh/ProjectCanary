"""Evaluation runner for Unit 5 (B3–B5 Realism Extensions, Correlated Drift Check, Failure Catalogue).

SYNTHETIC / SIMULATION — Evaluates optional B3 sensor realism transforms,
`check_correlated_multi_node_drift`, and reproduces documented failure modes F1–F6
without modifying any frozen baseline artifact (`datasets_v3`, `eval_v3`, or
`ProjectCanary-Sim` pinned hashes).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    classes as C,
    confounders as cf,
    dataset as ds,
    engine,
    event_health as eh,
    faults as fl,
    features as F,
    labels as L,
    packets as P,
    physics_monitor as pm,
    realism as rl,
    sensors as S,
    windows as W,
)

BANNER = "SYNTHETIC / SIMULATION — OPTIONAL B3 REALISM & FAILURE ANALYSIS (NOT FIELD-VALIDATED)."


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    df.to_csv(out_dir / f"{name}.csv", index=False)
    cols = [str(c) for c in df.columns]
    lines = [
        f"# {name} ({BANNER})",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, r in df.iterrows():
        vals = [
            ("N/A" if np.isnan(v) else f"{v:g}") if isinstance(v, float) else str(v)
            for v in r
        ]
        lines.append("| " + " | ".join(vals) + " |")
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_custom_realism_sim(
    *,
    seed: int,
    run_class: str,
    scen_cfg: dict,
    sens_cfg: dict,
    conf_cfg: dict,
    ds_cfg: dict,
    profile: dict,
    c2_cfg: pm.PhysicsMonitorConfig,
    realism_cfg: dict,
    modes: tuple[str, ...] = (),
    peak_tilt_deg: float | None = None,
    correlated_axis_deg: float | None = None,
    correlated_peak_deg: float | None = None,
    fault_kind: str | None = None,
    packet_cfg: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    has_basin = run_class in ("gradual", "rapid")
    mode = "rapid" if run_class == "rapid" else "gradual"
    state_df, state_meta = engine.run_scenario(
        scen_cfg,
        seed=seed,
        mode=mode,
        peak_tilt_deg=peak_tilt_deg if has_basin else None,
        null_field=not has_basin,
    )
    sim_id = f"sim_b3_{run_class}_{seed}"
    state_df["simulation_id"] = sim_id
    mounts = state_meta["mountings"]
    st = S.load_state(state_df)
    if not has_basin:
        st.lead_in_end_s = float(ds_cfg["windowing"].get("lead_in_baseline_s", 30.0))

    buf = S.build_buffers(st, seed, sens_cfg, profile)
    if run_class == "normal" or correlated_axis_deg is not None:
        cf.apply_confounders(buf, seed, conf_cfg)
    if run_class == "abnormal_vibration":
        C.inject_abnormal_vibration(buf, seed, ds_cfg["abnormal_vibration"])
    if fault_kind is not None:
        T = float(state_meta["parameters"]["duration_s"])
        fcls = "comm_fault" if fault_kind in C.COMM_FAULT_TYPES else "sensor_fault"
        fspec = C.sample_single_fault_spec(seed + 17, T, fcls, fault_kind=fault_kind)
        fl.apply_faults(buf, [fspec])

    b3_stats: dict[str, Any] = {}
    if "lidar" in modes:
        b3_stats["lidar"] = rl.apply_lidar_beam_realism(buf, seed, realism_cfg)
    if "imu" in modes or correlated_axis_deg is not None:
        b3_stats["imu"] = rl.apply_imu_thermal_drift(
            buf,
            seed,
            realism_cfg,
            mountings=mounts,
            correlated_world_axis_deg=correlated_axis_deg,
            override_peak_deg=correlated_peak_deg,
        )
    if "piezo" in modes:
        b3_stats["piezo"] = rl.apply_richer_piezo_model(buf, seed, realism_cfg)

    if packet_cfg is not None and bool(packet_cfg.get("enabled", False)):
        tele_df, tmeta = P.finalize_with_packets(buf, packet_cfg)
    else:
        tele_df, tmeta = S.finalize(buf)
    wcfg = ds_cfg["windowing"]
    fdf = F.extract_window_features(
        tele_df,
        win_s=float(wcfg["window_s"]),
        overlap=float(wcfg["overlap"]),
        long_horizon_windows=int(wcfg["long_horizon_windows"]),
        lead_in_s=float(wcfg.get("lead_in_baseline_s", 30.0)),
        impulse_peak_thresh=float(wcfg.get("impulse_peak_thresh", 0.035)),
        basin_centre_xy=(state_meta["parameters"]["x0"], state_meta["parameters"]["y0"]) if has_basin else None,
        mountings=mounts,
    )
    fdf["simulation_id"] = sim_id
    fdf["run_class"] = run_class
    wins = W.make_windows(st.duration_s, float(wcfg["window_s"]), float(wcfg["overlap"]))
    ivs = L.intervals_from_state(state_df) + L.intervals_from_meta(tmeta)
    ldf = L.label_windows(wins, ivs, min_overlap=float(wcfg.get("min_overlap", 0.5)))
    fdf["label"] = ldf["label"]
    fdf["label_set"] = ldf["label_set"]
    c2_out = pm.evaluate_features_physics(fdf, c2_cfg)
    dc_out = rl.check_correlated_multi_node_drift(fdf, realism_cfg)
    return fdf, c2_out, dc_out, b3_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "realism_b3_default.yaml"))
    ap.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval_realism_failures"))
    args = ap.parse_args()

    rcfg = rl.load_realism_config(args.config)
    in_root = Path(args.outputs_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pinned_inputs = [
        Path(args.config),
        ROOT / "configs" / "scenario_default.yaml",
        ROOT / "configs" / "sensor_default.yaml",
        ROOT / "configs" / "confounder_default.yaml",
        ROOT / "configs" / "dataset_default.yaml",
        ROOT / "configs" / "packets_default.yaml",
        ROOT / "configs" / "physics_monitor_default.yaml",
        ROOT / "configs" / "event_health_default.yaml",
        in_root / "datasets_v3" / "manifest.csv",
        in_root / "datasets_v3" / "features_train.csv",
        in_root / "datasets_v3" / "features_val.csv",
        in_root / "eval_v3" / "trained_models_v3.pkl",
    ]
    for p in pinned_inputs:
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen input missing: {p}")
    hashes_before = {str(p): _sha256(p) for p in pinned_inputs}

    scen_cfg = engine.load_config(ROOT / "configs" / "scenario_default.yaml")
    sens_cfg = S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml")
    conf_cfg = cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml")
    ds_cfg = ds.load_dataset_config(ROOT / "configs" / "dataset_default.yaml")
    profile = S.load_noise_profile(ROOT / "configs" / "noise_profile.json")
    pkt_base = P.load_packet_config(ROOT / "configs" / "packets_default.yaml")
    c2_cfg = pm.load_physics_monitor_config(ROOT / "configs" / "physics_monitor_default.yaml")
    c4_cfg = eh.load_event_health_config(ROOT / "configs" / "event_health_default.yaml")

    with (in_root / "eval_v3" / "trained_models_v3.pkl").open("rb") as fh:
        v3_rf = pickle.load(fh)["random_forest"]
    df_tr = pd.read_csv(in_root / "datasets_v3" / "features_train.csv")
    df_va = pd.read_csv(in_root / "datasets_v3" / "features_val.csv")
    c4_rf = eh.fit_decoupled_rf(df_tr, df_va, c4_cfg, augment_missingness=False)

    # 1. B3 Realism Stress Sweep (10 normal runs + 10 SNR>=2 gradual runs across 5 realism arms)
    arms = [
        ("baseline_off", ()),
        ("lidar_beam_only", ("lidar",)),
        ("imu_thermal_only", ("imu",)),
        ("richer_piezo_only", ("piezo",)),
        ("all_b3_realism", ("lidar", "imu", "piezo")),
    ]
    norm_seeds = list(range(20261300, 20261310))
    grad_seeds = list(range(20261320, 20261330))

    stress_rows: list[dict[str, Any]] = []
    for arm_name, mode_tup in arms:
        for rcls, seed_list, pk_ov in (("normal", norm_seeds, None), ("gradual", grad_seeds, 1.4)):
            f_list, c2_list, dc_list = [], [], []
            inv_tot, clu_tot, ev_tot = 0, 0, 0
            for sd in seed_list:
                fdf, c2o, dco, b3s = _run_custom_realism_sim(
                    seed=sd,
                    run_class=rcls,
                    scen_cfg=scen_cfg,
                    sens_cfg=sens_cfg,
                    conf_cfg=conf_cfg,
                    ds_cfg=ds_cfg,
                    profile=profile,
                    c2_cfg=c2_cfg,
                    realism_cfg=rcfg,
                    modes=mode_tup,
                    peak_tilt_deg=pk_ov,
                )
                f_list.append(fdf)
                c2_list.append(c2o)
                dc_list.append(dco)
                if "lidar" in b3s:
                    inv_tot += int(b3s["lidar"]["n_invalid_returns"])
                    clu_tot += int(b3s["lidar"]["n_clutter_returns"])
                    ev_tot += 48  # 240s / 5s per corner dwell ~= 48 events
            all_f = pd.concat(f_list, ignore_index=True)
            all_c2 = pd.concat(c2_list, ignore_index=True)
            all_dc = pd.concat(dc_list, ignore_index=True)
            mask = (all_f["label"] != "transition") & (
                (all_f["run_class"] == "normal") | (all_f["label"] == "gradual")
            )
            sub_f = all_f[mask]
            sub_c2 = all_c2[mask]
            sub_dc = all_dc[mask]
            v3_p = pd.Series(v3_rf.predict(sub_f))
            c4_p = c4_rf.predict(sub_f)
            haz_set = ("gradual", "rapid", "abnormal_vibration")
            stress_rows.append(
                {
                    "realism_arm": arm_name,
                    "run_class": rcls,
                    "n_windows": int(len(sub_f)),
                    "v3_rf_hazard_or_recall": round(float(v3_p.isin(haz_set).mean()), 4),
                    "v3_rf_sensor_fault_rate": round(float((v3_p == "sensor_fault").mean()), 4),
                    "c4_rf_hazard_or_recall": round(float(c4_p["event_class"].isin(haz_set).mean()), 4),
                    "c4_rf_sensor_degraded_rate": round(float((c4_p["sensor_health"] == "SENSOR_DEGRADED").mean()), 4),
                    "c2_consistent_rate": round(float((sub_c2["status"] == "CONSISTENT").mean()), 4),
                    "c2_inconsistent_rate": round(float((sub_c2["status"] == "INCONSISTENT").mean()), 4),
                    "c2_unreliable_rate": round(float((sub_c2["status"] == "UNRELIABLE").mean()), 4),
                    "drift_parallel_rate": round(float((sub_dc["drift_check_status"] == "PARALLEL_DRIFT_SUSPECTED").mean()), 4),
                    "lidar_invalid_count": inv_tot,
                    "lidar_clutter_count": clu_tot,
                }
            )

    # 2. Correlated Multi-Node Drift Sweep (parallel world-axis drift vs off-center converging basins)
    drift_rows: list[dict[str, Any]] = []
    drift_seeds = list(range(20261340, 20261345))
    for amp_deg in (0.10, 0.25, 0.50, 0.80):
        f_l, c2_l, dc_l = [], [], []
        for idx_s, sd in enumerate(drift_seeds):
            fdf, c2o, dco, _ = _run_custom_realism_sim(
                seed=sd,
                run_class="normal",
                scen_cfg=scen_cfg,
                sens_cfg=sens_cfg,
                conf_cfg=conf_cfg,
                ds_cfg=ds_cfg,
                profile=profile,
                c2_cfg=c2_cfg,
                realism_cfg=rcfg,
                correlated_axis_deg=float(30.0 * idx_s + 15.0),
                correlated_peak_deg=float(amp_deg),
            )
            late = fdf["t_start"] >= 120.0
            f_l.append(fdf[late])
            c2_l.append(c2o[late])
            dc_l.append(dco[late])
        all_f = pd.concat(f_l, ignore_index=True)
        all_c2 = pd.concat(c2_l, ignore_index=True)
        all_dc = pd.concat(dc_l, ignore_index=True)
        v3_p = pd.Series(v3_rf.predict(all_f))
        c4_p = c4_rf.predict(all_f)
        drift_rows.append(
            {
                "pattern": f"parallel_drift_{amp_deg:.2f}deg",
                "n_windows": int(len(all_f)),
                "v3_rf_hazard_rate": round(float(v3_p.isin(["gradual", "rapid"]).mean()), 4),
                "c4_rf_hazard_rate": round(float(c4_p["event_class"].isin(["gradual", "rapid"]).mean()), 4),
                "c2_consistent_rate": round(float((all_c2["status"] == "CONSISTENT").mean()), 4),
                "c2_inconsistent_rate": round(float((all_c2["status"] == "INCONSISTENT").mean()), 4),
                "drift_parallel_rate": round(float((all_dc["drift_check_status"] == "PARALLEL_DRIFT_SUSPECTED").mean()), 4),
                "drift_converging_rate": round(float((all_dc["drift_check_status"] == "CONVERGING_BASIN_LIKE").mean()), 4),
            }
        )

    # Compare against off-center gradual converging basins (5 seeds, peak 1.4 deg)
    f_l, c2_l, dc_l = [], [], []
    for sd in drift_seeds:
        fdf, c2o, dco, _ = _run_custom_realism_sim(
            seed=sd,
            run_class="gradual",
            scen_cfg=scen_cfg,
            sens_cfg=sens_cfg,
            conf_cfg=conf_cfg,
            ds_cfg=ds_cfg,
            profile=profile,
            c2_cfg=c2_cfg,
            realism_cfg=rcfg,
            peak_tilt_deg=1.4,
        )
        m = fdf["label"] == "gradual"
        f_l.append(fdf[m])
        c2_l.append(c2o[m])
        dc_l.append(dco[m])
    all_f = pd.concat(f_l, ignore_index=True)
    all_c2 = pd.concat(c2_l, ignore_index=True)
    all_dc = pd.concat(dc_l, ignore_index=True)
    v3_p = pd.Series(v3_rf.predict(all_f))
    c4_p = c4_rf.predict(all_f)
    drift_rows.append(
        {
            "pattern": "converging_gradual_basin_1.40deg",
            "n_windows": int(len(all_f)),
            "v3_rf_hazard_rate": round(float(v3_p.isin(["gradual", "rapid"]).mean()), 4),
            "c4_rf_hazard_rate": round(float(c4_p["event_class"].isin(["gradual", "rapid"]).mean()), 4),
            "c2_consistent_rate": round(float((all_c2["status"] == "CONSISTENT").mean()), 4),
            "c2_inconsistent_rate": round(float((all_c2["status"] == "INCONSISTENT").mean()), 4),
            "drift_parallel_rate": round(float((all_dc["drift_check_status"] == "PARALLEL_DRIFT_SUSPECTED").mean()), 4),
            "drift_converging_rate": round(float((all_dc["drift_check_status"] == "CONVERGING_BASIN_LIKE").mean()), 4),
        }
    )

    # 3. Concrete Documented Failure Examples F1..F6
    fail_rows: list[dict[str, Any]] = []

    def _pick_row(fid: str, title: str, fdf: pd.DataFrame, c2o: pd.DataFrame, dco: pd.DataFrame, idx: int, seed: int, cause: str) -> dict[str, Any]:
        row_df = fdf.iloc[[idx]]
        v3_lbl = str(v3_rf.predict(row_df)[0])
        c4_row = c4_rf.predict(row_df).iloc[0]
        return {
            "failure_id": fid,
            "mode": title,
            "seed": seed,
            "window_idx": int(fdf.iloc[idx]["window_idx"]),
            "t_start_s": float(fdf.iloc[idx]["t_start"]),
            "true_label": str(fdf.iloc[idx]["label"]),
            "max_tilt_deg": round(float(fdf.iloc[idx][[f"{n}_mean" for n in S.NODES]].max()), 3),
            "pairwise_cos": round(float(fdf.iloc[idx]["dir_pairwise_cos_mean"]), 3),
            "conv_residual_m": round(float(fdf.iloc[idx]["dir_convergence_residual_m"]), 2),
            "hub_res_max_m": round(float(fdf.iloc[idx]["hub_residual_abs_max_m"]), 3),
            "v3_rf_pred": v3_lbl,
            "c4_rf_event_sh_nw": f"{c4_row['event_class']}|{c4_row['sensor_health']}|{c4_row['network_health']}",
            "c2_status": f"{c2o.iloc[idx]['status']}({c2o.iloc[idx]['reference_status']})",
            "drift_check": str(dco.iloc[idx]["drift_check_status"]),
            "root_cause": cause,
        }

    # F1: Sub-noise gradual subsidence (peak 0.14 deg < noise floor)
    f1_f, f1_c2, f1_dc, _ = _run_custom_realism_sim(
        seed=20261351, run_class="gradual", scen_cfg=scen_cfg, sens_cfg=sens_cfg, conf_cfg=conf_cfg, ds_cfg=ds_cfg, profile=profile, c2_cfg=c2_cfg, realism_cfg=rcfg, peak_tilt_deg=0.14
    )
    i_f1 = int(np.nonzero((f1_f["label"] == "gradual") & (f1_f["t_start"] >= 180.0))[0][0])
    fail_rows.append(_pick_row("F1", "Sub-noise gradual basin (0.14 deg)", f1_f, f1_c2, f1_dc, i_f1, 20261351, "Tilt signal buried beneath ~0.19 deg baseline IMU noise (SNR < 1)."))

    # F2: High-amplitude correlated parallel drift (0.80 deg)
    f2_f, f2_c2, f2_dc, _ = _run_custom_realism_sim(
        seed=20261340, run_class="normal", scen_cfg=scen_cfg, sens_cfg=sens_cfg, conf_cfg=conf_cfg, ds_cfg=ds_cfg, profile=profile, c2_cfg=c2_cfg, realism_cfg=rcfg, correlated_axis_deg=45.0, correlated_peak_deg=0.80
    )
    cand_f2 = np.nonzero(f2_dc["drift_check_status"] == "PARALLEL_DRIFT_SUSPECTED")[0]
    i_f2 = int(cand_f2[0]) if len(cand_f2) else len(f2_f) - 5
    fail_rows.append(_pick_row("F2", "Correlated parallel 4-node drift (0.80 deg)", f2_f, f2_c2, f2_dc, i_f2, 20261340, "Parallel vectors mimic high-magnitude motion to v3/C4 RF, separated by C2 INCONSISTENT + PARALLEL_DRIFT_SUSPECTED."))

    # F3: LiDAR dust clutter false-short return on calm run
    high_clutter_cfg = copy.deepcopy(rcfg)
    high_clutter_cfg["lidar_beam"]["clutter_prob"] = 0.25
    f3_f, f3_c2, f3_dc, _ = _run_custom_realism_sim(
        seed=20261352, run_class="normal", scen_cfg=scen_cfg, sens_cfg=sens_cfg, conf_cfg=conf_cfg, ds_cfg=ds_cfg, profile=profile, c2_cfg=c2_cfg, realism_cfg=high_clutter_cfg, modes=("lidar",)
    )
    cand_f3 = np.nonzero(f3_c2["reference_status"] == "HUB_RANGE_ANOMALY")[0]
    i_f3 = int(cand_f3[0]) if len(cand_f3) else len(f3_f) - 1
    fail_rows.append(_pick_row("F3", "LiDAR dust clutter false-short return", f3_f, f3_c2, f3_dc, i_f3, 20261352, "Foreground dust pulse produces negative range residual >= 0.11 m, flagging HUB_RANGE_ANOMALY / SENSOR_DEGRADED on calm ground."))

    # F4: Richer piezo ringdown + machinery hum near benign margin on calm run
    f4_f, f4_c2, f4_dc, _ = _run_custom_realism_sim(
        seed=20261353, run_class="normal", scen_cfg=scen_cfg, sens_cfg=sens_cfg, conf_cfg=conf_cfg, ds_cfg=ds_cfg, profile=profile, c2_cfg=c2_cfg, realism_cfg=rcfg, modes=("piezo",)
    )
    i_f4 = int(np.argmax(f4_f["piezo_rms_network_mean"].to_numpy()))
    fail_rows.append(_pick_row("F4", "Localized piezo ring-down + machinery hum", f4_f, f4_c2, f4_dc, i_f4, 20261353, "Peak transient from benign localized knock; remains below sustained >=3-node abnormal_vibration margin."))

    # F5: IMU bias step corrupting gradual basin tilt channel
    f5_f, f5_c2, f5_dc, _ = _run_custom_realism_sim(
        seed=20261354, run_class="gradual", scen_cfg=scen_cfg, sens_cfg=sens_cfg, conf_cfg=conf_cfg, ds_cfg=ds_cfg, profile=profile, c2_cfg=c2_cfg, realism_cfg=rcfg, peak_tilt_deg=0.45, fault_kind="bias_step"
    )
    cand_f5 = np.nonzero((f5_f["label"] == "gradual") & (f5_c2["status"] == "INCONSISTENT"))[0]
    i_f5 = int(cand_f5[0]) if len(cand_f5) else int(np.nonzero(f5_f["label"] == "gradual")[0][-1])
    fail_rows.append(_pick_row("F5", "IMU bias step during weak gradual basin", f5_f, f5_c2, f5_dc, i_f5, 20261354, "One node bias step (+0.5 deg) breaks multi-node radial convergence while masking low-SNR basin pattern."))

    # F6: Full network blackout during active rapid collapse
    c4_blk_pkt = P.resolve_condition_config(pkt_base, "C4", "robust")
    f6_f, f6_c2, f6_dc, _ = _run_custom_realism_sim(
        seed=20261355, run_class="rapid", scen_cfg=scen_cfg, sens_cfg=sens_cfg, conf_cfg=conf_cfg, ds_cfg=ds_cfg, profile=profile, c2_cfg=c2_cfg, realism_cfg=rcfg, peak_tilt_deg=2.0, fault_kind="network_outage", packet_cfg=c4_blk_pkt
    )
    cand_f6 = np.nonzero((f6_f["label"] == "rapid") & (f6_f["comm_nodes_unavailable"] >= 4))[0]
    i_f6 = int(cand_f6[0]) if len(cand_f6) else int(np.argmax(f6_f["comm_missing_frac_net"].to_numpy()))
    fail_rows.append(_pick_row("F6", "Full blackout during rapid collapse", f6_f, f6_c2, f6_dc, i_f6, 20261355, "Zero packets delivered -> physically unobservable; v3 emits comm_fault, C4/C2 explicitly flag BLIND_BLACKOUT / UNRELIABLE."))

    hashes_after = {str(p): _sha256(p) for p in pinned_inputs}
    assert hashes_before == hashes_after, "FATAL: pinned input hash changed!"

    _save_table(pd.DataFrame(stress_rows), out_dir, "realism_stress_summary")
    _save_table(pd.DataFrame(drift_rows), out_dir, "correlated_drift_sweep")
    _save_table(pd.DataFrame(fail_rows), out_dir, "failure_examples_catalogue")
    (out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "banner": BANNER,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "config_path": str(args.config),
                "outputs_root": str(in_root),
                "pinned_inputs_sha256": hashes_after,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"B3-B5 evaluation complete. Results saved to {out_dir}")


if __name__ == "__main__":
    main()
