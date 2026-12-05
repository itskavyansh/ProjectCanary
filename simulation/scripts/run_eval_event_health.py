"""Evaluation runner for C4 Separate Event and Health Outputs (SYNTHETIC / SIMULATION).

Fits `c4_rule`, `c4_lr`, `c4_rf_vA`, and `c4_rf_vB` strictly on `train`/`val` splits,
and compares them side-by-side against frozen 6-class v3 models (`v3_threshold_rule`,
`v3_logistic_regression`, `v3_random_forest`) across clean cohorts (`test`,
`shifted_test`, `broad_basin`), compound `stress` scenarios, hub-vs-IMU & outage splits,
and `C0..C4` (`naive`/`robust`) packet-layer replays.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    confounders as cf,
    dataset as ds,
    engine,
    event_health as eh,
    packets as P,
    sensors as S,
)

BANNER = "SYNTHETIC / SIMULATION. Decoupled event/health evaluation, not field-validated."
HUB_FAULT_TYPES = frozenset({"motor_stall", "wrong_dwell_position", "stale_readings", "hub_self_motion"})
IMU_FAULT_TYPES = frozenset(
    {"bias_step", "slow_drift", "stuck_at", "isolated_spikes", "intermittent_disconnect", "implausible_reading"}
)
EVENT_ONLY = ("normal", "gradual", "rapid", "abnormal_vibration")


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


def _predict_unified(model_name: str, model_obj: Any, df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Return uniform prediction columns for either frozen 6-class v3 or C4 models."""
    obs = eh.compute_event_observability(df, cfg)
    if model_name.startswith("v3_"):
        raw = pd.Series(model_obj.predict(df), index=df.index, dtype=object).astype(str)
        ev = raw.where(raw.isin(EVENT_ONLY), "normal")
        sh = np.where(raw == "sensor_fault", eh.SensorHealthStatus.SENSOR_DEGRADED, eh.SensorHealthStatus.OK)
        nw = np.where(raw == "comm_fault", eh.NetworkHealthStatus.NETWORK_DEGRADED, eh.NetworkHealthStatus.OK)
        return pd.DataFrame(
            {
                "raw_pred": raw.to_numpy(dtype=object),
                "event_class": ev.to_numpy(dtype=object),
                "sensor_health": sh,
                "network_health": nw,
                "event_observability": obs,
            },
            index=df.index,
        )
    out = model_obj.predict(df)
    return pd.DataFrame(
        {
            "raw_pred": out["event_class"].to_numpy(dtype=object),
            "event_class": out["event_class"].to_numpy(dtype=object),
            "sensor_health": out["sensor_health"].to_numpy(dtype=object),
            "network_health": out["network_health"].to_numpy(dtype=object),
            "event_observability": out["event_observability"].to_numpy(dtype=object),
        },
        index=df.index,
    )


def _recall_for_class(y_true: np.ndarray, y_pred: np.ndarray, cls_name: str) -> float:
    mask = y_true == cls_name
    if not mask.any():
        return np.nan
    return round(float((y_pred[mask] == cls_name).mean()), 4)


def _summarize_clean_slice(
    df: pd.DataFrame, gt: pd.DataFrame, pred: pd.DataFrame, meta: dict[str, Any], include_health: bool = True
) -> dict[str, Any]:
    tr_mask = ~gt["is_transition"].to_numpy()
    if not tr_mask.any():
        return {**meta, "n_windows": 0}
    yt_ev = gt.loc[tr_mask, "y_event"].to_numpy()
    yp_ev = pred.loc[tr_mask, "event_class"].to_numpy()
    present_classes = [c for c in EVENT_ONLY if (yt_ev == c).any()]
    ev_f1 = float(f1_score(yt_ev, yp_ev, labels=present_classes, average="macro", zero_division=0))

    rcls = df.loc[tr_mask, "run_class"].to_numpy()
    norm_run = rcls == "normal"
    norm_false_hazard = float((yp_ev[norm_run] != "normal").mean()) if norm_run.any() else np.nan

    row: dict[str, Any] = {
        **meta,
        "n_windows": int(tr_mask.sum()),
        "event_macro_f1": round(ev_f1, 4),
        "gradual_recall": _recall_for_class(yt_ev, yp_ev, "gradual"),
        "rapid_recall": _recall_for_class(yt_ev, yp_ev, "rapid"),
        "abn_vib_recall": _recall_for_class(yt_ev, yp_ev, "abnormal_vibration"),
        "normal_false_hazard_rate": round(norm_false_hazard, 4) if not np.isnan(norm_false_hazard) else np.nan,
    }
    if include_health:
        yt_sh = gt.loc[tr_mask, "y_sensor_bin"].to_numpy()
        yp_sh = (pred.loc[tr_mask, "sensor_health"].to_numpy() == eh.SensorHealthStatus.SENSOR_DEGRADED).astype(int)
        yt_nw = gt.loc[tr_mask, "y_network_bin"].to_numpy()
        yp_nw = (pred.loc[tr_mask, "network_health"].to_numpy() != eh.NetworkHealthStatus.OK).astype(int)
        sh_f1 = float(f1_score(yt_sh, yp_sh, zero_division=0)) if yt_sh.any() else np.nan
        nw_f1 = float(f1_score(yt_nw, yp_nw, zero_division=0)) if yt_nw.any() else np.nan
        row.update(
            {
                "sensor_health_f1": round(sh_f1, 4) if not np.isnan(sh_f1) else np.nan,
                "sensor_degraded_recall": round(float(yp_sh[yt_sh == 1].mean()), 4) if (yt_sh == 1).any() else np.nan,
                "normal_false_sensor_rate": round(float(yp_sh[norm_run].mean()), 4) if norm_run.any() else np.nan,
                "network_health_f1": round(nw_f1, 4) if not np.isnan(nw_f1) else np.nan,
                "network_degraded_recall": round(float(yp_nw[yt_nw == 1].mean()), 4) if (yt_nw == 1).any() else np.nan,
                "normal_false_network_rate": round(float(yp_nw[norm_run].mean()), 4) if norm_run.any() else np.nan,
            }
        )
    else:
        row.update(
            {
                "sensor_health_f1": np.nan,
                "sensor_degraded_recall": np.nan,
                "normal_false_sensor_rate": round(
                    float((pred.loc[tr_mask, "sensor_health"].to_numpy()[norm_run] == eh.SensorHealthStatus.SENSOR_DEGRADED).mean()), 4
                )
                if norm_run.any()
                else np.nan,
                "network_health_f1": np.nan,
                "network_degraded_recall": np.nan,
                "normal_false_network_rate": round(
                    float((pred.loc[tr_mask, "network_health"].to_numpy()[norm_run] != eh.NetworkHealthStatus.OK).mean()), 4
                )
                if norm_run.any()
                else np.nan,
            }
        )
    return row


def _summarize_compound_slice(
    gt: pd.DataFrame, pred: pd.DataFrame, mask: np.ndarray, meta: dict[str, Any]
) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {**meta, "n_windows": 0}
    yt_ev = gt.loc[mask, "y_event"].to_numpy()
    yp_ev = pred.loc[mask, "event_class"].to_numpy()
    raw_p = pred.loc[mask, "raw_pred"].to_numpy()
    yp_sh = pred.loc[mask, "sensor_health"].to_numpy()
    yt_sh = gt.loc[mask, "y_sensor_health"].to_numpy()
    yp_nw_bad = pred.loc[mask, "network_health"].to_numpy() != eh.NetworkHealthStatus.OK
    yt_nw_bad = gt.loc[mask, "y_network_bin"].to_numpy() == 1
    obs = pred.loc[mask, "event_observability"].to_numpy()

    ev_ok = yp_ev == yt_ev
    sh_ok = yp_sh == yt_sh
    nw_ok = yp_nw_bad == yt_nw_bad
    joint_ok = ev_ok & sh_ok & nw_ok

    return {
        **meta,
        "n_windows": n,
        "event_acc_or_recall": round(float(ev_ok.mean()), 4),
        "false_physical_hazard_rate": round(float(((yt_ev == "normal") & (yp_ev != "normal")).mean()), 4),
        "comm_mask_rate": round(float((raw_p == "comm_fault").mean()), 4),
        "sf_mask_rate": round(float((raw_p == "sensor_fault").mean()), 4),
        "sensor_health_recall": round(float((yp_sh[yt_sh == eh.SensorHealthStatus.SENSOR_DEGRADED] == eh.SensorHealthStatus.SENSOR_DEGRADED).mean()), 4)
        if (yt_sh == eh.SensorHealthStatus.SENSOR_DEGRADED).any()
        else np.nan,
        "network_health_recall": round(float(yp_nw_bad[yt_nw_bad].mean()), 4) if yt_nw_bad.any() else np.nan,
        "joint_all_3_correct": round(float(joint_ok.mean()), 4),
        "frac_partial_coverage": round(float((obs == eh.EventObservability.PARTIAL_COVERAGE).mean()), 4),
        "frac_blind_blackout": round(float((obs == eh.EventObservability.BLIND_BLACKOUT).mean()), 4),
    }


def _summarize_packet_arm(
    df: pd.DataFrame, gt: pd.DataFrame, pred: pd.DataFrame, snr_arr: np.ndarray, cond: str, mode: str, model_name: str
) -> dict[str, Any]:
    tr_mask = ~gt["is_transition"].to_numpy()
    yt_ev = gt.loc[tr_mask, "y_event"].to_numpy()
    yp_ev = pred.loc[tr_mask, "event_class"].to_numpy()
    raw_p = pred.loc[tr_mask, "raw_pred"].to_numpy()
    yp_sh = pred.loc[tr_mask, "sensor_health"].to_numpy()
    yp_nw = pred.loc[tr_mask, "network_health"].to_numpy()
    obs = pred.loc[tr_mask, "event_observability"].to_numpy()
    rcls = df.loc[tr_mask, "run_class"].to_numpy()
    snr_tr = snr_arr[tr_mask]

    ev_f1 = float(f1_score(yt_ev, yp_ev, labels=list(EVENT_ONLY), average="macro", zero_division=0))
    grad_hi = (yt_ev == "gradual") & (snr_tr >= 2.0)
    rap_hi = (yt_ev == "rapid") & (snr_tr >= 2.0)
    abn_m = yt_ev == "abnormal_vibration"
    ev_active = yt_ev != "normal"
    norm_run = rcls == "normal"

    return {
        "condition": cond,
        "gateway_mode": mode,
        "model": model_name,
        "n_windows": int(tr_mask.sum()),
        "event_macro_f1": round(ev_f1, 4),
        "gradual_recall_snr_ge2": round(float((yp_ev[grad_hi] == "gradual").mean()), 4) if grad_hi.any() else np.nan,
        "rapid_recall_snr_ge2": round(float((yp_ev[rap_hi] == "rapid").mean()), 4) if rap_hi.any() else np.nan,
        "abn_vib_recall": round(float((yp_ev[abn_m] == "abnormal_vibration").mean()), 4) if abn_m.any() else np.nan,
        "comm_mask_rate_on_events": round(float((raw_p[ev_active] == "comm_fault").mean()), 4) if ev_active.any() else 0.0,
        "normal_false_hazard_rate": round(float((yp_ev[norm_run] != "normal").mean()), 4) if norm_run.any() else np.nan,
        "normal_false_sensor_rate": round(
            float((yp_sh[norm_run] == eh.SensorHealthStatus.SENSOR_DEGRADED).mean()), 4
        )
        if norm_run.any()
        else np.nan,
        "frac_network_degraded_or_blackout": round(float((yp_nw != eh.NetworkHealthStatus.OK).mean()), 4),
        "frac_blind_blackout": round(float((obs == eh.EventObservability.BLIND_BLACKOUT).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "event_health_default.yaml"))
    ap.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval_event_health"))
    args = ap.parse_args()

    cfg = eh.load_event_health_config(args.config)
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
        in_root / "datasets_v3" / "manifest.csv",
        in_root / "datasets_v3" / "features_train.csv",
        in_root / "datasets_v3" / "features_val.csv",
        in_root / "datasets_v3" / "features_test.csv",
        in_root / "datasets_v3" / "features_shifted_test.csv",
        in_root / "datasets_v3" / "features_stress.csv",
        in_root / "datasets_v3" / "features_broad_basin.csv",
        in_root / "eval_v3" / "trained_models_v3.pkl",
    ]
    for p in pinned_inputs:
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen input missing: {p}")
    hashes_before = {str(p): _sha256(p) for p in pinned_inputs}

    train_df = pd.read_csv(in_root / "datasets_v3" / "features_train.csv")
    val_df = pd.read_csv(in_root / "datasets_v3" / "features_val.csv")
    man_v3 = pd.read_csv(in_root / "datasets_v3" / "manifest.csv")
    snr_map = dict(zip(man_v3["simulation_id"], man_v3["snr_vs_imu_noise"]))
    fault_map = dict(zip(man_v3["simulation_id"], man_v3["fault_types"].fillna("")))

    with (in_root / "eval_v3" / "trained_models_v3.pkl").open("rb") as fh:
        v3_models = pickle.load(fh)

    c4_models = {
        "c4_rule": eh.fit_decoupled_rule(train_df, val_df, cfg),
        "c4_lr": eh.fit_decoupled_lr(train_df, val_df, cfg),
        "c4_rf_vA": eh.fit_decoupled_rf(train_df, val_df, cfg, augment_missingness=False),
        "c4_rf_vB": eh.fit_decoupled_rf(train_df, val_df, cfg, augment_missingness=True),
    }

    val_rows = []
    for mname, mobj in c4_models.items():
        val_rows.append(
            {
                "model": mname,
                **mobj.val_summary,
                "params_json": json.dumps(
                    mobj.best_params if hasattr(mobj, "best_params") else mobj.event_thresholds,
                    sort_keys=True,
                ),
            }
        )

    all_models: list[tuple[str, Any]] = [
        ("v3_threshold_rule", v3_models["threshold_rule"]),
        ("v3_logistic_regression", v3_models["logistic_regression"]),
        ("v3_random_forest", v3_models["random_forest"]),
        *list(c4_models.items()),
    ]

    # 1. Clean & shifted cohorts (test all/SNR>=2, shifted_test, broad_basin)
    clean_rows: list[dict[str, Any]] = []
    for cohort_name, fname in [
        ("test", "features_test.csv"),
        ("shifted_test", "features_shifted_test.csv"),
        ("broad_basin", "features_broad_basin.csv"),
    ]:
        df_c = pd.read_csv(in_root / "datasets_v3" / fname)
        gt_c = eh.decompose_ground_truth(df_c)
        snr_c = df_c["simulation_id"].map(snr_map).to_numpy(dtype=float)
        hi_mask = (df_c["run_class"].isin(["normal", "abnormal_vibration", "sensor_fault", "comm_fault"]) | (snr_c >= 2.0)).to_numpy()
        inc_health = cohort_name != "broad_basin"

        for mname, mobj in all_models:
            pred_c = _predict_unified(mname, mobj, df_c, cfg)
            clean_rows.append(
                _summarize_clean_slice(df_c, gt_c, pred_c, {"cohort": cohort_name, "subgroup": "all", "model": mname}, include_health=inc_health)
            )
            if cohort_name in ("test", "broad_basin"):
                clean_rows.append(
                    _summarize_clean_slice(
                        df_c[hi_mask],
                        gt_c[hi_mask],
                        pred_c[hi_mask],
                        {"cohort": cohort_name, "subgroup": "SNR>=2_plus_nonbasin", "model": mname},
                        include_health=inc_health,
                    )
                )

    # 2. Compound stress cohort + hub-vs-IMU / partial-vs-outage splits
    df_st = pd.read_csv(in_root / "datasets_v3" / "features_stress.csv")
    gt_st = eh.decompose_ground_truth(df_st)
    ft_st = df_st["simulation_id"].map(fault_map).fillna("").to_numpy()
    lset_st = df_st["label_set"].fillna("").astype(str).to_numpy()
    non_trans = ~gt_st["is_transition"].to_numpy()

    compound_labels = [
        "gradual|comm_fault",
        "rapid|comm_fault",
        "abnormal_vibration|comm_fault",
        "gradual|sensor_fault",
        "rapid|sensor_fault",
        "abnormal_vibration|sensor_fault",
        "sensor_fault|comm_fault",
    ]
    stress_rows: list[dict[str, Any]] = []
    fault_split_rows: list[dict[str, Any]] = []

    for mname, mobj in all_models:
        pred_st = _predict_unified(mname, mobj, df_st, cfg)
        obs_st = pred_st["event_observability"].to_numpy()
        for clbl in compound_labels:
            cmask = non_trans & (lset_st == clbl)
            stress_rows.append(_summarize_compound_slice(gt_st, pred_st, cmask, {"label_set": clbl, "subset": "all", "model": mname}))
            if clbl.endswith("|comm_fault") and not clbl.startswith("sensor_fault"):
                stress_rows.append(
                    _summarize_compound_slice(
                        gt_st,
                        pred_st,
                        cmask & (obs_st != eh.EventObservability.BLIND_BLACKOUT),
                        {"label_set": clbl, "subset": "non_blackout", "model": mname},
                    )
                )
                stress_rows.append(
                    _summarize_compound_slice(
                        gt_st,
                        pred_st,
                        cmask & (obs_st == eh.EventObservability.BLIND_BLACKOUT),
                        {"label_set": clbl, "subset": "blackout_only", "model": mname},
                    )
                )

        # Breakdown: event|sensor_fault -> hub_lidar_fault vs imu_fault
        sf_ev_mask = non_trans & np.isin(lset_st, ["gradual|sensor_fault", "rapid|sensor_fault", "abnormal_vibration|sensor_fault"])
        hub_m = sf_ev_mask & np.isin(ft_st, list(HUB_FAULT_TYPES))
        imu_m = sf_ev_mask & np.isin(ft_st, list(IMU_FAULT_TYPES))
        fault_split_rows.append(_summarize_compound_slice(gt_st, pred_st, hub_m, {"group": "event|sensor_fault", "fault_subtype": "hub_lidar_fault", "model": mname}))
        fault_split_rows.append(_summarize_compound_slice(gt_st, pred_st, imu_m, {"group": "event|sensor_fault", "fault_subtype": "imu_fault", "model": mname}))

        # Breakdown: event|comm_fault -> partial_comm_fault vs network_outage
        cf_ev_mask = non_trans & np.isin(lset_st, ["gradual|comm_fault", "rapid|comm_fault", "abnormal_vibration|comm_fault"])
        out_m = cf_ev_mask & (ft_st == "network_outage")
        part_m = cf_ev_mask & (ft_st != "network_outage")
        fault_split_rows.append(_summarize_compound_slice(gt_st, pred_st, part_m, {"group": "event|comm_fault", "fault_subtype": "partial_comm_fault", "model": mname}))
        fault_split_rows.append(_summarize_compound_slice(gt_st, pred_st, out_m, {"group": "event|comm_fault", "fault_subtype": "network_outage", "model": mname}))

    # 3. Packet-layer replay across C0..C4 (naive & robust) on frozen test specs
    scen_cfg = engine.load_config(ROOT / "configs" / "scenario_default.yaml")
    sens_cfg = S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml")
    conf_cfg = cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml")
    ds_cfg = ds.load_dataset_config(ROOT / "configs" / "dataset_default.yaml")
    profile = S.load_noise_profile(ROOT / "configs" / "noise_profile.json")
    pkt_base = P.load_packet_config(ROOT / "configs" / "packets_default.yaml")
    test_specs = [sp for sp in ds.build_run_specs(ds_cfg, scen_cfg) if sp["split"] == "test"]

    pkt_eval_arms = [("C0", "flag_off", P.resolve_condition_config(pkt_base, "C0"))] + [
        (c, m, P.resolve_condition_config(pkt_base, c, m))
        for c in ("C1", "C2", "C3", "C4")
        for m in ("naive", "robust")
    ]
    packet_rows: list[dict[str, Any]] = []
    for cond, mode, pcfg in pkt_eval_arms:
        frames = [
            ds.generate_one_run(sp, scen_cfg, sens_cfg, conf_cfg, ds_cfg, profile, packet_cfg=pcfg)[2]
            for sp in test_specs
        ]
        all_f = pd.concat(frames, ignore_index=True)
        gt_p = eh.decompose_ground_truth(all_f)
        snr_p = all_f["simulation_id"].map(snr_map).to_numpy(dtype=float)
        for mname, mobj in all_models:
            pred_p = _predict_unified(mname, mobj, all_f, cfg)
            packet_rows.append(_summarize_packet_arm(all_f, gt_p, pred_p, snr_p, cond, mode, mname))

    hashes_after = {str(p): _sha256(p) for p in pinned_inputs}
    assert hashes_before == hashes_after, "FATAL: pinned input hash changed during C4 evaluation!"

    _save_table(pd.DataFrame(val_rows), out_dir, "event_health_val_selection")
    _save_table(pd.DataFrame(clean_rows), out_dir, "event_health_clean_cohorts")
    _save_table(pd.DataFrame(stress_rows), out_dir, "event_health_stress_compounds")
    _save_table(pd.DataFrame(fault_split_rows), out_dir, "event_health_stress_fault_split")
    _save_table(pd.DataFrame(packet_rows), out_dir, "event_health_packet_conditions")

    meta = {
        "banner": BANNER,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config),
        "outputs_root": str(in_root),
        "pinned_inputs_sha256": hashes_after,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"C4 evaluation complete. Results saved to {out_dir}")


if __name__ == "__main__":
    main()
