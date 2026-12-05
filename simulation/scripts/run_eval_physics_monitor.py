"""Evaluation runner for C2 independent physics-consistency monitor (SYNTHETIC / SIMULATION).

Evaluates `canary_sim/physics_monitor.py` against frozen synthetic cohorts (`test`,
`shifted_test`, `stress`, `broad_basin`, `eval_shape_mismatch`) and packet-layer replays
(`C0`..`C4` in `naive` and `robust` modes) without modifying any frozen dataset, feature,
model, or operating point.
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
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    confounders as cf,
    dataset as ds,
    engine,
    packets as P,
    physics_monitor as pm,
    sensors as S,
)

BANNER = "SYNTHETIC / SIMULATION. Independent physics-consistency diagnostic, not field-validated."


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summarize_group(df: pd.DataFrame, meta_cols: dict[str, Any]) -> dict[str, Any]:
    n = len(df)
    if n == 0:
        return {**meta_cols, "n_windows": 0}
    st = df["status"]
    ref = df["reference_status"]
    reasons = df["unreliable_reasons"].fillna("")
    scores = df["consistency_score"].dropna()
    return {
        **meta_cols,
        "n_windows": int(n),
        "frac_quiet": round(float((st == pm.ConsistencyStatus.QUIET).mean()), 4),
        "frac_consistent": round(float((st == pm.ConsistencyStatus.CONSISTENT).mean()), 4),
        "frac_inconsistent": round(float((st == pm.ConsistencyStatus.INCONSISTENT).mean()), 4),
        "frac_unreliable": round(float((st == pm.ConsistencyStatus.UNRELIABLE).mean()), 4),
        "frac_moving_ref": round(float((ref == pm.ReferenceStatus.MOVING_REFERENCE).mean()), 4),
        "frac_hub_anomaly": round(float((ref == pm.ReferenceStatus.HUB_RANGE_ANOMALY).mean()), 4),
        "frac_stale_ref": round(float(reasons.str.contains("STALE_REFERENCE").mean()), 4),
        "frac_insufficient_nodes": round(float(reasons.str.contains("INSUFFICIENT_ACTIVE_NODES").mean()), 4),
        "frac_high_loss": round(float(reasons.str.contains("HIGH_PACKET_LOSS").mean()), 4),
        "mean_consistency_score": round(float(scores.mean()), 4) if len(scores) else np.nan,
    }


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "physics_monitor_default.yaml"))
    ap.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval_physics_monitor"))
    args = ap.parse_args()

    cfg = pm.load_physics_monitor_config(args.config)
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
        in_root / "datasets_v3" / "features_test.csv",
        in_root / "datasets_v3" / "features_shifted_test.csv",
        in_root / "datasets_v3" / "features_stress.csv",
        in_root / "datasets_v3" / "features_broad_basin.csv",
        in_root / "eval_shape_mismatch" / "manifest.csv",
        in_root / "eval_shape_mismatch" / "window_features.csv",
    ]
    for p in pinned_inputs:
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen input missing: {p}")
    hashes_before = {str(p): _sha256(p) for p in pinned_inputs}

    man_v3 = pd.read_csv(in_root / "datasets_v3" / "manifest.csv")
    cohort_rows: list[dict[str, Any]] = []
    fault_rows: list[dict[str, Any]] = []

    for cohort_name, fname in [
        ("test", "features_test.csv"),
        ("shifted_test", "features_shifted_test.csv"),
        ("stress", "features_stress.csv"),
        ("broad_basin", "features_broad_basin.csv"),
    ]:
        fdf = pd.read_csv(in_root / "datasets_v3" / fname)
        res = pm.evaluate_features_physics(fdf, cfg)
        joined = res.merge(
            fdf[["simulation_id", "window_idx", "run_class", "label"]],
            on=["simulation_id", "window_idx"],
            how="left",
        ).merge(
            man_v3[["simulation_id", "conditions", "snr_vs_imu_noise", "fault_types"]],
            on="simulation_id",
            how="left",
        )
        active_ev = joined[
            (joined["label"] != "transition")
            & ((joined["run_class"] == "normal") | (joined["label"] != "normal"))
        ]

        for rcls, g in active_ev.groupby("run_class"):
            cohort_rows.append(_summarize_group(g, {"cohort": cohort_name, "slice": str(rcls), "subgroup": "all"}))
            if rcls in ("gradual", "rapid"):
                cohort_rows.append(
                    _summarize_group(g[g["snr_vs_imu_noise"] >= 2.0], {"cohort": cohort_name, "slice": str(rcls), "subgroup": "SNR>=2"})
                )
                cohort_rows.append(
                    _summarize_group(g[g["snr_vs_imu_noise"] < 2.0], {"cohort": cohort_name, "slice": str(rcls), "subgroup": "SNR<2"})
                )
        if cohort_name == "stress":
            for cond_lbl, g in active_ev.groupby("conditions"):
                cohort_rows.append(_summarize_group(g, {"cohort": "stress_combo", "slice": str(cond_lbl), "subgroup": "active"}))
        if cohort_name == "test":
            for rcls in ("sensor_fault", "comm_fault"):
                sub = active_ev[active_ev["run_class"] == rcls]
                for ft, g in sub.groupby("fault_types"):
                    fault_rows.append(_summarize_group(g, {"run_class": rcls, "fault_type": str(ft), "subset": "all_active"}))
                    supra = g[g["status"].isin([pm.ConsistencyStatus.CONSISTENT, pm.ConsistencyStatus.INCONSISTENT])]
                    fault_rows.append(_summarize_group(supra, {"run_class": rcls, "fault_type": str(ft), "subset": "supra_threshold"}))

    # Shape mismatch cohort
    man_sh = pd.read_csv(in_root / "eval_shape_mismatch" / "manifest.csv")
    fdf_sh = pd.read_csv(in_root / "eval_shape_mismatch" / "window_features.csv")
    res_sh = pm.evaluate_features_physics(fdf_sh, cfg)
    joined_sh = res_sh.merge(
        fdf_sh[["simulation_id", "window_idx", "run_class", "label"]],
        on=["simulation_id", "window_idx"],
        how="left",
    ).merge(
        man_sh[["simulation_id", "shape", "snr_vs_imu_noise"]],
        on="simulation_id",
        how="left",
    )
    active_sh = joined_sh[(joined_sh["label"] != "transition") & ((joined_sh["shape"] == "none") | (joined_sh["label"] != "normal"))]
    shape_rows: list[dict[str, Any]] = []
    for shp, g in active_sh.groupby("shape"):
        shape_rows.append(_summarize_group(g, {"shape": str(shp), "subgroup": "all_active"}))
        if shp != "none":
            shape_rows.append(_summarize_group(g[g["snr_vs_imu_noise"] >= 2.0], {"shape": str(shp), "subgroup": "SNR>=2"}))

    # Packet-layer replay across C0..C4 (naive & robust) on frozen test specs
    scen_cfg = engine.load_config(ROOT / "configs" / "scenario_default.yaml")
    sens_cfg = S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml")
    conf_cfg = cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml")
    ds_cfg = ds.load_dataset_config(ROOT / "configs" / "dataset_default.yaml")
    profile = S.load_noise_profile(ROOT / "configs" / "noise_profile.json")
    pkt_base = P.load_packet_config(ROOT / "configs" / "packets_default.yaml")
    test_specs = [sp for sp in ds.build_run_specs(ds_cfg, scen_cfg) if sp["split"] == "test"]
    snr_map = dict(zip(man_v3["simulation_id"], man_v3["snr_vs_imu_noise"]))

    pkt_eval_arms = [("C0", "flag_off", P.resolve_condition_config(pkt_base, "C0"))] + [
        (c, m, P.resolve_condition_config(pkt_base, c, m))
        for c in ("C1", "C2", "C3", "C4")
        for m in ("naive", "robust")
    ]
    packet_rows: list[dict[str, Any]] = []
    for cond, mode, pcfg in pkt_eval_arms:
        frames = []
        for sp in test_specs:
            _, _, fdf_r = ds.generate_one_run(sp, scen_cfg, sens_cfg, conf_cfg, ds_cfg, profile, packet_cfg=pcfg)
            frames.append(fdf_r)
        all_f = pd.concat(frames, ignore_index=True)
        res_p = pm.evaluate_features_physics(all_f, cfg).merge(
            all_f[["simulation_id", "window_idx", "run_class", "label"]],
            on=["simulation_id", "window_idx"],
            how="left",
        )
        res_p["snr_vs_imu_noise"] = res_p["simulation_id"].map(snr_map)
        tr_p = res_p[res_p["label"] != "transition"]
        packet_rows.append(_summarize_group(tr_p[tr_p["run_class"] == "normal"], {"condition": cond, "gateway_mode": mode, "subset": "normal"}))
        basin_hi = tr_p[tr_p["label"].isin(["gradual", "rapid"]) & (tr_p["snr_vs_imu_noise"] >= 2.0)]
        packet_rows.append(_summarize_group(basin_hi, {"condition": cond, "gateway_mode": mode, "subset": "basin_SNR>=2"}))
        packet_rows.append(_summarize_group(tr_p[tr_p["label"] != "normal"], {"condition": cond, "gateway_mode": mode, "subset": "all_active_events"}))

    hashes_after = {str(p): _sha256(p) for p in pinned_inputs}
    assert hashes_before == hashes_after, "FATAL: pinned input hash changed!"

    _save_table(pd.DataFrame(cohort_rows), out_dir, "physics_cohort_summary")
    _save_table(pd.DataFrame(fault_rows), out_dir, "physics_fault_breakdown")
    _save_table(pd.DataFrame(shape_rows), out_dir, "physics_shape_mismatch")
    _save_table(pd.DataFrame(packet_rows), out_dir, "physics_packet_conditions")

    meta = {
        "banner": BANNER,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config),
        "outputs_root": str(in_root),
        "pinned_inputs_sha256": hashes_after,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"C2 evaluation complete. Results saved to {out_dir}")


if __name__ == "__main__":
    main()
