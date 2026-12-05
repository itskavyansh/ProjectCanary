"""LoRa packet layer & gateway windowing evaluation runner (SYNTHETIC / SIMULATION).

Evaluates the frozen v3 models (`threshold_rule`, `logistic_regression`, `random_forest`) and
frozen v3 operating points (`episode_fa<=1`, `strict_window_fa<=1`, and `raw`) on the frozen
120-run `test` split across 5 fixed-seed conditions (`C0` flag off, `C1` benign, `C2` harsh,
`C3` network-wide outage during event, `C4` high-latency link) and 2 gateway handling modes
(`naive` vs `robust`).

Strict invariants:
- Zero model training, calibration, or threshold tuning occurs here.
- Observable gateway packet-health counters (`duplicates_seen`, `reordered`, `late_dropped`,
  `sequence_gaps`, `node_availability`) are saved ONLY to separate diagnostics tables and never
  enter the 81-column model feature matrix.
- Every frozen file SHA-256 hash is verified before and after execution.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from canary_sim import (
    alarm as A,
    classes as C,
    confounders as cf,
    dataset as ds,
    engine,
    eval_extras_v2 as V2,
    evaluate as ev,
    features as F,
    labels as L,
    models as M,
    packets as P,
    sensors as S,
    versioning as VR,
)

BANNER = "SYNTHETIC / SIMULATION"
MODEL_NAMES = ("random_forest", "threshold_rule", "logistic_regression")
CONDITIONS = ("C0", "C1", "C2", "C3", "C4")
FROZEN_CHECK_FILES = (
    "canary_sim/schema.py",
    "canary_sim/engine.py",
    "canary_sim/features.py",
    "canary_sim/labels.py",
    "canary_sim/models.py",
    "canary_sim/alarm.py",
    "configs/scenario_default.yaml",
    "configs/sensor_default.yaml",
    "configs/confounder_default.yaml",
    "configs/dataset_default.yaml",
    "outputs/datasets_v3/manifest.csv",
    "outputs/datasets_v3/features_test.csv",
    "outputs/datasets_v3/labels_test.csv",
    "outputs/eval_v3/trained_models_v3.pkl",
    "outputs/eval_v3/operating_points_v3.pkl",
    "outputs/eval_extras/false_alarms_per_hour.csv",
    "outputs/eval_extras_v2/false_alarms_per_hour_both_definitions.csv",
)


def stamp_banner(fig, comp_grad: float = 360.0, comp_rap: float = 1.0, subtitle: str = "") -> None:
    fig.suptitle(
        f"{BANNER}  |  time compression: gradual x{comp_grad:g} (240 s = 24 h), rapid x{comp_rap:g} (real-time)\n{subtitle}",
        color="red",
        fontsize=10.5,
        fontweight="bold",
    )


def _df_to_md(df_in: pd.DataFrame) -> str:
    cols_h = [str(c) for c in df_in.columns]
    lines = [
        "| " + " | ".join(cols_h) + " |",
        "| " + " | ".join(["---"] * len(cols_h)) + " |",
    ]
    for _, r in df_in.iterrows():
        vals = []
        for v in r:
            if isinstance(v, float):
                vals.append("N/A" if np.isnan(v) else f"{v:g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def save_table(df_tab: pd.DataFrame, out_dir: Path, name: str) -> None:
    df_tab.to_csv(out_dir / f"{name}.csv", index=False)
    with open(out_dir / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(f"# {name} ({BANNER})\n\n")
        f.write(_df_to_md(df_tab))
        f.write("\n")


def _snapshot_frozen_hashes(root: Path) -> dict[str, str]:
    out = {}
    for rel in FROZEN_CHECK_FILES:
        p = root / rel
        if p.is_file():
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _boot_mean_ci(arr: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    pt = float(np.mean(arr))
    if n_boot <= 0 or len(arr) == 1:
        return pt, pt, pt
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return pt, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _boot_sum_ci(arr: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[int, float, float]:
    arr = np.asarray(arr, dtype=float)
    pt = int(round(float(np.sum(arr))))
    if len(arr) == 0 or n_boot <= 0:
        return pt, float(pt), float(pt)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    sums = arr[idx].sum(axis=1)
    return pt, float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))


def _boot_ratio_ci(num_by_run: np.ndarray, den_by_run: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    tot_den = float(np.sum(den_by_run))
    if tot_den <= 0:
        return float("nan"), float("nan"), float("nan")
    pt = float(np.sum(num_by_run) / tot_den)
    if n_boot <= 0 or len(den_by_run) <= 1:
        return pt, pt, pt
    idx = rng.integers(0, len(den_by_run), size=(n_boot, len(den_by_run)))
    b_num = num_by_run[idx].sum(axis=1)
    b_den = den_by_run[idx].sum(axis=1)
    ok = b_den > 0
    if not ok.any():
        return pt, pt, pt
    vals = b_num[ok] / b_den[ok]
    return pt, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def generate_condition_test_features(
    test_specs: list[dict],
    scen_cfg: dict,
    sens_cfg: dict,
    conf_cfg: dict,
    ds_cfg: dict,
    profile: dict,
    pkt_cfg: dict | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate test manifest, labels, 81-feature matrix, and SEPARATE run/window diagnostics."""
    manifest_rows = []
    label_frames = []
    feat_frames = []
    diag_records: list[dict[str, Any]] = []

    for sp in test_specs:
        mrow, ldf, fdf = ds.generate_one_run(
            sp,
            scen_cfg,
            sens_cfg,
            conf_cfg,
            ds_cfg,
            profile,
            packet_cfg=pkt_cfg,
            packet_diag_out=diag_records,
        )
        manifest_rows.append(mrow)
        label_frames.append(ldf)
        feat_frames.append(fdf)

    man_df = pd.DataFrame(manifest_rows)
    lbl_df = pd.concat(label_frames, ignore_index=True)
    feat_df = pd.concat(feat_frames, ignore_index=True)

    # Strictly guard feature columns: must be the exact 81 frozen v3 model features
    mcols = F.feature_columns(feat_df)
    M.guard_model_features(mcols)
    assert len(mcols) == 81, f"Expected 81 frozen model features, got {len(mcols)}"

    if diag_records:
        win_diag_frames = []
        run_diag_clean = []
        for rec in diag_records:
            rc = {k: v for k, v in rec.items() if k != "window_diagnostics"}
            run_diag_clean.append(rc)
            win_diag_frames.append(pd.DataFrame(rec["window_diagnostics"]))
        run_diag_df = pd.DataFrame(run_diag_clean)
        win_diag_df = pd.concat(win_diag_frames, ignore_index=True)
    else:
        cond_lbl = "C0" if pkt_cfg is None else str(pkt_cfg.get("condition_name", "C0"))
        run_diag_df = pd.DataFrame([
            {
                "simulation_id": r["simulation_id"],
                "condition": cond_lbl,
                "gateway_mode": "flag_off",
                "tx_packets_corner": 960,
                "rx_packets_raw_corner": int(round((1.0 - float(feat_df[feat_df.simulation_id == r["simulation_id"]]["comm_missing_frac_net"].mean())) * 960)),
                "accepted_packets_corner": int(round((1.0 - float(feat_df[feat_df.simulation_id == r["simulation_id"]]["comm_missing_frac_net"].mean())) * 960)),
                "crc_errors": 0,
                "duplicates_seen": 0,
                "reordered": 0,
                "late_dropped": 0,
                "sequence_gaps": 0,
                "rollovers_observed": 0,
                "NODE_01_availability": round(1.0 - float(feat_df[feat_df.simulation_id == r["simulation_id"]]["NODE_01_missing_frac"].mean()), 6),
                "NODE_02_availability": round(1.0 - float(feat_df[feat_df.simulation_id == r["simulation_id"]]["NODE_02_missing_frac"].mean()), 6),
                "NODE_03_availability": round(1.0 - float(feat_df[feat_df.simulation_id == r["simulation_id"]]["NODE_03_missing_frac"].mean()), 6),
                "NODE_04_availability": round(1.0 - float(feat_df[feat_df.simulation_id == r["simulation_id"]]["NODE_04_missing_frac"].mean()), 6),
                "mean_node_availability": round(1.0 - float(feat_df[feat_df.simulation_id == r["simulation_id"]]["comm_missing_frac_net"].mean()), 6),
                "hub_tx_packets": 48,
                "hub_accepted_packets": 48,
                "hub_late_dropped": 0,
                "health_imu_fault_packets": 0,
                "health_adc_fault_packets": 0,
                "health_low_batt_packets": 0,
            }
            for r in manifest_rows
        ])
        win_diag_df = feat_df[["simulation_id", "window_idx", "t_start", "t_end"]].copy()
        win_diag_df["condition"] = cond_lbl
        win_diag_df["gateway_mode"] = "flag_off"
        win_diag_df["late_dropped_in_window"] = 0
        win_diag_df["window_node_availability"] = 1.0 - feat_df["comm_missing_frac_net"].to_numpy(dtype=float)

    return man_df, lbl_df, feat_df, run_diag_df, win_diag_df


def compute_pair_confusions_with_ci(
    df: pd.DataFrame,
    preds: np.ndarray,
    cls_a: str,
    cls_b: str,
    n_boot: int,
    seed: int,
    stream_id: int,
) -> dict[str, float | int]:
    mask = L.trainable(df).to_numpy()
    sub = df.loc[mask, ["simulation_id", "label"]].copy()
    sub["pred"] = np.asarray(preds)[mask]
    run_ids = sub["simulation_id"].unique()
    a_to_b_by_run = np.zeros(len(run_ids), dtype=float)
    b_to_a_by_run = np.zeros(len(run_ids), dtype=float)
    for i, rid in enumerate(run_ids):
        g = sub[sub["simulation_id"] == rid]
        y_t = g["label"].to_numpy()
        y_p = g["pred"].to_numpy()
        a_to_b_by_run[i] = float(((y_t == cls_a) & (y_p == cls_b)).sum())
        b_to_a_by_run[i] = float(((y_t == cls_b) & (y_p == cls_a)).sum())
    tot_by_run = a_to_b_by_run + b_to_a_by_run

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1200 + stream_id]))
    ab, ab_lo, ab_hi = _boot_sum_ci(a_to_b_by_run, n_boot, rng)
    ba, ba_lo, ba_hi = _boot_sum_ci(b_to_a_by_run, n_boot, rng)
    tt, tt_lo, tt_hi = _boot_sum_ci(tot_by_run, n_boot, rng)
    return {
        f"{cls_a}_to_{cls_b}": ab,
        f"{cls_a}_to_{cls_b}_ci_lo": round(ab_lo, 2),
        f"{cls_a}_to_{cls_b}_ci_hi": round(ab_hi, 2),
        f"{cls_b}_to_{cls_a}": ba,
        f"{cls_b}_to_{cls_a}_ci_lo": round(ba_lo, 2),
        f"{cls_b}_to_{cls_a}_ci_hi": round(ba_hi, 2),
        f"{cls_a}_{cls_b}_total": tt,
        f"{cls_a}_{cls_b}_total_ci_lo": round(tt_lo, 2),
        f"{cls_a}_{cls_b}_total_ci_hi": round(tt_hi, 2),
    }


def evaluate_missing_late_as_normal(
    feat_df: pd.DataFrame,
    win_diag_df: pd.DataFrame,
    w_preds: np.ndarray,
    al_preds: np.ndarray,
    cond: str,
    gw_mode: str,
    mname: str,
    rname: str,
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Measure how often missing or late packet data gets read as 'normal' (or 'comm_fault')."""
    merged = feat_df[["simulation_id", "window_idx", "run_class", "label", "comm_missing_frac_net"]].merge(
        win_diag_df[["simulation_id", "window_idx", "late_dropped_in_window"]],
        on=["simulation_id", "window_idx"],
        how="left",
    )
    merged["late_dropped_in_window"] = merged["late_dropped_in_window"].fillna(0).astype(int)
    merged["w_pred"] = np.asarray(w_preds, dtype=object)
    merged["al_pred"] = np.asarray(al_preds, dtype=object)

    tr = merged[L.trainable(merged)].copy()
    run_ids = tr["simulation_id"].unique()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1400]))

    has_miss_or_late = (tr["comm_missing_frac_net"].to_numpy(float) > 1e-9) | (
        tr["late_dropped_in_window"].to_numpy(int) > 0
    )
    heavy_miss = tr["comm_missing_frac_net"].to_numpy(float) >= 0.20 - 1e-9
    is_event_win = tr["label"].to_numpy(object) != "normal"
    is_phys_non_comm = np.isin(
        tr["label"].to_numpy(object), ["gradual", "rapid", "abnormal_vibration", "sensor_fault"]
    )

    subsets = [
        ("active_event_any_missing_or_late", is_event_win & has_miss_or_late),
        ("active_event_heavy_missing_ge_20pct", is_event_win & heavy_miss),
        ("physical_non_comm_event_missing_or_late", is_phys_non_comm & has_miss_or_late),
        ("all_trainable_any_missing_or_late", has_miss_or_late),
    ]

    out_rows = []
    for sub_name, mask_sub in subsets:
        sub = tr.loc[mask_sub]
        den_r = np.zeros(len(run_ids), dtype=float)
        wnorm_r = np.zeros(len(run_ids), dtype=float)
        alnorm_r = np.zeros(len(run_ids), dtype=float)
        wcomm_r = np.zeros(len(run_ids), dtype=float)
        wtrue_r = np.zeros(len(run_ids), dtype=float)

        for i, rid in enumerate(run_ids):
            g = sub[sub["simulation_id"] == rid]
            n_g = len(g)
            den_r[i] = float(n_g)
            if n_g > 0:
                wnorm_r[i] = float((g["w_pred"] == "normal").sum())
                alnorm_r[i] = float((g["al_pred"] == "normal").sum())
                wcomm_r[i] = float((g["w_pred"] == "comm_fault").sum())
                wtrue_r[i] = float((g["w_pred"] == g["label"]).sum())

        wn_pt, wn_lo, wn_hi = _boot_ratio_ci(wnorm_r, den_r, n_boot, rng)
        an_pt, an_lo, an_hi = _boot_ratio_ci(alnorm_r, den_r, n_boot, rng)
        wc_pt, wc_lo, wc_hi = _boot_ratio_ci(wcomm_r, den_r, n_boot, rng)
        wt_pt, wt_lo, wt_hi = _boot_ratio_ci(wtrue_r, den_r, n_boot, rng)

        out_rows.append({
            "condition": cond,
            "gateway_mode": gw_mode,
            "model": mname,
            "regime": rname,
            "subset": sub_name,
            "n_impacted_windows": int(den_r.sum()),
            "window_read_as_normal_rate": round(wn_pt, 4) if np.isfinite(wn_pt) else np.nan,
            "window_read_as_normal_ci_lo": round(wn_lo, 4) if np.isfinite(wn_lo) else np.nan,
            "window_read_as_normal_ci_hi": round(wn_hi, 4) if np.isfinite(wn_hi) else np.nan,
            "alarm_read_as_normal_rate": round(an_pt, 4) if np.isfinite(an_pt) else np.nan,
            "alarm_read_as_normal_ci_lo": round(an_lo, 4) if np.isfinite(an_lo) else np.nan,
            "alarm_read_as_normal_ci_hi": round(an_hi, 4) if np.isfinite(an_hi) else np.nan,
            "window_read_as_comm_fault_rate": round(wc_pt, 4) if np.isfinite(wc_pt) else np.nan,
            "window_read_as_comm_fault_ci_lo": round(wc_lo, 4) if np.isfinite(wc_lo) else np.nan,
            "window_read_as_comm_fault_ci_hi": round(wc_hi, 4) if np.isfinite(wc_hi) else np.nan,
            "window_read_as_true_label_rate": round(wt_pt, 4) if np.isfinite(wt_pt) else np.nan,
            "window_read_as_true_label_ci_lo": round(wt_lo, 4) if np.isfinite(wt_lo) else np.nan,
            "window_read_as_true_label_ci_hi": round(wt_hi, 4) if np.isfinite(wt_hi) else np.nan,
        })
    return out_rows


def summarize_gateway_diagnostics(
    run_diag_df: pd.DataFrame,
    cond: str,
    gw_mode: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1500]))
    dup_m, dup_lo, dup_hi = _boot_mean_ci(run_diag_df["duplicates_seen"].to_numpy(float), n_boot, rng)
    reo_m, reo_lo, reo_hi = _boot_mean_ci(run_diag_df["reordered"].to_numpy(float), n_boot, rng)
    lat_m, lat_lo, lat_hi = _boot_mean_ci(run_diag_df["late_dropped"].to_numpy(float), n_boot, rng)
    gap_m, gap_lo, gap_hi = _boot_mean_ci(run_diag_df["sequence_gaps"].to_numpy(float), n_boot, rng)
    av_m, av_lo, av_hi = _boot_mean_ci(run_diag_df["mean_node_availability"].to_numpy(float), n_boot, rng)
    return {
        "condition": cond,
        "gateway_mode": gw_mode,
        "n_runs": len(run_diag_df),
        "tx_packets_per_run": round(float(run_diag_df["tx_packets_corner"].mean()), 2),
        "accepted_packets_per_run": round(float(run_diag_df["accepted_packets_corner"].mean()), 2),
        "duplicates_seen_per_run": round(dup_m, 3),
        "duplicates_seen_ci_lo": round(dup_lo, 3),
        "duplicates_seen_ci_hi": round(dup_hi, 3),
        "duplicates_seen_total": int(run_diag_df["duplicates_seen"].sum()),
        "reordered_per_run": round(reo_m, 3),
        "reordered_ci_lo": round(reo_lo, 3),
        "reordered_ci_hi": round(reo_hi, 3),
        "reordered_total": int(run_diag_df["reordered"].sum()),
        "late_dropped_per_run": round(lat_m, 3),
        "late_dropped_ci_lo": round(lat_lo, 3),
        "late_dropped_ci_hi": round(lat_hi, 3),
        "late_dropped_total": int(run_diag_df["late_dropped"].sum()),
        "sequence_gaps_per_run": round(gap_m, 3),
        "sequence_gaps_ci_lo": round(gap_lo, 3),
        "sequence_gaps_ci_hi": round(gap_hi, 3),
        "sequence_gaps_total": int(run_diag_df["sequence_gaps"].sum()),
        "rollovers_observed_total": int(run_diag_df["rollovers_observed"].sum()),
        "crc_errors_total": int(run_diag_df["crc_errors"].sum()),
        "mean_node_availability": round(av_m, 5),
        "mean_node_availability_ci_lo": round(av_lo, 5),
        "mean_node_availability_ci_hi": round(av_hi, 5),
    }


def make_plots(
    budget_df: pd.DataFrame,
    headline_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    conf_df: pd.DataFrame,
    miss_norm_df: pd.DataFrame,
    out_dir: Path,
    comp_grad: float,
    comp_rap: float,
) -> list[Path]:
    saved_paths: list[Path] = []

    # 1. Plot LoRa Link Budget (ToA, Duty Cycle, Aggregate Load G, Pure-ALOHA Collision)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    b25 = budget_df[budget_df["packet_period_s"] == 2.5].sort_values("sf")
    b50 = budget_df[budget_df["packet_period_s"] == 5.0].sort_values("sf")
    sfs = b25["sf"].to_numpy()
    x = np.arange(len(sfs))
    w = 0.36

    ax0 = axes[0]
    ax0.bar(x - w / 2, b25["node_utilisation_pct"], width=w, color="tab:blue", edgecolor="k", label="Single node (T_pkt = 2.5 s)")
    ax0.bar(x + w / 2, b50["node_utilisation_pct"], width=w, color="lightskyblue", edgecolor="k", label="Single node (T_pkt = 5.0 s)")
    duty_pct = float(b25["duty_cycle_limit_placeholder"].iloc[0]) * 100.0
    ax0.axhline(duty_pct, color="crimson", ls="--", lw=1.8, label=f"Duty-cycle limit = {duty_pct:g}% (PLACEHOLDER)")
    for i, (_, r) in enumerate(b25.iterrows()):
        ax0.text(i - w / 2, float(r["node_utilisation_pct"]) + 1.0, f"{r['corner_toa_ms']:.0f}ms", ha="center", fontsize=7.5)
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"SF{s}" for s in sfs])
    ax0.set_ylabel("Per-Node Airtime Utilisation (%)")
    ax0.set_title("(a) Per-Node Airtime & 20 B Corner ToA vs Placeholder Duty Cap", fontsize=10, fontweight="bold")
    ax0.text(0.5, 1.07, f"{BANNER} (gradual x{comp_grad:g}, rapid x{comp_rap:g})", transform=ax0.transAxes, color="red", ha="center", fontsize=8, fontweight="bold")
    ax0.legend(fontsize=8.5, loc="upper left")
    ax0.grid(axis="y", alpha=0.25)

    ax1 = axes[1]
    ax1.plot(x, b25["total_4nodes_plus_hub_pct"], "o-", color="firebrick", lw=2.2, label="4 Nodes + Hub Load G (2.5 s)")
    ax1.plot(x, b50["total_4nodes_plus_hub_pct"], "s--", color="darkorange", lw=2.0, label="4 Nodes + Hub Load G (5.0 s)")
    ax1.plot(x, b25["pure_aloha_collision_pct"], "^-", color="navy", lw=1.8, label="Pure-ALOHA P_coll (2.5 s)")
    ax1.plot(x, b50["pure_aloha_collision_pct"], "v:", color="teal", lw=1.8, label="Pure-ALOHA P_coll (5.0 s)")
    ax1.axhline(100.0, color="black", ls="-.", lw=1.5, label="100% Channel Capacity Ceiling (G = 1.0)")
    ax1.axhline(25.0, color="green", ls=":", lw=1.4, label="Channel Load Target G <= 25% (PLACEHOLDER)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"SF{s}" for s in sfs])
    ax1.set_ylabel("Channel Load / Collision Probability (%)")
    ax1.set_title("(b) 4 Nodes + Hub Channel Load & Pure-ALOHA Collisions", fontsize=10, fontweight="bold")
    ax1.text(0.5, 1.07, f"{BANNER} (gradual x{comp_grad:g}, rapid x{comp_rap:g})", transform=ax1.transAxes, color="red", ha="center", fontsize=8, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(alpha=0.25)

    stamp_banner(
        fig,
        comp_grad,
        comp_rap,
        "Semtech LoRa Link Budget (BW=125 kHz, CR=4/5, Preamble=8, 20 B Corner / 15 B Hub; Software Model Only)",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    p1 = out_dir / "plot_lora_link_budget.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Plot Headline Metrics: C0..C4 Naive vs Robust (Random Forest episode_fa<=1)
    rf_ep = headline_df[
        (headline_df["model"] == "random_forest")
        & (headline_df["regime"] == "episode_fa<=1 (k=3,m=3)")
    ].copy()

    def _series_for_mode(col: str, ci_lo_col: str, ci_hi_col: str, mode_name: str):
        pts, los, his = [], [], []
        for c in CONDITIONS:
            if c == "C0":
                r = rf_ep[rf_ep["condition"] == "C0"].iloc[0]
            else:
                r = rf_ep[(rf_ep["condition"] == c) & (rf_ep["gateway_mode"] == mode_name)].iloc[0]
            pt = float(r[col])
            pts.append(pt)
            los.append(max(0.0, pt - float(r[ci_lo_col])))
            his.append(max(0.0, float(r[ci_hi_col]) - pt))
        return np.array(pts), np.vstack([los, his])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5))
    xc = np.arange(len(CONDITIONS))
    wb = 0.35

    # Panel (a): Alarm Macro-F1
    f1_n, f1_n_err = _series_for_mode("alarm_macro_f1", "alarm_macro_f1_ci_lo", "alarm_macro_f1_ci_hi", "naive")
    f1_r, f1_r_err = _series_for_mode("alarm_macro_f1", "alarm_macro_f1_ci_lo", "alarm_macro_f1_ci_hi", "robust")
    axes[0].bar(xc - wb / 2, f1_n, width=wb, yerr=f1_n_err, capsize=3, color="salmon", edgecolor="k", label="Naive Gateway")
    axes[0].bar(xc + wb / 2, f1_r, width=wb, yerr=f1_r_err, capsize=3, color="steelblue", edgecolor="k", label="Robust Gateway (dedupe+reorder)")
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(CONDITIONS)
    axes[0].set_ylim(0, 0.80)
    axes[0].set_ylabel("Alarm Macro-F1 (95% run-bootstrap CI)")
    axes[0].set_title("(a) Persisted Alarm Macro-F1 (RF episode_fa<=1)", fontsize=10, fontweight="bold")
    axes[0].text(0.5, 1.07, f"{BANNER} (x{comp_grad:g} / x{comp_rap:g})", transform=axes[0].transAxes, color="red", ha="center", fontsize=8, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel (b): False Alarms per Hour (Sensor Time Def B + Slow-Process Def A twin axis)
    fa_n, fa_n_err = _series_for_mode("B_sensor_fa_per_hour", "B_sensor_fa_ci_lo", "B_sensor_fa_ci_hi", "naive")
    fa_r, fa_r_err = _series_for_mode("B_sensor_fa_per_hour", "B_sensor_fa_ci_lo", "B_sensor_fa_ci_hi", "robust")
    axes[1].bar(xc - wb / 2, fa_n, width=wb, yerr=fa_n_err, capsize=3, color="salmon", edgecolor="k", label="Naive Gateway")
    axes[1].bar(xc + wb / 2, fa_r, width=wb, yerr=fa_r_err, capsize=3, color="steelblue", edgecolor="k", label="Robust Gateway")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(CONDITIONS)
    axes[1].set_ylabel("FA / Hour in Sensor Time (Def B, 1x)")
    ax1_r = axes[1].twinx()
    y0, y1 = axes[1].get_ylim()
    ax1_r.set_ylim(y0 / comp_grad, y1 / comp_grad)
    ax1_r.set_ylabel(f"FA / Hour in Slow-Process Time (Def A, {comp_grad:g}x)", fontsize=8.5)
    axes[1].set_title("(b) False Alarms / Hour (Both Time Definitions)", fontsize=10, fontweight="bold")
    axes[1].text(0.5, 1.07, f"{BANNER} (x{comp_grad:g} / x{comp_rap:g})", transform=axes[1].transAxes, color="red", ha="center", fontsize=8, fontweight="bold")
    axes[1].legend(fontsize=8.5, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel (c): Run Exact Detection Rate & Gradual Window Recall
    det_n, det_n_err = _series_for_mode("run_exact_detect_rate", "run_exact_detect_ci_lo", "run_exact_detect_ci_hi", "naive")
    det_r, det_r_err = _series_for_mode("run_exact_detect_rate", "run_exact_detect_ci_lo", "run_exact_detect_ci_hi", "robust")
    gr_n, _ = _series_for_mode("gradual_window_recall", "gradual_window_recall_ci_lo", "gradual_window_recall_ci_hi", "naive")
    gr_r, _ = _series_for_mode("gradual_window_recall", "gradual_window_recall_ci_lo", "gradual_window_recall_ci_hi", "robust")
    axes[2].errorbar(xc - 0.06, det_n, yerr=det_n_err, fmt="o--", color="firebrick", capsize=3, lw=1.8, label="Run Exact Detect (Naive)")
    axes[2].errorbar(xc + 0.06, det_r, yerr=det_r_err, fmt="s-", color="navy", capsize=3, lw=2.0, label="Run Exact Detect (Robust)")
    axes[2].plot(xc - 0.06, gr_n, "^--", color="darkorange", lw=1.6, label="Gradual Win Recall (Naive)")
    axes[2].plot(xc + 0.06, gr_r, "D-", color="teal", lw=1.8, label="Gradual Win Recall (Robust)")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(CONDITIONS)
    axes[2].set_ylim(0, 0.90)
    axes[2].set_ylabel("Rate / Recall")
    axes[2].set_title("(c) Run Detection Rate & Gradual Window Recall", fontsize=10, fontweight="bold")
    axes[2].text(0.5, 1.07, f"{BANNER} (x{comp_grad:g} / x{comp_rap:g})", transform=axes[2].transAxes, color="red", ha="center", fontsize=8, fontweight="bold")
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].grid(alpha=0.25)

    stamp_banner(
        fig,
        comp_grad,
        comp_rap,
        "Frozen v3 Random Forest (episode_fa<=1, k=3, m=3) on Test Split (120 Runs) Across Packet Conditions C0-C4",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    p2 = out_dir / "plot_packet_eval_naive_vs_robust.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Plot Per-Class Degradation, Confusions, and Missing/Late Data Read as 'normal'
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.5))

    # Panel (a): Per-class F1 on C0 vs C2 Naive vs C2 Robust (RF episode_fa<=1)
    pc_rf = per_class_df[
        (per_class_df["model"] == "random_forest")
        & (per_class_df["regime"] == "episode_fa<=1 (k=3,m=3)")
    ]
    cls_order = list(C.CLASSES)
    x_cls = np.arange(len(cls_order))
    w3 = 0.26
    c0_f1 = [float(pc_rf[(pc_rf["condition"] == "C0") & (pc_rf["class"] == cl)]["window_f1"].iloc[0]) for cl in cls_order]
    c2n_f1 = [float(pc_rf[(pc_rf["condition"] == "C2") & (pc_rf["gateway_mode"] == "naive") & (pc_rf["class"] == cl)]["window_f1"].iloc[0]) for cl in cls_order]
    c2r_f1 = [float(pc_rf[(pc_rf["condition"] == "C2") & (pc_rf["gateway_mode"] == "robust") & (pc_rf["class"] == cl)]["window_f1"].iloc[0]) for cl in cls_order]
    axes[0].bar(x_cls - w3, c0_f1, width=w3, color="lightgrey", edgecolor="k", label="C0 (Flag Off)")
    axes[0].bar(x_cls, c2n_f1, width=w3, color="salmon", edgecolor="k", label="C2 Harsh (Naive)")
    axes[0].bar(x_cls + w3, c2r_f1, width=w3, color="steelblue", edgecolor="k", label="C2 Harsh (Robust)")
    axes[0].set_xticks(x_cls)
    axes[0].set_xticklabels([c.replace("_", "\n") for c in cls_order], fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Per-Class Window F1")
    axes[0].set_title("(a) Per-Class Window F1: C0 vs C2 Harsh", fontsize=10, fontweight="bold")
    axes[0].text(0.5, 1.07, f"{BANNER} (x{comp_grad:g} / x{comp_rap:g})", transform=axes[0].transAxes, color="red", ha="center", fontsize=8, fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel (b): gradual<->sensor_fault and gradual<->comm_fault confusions (RF episode_fa<=1, window-level)
    cf_rf = conf_df[
        (conf_df["model"] == "random_forest")
        & (conf_df["regime"] == "episode_fa<=1 (k=3,m=3)")
        & (conf_df["level"] == "window")
    ]
    cond_modes = [("C0", "flag_off"), ("C1", "naive"), ("C1", "robust"), ("C2", "naive"), ("C2", "robust"), ("C3", "robust"), ("C4", "robust")]
    cm_labels = ["C0", "C1\nNaive", "C1\nRobust", "C2\nNaive", "C2\nRobust", "C3\nRobust", "C4\nRobust"]
    x_cm = np.arange(len(cond_modes))
    gsf_vals, gcm_vals = [], []
    for c_k, m_k in cond_modes:
        r = cf_rf[(cf_rf["condition"] == c_k) & (cf_rf["gateway_mode"] == m_k)].iloc[0]
        gsf_vals.append(int(r["gradual_sensor_fault_total"]))
        gcm_vals.append(int(r["gradual_comm_fault_total"]))
    axes[1].bar(x_cm - 0.18, gsf_vals, width=0.35, color="goldenrod", edgecolor="k", label="gradual <-> sensor_fault")
    axes[1].bar(x_cm + 0.18, gcm_vals, width=0.35, color="mediumpurple", edgecolor="k", label="gradual <-> comm_fault")
    axes[1].set_xticks(x_cm)
    axes[1].set_xticklabels(cm_labels, fontsize=8)
    axes[1].set_ylabel("Window Confusion Count (Test Split)")
    axes[1].set_title("(b) Gradual Pairwise Confusions Across Conditions", fontsize=10, fontweight="bold")
    axes[1].text(0.5, 1.07, f"{BANNER} (x{comp_grad:g} / x{comp_rap:g})", transform=axes[1].transAxes, color="red", ha="center", fontsize=8, fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel (c): How often active event windows with missing/late data are read as 'normal' vs 'comm_fault'
    mn_rf = miss_norm_df[
        (miss_norm_df["model"] == "random_forest")
        & (miss_norm_df["regime"] == "episode_fa<=1 (k=3,m=3)")
        & (miss_norm_df["subset"] == "active_event_any_missing_or_late")
    ]
    c_sub = [("C1", "naive"), ("C1", "robust"), ("C2", "naive"), ("C2", "robust"), ("C3", "robust"), ("C4", "naive"), ("C4", "robust")]
    c_sub_lbl = ["C1\nNaive", "C1\nRobust", "C2\nNaive", "C2\nRobust", "C3\nRobust", "C4\nNaive", "C4\nRobust"]
    x_mn = np.arange(len(c_sub))
    as_norm_w, as_norm_al, as_comm_w = [], [], []
    for c_k, m_k in c_sub:
        r = mn_rf[(mn_rf["condition"] == c_k) & (mn_rf["gateway_mode"] == m_k)].iloc[0]
        as_norm_w.append(float(r["window_read_as_normal_rate"]))
        as_norm_al.append(float(r["alarm_read_as_normal_rate"]))
        as_comm_w.append(float(r["window_read_as_comm_fault_rate"]))
    axes[2].bar(x_mn - w3, as_norm_w, width=w3, color="slategray", edgecolor="k", label="Window pred == 'normal'")
    axes[2].bar(x_mn, as_norm_al, width=w3, color="lightsteelblue", edgecolor="k", label="Persisted alarm == 'normal'")
    axes[2].bar(x_mn + w3, as_comm_w, width=w3, color="orchid", edgecolor="k", label="Window pred == 'comm_fault'")
    axes[2].set_xticks(x_mn)
    axes[2].set_xticklabels(c_sub_lbl, fontsize=8)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Fraction of Missing/Late Event Windows")
    axes[2].set_title("(c) Missing/Late Event Windows Read as 'normal'", fontsize=10, fontweight="bold")
    axes[2].text(0.5, 1.07, f"{BANNER} (x{comp_grad:g} / x{comp_rap:g})", transform=axes[2].transAxes, color="red", ha="center", fontsize=8, fontweight="bold")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    stamp_banner(
        fig,
        comp_grad,
        comp_rap,
        "Class Vulnerability, Confusion Shifts & Silent 'Normal' Rate on Missing/Late Data (Frozen v3 RF)",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    p3 = out_dir / "plot_packet_confusions_and_missing_as_normal.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved_paths.append(p3)

    return saved_paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "packets_default.yaml"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval_packets"))
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--n-boot", type=int, default=300)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    hashes_before = _snapshot_frozen_hashes(ROOT)

    # Load frozen configs, frozen v3 models & operating points, and frozen test dataset for C0 verification
    pkt_base_cfg = P.load_packet_config(args.config)
    assert pkt_base_cfg.get("enabled") is False, "configs/packets_default.yaml must have enabled: false by default!"

    scen_cfg = engine.load_config(ROOT / "configs" / "scenario_default.yaml")
    sens_cfg = S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml")
    conf_cfg = cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml")
    ds_cfg = ds.load_dataset_config(ROOT / "configs" / "dataset_default.yaml")
    profile = S.load_noise_profile(ROOT / "configs" / "noise_profile.json")

    with open(ROOT / "outputs" / "eval_v3" / "trained_models_v3.pkl", "rb") as f:
        models_v3 = pickle.load(f)
    with open(ROOT / "outputs" / "eval_v3" / "operating_points_v3.pkl", "rb") as f:
        ops_v3 = pickle.load(f)

    frozen_manifest = pd.read_csv(ROOT / "outputs" / "datasets_v3" / "manifest.csv")
    frozen_test_feats = pd.read_csv(ROOT / "outputs" / "datasets_v3" / "features_test.csv")
    frozen_test_labels = pd.read_csv(ROOT / "outputs" / "datasets_v3" / "labels_test.csv")
    frozen_v3_headline = pd.read_csv(ROOT / "outputs" / "eval_v3" / "v2_vs_v3_all_snr_comparison.csv")
    frozen_v3_test = frozen_v3_headline[
        (frozen_v3_headline["split"] == "test") & (frozen_v3_headline["version"] == "v3 (new features)")
    ]

    # 1. Link Budget Table
    print("[packets] Computing Semtech LoRa link-budget table (SF7..SF12, 2.5 s & 5.0 s)...")
    budget_df = P.build_lora_link_budget_table(pkt_base_cfg)
    save_table(budget_df, out_dir, "lora_link_budget")

    # 2. Build frozen test specs (120 runs)
    all_specs = ds.build_run_specs(ds_cfg, scen_cfg)
    test_specs = [sp for sp in all_specs if sp["split"] == "test"]
    assert len(test_specs) == 120

    dur_norm, comp_norm, h_slow, h_sens = V2.normal_run_hours(frozen_manifest, "test")
    comp_grad = float(frozen_manifest[frozen_manifest.run_class == "gradual"]["compression_factor"].iloc[0])
    comp_rap = float(frozen_manifest[frozen_manifest.run_class == "rapid"]["compression_factor"].iloc[0])

    eval_runs: list[tuple[str, str, dict | None]] = [
        ("C0", "flag_off", P.resolve_condition_config(pkt_base_cfg, "C0")),
    ]
    for cond in ("C1", "C2", "C3", "C4"):
        for gw_mode in ("naive", "robust"):
            eval_runs.append((cond, gw_mode, P.resolve_condition_config(pkt_base_cfg, cond, gw_mode)))

    headline_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    missing_norm_rows: list[dict[str, Any]] = []
    diag_summary_rows: list[dict[str, Any]] = []

    for cond, gw_mode, p_cfg in eval_runs:
        print(f"[packets] Generating & scoring {cond} ({gw_mode})...", flush=True)
        man_c, lbl_c, feat_c, run_diag_c, win_diag_c = generate_condition_test_features(
            test_specs, scen_cfg, sens_cfg, conf_cfg, ds_cfg, profile, p_cfg
        )

        # Strict invariant: labels & manifest for test runs must ALWAYS match frozen test labels & manifest
        pd.testing.assert_series_equal(lbl_c["label"].reset_index(drop=True), frozen_test_labels["label"].reset_index(drop=True))
        assert list(man_c["simulation_id"]) == list(frozen_manifest[frozen_manifest["split"] == "test"]["simulation_id"])

        if cond == "C0":
            # Exact C0 reproduction check against frozen datasets_v3/features_test.csv
            mcols = F.feature_columns(frozen_test_feats)
            pd.testing.assert_frame_equal(
                feat_c[mcols].reset_index(drop=True),
                frozen_test_feats[mcols].reset_index(drop=True),
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )
            print("  [verified] C0 features match frozen outputs/datasets_v3/features_test.csv to 1e-12!")

        diag_sum = summarize_gateway_diagnostics(run_diag_c, cond, gw_mode, args.n_boot, args.seed)
        diag_summary_rows.append(diag_sum)

        for mname in MODEL_NAMES:
            regimes = V2.regimes_for(mname, models_v3[mname], ops_v3, feat_c)
            for rname, w_preds, k_val, m_val in regimes:
                w_ev = ev.evaluate_window_level_with_run_bootstrap(
                    feat_c, w_preds, n_boot=args.n_boot, seed=args.seed
                )
                al_ev = A.evaluate_alarm_level(
                    feat_c, w_preds, k=k_val, m=m_val, n_boot=args.n_boot, seed=args.seed
                )
                al_w_ev = ev.evaluate_window_level_with_run_bootstrap(
                    feat_c, al_ev["alarm_preds"], n_boot=args.n_boot, seed=args.seed
                )

                # Verify C0 matches frozen eval_v3 headline numbers exactly
                if cond == "C0":
                    fro_row = frozen_v3_test[
                        (frozen_v3_test["model"] == mname) & (frozen_v3_test["regime"] == rname)
                    ].iloc[0]
                    assert np.isclose(round(w_ev["macro_f1"], 4), float(fro_row["window_macro_f1"]), atol=1e-4)
                    assert np.isclose(round(al_w_ev["macro_f1"], 4), float(fro_row["alarm_macro_f1"]), atol=1e-4)
                    assert np.isclose(round(al_ev["exact_detect_rate"], 4), float(fro_row["alarm_exact_detect_rate"]), atol=1e-4)

                fa_ep = al_ev["fa_episodes_per_normal_run"]
                fa_ep_lo, fa_ep_hi = al_ev["fa_episodes_ci95"]
                ex_det = al_ev["exact_detect_rate"]
                ex_lo, ex_hi = al_ev["exact_detect_ci95"]
                miss_ev = 1.0 - ex_det
                miss_lo, miss_hi = 1.0 - ex_hi, 1.0 - ex_lo

                grad_pc = w_ev["per_class"]["gradual"]
                rap_pc = w_ev["per_class"]["rapid"]
                grad_run_det = al_ev["per_class"]["gradual"]
                rap_run_det = al_ev["per_class"]["rapid"]

                # Pairwise confusions (both window-level and persisted-alarm level)
                gsf_w = compute_pair_confusions_with_ci(feat_c, w_preds, "gradual", "sensor_fault", args.n_boot, args.seed, 1)
                gcm_w = compute_pair_confusions_with_ci(feat_c, w_preds, "gradual", "comm_fault", args.n_boot, args.seed, 2)
                gsf_a = compute_pair_confusions_with_ci(feat_c, al_ev["alarm_preds"], "gradual", "sensor_fault", args.n_boot, args.seed, 3)
                gcm_a = compute_pair_confusions_with_ci(feat_c, al_ev["alarm_preds"], "gradual", "comm_fault", args.n_boot, args.seed, 4)

                confusion_rows.append({
                    "condition": cond,
                    "gateway_mode": gw_mode,
                    "model": mname,
                    "regime": rname,
                    "level": "window",
                    **gsf_w,
                    **gcm_w,
                })
                confusion_rows.append({
                    "condition": cond,
                    "gateway_mode": gw_mode,
                    "model": mname,
                    "regime": rname,
                    "level": "alarm",
                    **gsf_a,
                    **gcm_a,
                })

                headline_rows.append({
                    "condition": cond,
                    "gateway_mode": gw_mode,
                    "model": mname,
                    "regime": rname,
                    "k": k_val,
                    "m": m_val,
                    "alarm_macro_f1": round(al_w_ev["macro_f1"], 4),
                    "alarm_macro_f1_ci_lo": round(al_w_ev["macro_f1_ci95"][0], 4),
                    "alarm_macro_f1_ci_hi": round(al_w_ev["macro_f1_ci95"][1], 4),
                    "window_macro_f1": round(w_ev["macro_f1"], 4),
                    "window_macro_f1_ci_lo": round(w_ev["macro_f1_ci95"][0], 4),
                    "window_macro_f1_ci_hi": round(w_ev["macro_f1_ci95"][1], 4),
                    "fa_episodes_per_normal_run": round(fa_ep, 4),
                    "fa_episodes_ci_lo": round(fa_ep_lo, 4),
                    "fa_episodes_ci_hi": round(fa_ep_hi, 4),
                    "B_sensor_fa_per_hour": round(V2.rate_per_hour(fa_ep, h_sens), 4),
                    "B_sensor_fa_ci_lo": round(V2.rate_per_hour(fa_ep_lo, h_sens), 4),
                    "B_sensor_fa_ci_hi": round(V2.rate_per_hour(fa_ep_hi, h_sens), 4),
                    "A_slow_fa_per_hour": round(V2.rate_per_hour(fa_ep, h_slow), 5),
                    "A_slow_fa_ci_lo": round(V2.rate_per_hour(fa_ep_lo, h_slow), 5),
                    "A_slow_fa_ci_hi": round(V2.rate_per_hour(fa_ep_hi, h_slow), 5),
                    "run_exact_detect_rate": round(ex_det, 4),
                    "run_exact_detect_ci_lo": round(ex_lo, 4),
                    "run_exact_detect_ci_hi": round(ex_hi, 4),
                    "missed_event_rate": round(miss_ev, 4),
                    "missed_event_ci_lo": round(miss_lo, 4),
                    "missed_event_ci_hi": round(miss_hi, 4),
                    "gradual_window_recall": round(grad_pc["recall"], 4),
                    "gradual_window_recall_ci_lo": round(grad_pc["recall_ci95"][0], 4),
                    "gradual_window_recall_ci_hi": round(grad_pc["recall_ci95"][1], 4),
                    "gradual_run_detect_rate": round(grad_run_det["exact_detect_rate"], 4),
                    "gradual_run_detect_ci_lo": round(grad_run_det["exact_detect_rate_ci95"][0], 4),
                    "gradual_run_detect_ci_hi": round(grad_run_det["exact_detect_rate_ci95"][1], 4),
                    "rapid_window_recall": round(rap_pc["recall"], 4),
                    "rapid_window_recall_ci_lo": round(rap_pc["recall_ci95"][0], 4),
                    "rapid_window_recall_ci_hi": round(rap_pc["recall_ci95"][1], 4),
                    "rapid_run_detect_rate": round(rap_run_det["exact_detect_rate"], 4),
                    "rapid_run_detect_ci_lo": round(rap_run_det["exact_detect_rate_ci95"][0], 4),
                    "rapid_run_detect_ci_hi": round(rap_run_det["exact_detect_rate_ci95"][1], 4),
                    "mean_delay_exact_s": round(al_ev["mean_delay_exact_s"], 3),
                    "mean_delay_exact_ci_lo": round(al_ev["mean_delay_exact_ci95"][0], 3),
                    "mean_delay_exact_ci_hi": round(al_ev["mean_delay_exact_ci95"][1], 3),
                    "late_dropped_per_run": diag_sum["late_dropped_per_run"],
                    "late_dropped_ci_lo": diag_sum["late_dropped_ci_lo"],
                    "late_dropped_ci_hi": diag_sum["late_dropped_ci_hi"],
                    "late_dropped_total": diag_sum["late_dropped_total"],
                    "gradual_sensor_fault_win_confusions": gsf_w["gradual_sensor_fault_total"],
                    "gradual_comm_fault_win_confusions": gcm_w["gradual_comm_fault_total"],
                })

                for cls_name in C.CLASSES:
                    w_c = w_ev["per_class"][cls_name]
                    a_c = al_w_ev["per_class"][cls_name]
                    r_det = al_ev["per_class"].get(cls_name, {})
                    per_class_rows.append({
                        "condition": cond,
                        "gateway_mode": gw_mode,
                        "model": mname,
                        "regime": rname,
                        "class": cls_name,
                        "support_windows": w_c["support"],
                        "window_precision": round(w_c["precision"], 4),
                        "window_recall": round(w_c["recall"], 4),
                        "window_recall_ci_lo": round(w_c["recall_ci95"][0], 4),
                        "window_recall_ci_hi": round(w_c["recall_ci95"][1], 4),
                        "window_f1": round(w_c["f1"], 4),
                        "window_f1_ci_lo": round(w_c["f1_ci95"][0], 4),
                        "window_f1_ci_hi": round(w_c["f1_ci95"][1], 4),
                        "alarm_recall": round(a_c["recall"], 4),
                        "alarm_f1": round(a_c["f1"], 4),
                        "run_exact_detect_rate": round(r_det["exact_detect_rate"], 4) if "exact_detect_rate" in r_det else np.nan,
                    })

                missing_norm_rows.extend(
                    evaluate_missing_late_as_normal(
                        feat_c,
                        win_diag_c,
                        w_preds,
                        al_ev["alarm_preds"],
                        cond,
                        gw_mode,
                        mname,
                        rname,
                        args.n_boot,
                        args.seed,
                    )
                )

    headline_df = pd.DataFrame(headline_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    conf_df = pd.DataFrame(confusion_rows)
    miss_norm_df = pd.DataFrame(missing_norm_rows)
    diag_summary_df = pd.DataFrame(diag_summary_rows)

    save_table(headline_df, out_dir, "packet_eval_headline")
    save_table(per_class_df, out_dir, "per_class_metrics_by_condition")
    save_table(conf_df, out_dir, "packet_confusions")
    save_table(miss_norm_df, out_dir, "missing_late_as_normal")
    save_table(diag_summary_df, out_dir, "gateway_diagnostics_summary")

    plots = make_plots(
        budget_df,
        headline_df,
        per_class_df,
        conf_df,
        miss_norm_df,
        out_dir,
        comp_grad,
        comp_rap,
    )

    hashes_after = _snapshot_frozen_hashes(ROOT)
    assert hashes_before == hashes_after, "FATAL: a frozen file hash changed during packet evaluation!"

    VR.write_dataset_metadata(
        out_dir,
        config_files={
            "packets": Path(args.config),
            "scenario": ROOT / "configs" / "scenario_default.yaml",
            "sensor": ROOT / "configs" / "sensor_default.yaml",
            "confounder": ROOT / "configs" / "confounder_default.yaml",
            "dataset": ROOT / "configs" / "dataset_default.yaml",
        },
        repo_dir=ROOT,
        extra={
            "banner": f"{BANNER} - SOFTWARE LINK MODEL ONLY (NO RF PROPAGATION, NO HARDWARE MEASURED)",
            "seed": int(args.seed),
            "n_boot": int(args.n_boot),
            "compression_factors": {"gradual": comp_grad, "normal": comp_norm, "rapid": comp_rap},
            "frozen_sha256": hashes_after,
            "plots": [p.name for p in plots],
        },
    )

    print("\n=== HEADLINE PACKET EVALUATION (episode_fa<=1, Random Forest & Threshold Rule) ===")
    sub_show = headline_df[
        (headline_df["regime"] == "episode_fa<=1 (k=3,m=3)")
        & (headline_df["model"].isin(["random_forest", "threshold_rule", "logistic_regression"]))
    ][
        [
            "condition",
            "gateway_mode",
            "model",
            "alarm_macro_f1",
            "window_macro_f1",
            "B_sensor_fa_per_hour",
            "A_slow_fa_per_hour",
            "run_exact_detect_rate",
            "gradual_window_recall",
            "mean_delay_exact_s",
            "late_dropped_per_run",
            "gradual_sensor_fault_win_confusions",
            "gradual_comm_fault_win_confusions",
        ]
    ]
    print(sub_show.to_string(index=False))
    print("\n=== GATEWAY OBSERVABLE DIAGNOSTICS SUMMARY ===")
    print(diag_summary_df.to_string(index=False))
    print("\nSaved plots:", [str(p) for p in plots])


if __name__ == "__main__":
    main()
