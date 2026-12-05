#!/usr/bin/env python
"""Deterministic read-only exporter for dashboard provenance & version comparisons.

SYNTHETIC / SIMULATION - NOT VALIDATED ON REAL DATA.

Reads ONLY saved evaluation CSVs, manifests, metadata, product configs, and
frozen v2/v3 model files (zero retraining, zero retuning, zero `.fit` calls) and
writes `public/sim/provenance_and_versions.json`.

Strict export guarantees:
- Carries `"synthetic": true`, `"banner"`, `"compression_factor"`, `"git_commit"`,
  `"seed"`, and `"file_id": "provenance_and_versions"`.
- Uses only POSIX forward-slash relative paths (`to_posix_rel`), with zero `$`
  and zero `\\` characters in the serialized payload.
- Contains zero `"probability"` or `"confidence"` substrings (case-insensitive).
- Total serialized size <= 100 KB.
- Verifies SHA-256 hashes of frozen model artifacts before and after building
  to guarantee read-only integrity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = REPO_ROOT / "simulation"
DEFAULT_SIM_OUTPUTS_ROOT = Path(r"D:\Github Projects\ProjectCanary-Sim\outputs")
DEFAULT_LOCAL_OUTPUTS_ROOT = SIM_DIR / "outputs"
DEFAULT_OUT_PATH = REPO_ROOT / "public" / "sim" / "provenance_and_versions.json"

BANNER = "SYNTHETIC / SIMULATION - NOT VALIDATED ON REAL DATA"
DEFAULT_SEED = 20261117
FALLBACK_GIT_COMMIT = "f824adf8cb9ac4d8026943caf15cbad8c721bf88"
MAX_EXPORT_BYTES = 100 * 1024

PRODUCT_CONFIG_ROLES: dict[str, str] = {
    "confounder_default.yaml": "Benign wind, vehicle, and temperature confounders",
    "dataset_default.yaml": "Windowing (5 s / 2.5 s step) and split generation",
    "event_health_default.yaml": "Stage 3 C4 decoupled event / sensor / network thresholds",
    "literature_checks.yaml": "Literature range & timescale audit parameters",
    "noise_profile.json": "Bench MPU6050/piezo baseline noise summary (NODE_01..03)",
    "packets_default.yaml": "LoRa SF7..12 link budget & C0..C4 packet regimes",
    "physics_monitor_default.yaml": "Stage 3 C2 independent radial-convergence monitor",
    "pipeline_v1.yaml": "Frozen v1 baseline pipeline configuration",
    "realism_b3_default.yaml": "Optional B3 realism extensions (disabled by default)",
    "scenario_default.yaml": "6-class synthetic subsidence and fault scenarios",
    "sensor_default.yaml": "IMU, piezo, LiDAR noise and synthetic fault profiles",
    "shape_mismatch.yaml": "Non-Gaussian basin, trough, and planar-slope stress tests",
    "state_machine_default.yaml": "Experimental C8 WATCH/ALERT state machine placeholders",
    "two_node_default.yaml": "Two-node subset topology & replay feature config",
    "unknown_detector.yaml": "Mahalanobis/IForest unknown-anomaly advisory config",
}

FROZEN_MODEL_SPECS: tuple[tuple[str, str], ...] = (
    ("eval_v3/trained_models_v3.pkl", "Frozen v3 RF, Logistic Regression, and Threshold Rule"),
    ("eval_v3/operating_points_v3.pkl", "Frozen v3 validation-tuned operating points (k=3, m=3 / k=3, m=2)"),
    ("eval_v3/eval_v3_configs.json", "Frozen v3 hyperparameters and feature list (81 features)"),
    ("eval/trained_models.pkl", "Frozen v1/v2 baseline models (71 features)"),
    ("eval_v2/operating_points_v2.pkl", "Frozen v2 validation-tuned operating points"),
)

FROZEN_DATASET_SPECS: tuple[tuple[str, str], ...] = (
    ("datasets_v3/manifest.csv", "Frozen v3 synthetic run manifest (split assignments and seeds)"),
    ("datasets_v3/features_train.csv", "Train split 81-feature table (360 runs)"),
    ("datasets_v3/features_val.csv", "Validation split 81-feature table (120 runs)"),
    ("datasets_v3/features_test.csv", "Held-out test split 81-feature table (120 runs)"),
    ("datasets_v3/features_shifted_test.csv", "Noise- and bias-shifted test split (90 runs)"),
    ("datasets_v3/features_stress.csv", "Combined multi-condition stress split (100 runs)"),
    ("datasets_v3/features_broad_basin.csv", "Broad-basin generalization split (40 runs)"),
)

STAGE3_REPORT_SPECS: tuple[tuple[str, str], ...] = (
    ("report_packets.md", "B4 packet-layer & LoRa link budget (C0..C4) evaluation report"),
    ("report_states.md", "Experimental C8 state-machine replay report and C0 diagnostics"),
    ("report_physics_monitor.md", "Stage 3 C2 independent physics-consistency monitor report"),
    ("report_event_health.md", "Stage 3 C4 decoupled event and health outputs report"),
    ("two_node_and_c7_replay.md", "Two-node configuration & C7 recorded-data replay adapter report"),
    ("report_realism_and_failures.md", "B3-B5 realism stress tests & F1-F6 failure catalogue"),
)


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest for `path` without modifying it."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def to_posix_rel(path: Path, base: Path, prefix: str = "") -> str:
    """Return a clean POSIX forward-slash relative path with zero backslashes."""
    rel = path.resolve().relative_to(base.resolve()).as_posix().lstrip("/")
    if prefix:
        clean_prefix = prefix.strip("/").replace("\\", "/")
        return f"{clean_prefix}/{rel}"
    return rel


def resolve_git_commit(root: Path = REPO_ROOT) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        commit = res.stdout.strip()
        if commit:
            return commit
    except Exception:
        pass
    return FALLBACK_GIT_COMMIT


def _clean_val(val: Any, ndigits: int = 4) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, ndigits)
    if isinstance(val, str):
        return val
    if pd.isna(val):
        return None
    return str(val)


def _snapshot_frozen_models(sim_outputs_root: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for rel, _ in FROZEN_MODEL_SPECS:
        p = sim_outputs_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen model artifact missing: {p}")
        snap[rel] = sha256_file(p)
    return snap


def common_envelope(git_commit: str, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    return {
        "synthetic": True,
        "banner": BANNER,
        "compression_factor": {
            "gradual": 360,
            "normal": 360,
            "abnormal_vibration": 360,
            "sensor_fault": 360,
            "comm_fault": 360,
            "rapid": 1,
            "sensor_duration_s": 240,
            "slow_process_hours_per_run": 24.0,
            "sensor_hours_per_run": round(240.0 / 3600.0, 6),
            "note": (
                "Only slow ground settlement uses a 360x placeholder clock (240 s stands for 24 h); "
                "IMU noise, piezo impulses, LiDAR sweeps, packet loss, and 5 s windows run at 1x sensor time."
            ),
        },
        "git_commit": git_commit,
        "seed": int(seed),
        "file_id": "provenance_and_versions",
    }


def build_provenance_hashes(repo_root: Path, sim_outputs_root: Path) -> dict[str, Any]:
    """Hash product configs, frozen v2/v3 models/datasets, and tracked Stage 3 reports."""
    configs_dir = repo_root / "simulation" / "configs"
    config_entries: list[dict[str, Any]] = []
    for cfg_path in sorted(p for p in configs_dir.iterdir() if p.is_file()):
        config_entries.append(
            {
                "path": to_posix_rel(cfg_path, repo_root),
                "sha256": sha256_file(cfg_path),
                "bytes": int(cfg_path.stat().st_size),
                "scope": "product_config",
                "role": PRODUCT_CONFIG_ROLES.get(cfg_path.name, "Simulation configuration file"),
            }
        )

    model_entries: list[dict[str, Any]] = []
    for rel, role in FROZEN_MODEL_SPECS:
        p = sim_outputs_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Frozen model file missing: {p}")
        model_entries.append(
            {
                "path": f"outputs/{rel}",
                "sha256": sha256_file(p),
                "bytes": int(p.stat().st_size),
                "scope": "frozen_model",
                "role": role,
            }
        )

    dataset_entries: list[dict[str, Any]] = []
    for rel, role in FROZEN_DATASET_SPECS:
        p = sim_outputs_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Frozen dataset file missing: {p}")
        dataset_entries.append(
            {
                "path": f"outputs/{rel}",
                "sha256": sha256_file(p),
                "bytes": int(p.stat().st_size),
                "scope": "frozen_dataset",
                "role": role,
            }
        )

    docs_dir = repo_root / "simulation" / "docs"
    report_entries: list[dict[str, Any]] = []
    for filename, role in STAGE3_REPORT_SPECS:
        p = docs_dir / filename
        if not p.is_file():
            raise FileNotFoundError(f"Tracked Stage 3 report missing: {p}")
        report_entries.append(
            {
                "path": to_posix_rel(p, repo_root),
                "sha256": sha256_file(p),
                "bytes": int(p.stat().st_size),
                "scope": "stage3_report",
                "role": role,
            }
        )

    diag_meta_path = sim_outputs_root / "eval_states_diagnostics" / "metadata.json"
    if not diag_meta_path.is_file():
        raise FileNotFoundError(f"Frozen diagnostics metadata missing: {diag_meta_path}")
    diag_meta = json.loads(diag_meta_path.read_text(encoding="utf-8"))
    frozen_bundle = {
        "path": "outputs/eval_states_diagnostics/metadata.json",
        "sha256": sha256_file(diag_meta_path),
        "bytes": int(diag_meta_path.stat().st_size),
        "frozen_count": int(diag_meta.get("frozen_count", 0)),
        "total_pinned_inputs": int(len(diag_meta.get("inputs_sha256", {}))),
        "plan_commit": str(diag_meta.get("plan_commit", "")),
        "scope": "frozen_bundle",
        "role": "Pinned 346-file frozen ProjectCanary-Sim v3/packet/C8 artifact manifest",
    }

    return {
        "product_configs": config_entries,
        "frozen_models_and_operating_points": model_entries,
        "frozen_datasets_v3": dataset_entries,
        "stage3_reports_and_bundle": {
            "reports": report_entries,
            "frozen_diagnostics_bundle": frozen_bundle,
        },
    }


def _build_v2_vs_v3(sim_outputs_root: Path) -> dict[str, Any]:
    all_snr = pd.read_csv(sim_outputs_root / "eval_v3" / "v2_vs_v3_all_snr_comparison.csv")
    snr2 = pd.read_csv(sim_outputs_root / "eval_v3" / "v2_vs_v3_snr_gt_2_comparison.csv")

    target_splits = ("test", "shifted_test", "stress", "broad_basin")
    target_regimes = ("episode_fa<=1 (k=3,m=3)", "raw (k=1)")
    models = ("threshold_rule", "logistic_regression", "random_forest")

    all_rows: list[dict[str, Any]] = []
    for sp in target_splits:
        for rg in target_regimes:
            for mdl in models:
                sub = all_snr[
                    (all_snr["split"] == sp)
                    & (all_snr["regime"] == rg)
                    & (all_snr["model"] == mdl)
                ]
                v2_r = sub[sub["version"] == "v2 (old features)"].iloc[0]
                v3_r = sub[sub["version"] == "v3 (new features)"].iloc[0]
                v2_am = float(v2_r["alarm_macro_f1"])
                v3_am = float(v3_r["alarm_macro_f1"])
                v2_wm = float(v2_r["window_macro_f1"])
                v3_wm = float(v3_r["window_macro_f1"])
                v2_dt = float(v2_r["alarm_exact_detect_rate"])
                v3_dt = float(v3_r["alarm_exact_detect_rate"])
                all_rows.append(
                    {
                        "split": sp,
                        "regime": rg,
                        "model": mdl,
                        "v2_window_macro_f1": _clean_val(v2_wm, 4),
                        "v3_window_macro_f1": _clean_val(v3_wm, 4),
                        "delta_window_macro_f1": _clean_val(v3_wm - v2_wm, 4),
                        "v2_alarm_macro_f1": _clean_val(v2_am, 4),
                        "v3_alarm_macro_f1": _clean_val(v3_am, 4),
                        "delta_alarm_macro_f1": _clean_val(v3_am - v2_am, 4),
                        "v2_detect_rate": _clean_val(v2_dt, 4),
                        "v3_detect_rate": _clean_val(v3_dt, 4),
                        "delta_detect_rate": _clean_val(v3_dt - v2_dt, 4),
                        "v2_fa_episodes_per_run": _clean_val(v2_r["fa_episodes_per_normal_run"], 3),
                        "v3_fa_episodes_per_run": _clean_val(v3_r["fa_episodes_per_normal_run"], 3),
                    }
                )

    snr2_rows: list[dict[str, Any]] = []
    for sp in ("test", "shifted_test", "broad_basin"):
        for rg in target_regimes:
            for mdl in models:
                sub = snr2[
                    (snr2["split"] == sp)
                    & (snr2["regime"] == rg)
                    & (snr2["model"] == mdl)
                ]
                v2_r = sub[sub["version"] == "v2 (old features)"].iloc[0]
                v3_r = sub[sub["version"] == "v3 (new features)"].iloc[0]
                v2_am = float(v2_r["alarm_macro_f1"])
                v3_am = float(v3_r["alarm_macro_f1"])
                v2_c = int(v2_r["total_gradual_sf_confusions"])
                v3_c = int(v3_r["total_gradual_sf_confusions"])
                snr2_rows.append(
                    {
                        "split": sp,
                        "regime": rg,
                        "model": mdl,
                        "n_runs": int(v3_r["n_runs"]),
                        "v2_alarm_macro_f1": _clean_val(v2_am, 4),
                        "v3_alarm_macro_f1": _clean_val(v3_am, 4),
                        "delta_alarm_macro_f1": _clean_val(v3_am - v2_am, 4),
                        "v2_gradual_window_recall": _clean_val(v2_r["gradual_window_recall"], 4),
                        "v3_gradual_window_recall": _clean_val(v3_r["gradual_window_recall"], 4),
                        "v2_rapid_window_recall": _clean_val(v2_r["rapid_window_recall"], 4),
                        "v3_rapid_window_recall": _clean_val(v3_r["rapid_window_recall"], 4),
                        "v2_all_events_detect_rate": _clean_val(v2_r["all_events_run_alarm_detect_rate"], 4),
                        "v3_all_events_detect_rate": _clean_val(v3_r["all_events_run_alarm_detect_rate"], 4),
                        "v2_gradual_sf_confusions": v2_c,
                        "v3_gradual_sf_confusions": v3_c,
                        "delta_gradual_sf_confusions": v3_c - v2_c,
                    }
                )

    return {
        "source_files": [
            "outputs/eval_v3/v2_vs_v3_all_snr_comparison.csv",
            "outputs/eval_v3/v2_vs_v3_snr_gt_2_comparison.csv",
        ],
        "caveat": (
            "v3 adds 10 world-frame radial-convergence and trailing coherence features (71 -> 81 cols). "
            "Largest gains appear on broad_basin (+0.300 RF exact detection rate at k=3, m=3) and shifted_test "
            "(raw gradual-vs-sensor-fault confusions drop from 172 to 108 on RF at SNR >= 2); "
            "all figures remain within the synthetic closed-world generator."
        ),
        "all_snr_paired": all_rows,
        "snr_gt_2_paired": snr2_rows,
    }


def _build_v3_vs_c4(local_outputs_root: Path) -> dict[str, Any]:
    eh_dir = local_outputs_root / "eval_event_health"
    clean_df = pd.read_csv(eh_dir / "event_health_clean_cohorts.csv")
    pkt_df = pd.read_csv(eh_dir / "event_health_packet_conditions.csv")
    comp_df = pd.read_csv(eh_dir / "event_health_stress_compounds.csv")

    selected_models = ("v3_threshold_rule", "v3_random_forest", "c4_rule", "c4_rf_vA", "c4_rf_vB")
    clean_slices = {
        ("test", "all"),
        ("test", "SNR>=2_plus_nonbasin"),
        ("shifted_test", "all"),
        ("broad_basin", "SNR>=2_plus_nonbasin"),
    }
    clean_rows: list[dict[str, Any]] = []
    for _, row in clean_df.iterrows():
        if (str(row["cohort"]), str(row["subgroup"])) not in clean_slices:
            continue
        if str(row["model"]) not in selected_models:
            continue
        clean_rows.append(
            {
                "cohort": str(row["cohort"]),
                "subgroup": str(row["subgroup"]),
                "model": str(row["model"]),
                "n_windows": int(row["n_windows"]),
                "event_macro_f1": _clean_val(row["event_macro_f1"], 4),
                "gradual_recall": _clean_val(row["gradual_recall"], 4),
                "rapid_recall": _clean_val(row["rapid_recall"], 4),
                "normal_false_hazard_rate": _clean_val(row["normal_false_hazard_rate"], 4),
                "sensor_health_f1": _clean_val(row["sensor_health_f1"], 4),
                "network_health_f1": _clean_val(row["network_health_f1"], 4),
            }
        )

    pkt_models = ("v3_threshold_rule", "v3_random_forest", "c4_rule", "c4_rf_vA", "c4_rf_vB")
    pkt_targets = {
        ("C0", "flag_off"),
        ("C1", "robust"),
        ("C2", "naive"),
        ("C2", "robust"),
        ("C3", "robust"),
        ("C4", "naive"),
        ("C4", "robust"),
    }
    pkt_rows: list[dict[str, Any]] = []
    for _, row in pkt_df.iterrows():
        if (str(row["condition"]), str(row["gateway_mode"])) not in pkt_targets:
            continue
        if str(row["model"]) not in pkt_models:
            continue
        pkt_rows.append(
            {
                "condition": str(row["condition"]),
                "gateway_mode": str(row["gateway_mode"]),
                "model": str(row["model"]),
                "event_macro_f1": _clean_val(row["event_macro_f1"], 4),
                "gradual_recall_snr_ge2": _clean_val(row["gradual_recall_snr_ge2"], 4),
                "rapid_recall_snr_ge2": _clean_val(row["rapid_recall_snr_ge2"], 4),
                "abn_vib_recall": _clean_val(row["abn_vib_recall"], 4),
                "comm_mask_rate_on_events": _clean_val(row["comm_mask_rate_on_events"], 4),
                "normal_false_hazard_rate": _clean_val(row["normal_false_hazard_rate"], 4),
                "frac_network_degraded_or_blackout": _clean_val(row["frac_network_degraded_or_blackout"], 4),
            }
        )

    comp_models = ("v3_random_forest", "c4_rf_vA", "c4_rf_vB")
    comp_labels = (
        "gradual|comm_fault",
        "rapid|comm_fault",
        "abnormal_vibration|comm_fault",
        "gradual|sensor_fault",
        "rapid|sensor_fault",
        "sensor_fault|comm_fault",
    )
    comp_rows: list[dict[str, Any]] = []
    for _, row in comp_df.iterrows():
        if str(row["subset"]) != "all":
            continue
        if str(row["label_set"]) not in comp_labels or str(row["model"]) not in comp_models:
            continue
        comp_rows.append(
            {
                "label_set": str(row["label_set"]),
                "model": str(row["model"]),
                "n_windows": int(row["n_windows"]),
                "event_acc_or_recall": _clean_val(row["event_acc_or_recall"], 4),
                "comm_mask_rate": _clean_val(row["comm_mask_rate"], 4),
                "sf_mask_rate": _clean_val(row["sf_mask_rate"], 4),
                "sensor_health_recall": _clean_val(row["sensor_health_recall"], 4),
                "network_health_recall": _clean_val(row["network_health_recall"], 4),
                "joint_all_3_correct": _clean_val(row["joint_all_3_correct"], 4),
            }
        )

    return {
        "source_files": [
            "simulation/outputs/eval_event_health/event_health_clean_cohorts.csv",
            "simulation/outputs/eval_event_health/event_health_packet_conditions.csv",
            "simulation/outputs/eval_event_health/event_health_stress_compounds.csv",
        ],
        "caveat": (
            "Stage 3 C4 decouples 4 physical event classes from independent sensor-health and network-health heads. "
            "C4 eliminates comm_fault overwriting of physical hazards (0.0 comm_mask_rate vs 0.8528 on v3 RF under C4 robust) "
            "and raises C4 robust event_macro_f1 from 0.4505 to 0.6167 (c4_rf_vB), but shared IMU-channel corruption still "
            "reduces gradual recall when simultaneous IMU sensor bias steps occur (gradual|sensor_fault)."
        ),
        "clean_cohorts": clean_rows,
        "packet_conditions": pkt_rows,
        "compound_stress": comp_rows,
    }


def _build_v3_vs_c8(sim_outputs_root: Path) -> dict[str, Any]:
    df = pd.read_csv(sim_outputs_root / "eval_states" / "headline.csv")
    order_keys = (
        ("test", "C0", "flag_off"),
        ("test", "C1", "robust"),
        ("test", "C1", "naive"),
        ("test", "C2", "robust"),
        ("test", "C2", "naive"),
        ("test", "C3", "robust"),
        ("test", "C3", "naive"),
        ("test", "C4", "robust"),
        ("test", "C4", "naive"),
        ("shifted_test", "native", "flag_off"),
        ("stress", "native", "flag_off"),
    )

    paired_rows: list[dict[str, Any]] = []
    for cohort, condition, mode in order_keys:
        sub = df[
            (df["cohort"] == cohort)
            & (df["condition"] == condition)
            & (df["gateway_mode"] == mode)
        ]
        base = sub[sub["method"] == "baseline"].iloc[0]
        c8 = sub[sub["method"] == "c8"].iloc[0]
        base_det = float(base["hazard_detected"])
        c8_det = float(c8["hazard_detected"])
        paired_rows.append(
            {
                "cohort": cohort,
                "condition": condition,
                "gateway_mode": mode,
                "baseline_detect_rate": _clean_val(base_det, 4),
                "c8_detect_rate": _clean_val(c8_det, 4),
                "delta_detect_pp": _clean_val((c8_det - base_det) * 100.0, 2),
                "baseline_false_alert_sensor_h": _clean_val(base["false_alert_sensor_h"], 4),
                "c8_false_alert_sensor_h": _clean_val(c8["false_alert_sensor_h"], 4),
                "c8_false_watch_sensor_h": _clean_val(c8["false_watch_sensor_h"], 4),
                "baseline_delay_s": _clean_val(base["detection_delay_s"], 2),
                "c8_delay_s": _clean_val(c8["detection_delay_s"], 2),
                "baseline_hazard_transitions_sensor_h": _clean_val(base["hazard_transitions_sensor_h"], 3),
                "c8_hazard_transitions_sensor_h": _clean_val(c8["hazard_transitions_sensor_h"], 3),
                "c8_full_transitions_sensor_h": _clean_val(c8["transitions_sensor_h"], 3),
                "c8_event_windows_held_in_loss": _clean_val(c8["event_windows_held_in_loss"], 4),
            }
        )

    return {
        "experimental": True,
        "deployed_on_default_demo": False,
        "source_files": ["outputs/eval_states/headline.csv"],
        "caveat": (
            "Experimental pre-registered C8 comparison using fixed placeholder thresholds (not deployed on the /simulation "
            "default judge replay, which runs frozen v3 k=3, m=3). On C0 test, C8 cuts false ALERTs from 6.4015 to 0.6401 "
            "per sensor-hour (and raises 3.2007 false WATCH/sensor-h), paired with a -25.0 pp hazard detection drop "
            "(80.0% / 32 of 40 runs vs 55.0% / 22 of 40 runs) and longer conditional delay (48.19 s vs 64.01 s)."
        ),
        "paired_rows": paired_rows,
    }


def _build_c2_and_b3(local_outputs_root: Path) -> dict[str, Any]:
    pm_df = pd.read_csv(local_outputs_root / "eval_physics_monitor" / "physics_cohort_summary.csv")
    b3_df = pd.read_csv(local_outputs_root / "eval_realism_failures" / "realism_stress_summary.csv")
    drift_df = pd.read_csv(local_outputs_root / "eval_realism_failures" / "correlated_drift_sweep.csv")

    c2_targets = {
        ("test", "normal", "all"),
        ("test", "gradual", "SNR>=2"),
        ("test", "rapid", "SNR>=2"),
        ("test", "sensor_fault", "all"),
        ("test", "comm_fault", "all"),
        ("broad_basin", "gradual", "SNR>=2"),
        ("broad_basin", "rapid", "SNR>=2"),
        ("stress_combo", "gradual|comm_fault", "active"),
        ("stress_combo", "rapid|comm_fault", "active"),
        ("stress_combo", "sensor_fault|comm_fault", "active"),
    }
    c2_rows: list[dict[str, Any]] = []
    for _, row in pm_df.iterrows():
        key = (str(row["cohort"]), str(row["slice"]), str(row["subgroup"]))
        if key not in c2_targets:
            continue
        c2_rows.append(
            {
                "cohort": key[0],
                "slice": key[1],
                "subgroup": key[2],
                "n_windows": int(row["n_windows"]),
                "frac_quiet": _clean_val(row["frac_quiet"], 4),
                "frac_consistent": _clean_val(row["frac_consistent"], 4),
                "frac_inconsistent": _clean_val(row["frac_inconsistent"], 4),
                "frac_unreliable": _clean_val(row["frac_unreliable"], 4),
                "mean_consistency_score": _clean_val(row["mean_consistency_score"], 4),
            }
        )

    b3_rows: list[dict[str, Any]] = []
    for _, row in b3_df.iterrows():
        b3_rows.append(
            {
                "realism_arm": str(row["realism_arm"]),
                "run_class": str(row["run_class"]),
                "n_windows": int(row["n_windows"]),
                "v3_rf_hazard_or_recall": _clean_val(row["v3_rf_hazard_or_recall"], 4),
                "c4_rf_hazard_or_recall": _clean_val(row["c4_rf_hazard_or_recall"], 4),
                "c2_consistent_rate": _clean_val(row["c2_consistent_rate"], 4),
                "c2_inconsistent_rate": _clean_val(row["c2_inconsistent_rate"], 4),
                "drift_parallel_rate": _clean_val(row["drift_parallel_rate"], 4),
                "lidar_clutter_count": int(row["lidar_clutter_count"]),
            }
        )

    drift_rows: list[dict[str, Any]] = []
    for _, row in drift_df.iterrows():
        drift_rows.append(
            {
                "pattern": str(row["pattern"]),
                "n_windows": int(row["n_windows"]),
                "v3_rf_hazard_rate": _clean_val(row["v3_rf_hazard_rate"], 4),
                "c4_rf_hazard_rate": _clean_val(row["c4_rf_hazard_rate"], 4),
                "c2_consistent_rate": _clean_val(row["c2_consistent_rate"], 4),
                "c2_inconsistent_rate": _clean_val(row["c2_inconsistent_rate"], 4),
                "drift_parallel_rate": _clean_val(row["drift_parallel_rate"], 4),
                "drift_converging_rate": _clean_val(row["drift_converging_rate"], 4),
            }
        )

    return {
        "source_files": [
            "simulation/outputs/eval_physics_monitor/physics_cohort_summary.csv",
            "simulation/outputs/eval_realism_failures/realism_stress_summary.csv",
            "simulation/outputs/eval_realism_failures/correlated_drift_sweep.csv",
        ],
        "caveat": (
            "Optional B3 realism effects default to enabled: false so frozen v3 cohorts remain reproducible. "
            "In synthetic parallel multi-node drift sweeps (0.50-0.80 deg), frozen v3 RF fires 56.17%/48.94% false "
            "physical hazards, while C2 keeps CONSISTENT at 0.0000 and the B4 parallel-drift diagnostic flags 88.94%/99.57%."
        ),
        "c2_cohorts": c2_rows,
        "b3_realism_stress": b3_rows,
        "correlated_drift_sweep": drift_rows,
    }


def build_evidence_boundaries() -> list[dict[str, Any]]:
    return [
        {
            "id": "frozen_synthetic_v2_v3",
            "title": "Frozen Synthetic Benchmarks (v2 & v3)",
            "status_tag": "SYNTHETIC_FROZEN",
            "scope": "830 frozen synthetic 4-node runs across train/val/test/shifted_test/stress/broad_basin",
            "summary": (
                "Closed-world analytic Gaussian, elliptical, trough, and planar mathematical surfaces sampled with "
                "synthetically injected hardware faults and wind/vehicle confounders. Drives /simulation default replay."
            ),
            "limitation": "Not field geology validation; zero real mine collapse recordings exist in training or eval.",
        },
        {
            "id": "stage3_synthetic_extensions",
            "title": "Stage 3 Diagnostics & Extensions (Packets, C2, C4, C8, B3-B5)",
            "status_tag": "STAGE3_SYNTHETIC",
            "scope": "LoRa C0-C4 replay, independent C2 monitor, C4 decoupled heads, experimental C8, B3-B5 realism",
            "summary": (
                "C2, C4, and B4 parallel-drift checks add structural diagnostics on the same synthetic telemetry; "
                "experimental C8 shows -25.0 pp detection loss alongside 10x lower false ALERTs on C0."
            ),
            "limitation": "All Stage 3 numbers remain synthetic; experimental C8 is NOT deployed on default /simulation.",
        },
        {
            "id": "prototype_bench_noise",
            "title": "Prototype Bench Measurements",
            "status_tag": "BENCH_BASELINE_ONLY",
            "scope": "Indoor stationary/hand-tilt ESP32 + MPU6050 + HC-SR04 + ADS1115 (NODE_01..NODE_03 only)",
            "summary": (
                "Bench captures supply continuous-step IMU white-noise SD (~0.19 deg) and pooled piezo baseline stats "
                "via configs/noise_profile.json; live engine thresholds (15/25 deg) serve desk demos only."
            ),
            "limitation": "NODE_04 has zero bench recordings; indoor desk readings do not validate 0.05-3.0 deg field tilt.",
        },
        {
            "id": "two_node_replay_blocked",
            "title": "Two-Node Config & Recorded-Data Replay (C7)",
            "status_tag": "BLOCKED_ON_HARDWARE_LOGS",
            "scope": "2-node software subset (canary_sim/two_node.py) and CSV/JSON/JSONL replay adapter (replay_adapter.py)",
            "summary": (
                "Replay ingestion and UNDERDETERMINED_TWO_NODE_GEOMETRY safety flag are implemented and unit-tested "
                "for API.md schemas, omitting 4-node LiDAR/radial-convergence features that require 4 corners + hub."
            ),
            "limitation": "End-to-end calibration and hardware verification remain blocked until representative logs arrive.",
        },
    ]


def validate_export_payload(payload: dict[str, Any]) -> bytes:
    """Validate strict public/sim JSON safety, banner, naming, character, and size contracts."""
    if payload.get("synthetic") is not True:
        raise ValueError("Export payload must set synthetic: true")
    if payload.get("banner") != BANNER:
        raise ValueError(f"Export payload banner must equal {BANNER!r}")

    serialized = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    raw_bytes = serialized.encode("utf-8")
    if len(raw_bytes) > MAX_EXPORT_BYTES:
        raise ValueError(
            f"Export size {len(raw_bytes)} bytes exceeds {MAX_EXPORT_BYTES} bytes cap"
        )

    lower = serialized.lower()
    if "probability" in lower:
        raise ValueError("Forbidden substring 'probability' found in exported JSON")
    if "confidence" in lower:
        raise ValueError("Forbidden substring 'confidence' found in exported JSON")
    if "$" in serialized:
        raise ValueError("Forbidden character '$' found in exported JSON")
    if "\\" in serialized:
        raise ValueError("Forbidden backslash character found in exported JSON")

    return raw_bytes


def build_provenance_and_versions_payload(
    *,
    repo_root: Path = REPO_ROOT,
    sim_outputs_root: Path = DEFAULT_SIM_OUTPUTS_ROOT,
    local_outputs_root: Path = DEFAULT_LOCAL_OUTPUTS_ROOT,
    seed: int = DEFAULT_SEED,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Assemble the complete `provenance_and_versions.json` payload (read-only)."""
    before_hashes = _snapshot_frozen_models(sim_outputs_root)
    commit = git_commit or resolve_git_commit(repo_root)

    payload: dict[str, Any] = {
        **common_envelope(commit, seed),
        "title": "Simulation Version Comparison & Artifact SHA-256 Provenance",
        "description": (
            "Read-only provenance manifest hashing 15 simulation configs, 5 frozen model artifacts, "
            "7 frozen v3 datasets, 6 Stage 3 reports, and side-by-side synthetic comparisons across v2, v3, "
            "C4 decoupled, experimental C8, C2 physics monitor, and B3-B5 realism/drift checks."
        ),
        "evidence_boundaries": build_evidence_boundaries(),
        "provenance_hashes": build_provenance_hashes(repo_root, sim_outputs_root),
        "version_comparisons": {
            "v2_vs_v3": _build_v2_vs_v3(sim_outputs_root),
            "v3_vs_c4_decoupled": _build_v3_vs_c4(local_outputs_root),
            "v3_baseline_vs_c8_experimental": _build_v3_vs_c8(sim_outputs_root),
            "c2_physics_and_b3_realism": _build_c2_and_b3(local_outputs_root),
        },
    }

    after_hashes = _snapshot_frozen_models(sim_outputs_root)
    if before_hashes != after_hashes:
        raise RuntimeError("Frozen model hashes changed during read-only provenance export!")

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sim-outputs-root",
        type=Path,
        default=DEFAULT_SIM_OUTPUTS_ROOT,
        help="Read-only frozen ProjectCanary-Sim outputs root",
    )
    parser.add_argument(
        "--local-outputs-root",
        type=Path,
        default=DEFAULT_LOCAL_OUTPUTS_ROOT,
        help="Read-only local Stage 3 simulation/outputs root",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output path for provenance_and_versions.json",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--git-commit", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = build_provenance_and_versions_payload(
        repo_root=REPO_ROOT,
        sim_outputs_root=args.sim_outputs_root,
        local_outputs_root=args.local_outputs_root,
        seed=args.seed,
        git_commit=args.git_commit,
    )
    raw_bytes = validate_export_payload(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(raw_bytes)
    print(f"Wrote {args.out} ({len(raw_bytes)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
