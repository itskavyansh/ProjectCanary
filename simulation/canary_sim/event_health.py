"""C4 Separate Physical Event and Health Outputs (SYNTHETIC / SIMULATION).

Decouples physical ground-event inference (`normal`, `gradual`, `rapid`,
`abnormal_vibration`) from sensor health (`OK`, `SENSOR_DEGRADED`) and network
health (`OK`, `NETWORK_DEGRADED`, `BLACKOUT`), while exposing explicit window
observability (`OBSERVABLE`, `PARTIAL_COVERAGE`, `BLIND_BLACKOUT`).

Key guarantees:
- Strictly observable model inputs only (`diag_*`, `label`, `label_set`, etc. rejected).
- Exact invariance under consistent node-ID permutations and constant time shifts
  via sorted order statistics across nodes (`r0 >= r1 >= r2 >= r3`) and time-shift-free
  features.
- Physical event feature block (`X_event`) omits all `comm_*`, `*_missing_frac`,
  `*_latency*`, `hub_*`, `*_lidar_*`, `*_tilt_angle_rad`, and `r3` zero-fallback columns
  so packet loss cannot mask or fabricate physical events.
- Sensor health feature block (`X_sensor_health`) masks out unavailable/blacked-out
  nodes (`missing_frac >= active_node_max_missing_frac`) before computing IMU stats so
  packet loss cannot fabricate `stuck_at` or single-node faults.
- All fitting, imputation, scaling, and operating-point selection are guarded strictly
  to `train`/`val` splits via `models.guard_no_test_data`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from . import features as F, labels as L, models as M

NODES: tuple[str, ...] = tuple(F.NODES)
EVENT_CLASSES: tuple[str, ...] = ("normal", "gradual", "rapid", "abnormal_vibration")
_EVENT_PRIORITY: tuple[str, ...] = ("rapid", "gradual", "abnormal_vibration")


class SensorHealthStatus:
    OK = "OK"
    SENSOR_DEGRADED = "SENSOR_DEGRADED"
    ALL = ("OK", "SENSOR_DEGRADED")


class NetworkHealthStatus:
    OK = "OK"
    NETWORK_DEGRADED = "NETWORK_DEGRADED"
    BLACKOUT = "BLACKOUT"
    ALL = ("OK", "NETWORK_DEGRADED", "BLACKOUT")


class EventObservability:
    OBSERVABLE = "OBSERVABLE"
    PARTIAL_COVERAGE = "PARTIAL_COVERAGE"
    BLIND_BLACKOUT = "BLIND_BLACKOUT"
    ALL = ("OBSERVABLE", "PARTIAL_COVERAGE", "BLIND_BLACKOUT")


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "event_health_default.yaml"

_SYMMETRIC_DIR_COLS: tuple[str, ...] = (
    "dir_pairwise_cos_mean",
    "dir_pairwise_cos_min",
    "dir_circular_spread",
    "dir_win_convergence_align_cos",
    "dir_win_convergence_weighted_cos",
    "dir_win_convergence_residual_m",
    "dir_convergence_align_cos",
    "dir_convergence_weighted_cos",
    "dir_convergence_residual_m",
)

_SYMMETRIC_COH_COLS: tuple[str, ...] = (
    "coherence",
    "coherence_signed_tx",
    "coherence_signed_ty",
    "coherence_signed_mean",
    "coherence_trailing_wx",
    "coherence_trailing_wy",
    "coherence_trailing_signed_mean",
    "coherence_trailing_mag",
)

EVENT_FEATURE_COLUMNS: tuple[str, ...] = (
    "tilt_mean_r0",
    "tilt_mean_r1",
    "tilt_mean_r2",
    "tilt_mean_top3_mean",
    "tilt_mean_r0_over_r1",
    "tilt_mean_r1_over_r2",
    "tilt_mean_r0_minus_r1",
    "tilt_std_r0",
    "tilt_std_r1",
    "tilt_std_r2",
    "tilt_std_r0_over_r1",
    "tilt_abs_slope_r0",
    "tilt_abs_slope_r1",
    "tilt_abs_slope_r2",
    "tilt_abs_slope_max",
    "long_slope_abs_r0",
    "long_slope_abs_r1",
    "long_slope_abs_r2",
    "long_slope_max_deg_s",
    *_SYMMETRIC_DIR_COLS,
    *_SYMMETRIC_COH_COLS,
    "piezo_peak_r0",
    "piezo_peak_r1",
    "piezo_peak_r2",
    "piezo_rms_r0",
    "piezo_rms_r1",
    "piezo_rms_r2",
    "piezo_rms_top3_mean",
    "piezo_p2p_r0",
    "piezo_p2p_r1",
    "piezo_p2p_r2",
    "piezo_imp_r0",
    "piezo_imp_r1",
    "piezo_imp_r2",
    "piezo_impulse_total",
    "piezo_nodes_with_impulse",
)

SENSOR_HEALTH_FEATURE_COLUMNS: tuple[str, ...] = (
    "hub_common_mode_m",
    "hub_common_mode_abs_m",
    "hub_residual_abs_max_m",
    "hub_staleness_max_s",
    "lidar_range_abs_r0",
    "lidar_range_abs_r1",
    "lidar_range_abs_r2",
    "lidar_range_abs_r3",
    "lidar_res_abs_r0",
    "lidar_res_abs_r1",
    "lidar_res_abs_r2",
    "lidar_res_abs_r3",
    "lidar_stale_r0",
    "lidar_stale_r1",
    "lidar_stale_r2",
    "lidar_stale_r3",
    "active_imu_mean_max",
    "active_imu_mean_2nd",
    "active_imu_ratio_max_over_2nd",
    "active_imu_std_max",
    "active_imu_std_min",
    "active_imu_std_ratio_max_over_2nd",
    "node_stuck_count",
    "active_imu_abs_slope_max",
    "dir_convergence_weighted_cos",
    "dir_convergence_residual_m",
    "dir_win_convergence_weighted_cos",
    "dir_win_convergence_residual_m",
    "coherence",
    "coherence_signed_mean",
)

NETWORK_HEALTH_FEATURE_COLUMNS: tuple[str, ...] = (
    "comm_missing_frac_net",
    "miss_frac_r0",
    "miss_frac_r1",
    "miss_frac_r2",
    "miss_frac_r3",
    "comm_max_burst_len",
    "comm_nodes_unavailable",
    "comm_latency_mean_s",
    "comm_latency_max_s",
)

# Assert static column isolation at import time
assert not any(
    c.startswith("comm_") or c.startswith("hub_") or "missing_frac" in c or "lidar" in c or c.startswith("diag_")
    for c in EVENT_FEATURE_COLUMNS
), "EVENT_FEATURE_COLUMNS must remain strictly free of comm/hub/diag features."


def load_event_health_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration for C4 decoupled models and observability thresholds."""
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with p.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _node_matrix(df: pd.DataFrame, suffix: str) -> np.ndarray:
    cols = [f"{n}_{suffix}" for n in NODES]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required per-node columns: {missing}")
    return df[cols].to_numpy(dtype=float)


def _sort_desc(mat: np.ndarray) -> np.ndarray:
    return np.sort(mat, axis=1)[:, ::-1]


def decompose_ground_truth(df: pd.DataFrame) -> pd.DataFrame:
    """Decompose single- or compound-condition `label_set`/`label` into 3 target heads."""
    if "label" not in df.columns:
        raise ValueError("DataFrame is missing required 'label' column for target decomposition.")
    labels = df["label"].fillna("normal").astype(str).to_numpy()
    if "label_set" in df.columns:
        lsets = df["label_set"].fillna("").astype(str).to_numpy()
    else:
        lsets = labels

    n = len(df)
    y_event = np.empty(n, dtype=object)
    y_sensor = np.full(n, SensorHealthStatus.OK, dtype=object)
    y_network = np.full(n, NetworkHealthStatus.OK, dtype=object)
    y_sensor_bin = np.zeros(n, dtype=int)
    y_network_bin = np.zeros(n, dtype=int)
    is_trans = labels == L.TRANSITION

    for i in range(n):
        if is_trans[i]:
            y_event[i] = L.TRANSITION
            continue
        raw = lsets[i].strip() if lsets[i] else labels[i].strip()
        active = {tok.strip() for tok in raw.split("|") if tok.strip()} if raw else {labels[i]}
        ev = "normal"
        for candidate in _EVENT_PRIORITY:
            if candidate in active:
                ev = candidate
                break
        y_event[i] = ev
        if "sensor_fault" in active:
            y_sensor[i] = SensorHealthStatus.SENSOR_DEGRADED
            y_sensor_bin[i] = 1
        if "comm_fault" in active:
            y_network[i] = NetworkHealthStatus.NETWORK_DEGRADED
            y_network_bin[i] = 1

    return pd.DataFrame(
        {
            "is_transition": is_trans,
            "y_event": y_event,
            "y_sensor_health": y_sensor,
            "y_network_health": y_network,
            "y_sensor_bin": y_sensor_bin,
            "y_network_bin": y_network_bin,
        },
        index=df.index,
    )


def build_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build permutation-invariant, tilt+piezo-only physical event features (`X_event`).

    Excludes `comm_*`, `*_missing_frac`, `*_latency*`, `hub_*`, `*_lidar_*`,
    `*_tilt_angle_rad`, `diag_*`, and 4th-rank (`r3`) zero-fallback columns.
    """
    m_desc = _sort_desc(_node_matrix(df, "mean"))
    s_desc = _sort_desc(_node_matrix(df, "std"))
    sl_desc = _sort_desc(np.abs(_node_matrix(df, "slope")))
    lsl_desc = _sort_desc(np.abs(_node_matrix(df, "long_slope_deg_s")))

    pk_desc = _sort_desc(_node_matrix(df, "piezo_peak_max"))
    rms_desc = _sort_desc(_node_matrix(df, "piezo_rms_mean"))
    p2p_desc = _sort_desc(_node_matrix(df, "piezo_p2p_max"))
    imp_mat = _node_matrix(df, "piezo_impulse_count")
    imp_desc = _sort_desc(imp_mat)

    data: dict[str, Any] = {
        "tilt_mean_r0": m_desc[:, 0],
        "tilt_mean_r1": m_desc[:, 1],
        "tilt_mean_r2": m_desc[:, 2],
        "tilt_mean_top3_mean": np.mean(m_desc[:, :3], axis=1),
        "tilt_mean_r0_over_r1": m_desc[:, 0] / np.maximum(m_desc[:, 1], 0.15),
        "tilt_mean_r1_over_r2": m_desc[:, 1] / np.maximum(m_desc[:, 2], 0.15),
        "tilt_mean_r0_minus_r1": m_desc[:, 0] - m_desc[:, 1],
        "tilt_std_r0": s_desc[:, 0],
        "tilt_std_r1": s_desc[:, 1],
        "tilt_std_r2": s_desc[:, 2],
        "tilt_std_r0_over_r1": s_desc[:, 0] / np.maximum(s_desc[:, 1], 0.05),
        "tilt_abs_slope_r0": sl_desc[:, 0],
        "tilt_abs_slope_r1": sl_desc[:, 1],
        "tilt_abs_slope_r2": sl_desc[:, 2],
        "tilt_abs_slope_max": sl_desc[:, 0],
        "long_slope_abs_r0": lsl_desc[:, 0],
        "long_slope_abs_r1": lsl_desc[:, 1],
        "long_slope_abs_r2": lsl_desc[:, 2],
        "long_slope_max_deg_s": lsl_desc[:, 0],
    }
    for c in _SYMMETRIC_DIR_COLS + _SYMMETRIC_COH_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing observable symmetry/convergence column: {c}")
        data[c] = df[c].to_numpy(dtype=float)

    data.update(
        {
            "piezo_peak_r0": pk_desc[:, 0],
            "piezo_peak_r1": pk_desc[:, 1],
            "piezo_peak_r2": pk_desc[:, 2],
            "piezo_rms_r0": rms_desc[:, 0],
            "piezo_rms_r1": rms_desc[:, 1],
            "piezo_rms_r2": rms_desc[:, 2],
            "piezo_rms_top3_mean": np.mean(rms_desc[:, :3], axis=1),
            "piezo_p2p_r0": p2p_desc[:, 0],
            "piezo_p2p_r1": p2p_desc[:, 1],
            "piezo_p2p_r2": p2p_desc[:, 2],
            "piezo_imp_r0": imp_desc[:, 0],
            "piezo_imp_r1": imp_desc[:, 1],
            "piezo_imp_r2": imp_desc[:, 2],
            "piezo_impulse_total": np.sum(imp_mat, axis=1),
            "piezo_nodes_with_impulse": np.sum(imp_mat > 0.5, axis=1).astype(float),
        }
    )
    return pd.DataFrame(data, columns=list(EVENT_FEATURE_COLUMNS), index=df.index)


def build_sensor_health_features(
    df: pd.DataFrame, active_node_max_missing_frac: float = 0.80
) -> pd.DataFrame:
    """Build active-node-aware, permutation-invariant sensor health features (`X_sensor_health`).

    Nodes with `missing_frac >= active_node_max_missing_frac` are excluded before
    computing IMU min/max/2nd/stuck statistics so comm outages cannot fabricate stuck-at
    or single-node IMU faults.
    """
    m_mat = _node_matrix(df, "mean")
    s_mat = _node_matrix(df, "std")
    sl_mat = np.abs(_node_matrix(df, "slope"))
    ms_mat = _node_matrix(df, "missing_frac")

    lr_abs = _sort_desc(np.abs(_node_matrix(df, "lidar_range_change_m")))
    lres_abs = _sort_desc(np.abs(_node_matrix(df, "lidar_residual_m")))
    lstale = _sort_desc(_node_matrix(df, "lidar_staleness_s"))

    active = ms_mat < float(active_node_max_missing_frac)
    n_active = np.sum(active, axis=1)

    m_act_desc = np.sort(np.where(active, m_mat, -np.inf), axis=1)[:, ::-1]
    s_act_desc = np.sort(np.where(active, s_mat, -np.inf), axis=1)[:, ::-1]
    s_act_asc = np.sort(np.where(active, s_mat, np.inf), axis=1)
    sl_act_max = np.max(np.where(active, sl_mat, 0.0), axis=1)

    has1 = n_active >= 1
    has2 = n_active >= 2

    mean_max = np.where(has1, np.maximum(m_act_desc[:, 0], 0.0), np.nan)
    mean_2nd = np.where(has2, np.maximum(m_act_desc[:, 1], 0.0), mean_max)
    ratio_max_2nd = np.where(has2, mean_max / np.maximum(mean_2nd, 0.15), 1.0)

    std_max = np.where(has1, np.maximum(s_act_desc[:, 0], 0.0), np.nan)
    std_2nd = np.where(has2, np.maximum(s_act_desc[:, 1], 0.0), std_max)
    # Missing/blackout windows with 0 active IMU nodes yield NaN so neither rules nor scalers fake stuck-at
    std_min = np.where(has1, np.maximum(s_act_asc[:, 0], 0.0), np.nan)
    std_ratio = np.where(has2, std_max / np.maximum(std_2nd, 0.05), 1.0)
    node_stuck = np.sum(active & (s_mat <= 1e-4), axis=1).astype(float)

    hub_cm = df["hub_common_mode_m"].to_numpy(dtype=float)
    data = {
        "hub_common_mode_m": hub_cm,
        "hub_common_mode_abs_m": np.abs(hub_cm),
        "hub_residual_abs_max_m": df["hub_residual_abs_max_m"].to_numpy(dtype=float),
        "hub_staleness_max_s": df["hub_staleness_max_s"].to_numpy(dtype=float),
        "lidar_range_abs_r0": lr_abs[:, 0],
        "lidar_range_abs_r1": lr_abs[:, 1],
        "lidar_range_abs_r2": lr_abs[:, 2],
        "lidar_range_abs_r3": lr_abs[:, 3],
        "lidar_res_abs_r0": lres_abs[:, 0],
        "lidar_res_abs_r1": lres_abs[:, 1],
        "lidar_res_abs_r2": lres_abs[:, 2],
        "lidar_res_abs_r3": lres_abs[:, 3],
        "lidar_stale_r0": lstale[:, 0],
        "lidar_stale_r1": lstale[:, 1],
        "lidar_stale_r2": lstale[:, 2],
        "lidar_stale_r3": lstale[:, 3],
        "active_imu_mean_max": mean_max,
        "active_imu_mean_2nd": mean_2nd,
        "active_imu_ratio_max_over_2nd": ratio_max_2nd,
        "active_imu_std_max": std_max,
        "active_imu_std_min": std_min,
        "active_imu_std_ratio_max_over_2nd": std_ratio,
        "node_stuck_count": node_stuck,
        "active_imu_abs_slope_max": np.where(has1, sl_act_max, np.nan),
        "dir_convergence_weighted_cos": np.where(
            has2, df["dir_convergence_weighted_cos"].to_numpy(dtype=float), 0.0
        ),
        "dir_convergence_residual_m": np.where(
            has2, df["dir_convergence_residual_m"].to_numpy(dtype=float), 5.0
        ),
        "dir_win_convergence_weighted_cos": np.where(
            has2, df["dir_win_convergence_weighted_cos"].to_numpy(dtype=float), 0.0
        ),
        "dir_win_convergence_residual_m": np.where(
            has2, df["dir_win_convergence_residual_m"].to_numpy(dtype=float), 5.0
        ),
        "coherence": np.where(has2, df["coherence"].to_numpy(dtype=float), 0.0),
        "coherence_signed_mean": np.where(
            has2, df["coherence_signed_mean"].to_numpy(dtype=float), 0.0
        ),
    }
    return pd.DataFrame(data, columns=list(SENSOR_HEALTH_FEATURE_COLUMNS), index=df.index)


def build_network_health_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build permutation-invariant communication/network health features (`X_network_health`)."""
    miss_desc = _sort_desc(_node_matrix(df, "missing_frac"))
    data = {
        "comm_missing_frac_net": df["comm_missing_frac_net"].to_numpy(dtype=float),
        "miss_frac_r0": miss_desc[:, 0],
        "miss_frac_r1": miss_desc[:, 1],
        "miss_frac_r2": miss_desc[:, 2],
        "miss_frac_r3": miss_desc[:, 3],
        "comm_max_burst_len": df["comm_max_burst_len"].to_numpy(dtype=float),
        "comm_nodes_unavailable": df["comm_nodes_unavailable"].to_numpy(dtype=float),
        "comm_latency_mean_s": df["comm_latency_mean_s"].to_numpy(dtype=float),
        "comm_latency_max_s": df["comm_latency_max_s"].to_numpy(dtype=float),
    }
    return pd.DataFrame(data, columns=list(NETWORK_HEALTH_FEATURE_COLUMNS), index=df.index)


def compute_event_observability(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> np.ndarray:
    """Classify observable telemetry coverage as `OBSERVABLE`, `PARTIAL_COVERAGE`, or `BLIND_BLACKOUT`."""
    obs = (cfg or {}).get("observability", {})
    hi_loss = float(obs.get("high_loss_threshold", 0.30))
    blk_loss = float(obs.get("blackout_missing_frac", 0.99))
    blk_nodes = int(obs.get("blackout_nodes_unavailable", 4))

    net_miss = df["comm_missing_frac_net"].to_numpy(dtype=float)
    unavail = df["comm_nodes_unavailable"].to_numpy(dtype=float)
    is_blackout = (unavail >= blk_nodes) | (net_miss >= blk_loss)
    is_partial = (~is_blackout) & ((unavail >= 1.0) | (net_miss >= hi_loss))
    out = np.full(len(df), EventObservability.OBSERVABLE, dtype=object)
    out[is_partial] = EventObservability.PARTIAL_COVERAGE
    out[is_blackout] = EventObservability.BLIND_BLACKOUT
    return out


def augment_train_missingness(train_df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Train-only 1-node and 2-node dropout augmentation for Variant B physical event robustness."""
    M.guard_no_test_data(train_df)
    if set(train_df["split"].unique()) != {"train"}:
        raise ValueError("augment_train_missingness requires split == 'train' only.")

    aug_cfg = cfg.get("variant_b_augmentation", {})
    rng = np.random.default_rng(int(aug_cfg.get("seed", 20261199)))
    f1 = float(aug_cfg.get("one_node_drop_frac", 0.25))
    f2 = float(aug_cfg.get("two_node_drop_frac", 0.10))

    base = train_df[L.trainable(train_df)].copy()
    eligible = base[base["label"] != "comm_fault"].reset_index(drop=True)
    if len(eligible) == 0:
        return base.reset_index(drop=True)

    parts = [base.reset_index(drop=True)]
    per_node_zero_suffixes = (
        "mean",
        "std",
        "slope",
        "long_slope_deg_s",
        "piezo_peak_max",
        "piezo_rms_mean",
        "piezo_p2p_max",
        "piezo_impulse_count",
    )

    for k_drop, frac in ((1, f1), (2, f2)):
        n_pick = int(round(frac * len(eligible)))
        if n_pick <= 0:
            continue
        idx = rng.choice(len(eligible), size=n_pick, replace=False)
        sub = eligible.iloc[idx].copy().reset_index(drop=True)
        for r_idx in range(n_pick):
            drop_nodes = rng.choice(len(NODES), size=k_drop, replace=False)
            for ni in drop_nodes:
                nd = NODES[int(ni)]
                for suf in per_node_zero_suffixes:
                    col = f"{nd}_{suf}"
                    if col in sub.columns:
                        sub.iat[r_idx, sub.columns.get_loc(col)] = 0.0
        parts.append(sub)

    return pd.concat(parts, ignore_index=True)


def _active_missing_limit(cfg: dict[str, Any]) -> float:
    return float(cfg.get("observability", {}).get("active_node_max_missing_frac", 0.80))


def _check_fit_inputs(train_df: pd.DataFrame, val_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    M.guard_no_test_data(train_df, val_df)
    if set(train_df["split"].unique()) != {"train"}:
        raise ValueError("train_df must contain only the 'train' split.")
    if set(val_df["split"].unique()) != {"val"}:
        raise ValueError("val_df must contain only the 'val' split.")
    tr = M.prepare_trainable(train_df)
    va = M.prepare_trainable(val_df)
    # Guard only standard feature columns if raw pipeline DataFrame is passed
    M.guard_model_features([c for c in F.feature_columns(tr) if c in tr.columns])
    return tr, va


def _select_health_threshold(
    y_true_bin: np.ndarray,
    y_event_val: np.ndarray,
    probs: np.ndarray,
    grid: list[float],
    max_normal_fpr: float,
) -> tuple[float, float, float]:
    """Tune binary health probability threshold on `val` F1 under normal-FPR budget."""
    norm_mask = y_event_val == "normal"
    best_th = 0.5
    best_f1 = -1.0
    best_fpr = 1.0
    fallback_th = 0.5
    fallback_f1 = -1.0
    fallback_fpr = 1.0

    for th in grid:
        th_f = float(th)
        preds = (probs >= th_f).astype(int)
        f1 = float(f1_score(y_true_bin, preds, zero_division=0))
        norm_neg = norm_mask & (y_true_bin == 0)
        fpr = float((preds[norm_neg] == 1).mean()) if norm_neg.any() else 0.0
        if f1 > fallback_f1:
            fallback_f1, fallback_th, fallback_fpr = f1, th_f, fpr
        if fpr <= max_normal_fpr and f1 > best_f1:
            best_f1, best_th, best_fpr = f1, th_f, fpr

    if best_f1 >= 0.0:
        return best_th, best_f1, best_fpr
    return fallback_th, fallback_f1, fallback_fpr


# ---------------------------------------------------------------------------
# Unified Decoupled Output Contract & Model Wrappers
# ---------------------------------------------------------------------------
def _assemble_output_df(
    df: pd.DataFrame,
    event_probs: np.ndarray,
    event_preds: np.ndarray,
    sensor_probs: np.ndarray,
    sensor_preds: np.ndarray,
    network_probs: np.ndarray,
    network_preds: np.ndarray,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    obs = compute_event_observability(df, cfg)
    net_out = network_preds.astype(object).copy()
    net_p = network_probs.astype(float).copy()
    blk = obs == EventObservability.BLIND_BLACKOUT
    net_out[blk] = NetworkHealthStatus.BLACKOUT
    net_p[blk] = 1.0

    hazard_score = 1.0 - event_probs[:, 0]
    return pd.DataFrame(
        {
            "event_class": event_preds,
            "p_event_normal": event_probs[:, 0],
            "p_event_gradual": event_probs[:, 1],
            "p_event_rapid": event_probs[:, 2],
            "p_event_abnormal_vibration": event_probs[:, 3],
            "event_hazard_score": np.clip(hazard_score, 0.0, 1.0),
            "event_observability": obs,
            "sensor_health": sensor_preds,
            "p_sensor_degraded": np.clip(sensor_probs, 0.0, 1.0),
            "network_health": net_out,
            "p_network_degraded": np.clip(net_p, 0.0, 1.0),
        },
        index=df.index,
    )


@dataclass
class DecoupledRuleModel:
    """Decoupled 3-head interpretable threshold classifier (`c4_rule`)."""

    name: str
    config: dict[str, Any]
    event_thresholds: dict[str, float] = field(default_factory=dict)
    sensor_thresholds: dict[str, float] = field(default_factory=dict)
    network_thresholds: dict[str, float] = field(default_factory=dict)
    val_summary: dict[str, Any] = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        x_ev = build_event_features(df)
        x_sh = build_sensor_health_features(df, active_node_max_missing_frac=_active_missing_limit(cfg))
        x_nw = build_network_health_features(df)

        # 1. Event head (uses X_event ONLY: zero hub/comm influence)
        ev_pred = _apply_event_rule(x_ev, self.event_thresholds)
        ev_probs = np.zeros((len(df), len(EVENT_CLASSES)), dtype=float)
        for ci, cname in enumerate(EVENT_CLASSES):
            ev_probs[ev_pred == cname, ci] = 1.0

        # 2. Sensor health head (uses X_sensor_health ONLY: active-node IMU + hub LiDAR, blackout staleness suppressed)
        is_blackout = compute_event_observability(df, cfg) == EventObservability.BLIND_BLACKOUT
        sh_bin = _apply_sensor_rule(x_sh, self.sensor_thresholds, is_blackout=is_blackout)
        sh_pred = np.where(sh_bin, SensorHealthStatus.SENSOR_DEGRADED, SensorHealthStatus.OK)
        sh_prob = sh_bin.astype(float)

        # 3. Network health head (uses X_network_health ONLY)
        nw_bin = _apply_network_rule(x_nw, self.network_thresholds)
        nw_pred = np.where(nw_bin, NetworkHealthStatus.NETWORK_DEGRADED, NetworkHealthStatus.OK)
        nw_prob = nw_bin.astype(float)

        return _assemble_output_df(df, ev_probs, ev_pred, sh_prob, sh_pred, nw_prob, nw_pred, cfg)


def _apply_event_rule(x_ev: pd.DataFrame, th: dict[str, float]) -> np.ndarray:
    n = len(x_ev)
    out = np.full(n, "normal", dtype=object)

    t_r0 = x_ev["tilt_mean_r0"].to_numpy(dtype=float)
    t_r1 = x_ev["tilt_mean_r1"].to_numpy(dtype=float)
    t_r2 = x_ev["tilt_mean_r2"].to_numpy(dtype=float)
    t_med = 0.5 * (t_r1 + t_r2)
    sl_max = x_ev["tilt_abs_slope_max"].to_numpy(dtype=float)
    lsl_max = x_ev["long_slope_max_deg_s"].to_numpy(dtype=float)

    ratio_01 = x_ev["tilt_mean_r0_over_r1"].to_numpy(dtype=float)
    conv_res = x_ev["dir_convergence_residual_m"].to_numpy(dtype=float)
    conv_wcos = x_ev["dir_convergence_weighted_cos"].to_numpy(dtype=float)

    eff_ratio_th = np.where(
        (conv_wcos > 0.75) & (conv_res < th["dir_convergence_residual_m_th"]),
        th["imu_single_node_ratio_th"] * 1.25,
        np.where(conv_wcos < -0.15, th["imu_single_node_ratio_th"] * 0.78, th["imu_single_node_ratio_th"]),
    )
    single_node_excursion = (t_r0 >= th["basin_tilt_max_deg_th"] * 1.10) & (ratio_01 >= eff_ratio_th)
    implausible_tilt = t_r0 >= th["imu_implausible_tilt_deg_th"]
    std_r0 = x_ev["tilt_std_r0"].to_numpy(dtype=float)
    spike_only = std_r0 >= th["imu_spike_std_deg_th"]
    looks_like_imu_fault = implausible_tilt | spike_only | single_node_excursion

    is_basin = ((t_r0 >= th["basin_tilt_max_deg_th"]) | (t_med >= th["basin_tilt_median_deg_th"])) & (~looks_like_imu_fault)
    is_rapid = is_basin & (
        (sl_max >= th["rapid_win_slope_deg_s_th"])
        | ((t_r0 >= 1.25 * th["basin_tilt_max_deg_th"]) & (lsl_max < th["gradual_long_slope_deg_s_th"]))
    )
    out[is_basin & ~is_rapid] = "gradual"
    out[is_rapid] = "rapid"

    rms_top3 = x_ev["piezo_rms_top3_mean"].to_numpy(dtype=float)
    rms_r1 = x_ev["piezo_rms_r1"].to_numpy(dtype=float)
    nodes_imp = x_ev["piezo_nodes_with_impulse"].to_numpy(dtype=float)
    is_abn = (
        (rms_top3 >= th["piezo_rms_top3_th"])
        | ((nodes_imp >= 2.0) & (rms_r1 >= 0.65 * th["piezo_rms_top3_th"]))
    )
    out[is_abn] = "abnormal_vibration"
    return out


def _apply_sensor_rule(
    x_sh: pd.DataFrame, th: dict[str, float], is_blackout: np.ndarray | None = None
) -> np.ndarray:
    stale_fault = x_sh["hub_staleness_max_s"].to_numpy(dtype=float) >= th["hub_staleness_max_s_th"]
    if is_blackout is not None:
        # Total radio blackout explains stale LiDAR readings without fabricating a sensor fault
        stale_fault = stale_fault & (~is_blackout)
    hub_fault = (
        (x_sh["hub_common_mode_abs_m"].to_numpy(dtype=float) >= th["hub_common_mode_abs_m_th"])
        | (x_sh["hub_residual_abs_max_m"].to_numpy(dtype=float) >= th["hub_residual_abs_max_m_th"])
        | stale_fault
    )
    ratio = x_sh["active_imu_ratio_max_over_2nd"].to_numpy(dtype=float)
    conv_res = x_sh["dir_convergence_residual_m"].to_numpy(dtype=float)
    conv_wcos = x_sh["dir_convergence_weighted_cos"].to_numpy(dtype=float)
    eff_ratio_th = np.where(
        (conv_wcos > 0.75) & (conv_res < th["dir_convergence_residual_m_th"]),
        th["imu_single_node_ratio_th"] * 1.25,
        np.where(conv_wcos < -0.15, th["imu_single_node_ratio_th"] * 0.78, th["imu_single_node_ratio_th"]),
    )
    single_node = (x_sh["active_imu_mean_max"].to_numpy(dtype=float) >= th["imu_ratio_min_tilt_th"]) & (
        ratio >= eff_ratio_th
    )
    imu_fault = (
        (x_sh["active_imu_mean_max"].to_numpy(dtype=float) >= th["imu_implausible_tilt_deg_th"])
        | (x_sh["node_stuck_count"].to_numpy(dtype=float) >= 1.0)
        | (x_sh["active_imu_std_max"].to_numpy(dtype=float) >= th["imu_spike_std_deg_th"])
        | single_node
    )
    return hub_fault | imu_fault


def _apply_network_rule(x_nw: pd.DataFrame, th: dict[str, float]) -> np.ndarray:
    return (
        (x_nw["comm_missing_frac_net"].to_numpy(dtype=float) >= th["comm_missing_frac_net_th"])
        | (x_nw["comm_max_burst_len"].to_numpy(dtype=float) >= th["comm_max_burst_len_th"])
        | (x_nw["comm_nodes_unavailable"].to_numpy(dtype=float) >= 1.0)
        | (x_nw["comm_latency_max_s"].to_numpy(dtype=float) >= th["comm_latency_max_s_th"])
    )


def fit_decoupled_rule(
    train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: dict[str, Any] | None = None
) -> DecoupledRuleModel:
    """Fit `c4_rule` thresholds strictly on `train` quantiles and `val` macro-F1 / F1."""
    cfg = cfg or load_event_health_config()
    tr, va = _check_fit_inputs(train_df, val_df)
    gt_tr = decompose_ground_truth(tr)
    gt_va = decompose_ground_truth(va)

    x_ev_tr = build_event_features(tr)
    x_ev_va = build_event_features(va)
    x_sh_tr = build_sensor_health_features(tr, active_node_max_missing_frac=_active_missing_limit(cfg))
    x_sh_va = build_sensor_health_features(va, active_node_max_missing_frac=_active_missing_limit(cfg))
    x_nw_tr = build_network_health_features(tr)
    x_nw_va = build_network_health_features(va)

    ev_norm = x_ev_tr[gt_tr["y_event"] == "normal"]
    ev_grad = x_ev_tr[gt_tr["y_event"] == "gradual"]
    ev_rap = x_ev_tr[gt_tr["y_event"] == "rapid"]
    ev_abn = x_ev_tr[gt_tr["y_event"] == "abnormal_vibration"]

    piezo_top3_th = float(
        0.5 * (np.quantile(ev_norm["piezo_rms_top3_mean"], 0.999) + np.quantile(ev_abn["piezo_rms_top3_mean"], 0.01))
    )
    imu_spike_th = float(np.quantile(ev_norm["tilt_std_r0"], 0.998) * 1.5)
    conv_res_th = float(np.quantile(ev_grad["dir_convergence_residual_m"], 0.85))
    grad_lh_slope_th = float(np.quantile(ev_grad["long_slope_max_deg_s"], 0.55))

    best_ev_f1 = -1.0
    best_ev_th: dict[str, float] = {}
    tilt_med_norm = 0.5 * (ev_norm["tilt_mean_r1"] + ev_norm["tilt_mean_r2"])
    for q_tilt in (0.94, 0.96, 0.98, 0.99):
        t_max_th = float(np.quantile(ev_norm["tilt_mean_r0"], q_tilt))
        t_med_th = float(np.quantile(tilt_med_norm, q_tilt - 0.02))
        for sf_ratio in (2.0, 2.4, 2.8):
            for q_rap in (0.60, 0.75, 0.85):
                rap_slope_th = float(np.quantile(ev_rap["tilt_abs_slope_max"], q_rap))
                cand = {
                    "basin_tilt_max_deg_th": round(t_max_th, 5),
                    "basin_tilt_median_deg_th": round(t_med_th, 5),
                    "rapid_win_slope_deg_s_th": round(rap_slope_th, 5),
                    "gradual_long_slope_deg_s_th": round(grad_lh_slope_th, 5),
                    "piezo_rms_top3_th": round(piezo_top3_th, 5),
                    "imu_implausible_tilt_deg_th": 3.5,
                    "imu_spike_std_deg_th": round(imu_spike_th, 5),
                    "imu_single_node_ratio_th": float(sf_ratio),
                    "dir_convergence_residual_m_th": round(conv_res_th, 5),
                }
                preds = _apply_event_rule(x_ev_va, cand)
                f1 = float(f1_score(gt_va["y_event"], preds, labels=list(EVENT_CLASSES), average="macro", zero_division=0))
                if f1 > best_ev_f1:
                    best_ev_f1 = f1
                    best_ev_th = cand

    sh_norm = x_sh_tr[gt_tr["y_sensor_bin"] == 0]
    hub_cm_th = float(max(0.09, np.quantile(sh_norm["hub_common_mode_abs_m"], 0.999)))
    hub_res_th = float(max(0.11, np.quantile(sh_norm["hub_residual_abs_max_m"], 0.999)))
    hub_stale_th = float(max(45.0, np.quantile(sh_norm["hub_staleness_max_s"], 0.999) * 1.15))
    sh_spike_th = float(np.quantile(sh_norm["active_imu_std_max"], 0.998) * 1.5)

    va_blackout = compute_event_observability(va, cfg) == EventObservability.BLIND_BLACKOUT
    best_sh_f1 = -1.0
    best_sh_th: dict[str, float] = {}
    for q_tilt_min in (0.96, 0.98, 0.99):
        min_tilt_th = float(np.quantile(sh_norm["active_imu_mean_max"], q_tilt_min))
        for sf_ratio in (2.0, 2.4, 2.8):
            cand_sh = {
                "hub_common_mode_abs_m_th": round(hub_cm_th, 5),
                "hub_residual_abs_max_m_th": round(hub_res_th, 5),
                "hub_staleness_max_s_th": round(hub_stale_th, 5),
                "imu_implausible_tilt_deg_th": 3.5,
                "imu_spike_std_deg_th": round(sh_spike_th, 5),
                "imu_ratio_min_tilt_th": round(min_tilt_th * 1.10, 5),
                "imu_single_node_ratio_th": float(sf_ratio),
                "dir_convergence_residual_m_th": round(conv_res_th, 5),
            }
            p_sh = _apply_sensor_rule(x_sh_va, cand_sh, is_blackout=va_blackout).astype(int)
            f1 = float(f1_score(gt_va["y_sensor_bin"], p_sh, zero_division=0))
            if f1 > best_sh_f1:
                best_sh_f1 = f1
                best_sh_th = cand_sh

    nw_norm = x_nw_tr[gt_tr["y_network_bin"] == 0]
    nw_th = {
        "comm_missing_frac_net_th": round(float(max(0.12, np.quantile(nw_norm["comm_missing_frac_net"], 0.995))), 5),
        "comm_max_burst_len_th": 2.0,
        "comm_latency_max_s_th": round(float(max(3.0, np.quantile(nw_norm["comm_latency_max_s"], 0.999))), 5),
    }
    p_nw = _apply_network_rule(x_nw_va, nw_th).astype(int)
    val_nw_f1 = float(f1_score(gt_va["y_network_bin"], p_nw, zero_division=0))

    return DecoupledRuleModel(
        name="c4_rule",
        config=cfg,
        event_thresholds=best_ev_th,
        sensor_thresholds=best_sh_th,
        network_thresholds=nw_th,
        val_summary={
            "event_macro_f1": round(best_ev_f1, 4),
            "sensor_health_f1": round(best_sh_f1, 4),
            "network_health_f1": round(val_nw_f1, 4),
        },
    )


@dataclass
class DecoupledSklearnModel:
    """Decoupled 3-head sklearn classifier (`c4_lr`, `c4_rf_vA`, `c4_rf_vB`)."""

    name: str
    config: dict[str, Any]
    event_pipe: Pipeline
    sensor_pipe: Pipeline
    network_pipe: Pipeline
    sensor_threshold: float
    network_threshold: float
    best_params: dict[str, Any] = field(default_factory=dict)
    val_summary: dict[str, Any] = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        x_ev = np.clip(build_event_features(df).to_numpy(dtype=float), -1e4, 1e4)
        x_sh = np.clip(
            build_sensor_health_features(df, active_node_max_missing_frac=_active_missing_limit(cfg)).to_numpy(dtype=float),
            -1e4,
            1e4,
        )
        x_nw = np.clip(build_network_health_features(df).to_numpy(dtype=float), -1e4, 1e4)

        raw_ev_probs = self.event_pipe.predict_proba(x_ev)
        ev_classes = list(self.event_pipe.named_steps["clf"].classes_)
        col_order = [ev_classes.index(c) for c in EVENT_CLASSES]
        ev_probs = raw_ev_probs[:, col_order]
        ev_preds = np.asarray(EVENT_CLASSES, dtype=object)[np.argmax(ev_probs, axis=1)]

        sh_classes = list(self.sensor_pipe.named_steps["clf"].classes_)
        sh_probs = self.sensor_pipe.predict_proba(x_sh)[:, sh_classes.index(1)]
        sh_preds = np.where(sh_probs >= self.sensor_threshold, SensorHealthStatus.SENSOR_DEGRADED, SensorHealthStatus.OK)

        nw_classes = list(self.network_pipe.named_steps["clf"].classes_)
        nw_probs = self.network_pipe.predict_proba(x_nw)[:, nw_classes.index(1)]
        nw_preds = np.where(nw_probs >= self.network_threshold, NetworkHealthStatus.NETWORK_DEGRADED, NetworkHealthStatus.OK)

        return _assemble_output_df(df, ev_probs, ev_preds, sh_probs, sh_preds, nw_probs, nw_preds, cfg)


def _fit_sklearn_heads(
    name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: dict[str, Any],
    candidates: list[dict[str, Any]],
    make_estimator,
    augment_event: bool = False,
) -> DecoupledSklearnModel:
    tr, va = _check_fit_inputs(train_df, val_df)
    tr_ev_df = augment_train_missingness(tr, cfg) if augment_event else tr

    gt_tr_ev = decompose_ground_truth(tr_ev_df)
    gt_tr = decompose_ground_truth(tr)
    gt_va = decompose_ground_truth(va)

    x_ev_tr = np.clip(build_event_features(tr_ev_df).to_numpy(dtype=float), -1e4, 1e4)
    y_ev_tr = gt_tr_ev["y_event"].to_numpy()
    x_ev_va = np.clip(build_event_features(va).to_numpy(dtype=float), -1e4, 1e4)
    y_ev_va = gt_va["y_event"].to_numpy()

    act_lim = _active_missing_limit(cfg)
    x_sh_tr = np.clip(build_sensor_health_features(tr, active_node_max_missing_frac=act_lim).to_numpy(dtype=float), -1e4, 1e4)
    x_sh_va = np.clip(build_sensor_health_features(va, active_node_max_missing_frac=act_lim).to_numpy(dtype=float), -1e4, 1e4)
    x_nw_tr = np.clip(build_network_health_features(tr).to_numpy(dtype=float), -1e4, 1e4)
    x_nw_va = np.clip(build_network_health_features(va).to_numpy(dtype=float), -1e4, 1e4)

    th_grid = list(cfg.get("models", {}).get("health_threshold_grid", [0.35, 0.45, 0.50, 0.60, 0.70]))
    max_fpr = float(cfg.get("models", {}).get("health_max_val_normal_fpr", 0.015))
    seed = int(cfg.get("seed", 20261117))

    # 1. Tune physical event head on val macro-F1
    best_ev_pipe = None
    best_ev_params: dict[str, Any] = {}
    best_ev_f1 = -1.0
    for idx, params in enumerate(candidates):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            *([("scaler", RobustScaler())] if name == "c4_lr" else []),
            ("clf", make_estimator(params, seed + idx)),
        ])
        pipe.fit(x_ev_tr, y_ev_tr)
        f1 = float(f1_score(y_ev_va, pipe.predict(x_ev_va), labels=list(EVENT_CLASSES), average="macro", zero_division=0))
        if f1 > best_ev_f1:
            best_ev_f1 = f1
            best_ev_pipe = pipe
            best_ev_params = dict(params)

    # 2. Tune sensor_health & network_health binary heads on val F1 under normal FPR bound
    def _tune_binary_head(x_tr_h, y_tr_h, x_va_h, y_va_h, seed_offset: int):
        best_pipe = None
        best_params: dict[str, Any] = {}
        best_th = 0.5
        best_f1 = -1.0
        best_fpr = 1.0
        for idx, params in enumerate(candidates):
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                *([("scaler", RobustScaler())] if name == "c4_lr" else []),
                ("clf", make_estimator(params, seed + seed_offset + idx)),
            ])
            pipe.fit(x_tr_h, y_tr_h)
            pos_idx = list(pipe.named_steps["clf"].classes_).index(1)
            probs = pipe.predict_proba(x_va_h)[:, pos_idx]
            th, f1, fpr = _select_health_threshold(y_va_h, y_ev_va, probs, th_grid, max_fpr)
            if f1 > best_f1:
                best_f1, best_th, best_fpr = f1, th, fpr
                best_pipe, best_params = pipe, dict(params)
        return best_pipe, best_params, best_th, best_f1, best_fpr

    best_sh_pipe, best_sh_params, best_sh_th, best_sh_f1, best_sh_fpr = _tune_binary_head(
        x_sh_tr, gt_tr["y_sensor_bin"].to_numpy(), x_sh_va, gt_va["y_sensor_bin"].to_numpy(), 100
    )
    best_nw_pipe, best_nw_params, best_nw_th, best_nw_f1, best_nw_fpr = _tune_binary_head(
        x_nw_tr, gt_tr["y_network_bin"].to_numpy(), x_nw_va, gt_va["y_network_bin"].to_numpy(), 200
    )

    return DecoupledSklearnModel(
        name=name,
        config=cfg,
        event_pipe=best_ev_pipe,
        sensor_pipe=best_sh_pipe,
        network_pipe=best_nw_pipe,
        sensor_threshold=best_sh_th,
        network_threshold=best_nw_th,
        best_params={
            "event": best_ev_params,
            "sensor_health": best_sh_params,
            "network_health": best_nw_params,
            "sensor_threshold": best_sh_th,
            "network_threshold": best_nw_th,
            "augment_missingness": bool(augment_event),
        },
        val_summary={
            "event_macro_f1": round(best_ev_f1, 4),
            "sensor_health_f1": round(best_sh_f1, 4),
            "sensor_normal_fpr": round(best_sh_fpr, 4),
            "network_health_f1": round(best_nw_f1, 4),
            "network_normal_fpr": round(best_nw_fpr, 4),
        },
    )


def fit_decoupled_lr(
    train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: dict[str, Any] | None = None
) -> DecoupledSklearnModel:
    """Fit 3 decoupled balanced Logistic Regression heads (`c4_lr`)."""
    cfg = cfg or load_event_health_config()
    c_grid = cfg.get("models", {}).get("lr_c_grid", [0.1, 1.0, 5.0])
    candidates = [{"C": float(c)} for c in c_grid]

    def _make_lr(p: dict[str, Any], s: int) -> LogisticRegression:
        return LogisticRegression(
            C=float(p["C"]),
            class_weight="balanced",
            max_iter=300,
            tol=1e-3,
            random_state=int(s),
        )

    return _fit_sklearn_heads("c4_lr", train_df, val_df, cfg, candidates, _make_lr, augment_event=False)


def fit_decoupled_rf(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    augment_missingness: bool = False,
) -> DecoupledSklearnModel:
    """Fit 3 decoupled balanced Random Forest heads (`c4_rf_vA` or `c4_rf_vB`)."""
    cfg = cfg or load_event_health_config()
    m_cfg = cfg.get("models", {})
    n_est = int(m_cfg.get("rf_n_estimators", 120))
    depths = m_cfg.get("rf_max_depth_grid", [12, 18, None])
    leaves = m_cfg.get("rf_min_samples_leaf_grid", [1, 3])
    candidates = [{"max_depth": d, "min_samples_leaf": int(lf)} for d in depths for lf in leaves]

    def _make_rf(p: dict[str, Any], s: int) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=n_est,
            max_depth=p["max_depth"],
            min_samples_leaf=int(p["min_samples_leaf"]),
            class_weight="balanced_subsample",
            random_state=int(s),
            n_jobs=1,
        )

    name = "c4_rf_vB" if augment_missingness else "c4_rf_vA"
    return _fit_sklearn_heads(name, train_df, val_df, cfg, candidates, _make_rf, augment_event=augment_missingness)
