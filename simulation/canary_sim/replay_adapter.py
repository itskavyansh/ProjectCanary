"""C7 Recorded-Data Replay Adapter (SYNTHETIC / SIMULATION SCHEMA BRIDGE).

Normalizes recorded prototype or simulator logs (JSON array, JSONL, CSV, or
DataFrame) into a uniform relative-time telemetry grid and routes them through
either the 2-node diagnostic pipeline (`canary_sim.two_node`) or the 4-node
pipeline (`features.py` + `physics_monitor.py` + optional `state_machine.py`).

Important caveats:
- Thresholds come from uncalibrated placeholder defaults (`two_node_default.yaml`
  and `physics_monitor_default.yaml`) unless field-calibrated against representative
  hardware logs.
- Legacy `vibration` fallback and `distance` (cm -> m) conversions match the
  documented `API.md` contract, which still notes unit confirmation against field
  hardware is open.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import (
    features as F,
    node_geometry as ng,
    physics_monitor as pm,
    state_machine as sm,
    two_node as tn,
)

BANNER = (
    "SYNTHETIC / REPLAY DIAGNOSTIC ADAPTER — PLACEHOLDER THRESHOLDS. "
    "Not calibrated against representative hardware logs."
)

_UNIT_SCALE_TO_M = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
}


def load_recorded_log(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load a recorded telemetry table from a DataFrame, `.json`, `.jsonl`, or `.csv` file."""
    if isinstance(source, pd.DataFrame):
        if len(source) == 0:
            raise ValueError("Recorded telemetry DataFrame is empty.")
        return source.copy()

    p = Path(source)
    if not p.is_file():
        raise FileNotFoundError(f"Recorded log not found: {p}")

    suf = p.suffix.lower()
    if suf == ".csv":
        df = pd.read_csv(p)
    elif suf == ".jsonl":
        records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(records)
    elif suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            df = pd.DataFrame(raw)
        elif isinstance(raw, dict):
            for key in ("records", "rows", "data", "readings"):
                if key in raw and isinstance(raw[key], list):
                    df = pd.DataFrame(raw[key])
                    break
            else:
                df = pd.DataFrame([raw])
        else:
            raise ValueError(f"Unsupported JSON root type in {p}: {type(raw).__name__}")
    else:
        raise ValueError(f"Unsupported log extension {suf!r}; expected .json, .jsonl, or .csv.")

    if len(df) == 0:
        raise ValueError(f"Recorded log {p} contains zero rows.")
    return df


def _iso_to_epoch_seconds(series: pd.Series, col_name: str) -> np.ndarray:
    ts = pd.to_datetime(series, utc=True, format="ISO8601", errors="coerce")
    if ts.isna().any():
        ts = pd.to_datetime(series, utc=True, format="mixed", errors="coerce")
    if ts.isna().any():
        raise ValueError(f"Failed to parse one or more '{col_name}' values as ISO 8601 UTC.")
    return (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=float)


def _parse_timestamps_seconds(df: pd.DataFrame) -> tuple[np.ndarray, str, np.ndarray, str]:
    """Return `(time_s, time_source, arrival_time_s, latency_source)` in float seconds."""
    if "time_s" in df.columns and pd.api.types.is_numeric_dtype(df["time_s"]):
        t = df["time_s"].to_numpy(dtype=float)
        t_src = "time_s"
    elif "timestamp" in df.columns and df["timestamp"].notna().any():
        if pd.api.types.is_numeric_dtype(df["timestamp"]):
            t = df["timestamp"].to_numpy(dtype=float)
            t_src = "timestamp_numeric"
        else:
            t = _iso_to_epoch_seconds(df["timestamp"], "timestamp")
            t_src = "timestamp_iso8601"
    elif "created_at" in df.columns and df["created_at"].notna().any():
        t = _iso_to_epoch_seconds(df["created_at"], "created_at")
        t_src = "created_at_iso8601"
    else:
        raise ValueError("Recorded telemetry must provide 'time_s', 'timestamp', or 'created_at'.")

    if "arrival_time_s" in df.columns and pd.api.types.is_numeric_dtype(df["arrival_time_s"]):
        arr = df["arrival_time_s"].to_numpy(dtype=float)
        lat_src = "arrival_time_s"
    elif "created_at" in df.columns and t_src == "timestamp_iso8601" and df["created_at"].notna().all():
        ca_s = _iso_to_epoch_seconds(df["created_at"], "created_at")
        arr = np.maximum(ca_s, t)
        lat_src = "created_at_minus_timestamp"
    else:
        arr = t.copy()
        lat_src = "assumed_zero_latency"

    return t, t_src, arr, lat_src


def _status_is_fault(df: pd.DataFrame, str_col: str, bool_col: str) -> np.ndarray:
    out = np.zeros(len(df), dtype=bool)
    if str_col in df.columns:
        txt = df[str_col].fillna("ok").astype(str).str.strip().str.lower()
        out |= txt.isin({"fault", "error", "fail", "failed", "1", "true"}).to_numpy()
    if bool_col in df.columns:
        out |= df[bool_col].fillna(False).astype(bool).to_numpy()
    return out


def normalize_recorded_telemetry(
    raw_df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    *,
    expected_nodes: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize prototype (`API.md`) or simulator logs cleanly and return `(norm_df, audit)`."""
    cfg = cfg or tn.load_two_node_config()
    if "node_id" not in raw_df.columns:
        raise ValueError("Recorded telemetry must include a 'node_id' column.")

    df = raw_df.copy()
    df["node_id"] = df["node_id"].fillna("").astype(str).str.strip()
    if (df["node_id"] == "").any():
        raise ValueError("Recorded telemetry contains blank node_id values.")

    if expected_nodes is not None:
        df = df[df["node_id"].isin(expected_nodes)].copy()
        if len(df) == 0:
            raise ValueError(f"No rows left after filtering to expected_nodes={expected_nodes}.")

    time_s, time_src, arr_s, lat_src = _parse_timestamps_seconds(df)
    df["time_s"] = time_s
    df["arrival_time_s"] = arr_s

    # Audit out-of-order and duplicate (node_id, time_s) records prior to canonical sorting
    out_of_order_count = 0
    for _, grp in df.groupby("node_id", sort=False):
        t_seq = grp["time_s"].to_numpy(dtype=float)
        if len(t_seq) > 1:
            out_of_order_count += int(np.sum(np.diff(t_seq) < -1e-9))

    df["_orig_idx"] = np.arange(len(df))
    df = df.sort_values(["node_id", "time_s", "_orig_idx"]).reset_index(drop=True)
    n_before_dedupe = len(df)
    df = df.drop_duplicates(subset=["node_id", "time_s"], keep="last").reset_index(drop=True)
    duplicates_removed = int(n_before_dedupe - len(df))

    # Tilt (deg)
    if "tilt_x_deg" in df.columns and "tilt_y_deg" in df.columns:
        tilt_x = pd.to_numeric(df["tilt_x_deg"], errors="coerce").to_numpy(dtype=float)
        tilt_y = pd.to_numeric(df["tilt_y_deg"], errors="coerce").to_numpy(dtype=float)
        tilt_src = "tilt_xy_deg"
    elif "tilt_x" in df.columns and "tilt_y" in df.columns:
        tilt_x = pd.to_numeric(df["tilt_x"], errors="coerce").to_numpy(dtype=float)
        tilt_y = pd.to_numeric(df["tilt_y"], errors="coerce").to_numpy(dtype=float)
        tilt_src = "api_tilt_xy_deg"
    else:
        raise ValueError("Recorded telemetry must contain ('tilt_x_deg','tilt_y_deg') or ('tilt_x','tilt_y').")

    # Piezo: native channels preferred; fall back cleanly to legacy `vibration`
    if "piezo_rms" in df.columns and pd.to_numeric(df["piezo_rms"], errors="coerce").notna().any():
        pz_rms = pd.to_numeric(df["piezo_rms"], errors="coerce").to_numpy(dtype=float)
        pz_pk = (
            pd.to_numeric(df["piezo_peak"], errors="coerce").to_numpy(dtype=float)
            if "piezo_peak" in df.columns
            else pz_rms.copy()
        )
        pz_p2p = (
            pd.to_numeric(df["piezo_peak_to_peak"], errors="coerce").to_numpy(dtype=float)
            if "piezo_peak_to_peak" in df.columns
            else pz_pk * 1.6
        )
        piezo_src = "native_piezo"
    elif "vibration" in df.columns:
        vib = pd.to_numeric(df["vibration"], errors="coerce").to_numpy(dtype=float)
        pz_rms = vib
        pz_pk = vib.copy()
        pz_p2p = 2.0 * np.abs(vib)
        piezo_src = "legacy_vibration_fallback"
    else:
        pz_rms = np.zeros(len(df), dtype=float)
        pz_pk = np.zeros(len(df), dtype=float)
        pz_p2p = np.zeros(len(df), dtype=float)
        piezo_src = "absent_zero_placeholder"

    # Range / distance -> range_change_m (negative = downward settlement / increasing range delta)
    unit_name = str(cfg.get("replay_units", {}).get("distance_input_unit", "cm")).lower()
    if unit_name not in _UNIT_SCALE_TO_M:
        raise ValueError(f"Unsupported distance_input_unit {unit_name!r}; expected one of {sorted(_UNIT_SCALE_TO_M)}")
    scale_m = _UNIT_SCALE_TO_M[unit_name]

    lead_in_s = float(cfg["run"]["lead_in_s"])
    t_all = df["time_s"].to_numpy(dtype=float)
    t_origin = float(np.min(t_all))
    dur_s = max(float(np.max(t_all) - t_origin), 1.0)
    lead_cut = t_origin + min(lead_in_s, dur_s * 0.25)

    if "lidar_range_change_m" in df.columns and pd.to_numeric(df["lidar_range_change_m"], errors="coerce").notna().any():
        range_chg = pd.to_numeric(df["lidar_range_change_m"], errors="coerce").to_numpy(dtype=float)
        range_src = "lidar_range_change_m"
    elif "range_change_m" in df.columns and pd.to_numeric(df["range_change_m"], errors="coerce").notna().any():
        range_chg = pd.to_numeric(df["range_change_m"], errors="coerce").to_numpy(dtype=float)
        range_src = "range_change_m"
    elif "displacement" in df.columns and pd.to_numeric(df["displacement"], errors="coerce").notna().any():
        range_chg = pd.to_numeric(df["displacement"], errors="coerce").to_numpy(dtype=float)
        range_src = "displacement_m_assumed"
    elif "distance" in df.columns:
        raw_dist = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=float) * scale_m
        range_chg = np.full(len(df), np.nan, dtype=float)
        for nid in df["node_id"].unique():
            nmask = (df["node_id"] == nid).to_numpy()
            lead_n = nmask & (t_all <= lead_cut) & np.isfinite(raw_dist)
            ref_vals = raw_dist[lead_n] if lead_n.any() else raw_dist[nmask & np.isfinite(raw_dist)]
            base = float(np.median(ref_vals)) if len(ref_vals) else 0.0
            range_chg[nmask] = raw_dist[nmask] - base
        range_src = f"distance_{unit_name}_baseline_subtracted"
    else:
        range_chg = np.zeros(len(df), dtype=float)
        range_src = "absent_zero_placeholder"

    # Hardware status flags
    imu_fault = _status_is_fault(df, "mpu6050_status", "mpu6050_fault")
    rng_fault = _status_is_fault(df, "hc_sr04_status", "range_sensor_fault")
    adc_fault = _status_is_fault(df, "ads1115_status", "ads1115_fault")

    pkt_rcv = (
        pd.to_numeric(df["packet_received"], errors="coerce").fillna(1).to_numpy(dtype=int)
        if "packet_received" in df.columns
        else np.ones(len(df), dtype=int)
    )
    rng_new = (
        pd.to_numeric(df["range_new"], errors="coerce").fillna(1).to_numpy(dtype=int)
        if "range_new" in df.columns
        else (
            pd.to_numeric(df["lidar_new"], errors="coerce").fillna(1).to_numpy(dtype=int)
            if "lidar_new" in df.columns
            else np.isfinite(range_chg).astype(int)
        )
    )

    if bool(cfg.get("replay_units", {}).get("mask_faulted_channels", True)):
        tilt_x = np.where(imu_fault, np.nan, tilt_x)
        tilt_y = np.where(imu_fault, np.nan, tilt_y)
        range_chg = np.where(rng_fault, np.nan, range_chg)
        rng_new = np.where(rng_fault, 0, rng_new)
        pz_rms = np.where(adc_fault, np.nan, pz_rms)
        pz_pk = np.where(adc_fault, np.nan, pz_pk)
        pz_p2p = np.where(adc_fault, np.nan, pz_p2p)

    sim_id = (
        str(df["simulation_id"].iloc[0])
        if "simulation_id" in df.columns and df["simulation_id"].notna().any()
        else "recorded_replay"
    )
    norm = pd.DataFrame(
        {
            "simulation_id": sim_id,
            "time_s": df["time_s"].to_numpy(dtype=float),
            "node_id": df["node_id"].to_numpy(dtype=object),
            "packet_received": pkt_rcv,
            "arrival_time_s": df["arrival_time_s"].to_numpy(dtype=float),
            "tilt_x_deg": tilt_x,
            "tilt_y_deg": tilt_y,
            "piezo_peak": pz_pk,
            "piezo_rms": pz_rms,
            "piezo_peak_to_peak": pz_p2p,
            "range_change_m": range_chg,
            "lidar_range_change_m": range_chg,
            "range_new": rng_new,
            "lidar_new": rng_new,
            "mpu6050_fault": imu_fault,
            "range_sensor_fault": rng_fault,
            "ads1115_fault": adc_fault,
        }
    )

    nodes_sorted = sorted(str(n) for n in norm["node_id"].unique())
    limitations = [
        "Thresholds use uncalibrated synthetic placeholders until hardware logs validate noise/event distributions."
    ]
    if piezo_src == "legacy_vibration_fallback":
        limitations.append("Piezo channels synthesized from scalar `vibration` fallback; amplitude units unverified.")
    if range_src.startswith("distance_"):
        limitations.append(f"Range delta converted assuming `distance` in {unit_name}; confirm hardware sensor units.")
    if lat_src == "assumed_zero_latency":
        limitations.append("Arrival timestamps absent; packet latency metrics assume zero network transit delay.")

    audit = {
        "banner": BANNER,
        "input_rows": int(len(raw_df)),
        "normalized_rows": int(len(norm)),
        "nodes": nodes_sorted,
        "duplicates_removed": duplicates_removed,
        "out_of_order_count": int(out_of_order_count),
        "time_origin_s": t_origin,
        "duration_s": float(np.max(norm["time_s"]) - t_origin),
        "time_source": time_src,
        "latency_source": lat_src,
        "tilt_source": tilt_src,
        "piezo_source": piezo_src,
        "range_source": range_src,
        "hw_imu_fault_rows": int(imu_fault.sum()),
        "hw_range_fault_rows": int(rng_fault.sum()),
        "hw_adc_fault_rows": int(adc_fault.sum()),
        "calibration_limitations": limitations,
    }
    return norm, audit


def resample_to_telemetry_grid(
    norm_df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    *,
    node_ids: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Align irregular per-node arrivals onto a uniform grid with causal `max_gap_s` bounds."""
    cfg = cfg or tn.load_two_node_config()
    rep_cfg = cfg.get("replay_units", {})
    period_s = float(rep_cfg.get("grid_period_s", 1.0))
    max_gap_s = float(rep_cfg.get("max_gap_s", 3.0))

    nodes = tuple(node_ids) if node_ids is not None else tuple(sorted(str(n) for n in norm_df["node_id"].unique()))
    t_min = float(norm_df["time_s"].min())
    t_max = float(norm_df["time_s"].max())
    n_steps = max(1, int(np.floor((t_max - t_min) / period_s + 1e-9)) + 1)
    t_grid = t_min + np.arange(n_steps, dtype=float) * period_s
    sim_id = str(norm_df["simulation_id"].iloc[0])

    grid_base = pd.DataFrame({"time_s": t_grid})
    per_node_frames: list[pd.DataFrame] = []

    for nid in nodes:
        sub = norm_df[norm_df["node_id"] == nid].sort_values("time_s").copy().reset_index(drop=True)
        sub["_sample_id"] = np.arange(len(sub), dtype=float)
        merged = pd.merge_asof(
            grid_base,
            sub.drop(columns=["simulation_id", "node_id"]),
            on="time_s",
            direction="backward",
            tolerance=max_gap_s,
        )
        matched = merged["_sample_id"].notna() & (merged["packet_received"].fillna(0) >= 0.5)
        merged["simulation_id"] = sim_id
        merged["node_id"] = nid
        merged["packet_received"] = matched.astype(int)

        # Mark range_new=1 ONLY on the first grid step where a fresh underlying sample arrived with finite range
        sid = merged["_sample_id"].to_numpy(dtype=float)
        fresh = np.zeros(len(merged), dtype=bool)
        prev_sid = -1.0
        for i in range(len(merged)):
            if np.isfinite(sid[i]) and sid[i] != prev_sid:
                fresh[i] = True
                prev_sid = sid[i]
        has_rng = merged["range_new"].fillna(0).to_numpy() > 0.5
        rng_new_out = (matched.to_numpy() & fresh & has_rng).astype(int)
        merged["range_new"] = rng_new_out
        merged["lidar_new"] = rng_new_out

        # Ensure gaps remain explicit NaN and never leak carried values
        gap = ~matched
        for col in (
            "arrival_time_s",
            "tilt_x_deg",
            "tilt_y_deg",
            "piezo_peak",
            "piezo_rms",
            "piezo_peak_to_peak",
            "range_change_m",
            "lidar_range_change_m",
        ):
            merged.loc[gap, col] = np.nan
        for fcol in ("mpu6050_fault", "range_sensor_fault", "ads1115_fault"):
            merged[fcol] = merged[fcol].where(merged[fcol].notna(), False).astype(bool)
            merged.loc[gap, fcol] = False

        merged["hub_link_up"] = merged["packet_received"]
        per_node_frames.append(merged.drop(columns=["_sample_id"]))

    combined = pd.concat(per_node_frames, ignore_index=True)
    return combined.sort_values(["time_s", "node_id"]).reset_index(drop=True)


def _run_c8_on_diagnostics(
    diag_df: pd.DataFrame,
    c8_cfg: sm.Config,
    topology: str,
) -> pd.DataFrame:
    """Replay window diagnostics through C8 `StateMachine` (using quorum=2 on 2-node topology)."""
    eff_cfg = (
        c8_cfg
        if topology == "four_node"
        else replace(c8_cfg, min_healthy_nodes=min(2, c8_cfg.min_healthy_nodes))
    )
    machine = sm.StateMachine(eff_cfg)
    corners = ("NODE_01", "NODE_02") if topology == "two_node" else ng.NODE_IDS
    t0 = float(diag_df["t_start"].iloc[0]) if len(diag_df) else 0.0
    rows = []
    for i, r in diag_df.iterrows():
        t_rel = float(r["t_end"] - t0)
        if topology == "two_node":
            mot = str(r["two_node_motion_status"])
            sh_bad = str(r["sensor_health"]) == "SENSOR_DEGRADED"
            obs_mode = str(r["event_observability"])
            if sh_bad:
                pcls = "sensor_fault"
            elif mot in ("BOTH_NODES_ELEVATED",):
                pcls = "gradual"
            elif mot == "VIBRATION_ELEVATED":
                pcls = "abnormal_vibration"
            elif obs_mode == "BLIND_BLACKOUT":
                pcls = "comm_fault"
            else:
                pcls = "normal"
            score = 0.70 if mot == "BOTH_NODES_ELEVATED" else (0.35 if mot == "VIBRATION_ELEVATED" else 0.05)
            miss_frac = 1.0 if obs_mode == "BLIND_BLACKOUT" else (0.5 if obs_mode == "SINGLE_NODE_ONLY" else 0.0)
            avail = 0.0 if obs_mode == "BLIND_BLACKOUT" else (0.0 if obs_mode == "SINGLE_NODE_ONLY" else 1.0)
            nodes = (
                sm.NodeObservation(corners[0], 1.0 if obs_mode != "BLIND_BLACKOUT" else 0.0),
                sm.NodeObservation(corners[1], avail),
            )
            stale_s = 10.0 if obs_mode == "BLIND_BLACKOUT" else 0.1
        else:
            st = str(r["status"])
            pcls = "gradual" if st == pm.ConsistencyStatus.CONSISTENT else (
                "sensor_fault" if st == pm.ConsistencyStatus.INCONSISTENT else "normal"
            )
            score = 0.72 if st == pm.ConsistencyStatus.CONSISTENT else 0.05
            miss_frac = 1.0 - float(r.get("active_nodes", 4)) / 4.0
            avail = 1.0 if float(r.get("active_nodes", 4)) >= 3 else 0.0
            nodes = tuple(sm.NodeObservation(n, avail) for n in corners)
            stale_s = 10.0 if st == pm.ConsistencyStatus.UNRELIABLE else 0.1

        dec = machine.step(
            sm.Observation(
                time_s=t_rel,
                predicted_class=pcls,
                model_score=score,
                alarm_state="normal",
                unknown_anomaly=False,
                nodes=nodes,
                missing_fraction=miss_frac,
                late_drops=0,
                staleness_s=stale_s,
            )
        )
        rows.append(
            {
                "window_idx": int(r["window_idx"]),
                "time_s": float(r["t_end"]),
                "c8_state": str(dec.state),
                "c8_flags": "|".join(sorted(str(f) for f in dec.flags)),
                "c8_reason": dec.reason,
                "c8_stale": bool(dec.stale),
            }
        )
    return pd.DataFrame(rows)


def replay_recorded_log(
    source: str | Path | pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    *,
    topology: str = "auto",
    c2_cfg: pm.PhysicsMonitorConfig | None = None,
    c8_cfg: sm.Config | None = None,
    mountings: dict[str, dict[str, float]] | None = None,
    node_xy: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """End-to-end C7 replay pipeline: load -> normalize -> resample -> feature/diagnostic extraction."""
    cfg = cfg or tn.load_two_node_config()
    raw_df = load_recorded_log(source)
    norm_df, audit = normalize_recorded_telemetry(raw_df, cfg)
    detected_nodes = tuple(audit["nodes"])

    if topology == "auto":
        if len(detected_nodes) == 2:
            resolved_topo = "two_node"
        elif len(detected_nodes) == 4 and set(detected_nodes) == set(ng.NODE_IDS):
            resolved_topo = "four_node"
        else:
            raise ValueError(
                f"Cannot auto-select topology for nodes={detected_nodes}; expected 2 nodes or all 4 corners."
            )
    elif topology in ("two_node", "four_node"):
        resolved_topo = topology
    else:
        raise ValueError(f"Unsupported topology {topology!r}; expected 'auto', 'two_node', or 'four_node'.")

    grid_df = resample_to_telemetry_grid(norm_df, cfg, node_ids=detected_nodes)
    rcfg = cfg["run"]

    if resolved_topo == "two_node":
        feat_df = tn.extract_two_node_features(grid_df, cfg, node_xy=node_xy, mountings=mountings)
        diag_df = tn.evaluate_two_node_window_diagnostics(feat_df, cfg)
        motion_counts = diag_df["two_node_motion_status"].value_counts().to_dict()
        obs_counts = diag_df["event_observability"].value_counts().to_dict()
        sh_counts = diag_df["sensor_health"].value_counts().to_dict()
        nw_counts = diag_df["network_health"].value_counts().to_dict()
    else:
        c2_cfg = c2_cfg or pm.load_physics_monitor_config(
            Path(__file__).resolve().parents[1] / "configs" / "physics_monitor_default.yaml"
        )
        feat_df = F.extract_window_features(
            grid_df,
            win_s=float(rcfg["window_s"]),
            overlap=float(rcfg["overlap"]),
            long_horizon_windows=int(rcfg["long_horizon_windows"]),
            lead_in_s=float(rcfg["lead_in_s"]),
            mountings=mountings,
        )
        feat_df["simulation_id"] = str(grid_df["simulation_id"].iloc[0])
        diag_df = pm.evaluate_features_physics(feat_df, c2_cfg)
        motion_counts = diag_df["status"].value_counts().to_dict()
        obs_counts = diag_df["reference_status"].value_counts().to_dict()
        sh_counts = {}
        nw_counts = {}

    sm_df = None
    c8_counts: dict[str, int] = {}
    if c8_cfg is not None:
        sm_df = _run_c8_on_diagnostics(diag_df, c8_cfg, resolved_topo)
        c8_counts = sm_df["c8_state"].value_counts().to_dict()

    summary = {
        "banner": BANNER,
        "topology": resolved_topo,
        "n_windows": int(len(feat_df)),
        "audit": audit,
        "motion_or_status_counts": {str(k): int(v) for k, v in motion_counts.items()},
        "observability_or_ref_counts": {str(k): int(v) for k, v in obs_counts.items()},
        "sensor_health_counts": {str(k): int(v) for k, v in sh_counts.items()},
        "network_health_counts": {str(k): int(v) for k, v in nw_counts.items()},
        "c8_state_counts": {str(k): int(v) for k, v in c8_counts.items()},
    }
    return {
        "banner": BANNER,
        "topology": resolved_topo,
        "audit": audit,
        "normalized_df": norm_df,
        "grid_df": grid_df,
        "features_df": feat_df,
        "diagnostics_df": diag_df,
        "state_machine_df": sm_df,
        "summary": summary,
    }
