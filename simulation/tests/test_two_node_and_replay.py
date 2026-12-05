"""Tests for Two-Node Simulation (`canary_sim/two_node.py`) and C7 Replay (`canary_sim/replay_adapter.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    replay_adapter as ra,
    state_machine as sm,
    two_node as tn,
)

CFG = tn.load_two_node_config()
C8_CFG = sm.load_config(ROOT / "configs" / "state_machine_default.yaml")


def _swap_two_node_telemetry(tele: pd.DataFrame) -> pd.DataFrame:
    swap = {"NODE_01": "NODE_02", "NODE_02": "NODE_01"}
    out = tele.copy()
    out["node_id"] = out["node_id"].map(swap)
    return out.sort_values(["time_s", "node_id"]).reset_index(drop=True)


def test_two_node_simulation_determinism_and_scenarios():
    t1, m1 = tn.simulate_two_node_run(seed=20261201, run_class="gradual", cfg=CFG, peak_tilt_deg=1.4)
    t2, m2 = tn.simulate_two_node_run(seed=20261201, run_class="gradual", cfg=CFG, peak_tilt_deg=1.4)
    t3, _ = tn.simulate_two_node_run(seed=20261202, run_class="gradual", cfg=CFG, peak_tilt_deg=1.4)

    pd.testing.assert_frame_equal(t1, t2)
    assert m1["geometry_note"] == tn.UNDERDETERMINED_NOTE
    assert not t1["tilt_x_deg"].equals(t3["tilt_x_deg"])

    # Rapid / gradual basin produces BOTH_NODES_ELEVATED while normal stays predominantly QUIET
    f_norm = tn.extract_two_node_features(tn.simulate_two_node_run(seed=10, run_class="normal", cfg=CFG)[0], CFG)
    d_norm = tn.evaluate_two_node_window_diagnostics(f_norm, CFG)
    assert float((d_norm["two_node_motion_status"] == "QUIET").mean()) >= 0.90
    assert (d_norm["geometry_note"] == tn.UNDERDETERMINED_NOTE).all()

    f_rap = tn.extract_two_node_features(
        tn.simulate_two_node_run(seed=11, run_class="rapid", cfg=CFG, peak_tilt_deg=1.8)[0], CFG
    )
    d_rap = tn.evaluate_two_node_window_diagnostics(f_rap, CFG)
    assert (d_rap["two_node_motion_status"] == "BOTH_NODES_ELEVATED").any()

    # Abnormal vibration, sensor fault, and compound gradual|comm_fault separate cleanly
    f_vib = tn.extract_two_node_features(tn.simulate_two_node_run(seed=12, run_class="abnormal_vibration", cfg=CFG)[0], CFG)
    d_vib = tn.evaluate_two_node_window_diagnostics(f_vib, CFG)
    assert (d_vib["two_node_motion_status"] == "VIBRATION_ELEVATED").any()

    f_sf = tn.extract_two_node_features(
        tn.simulate_two_node_run(seed=13, run_class="sensor_fault", cfg=CFG, sensor_fault_subtype="implausible_reading")[0], CFG
    )
    d_sf = tn.evaluate_two_node_window_diagnostics(f_sf, CFG)
    assert (d_sf["sensor_health"] == "SENSOR_DEGRADED").any()

    f_cmp = tn.extract_two_node_features(
        tn.simulate_two_node_run(
            seed=14, run_class="gradual|comm_fault", cfg=CFG, comm_fault_subtype="node_unavailable"
        )[0],
        CFG,
    )
    d_cmp = tn.evaluate_two_node_window_diagnostics(f_cmp, CFG)
    assert (d_cmp["network_health"] == "NETWORK_DEGRADED").any()
    assert (d_cmp["event_observability"] == "SINGLE_NODE_ONLY").any()


def test_two_node_metamorphic_swap_shift_and_packet_loss_safety():
    tele_g, meta_g = tn.simulate_two_node_run(seed=20261211, run_class="gradual", cfg=CFG, peak_tilt_deg=1.5)
    f_base = tn.extract_two_node_features(tele_g, CFG, node_xy=meta_g["node_xy"], mountings=meta_g["mountings"])
    d_base = tn.evaluate_two_node_window_diagnostics(f_base, CFG)

    # Swap NODE_01 <-> NODE_02 consistently across telemetry, node_xy, and mountings
    tele_swap = _swap_two_node_telemetry(tele_g)
    swap_map = {"NODE_01": "NODE_02", "NODE_02": "NODE_01"}
    xy_swap = {swap_map[k]: v for k, v in meta_g["node_xy"].items()}
    mnt_swap = {swap_map[k]: v for k, v in meta_g["mountings"].items()}
    f_swap = tn.extract_two_node_features(tele_swap, CFG, node_xy=xy_swap, mountings=mnt_swap)
    d_swap = tn.evaluate_two_node_window_diagnostics(f_swap, CFG)

    for col in tn.TWO_NODE_FEATURE_COLUMNS:
        assert np.allclose(
            f_swap[col].fillna(-999.0), f_base[col].fillna(-999.0), atol=1e-12
        ), f"Swap invariance failed on {col}"
    pd.testing.assert_frame_equal(d_swap, d_base)

    # Constant +86400 s timestamp shift invariance
    tele_sh = tele_g.copy()
    tele_sh["time_s"] = tele_sh["time_s"] + 86400.0
    tele_sh["arrival_time_s"] = tele_sh["arrival_time_s"] + 86400.0
    f_sh = tn.extract_two_node_features(tele_sh, CFG, node_xy=meta_g["node_xy"], mountings=meta_g["mountings"])
    d_sh = tn.evaluate_two_node_window_diagnostics(f_sh, CFG)
    for col in tn.TWO_NODE_FEATURE_COLUMNS:
        assert np.allclose(f_sh[col].fillna(-999.0), f_base[col].fillna(-999.0), atol=1e-12)
    pd.testing.assert_frame_equal(
        d_sh.drop(columns=["t_start", "t_end"]), d_base.drop(columns=["t_start", "t_end"])
    )

    # Packet loss on calm baseline (1-node outage or 2-node blackout) never fabricates elevated motion or stuck fault
    for subtype, exp_obs, exp_net in (
        ("node_unavailable", "SINGLE_NODE_ONLY", "NETWORK_DEGRADED"),
        ("network_outage", "BLIND_BLACKOUT", "BLACKOUT"),
    ):
        tele_loss, _ = tn.simulate_two_node_run(
            seed=20261212, run_class="comm_fault", cfg=CFG, comm_fault_subtype=subtype
        )
        f_loss = tn.extract_two_node_features(tele_loss, CFG)
        d_loss = tn.evaluate_two_node_window_diagnostics(f_loss, CFG)
        in_fault = d_loss[(d_loss["t_start"] >= 100.0) & (d_loss["t_end"] <= 160.0)]
        assert not (in_fault["two_node_motion_status"].isin(["BOTH_NODES_ELEVATED", "VIBRATION_ELEVATED"])).any()
        assert (in_fault["event_observability"] == exp_obs).all()
        assert (in_fault["network_health"] == exp_net).all()
        assert (in_fault["sensor_health"] == "OK").all()


def test_c7_replay_adapter_json_jsonl_csv_api_schema(tmp_path: Path):
    # Construct API.md prototype logs with:
    # - trimmed node_ids
    # - ISO 8601 UTC timestamps + created_at latency
    # - 1 duplicate row and 1 out-of-order row
    # - distance in cm (18.4 -> 18.4, then -15 cm step anomaly on NODE_01 at t>=40s)
    # - legacy `vibration` fallback (no piezo_rms/piezo_peak)
    # - a 6-second outage gap on NODE_02 (t = 25..30s) -> must become packet_received=0 (NaN)
    records = []
    rng = np.random.default_rng(77)
    base_ts = pd.Timestamp("2026-12-01T10:00:00Z")
    for s in range(50):
        ts_str = (base_ts + pd.Timedelta(seconds=s)).isoformat()
        ca_str = (base_ts + pd.Timedelta(seconds=s) + pd.Timedelta(milliseconds=250)).isoformat()
        # Tilt rises smoothly after t=32s on both nodes
        tilt_sig = 0.85 if s >= 32 else 0.0
        records.append(
            {
                "node_id": " NODE_01 ",
                "tilt_x": round(tilt_sig + float(rng.normal(0, 0.05)), 4),
                "tilt_y": round(float(rng.normal(0, 0.05)), 4),
                "vibration": 0.012,
                "distance": 18.4,
                "mpu6050_status": "ok",
                "hc_sr04_status": "ok",
                "ads1115_status": "ok",
                "timestamp": ts_str,
                "created_at": ca_str,
            }
        )
        if not (25 <= s <= 30):  # 6 s gap > max_gap_s (3 s) on NODE_02
            records.append(
                {
                    "node_id": "NODE_02",
                    "tilt_x": round(-tilt_sig + float(rng.normal(0, 0.05)), 4),
                    "tilt_y": round(float(rng.normal(0, 0.05)), 4),
                    "vibration": 0.011,
                    "distance": 18.4,
                    "mpu6050_status": "ok",
                    "hc_sr04_status": "ok",
                    "timestamp": ts_str,
                    "created_at": ca_str,
                }
            )
    # Inject 1 duplicate row and 1 out-of-order row at end
    records.append({**records[2], "tilt_x": records[2]["tilt_x"]})
    records.append(
        {
            **records[0],
            "node_id": "NODE_01",
            "timestamp": (base_ts + pd.Timedelta(seconds=5) + pd.Timedelta(milliseconds=500)).isoformat(),
            "created_at": (base_ts + pd.Timedelta(seconds=5) + pd.Timedelta(milliseconds=700)).isoformat(),
        }
    )

    p_json = tmp_path / "log.json"
    p_jsonl = tmp_path / "log.jsonl"
    p_csv = tmp_path / "log.csv"
    p_json.write_text(json.dumps(records), encoding="utf-8")
    p_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(p_csv, index=False)

    res_json = ra.replay_recorded_log(p_json, CFG, topology="auto", c8_cfg=C8_CFG)
    res_jsonl = ra.replay_recorded_log(p_jsonl, CFG, topology="auto", c8_cfg=C8_CFG)
    res_csv = ra.replay_recorded_log(p_csv, CFG, topology="auto", c8_cfg=C8_CFG)

    assert res_json["topology"] == "two_node"
    assert res_json["audit"]["duplicates_removed"] == 1
    assert res_json["audit"]["out_of_order_count"] >= 1
    assert res_json["audit"]["piezo_source"] == "legacy_vibration_fallback"
    assert res_json["audit"]["range_source"] == "distance_cm_baseline_subtracted"
    assert res_json["audit"]["latency_source"] == "created_at_minus_timestamp"
    assert any("vibration" in msg for msg in res_json["audit"]["calibration_limitations"])

    # JSON, JSONL, and CSV produce identical features & diagnostics
    pd.testing.assert_frame_equal(res_json["features_df"], res_jsonl["features_df"])
    pd.testing.assert_frame_equal(res_json["diagnostics_df"], res_jsonl["diagnostics_df"])
    pd.testing.assert_frame_equal(res_json["features_df"], res_csv["features_df"], atol=1e-6)

    # Gap at t=29s on NODE_02 (after 3s causal hold expires from t=24s) becomes NaN + packet_received=0
    g = res_json["grid_df"]
    gap_rows = g[(g["node_id"] == "NODE_02") & (g["time_s"] >= res_json["audit"]["time_origin_s"] + 28.0) & (g["time_s"] <= res_json["audit"]["time_origin_s"] + 30.0)]
    assert (gap_rows["packet_received"] == 0).all()
    assert gap_rows["tilt_x_deg"].isna().all()
    assert (res_json["diagnostics_df"]["two_node_motion_status"] == "BOTH_NODES_ELEVATED").any()
    assert res_json["state_machine_df"] is not None
    assert (res_json["diagnostics_df"]["geometry_note"] == tn.UNDERDETERMINED_NOTE).all()


def test_c7_hardware_fault_flags_and_four_node_replay():
    # 1. Hardware fault flags mask corrupted values & report SENSOR_DEGRADED without false BOTH_NODES_ELEVATED
    rows_2 = []
    rng = np.random.default_rng(19)
    for s in range(45):
        for nid in ("NODE_01", "NODE_02"):
            imu_bad = (nid == "NODE_01") and (20 <= s <= 35)
            rows_2.append(
                {
                    "time_s": float(s),
                    "node_id": nid,
                    "tilt_x": 99.0 if imu_bad else float(rng.normal(0.0, 0.08)),
                    "tilt_y": 99.0 if imu_bad else float(rng.normal(0.0, 0.08)),
                    "piezo_rms": 0.008,
                    "piezo_peak": 0.015,
                    "distance": 18.4,
                    "mpu6050_status": "fault" if imu_bad else "ok",
                    "hc_sr04_status": "ok",
                }
            )
    res_2 = ra.replay_recorded_log(pd.DataFrame(rows_2), CFG, topology="auto")
    d2 = res_2["diagnostics_df"]
    mid = d2[(d2["t_start"] >= 22.0) & (d2["t_end"] <= 34.0)]
    assert (mid["sensor_health"] == "SENSOR_DEGRADED").all()
    assert (mid["sensor_health_reasons"].str.contains("HW_IMU_FAULT_FLAG")).all()
    assert not (mid["two_node_motion_status"] == "BOTH_NODES_ELEVATED").any()

    # 2. Four-node recorded log routes cleanly through features.py + C2 physics_monitor
    rows_4 = []
    for s in range(55):
        for nid in ("NODE_01", "NODE_02", "NODE_03", "NODE_04"):
            rows_4.append(
                {
                    "time_s": float(s),
                    "node_id": nid,
                    "tilt_x": float(rng.normal(0.0, 0.08)),
                    "tilt_y": float(rng.normal(0.0, 0.08)),
                    "piezo_rms": 0.008,
                    "piezo_peak": 0.015,
                    "distance": 18.4,
                    "mpu6050_status": "ok",
                    "hc_sr04_status": "ok",
                }
            )
    res_4 = ra.replay_recorded_log(pd.DataFrame(rows_4), CFG, topology="auto", c8_cfg=C8_CFG)
    assert res_4["topology"] == "four_node"
    assert (res_4["diagnostics_df"]["status"] == "QUIET").all()
    assert res_4["state_machine_df"] is not None


def test_c7_cli_runner_smoke(tmp_path: Path):
    tele, _ = tn.simulate_two_node_run(seed=99, run_class="normal", cfg=CFG)
    in_csv = tmp_path / "two_node_sample.csv"
    out_dir = tmp_path / "cli_out"
    tele.head(120).to_csv(in_csv, index=False)

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_replay_recorded.py"),
            "--input",
            str(in_csv),
            "--out",
            str(out_dir),
            "--topology",
            "two_node",
            "--run-c8",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "two_node" in proc.stdout
    assert (out_dir / "replay_summary.json").is_file()
    assert (out_dir / "replay_features.csv").is_file()
    assert (out_dir / "replay_diagnostics.csv").is_file()
    assert (out_dir / "replay_state_machine.csv").is_file()
    summary = json.loads((out_dir / "replay_summary.json").read_text(encoding="utf-8"))
    assert summary["topology"] == "two_node"
    assert summary["n_windows"] > 0
