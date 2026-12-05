"""Tests for the optional LoRa packet & gateway windowing layer (SYNTHETIC / SIMULATION).

Covers:
1. Payload byte counts (`20 B` corner packet, `15 B` hub range packet), CRC-16 validation,
   round-trip pack/unpack, and observable-only health flags.
2. Standard Semtech LoRa Time-on-Air matching hand-computed values for two distinct settings
   (`SF7` and `SF12` at `BW = 125 kHz, CR = 4/5, preamble = 8, explicit header, CRC on`).
3. `uint16` sequence rollover (`65534 -> 65535 -> 0 -> 1`, including out-of-order across wrap).
4. Deduplication, reordering, and late-packet timeout dropping on hand-built packet sequences
   (`naive` vs `robust` `GatewayReceiver`).
5. Default config (`configs/packets_default.yaml`) has `enabled: false`, and C0 / flag-off
   reproduces frozen hashes, features, and metrics 100% identically.
6. Strictly zero ground-truth, injected-fault, or packet-diagnostic columns reach the 81-column
   model feature matrix.
7. Zero model training calls in `canary_sim/packets.py` and `scripts/run_eval_packets.py`.
8. Fixed seeds reproduce identical telemetry, features, and diagnostics across runs.
9. Pre-registration file `docs/packet_expectations.md` committed alone before `outputs/eval_packets/`.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    alarm as A,
    confounders as cf,
    dataset as ds,
    engine,
    evaluate as ev,
    faults as fl,
    features as F,
    models as M,
    packets as P,
    sensors as S,
)


@pytest.fixture(scope="module")
def base_configs():
    return {
        "scen": engine.load_config(ROOT / "configs" / "scenario_default.yaml"),
        "sens": S.load_sensor_config(ROOT / "configs" / "sensor_default.yaml"),
        "conf": cf.load_confounder_config(ROOT / "configs" / "confounder_default.yaml"),
        "ds": ds.load_dataset_config(ROOT / "configs" / "dataset_default.yaml"),
        "prof": S.load_noise_profile(ROOT / "configs" / "noise_profile.json"),
        "pkt": P.load_packet_config(ROOT / "configs" / "packets_default.yaml"),
    }


def _has_frozen_v3_artifacts() -> bool:
    return (
        (ROOT / "outputs/datasets_v3/features_test.csv").is_file()
        and (ROOT / "outputs/eval_v3/trained_models_v3.pkl").is_file()
        and (ROOT / "outputs/eval_v3/operating_points_v3.pkl").is_file()
    )


# ---------------------------------------------------------------------------
# 1. Payload Byte Count & CRC-16 Spec Verification
# ---------------------------------------------------------------------------
def test_payload_byte_counts_and_crc_roundtrip(base_configs):
    assert P.CORNER_PACKET_BYTES == 20
    assert P.HUB_PACKET_BYTES == 15

    # Standard CRC-16/CCITT-FALSE check vector ("123456789" -> 0x29B1)
    assert P.crc16_ccitt_false(b"123456789") == 0x29B1

    # Verify sum of placeholder field widths in configs/packets_default.yaml matches struct sizes
    pcfg = base_configs["pkt"]["payload"]
    assert sum(pcfg["corner_packet_fields_placeholder"].values()) == 20
    assert sum(pcfg["hub_packet_fields_placeholder"].values()) == 15

    # CornerPacket pack/unpack round-trip
    flags = P.build_observable_corner_health_flags(
        tilt_x_deg=1.234, tilt_y_deg=-0.567, piezo_rms_v=0.0185, piezo_peak_v=0.0642, low_battery=True
    )
    cpkt = P.CornerPacket.from_engineering(
        node_name="NODE_03",
        seq_num=65535,
        node_time_s=42.125,
        tilt_x_deg=1.234,
        tilt_y_deg=-0.567,
        piezo_rms_v=0.0185,
        piezo_peak_v=0.0642,
        piezo_event_count=2,
        health_flags=flags,
    )
    raw_c = cpkt.pack()
    assert len(raw_c) == 20
    dec_c = P.CornerPacket.unpack(raw_c)
    assert dec_c == cpkt
    assert dec_c.tilt_x_mdeg == 1234
    assert dec_c.tilt_y_mdeg == -567
    assert dec_c.piezo_event_count == 2
    assert (dec_c.health_flags & P.FLAG_LOW_BATTERY) != 0
    assert (dec_c.health_flags & P.FLAG_SELF_TEST_OK) != 0

    # Flipping 1 bit in payload must fail CRC verification
    corrupted = bytearray(raw_c)
    corrupted[9] ^= 0x04
    with pytest.raises(ValueError, match="CRC mismatch"):
        P.CornerPacket.unpack(bytes(corrupted))

    # HubRangePacket pack/unpack round-trip
    hpkt = P.HubRangePacket.from_engineering(
        seq_num=1024,
        hub_time_s=15.750,
        target_node_name="NODE_02",
        range_m=14.142,
        lidar_new=1,
    )
    raw_h = hpkt.pack()
    assert len(raw_h) == 15
    dec_h = P.HubRangePacket.unpack(raw_h)
    assert dec_h == hpkt
    assert dec_h.range_mm == 14142
    assert dec_h.lidar_new == 1


# ---------------------------------------------------------------------------
# 2. Semtech LoRa Time-on-Air Hand-Computed Verification (Two Settings)
# ---------------------------------------------------------------------------
def test_lora_time_on_air_matches_hand_computed_two_settings(base_configs):
    # Setting 1: PL = 20 B, SF = 7, BW = 125 kHz, CR = 4/5 (cr=1), Preamble = 8, Explicit (IH=0), CRC=1, DE=0
    # T_sym = 128 / 125000 = 1.024 ms
    # ceil((8*20 - 4*7 + 28 + 16 - 0) / (4*7)) = ceil(176 / 28) = 7
    # N_payload = 8 + 7 * 5 = 43 symbols; Total = 12.25 + 43 = 55.25 symbols
    # ToA = 55.25 * 1.024 ms = 56.576 ms
    r_sf7 = P.compute_lora_time_on_air(
        payload_bytes=20,
        sf=7,
        bw_hz=125_000,
        coding_rate="4/5",
        preamble_symbols=8,
        explicit_header=True,
        crc_on=True,
    )
    assert r_sf7["de"] == 0
    assert r_sf7["n_payload_symbols"] == 43
    assert np.isclose(r_sf7["total_symbols"], 55.25, atol=1e-9)
    assert np.isclose(r_sf7["time_on_air_ms"], 56.576, atol=1e-6)

    # Setting 2: PL = 20 B, SF = 12, BW = 125 kHz, CR = 4/5 (cr=1), Preamble = 8, Explicit (IH=0), CRC=1, DE=1
    # T_sym = 4096 / 125000 = 32.768 ms >= 16 ms -> DE = 1
    # ceil((8*20 - 4*12 + 28 + 16 - 0) / (4*(12 - 2))) = ceil(156 / 40) = 4
    # N_payload = 8 + 4 * 5 = 28 symbols; Total = 12.25 + 28 = 40.25 symbols
    # ToA = 40.25 * 32.768 ms = 1318.912 ms
    r_sf12 = P.compute_lora_time_on_air(
        payload_bytes=20,
        sf=12,
        bw_hz=125_000,
        coding_rate="4/5",
        preamble_symbols=8,
        explicit_header=True,
        crc_on=True,
    )
    assert r_sf12["de"] == 1
    assert r_sf12["n_payload_symbols"] == 28
    assert np.isclose(r_sf12["total_symbols"], 40.25, atol=1e-9)
    assert np.isclose(r_sf12["time_on_air_ms"], 1318.912, atol=1e-6)

    # Link-budget table covers SF7..SF12 x {2.5 s, 5.0 s} = 12 rows
    table = P.build_lora_link_budget_table(base_configs["pkt"])
    assert len(table) == 12
    sf12_25 = table[(table["sf"] == 12) & (table["packet_period_s"] == 2.5)].iloc[0]
    assert sf12_25["total_4nodes_plus_hub_load_G"] > 1.0
    assert not bool(sf12_25["passes_channel_capacity_lt_1"])


# ---------------------------------------------------------------------------
# 3. Sequence Rollover & Hand-Built Dedupe / Reorder / Late-Drop Sequences
# ---------------------------------------------------------------------------
def test_sequence_rollover_and_hand_built_dedupe_reorder_late_drop():
    # Direct uint16 rollover unwrapping (including out-of-order across 65535 <-> 0)
    u0 = P.unwrap_uint16_seq(65534, None)
    u1 = P.unwrap_uint16_seq(65535, u0)
    u2 = P.unwrap_uint16_seq(0, u1)
    u3 = P.unwrap_uint16_seq(1, u2)
    assert [u0, u1, u2, u3] == [65534, 65535, 65536, 65537]
    # Out-of-order packet 65535 arriving after 0 (ref = 65536) must unwrap to 65535
    assert P.unwrap_uint16_seq(65535, u2) == 65535

    # Build a hand-crafted arrival stream on NODE_01 crossing 65534 -> 65535 -> 0 -> 1 -> 2 -> 3:
    # - seq 65534 (slot 0, t=0.0): arrives at gw_rx = 0.30 s
    # - seq 0     (slot 2, t=2.0): arrives EARLY before seq 65535 at gw_rx = 2.30 s!
    # - seq 65535 (slot 1, t=1.0): arrives OUT-OF-ORDER at gw_rx = 2.60 s (within 2.0 s timeout of slot 1 -> 1.0+2.0=3.0s)
    # - seq 0 DUP (slot 2, t=2.0): DUPLICATE copy arrives at gw_rx = 2.85 s
    # - seq 2     (slot 4, t=4.0): arrives at gw_rx = 4.30 s (note: seq 1 is LOST -> 1 sequence gap!)
    # - seq 3     (slot 5, t=5.0): arrives LATE at gw_rx = 7.60 s (> 5.0 + 2.0 = 7.0 s timeout -> late_dropped!)
    def _mk(seq: int, node_t: float, tilt_deg: float) -> bytes:
        return P.CornerPacket.from_engineering(
            node_name="NODE_01",
            seq_num=seq,
            node_time_s=node_t,
            tilt_x_deg=tilt_deg,
            tilt_y_deg=0.0,
            piezo_rms_v=0.01,
            piezo_peak_v=0.02,
            piezo_event_count=0,
            health_flags=P.FLAG_SELF_TEST_OK,
        ).pack()

    hand_stream = [
        (0.30, _mk(65534, 100.0, 0.10)),   # slot 0 (+100s arbitrary node clock offset!)
        (2.30, _mk(0, 102.0, 0.30)),       # slot 2 (wrapped around 65535 -> 0)
        (2.60, _mk(65535, 101.0, 0.20)),   # slot 1 (arrived after seq 0 -> reordered!)
        (2.85, _mk(0, 102.0, 0.30)),       # duplicate of seq 0
        (4.30, _mk(2, 104.0, 0.50)),       # slot 4 (seq 1 missing -> gap of 1)
        (7.60, _mk(3, 105.0, 0.60)),       # slot 5 (arrived at 7.60 > 5.0 + 2.0 -> late_dropped!)
    ]

    gw_robust = P.GatewayReceiver(mode="robust", period_s=1.0, reorder_timeout_s=2.0, ref_min_latency_s=0.30)
    acc_rob, diag_rob = gw_robust.process_corner_stream(hand_stream)

    # Robust mode must: dedupe seq 0 dup, reorder [65534, 65535, 0, 2], drop late seq 3, record 1 gap & 1 rollover
    assert [f.seq_num for f in acc_rob] == [65534, 65535, 0, 2]
    assert [f.slot_idx for f in acc_rob] == [0, 1, 2, 4]
    assert np.allclose([f.tilt_x_deg for f in acc_rob], [0.10, 0.20, 0.30, 0.50], atol=1e-6)
    assert diag_rob["duplicates_seen"] == 1
    assert diag_rob["reordered"] == 1
    assert diag_rob["late_dropped"] == 1
    assert diag_rob["sequence_gaps"] == 1
    assert diag_rob["rollovers_observed"] == 1

    # Naive mode must: NOT dedupe, NOT reorder, NOT drop late packets (`late_dropped == 0`), emit all 6 frames
    gw_naive = P.GatewayReceiver(mode="naive", period_s=1.0, reorder_timeout_s=2.0, ref_min_latency_s=0.30)
    acc_naive, diag_naive = gw_naive.process_corner_stream(hand_stream)
    assert len(acc_naive) == 6
    assert [f.seq_num for f in acc_naive] == [65534, 0, 65535, 0, 2, 3]
    assert diag_naive["late_dropped"] == 0


# ---------------------------------------------------------------------------
# 4. Feature Guard, No `.fit(` Call, Flag-Off Identity & Seed Reproducibility
# ---------------------------------------------------------------------------
def test_no_ground_truth_or_packet_diagnostics_in_feature_matrix(base_configs):
    specs = [s for s in ds.build_run_specs(base_configs["ds"], base_configs["scen"]) if s["split"] == "test"][:4]
    c2_rob = P.resolve_condition_config(base_configs["pkt"], "C2", "robust")

    diags = []
    frames = []
    for sp in specs:
        _, _, fdf = ds.generate_one_run(
            sp,
            base_configs["scen"],
            base_configs["sens"],
            base_configs["conf"],
            base_configs["ds"],
            base_configs["prof"],
            packet_cfg=c2_rob,
            packet_diag_out=diags,
        )
        frames.append(fdf)
    all_f = pd.concat(frames, ignore_index=True)
    mcols = F.feature_columns(all_f)

    assert len(mcols) == 81
    M.guard_model_features(mcols)

    # Feature column list must match the exact 81 frozen baseline feature names (zero new/diagnostic columns)
    _, _, base_fdf = ds.generate_one_run(
        specs[0],
        base_configs["scen"],
        base_configs["sens"],
        base_configs["conf"],
        base_configs["ds"],
        base_configs["prof"],
    )
    assert mcols == F.feature_columns(base_fdf)

    forbidden_prefixes_or_names = (
        "diag_",
        "true_",
        "fault_flag",
        "active_class",
        "duplicates_seen",
        "reordered",
        "late_dropped",
        "sequence_gaps",
        "rollover",
        "crc_error",
        "health_flag",
        "x0",
        "y0",
        "true_s_max",
    )
    for col in mcols:
        low = col.lower()
        for bad in forbidden_prefixes_or_names:
            assert bad not in low, f"Forbidden field {bad!r} leaked into model feature column {col!r}"

    # Verify separate diagnostics table WAS populated with observable counters
    assert len(diags) == len(specs)
    for d in diags:
        for req_k in ("duplicates_seen", "reordered", "late_dropped", "sequence_gaps", "mean_node_availability"):
            assert req_k in d


def test_no_fit_calls_in_packet_modules():
    forbidden_fit = ".fit" + "("
    forbidden_ft = "fit_transform" + "("
    for rel in ("canary_sim/packets.py", "scripts/run_eval_packets.py"):
        p = ROOT / rel
        assert p.is_file(), f"Missing {rel}"
        src = p.read_text(encoding="utf-8")
        assert forbidden_fit not in src, f"{rel} must not contain {forbidden_fit}"
        assert forbidden_ft not in src, f"{rel} must not contain {forbidden_ft}"


def test_flag_off_and_seeds_reproduce_identically(base_configs):
    # Default config must be OFF
    assert base_configs["pkt"]["enabled"] is False
    c0_cfg = P.resolve_condition_config(base_configs["pkt"], "C0")
    assert c0_cfg["enabled"] is False

    sp = next(
        s for s in ds.build_run_specs(base_configs["ds"], base_configs["scen"])
        if s["split"] == "test" and s["run_class"] == "gradual"
    )

    # Flag off (None vs default disabled config vs C0) must be bitwise identical
    m_none, l_none, f_none = ds.generate_one_run(
        sp, base_configs["scen"], base_configs["sens"], base_configs["conf"], base_configs["ds"], base_configs["prof"]
    )
    m_def, l_def, f_def = ds.generate_one_run(
        sp,
        base_configs["scen"],
        base_configs["sens"],
        base_configs["conf"],
        base_configs["ds"],
        base_configs["prof"],
        packet_cfg=base_configs["pkt"],
    )
    m_c0, l_c0, f_c0 = ds.generate_one_run(
        sp,
        base_configs["scen"],
        base_configs["sens"],
        base_configs["conf"],
        base_configs["ds"],
        base_configs["prof"],
        packet_cfg=c0_cfg,
    )
    assert m_none == m_def == m_c0
    pd.testing.assert_frame_equal(l_none, l_def)
    pd.testing.assert_frame_equal(f_none, f_def)
    pd.testing.assert_frame_equal(f_none, f_c0)

    # Enabled harsh condition with same seed reproduces identically; different condition differs
    c2_rob = P.resolve_condition_config(base_configs["pkt"], "C2", "robust")
    d1, d2 = [], []
    _, l1, f1 = ds.generate_one_run(
        sp, base_configs["scen"], base_configs["sens"], base_configs["conf"], base_configs["ds"], base_configs["prof"],
        packet_cfg=c2_rob, packet_diag_out=d1,
    )
    _, l2, f2 = ds.generate_one_run(
        sp, base_configs["scen"], base_configs["sens"], base_configs["conf"], base_configs["ds"], base_configs["prof"],
        packet_cfg=c2_rob, packet_diag_out=d2,
    )
    pd.testing.assert_frame_equal(l1, l_none)  # labels frozen
    pd.testing.assert_frame_equal(f1, f2)
    assert d1 == d2
    assert not f1[F.feature_columns(f1)].equals(f_none[F.feature_columns(f_none)])


# ---------------------------------------------------------------------------
# 5. C0 Frozen Hashes / Metrics & Pre-Registration Commit Order
# ---------------------------------------------------------------------------
def test_c0_reproduces_frozen_hashes_and_metrics(base_configs):
    if not _has_frozen_v3_artifacts():
        pytest.skip("Frozen v3 datasets/models not present in this checkout (excluded from ProjectCanary repo).")

    te_v3 = pd.read_csv(ROOT / "outputs/datasets_v3/features_test.csv")
    models_v3 = pickle.load(open(ROOT / "outputs/eval_v3/trained_models_v3.pkl", "rb"))
    ops_v3 = pickle.load(open(ROOT / "outputs/eval_v3/operating_points_v3.pkl", "rb"))
    v3_cmp = pd.read_csv(ROOT / "outputs/eval_v3/v2_vs_v3_all_snr_comparison.csv")

    c0_cfg = P.resolve_condition_config(base_configs["pkt"], "C0")
    test_specs = [s for s in ds.build_run_specs(base_configs["ds"], base_configs["scen"]) if s["split"] == "test"]
    frames = [
        ds.generate_one_run(
            sp,
            base_configs["scen"],
            base_configs["sens"],
            base_configs["conf"],
            base_configs["ds"],
            base_configs["prof"],
            packet_cfg=c0_cfg,
        )[2]
        for sp in test_specs
    ]
    c0_df = pd.concat(frames, ignore_index=True)
    mcols = F.feature_columns(te_v3)
    pd.testing.assert_frame_equal(c0_df[mcols], te_v3[mcols], check_exact=False, rtol=1e-12, atol=1e-12)

    # Verify RF episode_fa<=1 metrics match frozen eval_v3 table identically
    w_preds = ops_v3["episode_fa_le_1"]["random_forest"].predict_window(c0_df)
    w_ev = ev.evaluate_window_level_with_run_bootstrap(c0_df, w_preds, n_boot=300, seed=20261117)
    al_ev = A.evaluate_alarm_level(c0_df, w_preds, k=3, m=3, n_boot=300, seed=20261117)
    al_w_ev = ev.evaluate_window_level_with_run_bootstrap(c0_df, al_ev["alarm_preds"], n_boot=300, seed=20261117)

    fro_rf = v3_cmp[
        (v3_cmp["split"] == "test")
        & (v3_cmp["version"] == "v3 (new features)")
        & (v3_cmp["model"] == "random_forest")
        & (v3_cmp["regime"] == "episode_fa<=1 (k=3,m=3)")
    ].iloc[0]
    assert round(w_ev["macro_f1"], 4) == float(fro_rf["window_macro_f1"])
    assert round(al_w_ev["macro_f1"], 4) == float(fro_rf["alarm_macro_f1"])
    assert round(al_ev["exact_detect_rate"], 4) == float(fro_rf["alarm_exact_detect_rate"])
    assert round(al_ev["fa_episodes_per_normal_run"], 3) == float(fro_rf["fa_episodes_per_normal_run"])

    # Verify frozen SHA-256 checksums recorded in outputs/eval_packets/metadata.json
    meta_p = ROOT / "outputs/eval_packets/metadata.json"
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        for rel, exp_sha in meta["extra"]["frozen_sha256"].items():
            cur_sha = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            assert cur_sha == exp_sha, f"Frozen file {rel} hash changed!"


def test_preregistration_committed_alone_before_eval_packets():
    prereg_rel = "docs/packet_expectations.md"
    assert (ROOT / prereg_rel).is_file(), "Missing docs/packet_expectations.md"
    if not (ROOT / ".git").exists():
        pytest.skip("Not running at ProjectCanary-Sim git root")

    res = subprocess.run(
        ["git", "log", "--diff-filter=A", "-n", "1", "--format=%H %ct", "--", prereg_rel],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    line = res.stdout.strip()
    if not line:
        pytest.skip("docs/packet_expectations.md not yet tracked in this checkout")
    commit_hash, ts_s = line.split()
    commit_ts = int(ts_s)

    # Pre-registration commit must touch ONLY docs/packet_expectations.md
    files_res = subprocess.run(
        ["git", "show", "--name-only", "--format=", commit_hash],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    touched = [ln.strip() for ln in files_res.stdout.splitlines() if ln.strip()]
    assert touched == [prereg_rel], f"Expected only {prereg_rel} in pre-registration commit, got {touched}"

    # No outputs/eval_packets files existed in that commit
    tree_res = subprocess.run(
        ["git", "ls-tree", "-r", commit_hash, "--", "outputs/eval_packets"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert tree_res.stdout.strip() == ""

    out_dir = ROOT / "outputs/eval_packets"
    if out_dir.is_dir():
        for f in out_dir.glob("*.csv"):
            assert int(f.stat().st_mtime) >= commit_ts
