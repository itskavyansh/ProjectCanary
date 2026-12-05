"""Tests for deterministic read-only provenance & version-comparison export."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SIM_DIR.parent
SCRIPTS_DIR = SIM_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import export_provenance_and_versions as EP  # noqa: E402

EXPORT_PATH = REPO_ROOT / "public" / "sim" / "provenance_and_versions.json"
FROZEN_SIM_OUTPUTS = Path(r"D:\Github Projects\ProjectCanary-Sim\outputs")


def test_posix_rel_and_validation_guards() -> None:
    rel = EP.to_posix_rel(SIM_DIR / "configs" / "scenario_default.yaml", REPO_ROOT)
    assert rel == "simulation/configs/scenario_default.yaml"
    assert "\\" not in rel

    base = {
        **EP.common_envelope("abcdef1", EP.DEFAULT_SEED),
        "title": "Test",
        "description": "Test",
    }
    raw = EP.validate_export_payload(base)
    assert len(raw) < EP.MAX_EXPORT_BYTES

    for bad_key, bad_val in [
        ("note", "probability of hazard"),
        ("note", "high confidence interval"),
        ("note", "$x$ math"),
        ("path", "C:\\Windows\\path"),
    ]:
        bad = {**base, bad_key: bad_val}
        with pytest.raises(ValueError):
            EP.validate_export_payload(bad)

    with pytest.raises(ValueError):
        EP.validate_export_payload({**base, "banner": "WRONG"})


def test_committed_provenance_export_matches_disk_hashes_and_key_numbers() -> None:
    assert EXPORT_PATH.is_file(), f"Missing exported file: {EXPORT_PATH}"
    stat_bytes = EXPORT_PATH.stat().st_size
    assert 0 < stat_bytes <= EP.MAX_EXPORT_BYTES

    raw_text = EXPORT_PATH.read_text(encoding="utf-8")
    lower = raw_text.lower()
    assert "probability" not in lower
    assert "confidence" not in lower
    assert "$" not in raw_text
    assert "\\" not in raw_text

    data = json.loads(raw_text)
    assert data["synthetic"] is True
    assert data["banner"] == EP.BANNER
    assert data["file_id"] == "provenance_and_versions"
    assert len(data["evidence_boundaries"]) == 4

    hashes = data["provenance_hashes"]
    assert len(hashes["product_configs"]) == 15
    for entry in hashes["product_configs"]:
        p = REPO_ROOT / entry["path"]
        assert p.is_file(), f"Missing hashed config: {entry['path']}"
        assert entry["sha256"] == EP.sha256_file(p)
        assert entry["bytes"] == p.stat().st_size

    reports = hashes["stage3_reports_and_bundle"]["reports"]
    assert len(reports) == 6
    for entry in reports:
        p = REPO_ROOT / entry["path"]
        assert p.is_file(), f"Missing Stage 3 report: {entry['path']}"
        assert entry["sha256"] == EP.sha256_file(p)

    # Key cross-checks against verified Stage 3 & frozen CSVs
    comp = data["version_comparisons"]

    v23_bb_rf = [
        r
        for r in comp["v2_vs_v3"]["all_snr_paired"]
        if r["split"] == "broad_basin"
        and r["regime"] == "episode_fa<=1 (k=3,m=3)"
        and r["model"] == "random_forest"
    ][0]
    assert v23_bb_rf["v3_alarm_macro_f1"] > v23_bb_rf["v2_alarm_macro_f1"]
    assert v23_bb_rf["delta_detect_rate"] == pytest.approx(0.3, abs=1e-4)

    c4_pkt = comp["v3_vs_c4_decoupled"]["packet_conditions"]
    c4_rob_v3 = [
        r for r in c4_pkt if r["condition"] == "C4" and r["gateway_mode"] == "robust" and r["model"] == "v3_random_forest"
    ][0]
    c4_rob_vb = [
        r for r in c4_pkt if r["condition"] == "C4" and r["gateway_mode"] == "robust" and r["model"] == "c4_rf_vB"
    ][0]
    assert c4_rob_v3["event_macro_f1"] == pytest.approx(0.4505, abs=1e-4)
    assert c4_rob_vb["event_macro_f1"] == pytest.approx(0.6167, abs=1e-4)
    assert c4_rob_vb["comm_mask_rate_on_events"] == pytest.approx(0.0, abs=1e-6)

    c8_c0 = [
        r
        for r in comp["v3_baseline_vs_c8_experimental"]["paired_rows"]
        if r["cohort"] == "test" and r["condition"] == "C0"
    ][0]
    assert comp["v3_baseline_vs_c8_experimental"]["experimental"] is True
    assert comp["v3_baseline_vs_c8_experimental"]["deployed_on_default_demo"] is False
    assert c8_c0["baseline_detect_rate"] == pytest.approx(0.8, abs=1e-4)
    assert c8_c0["c8_detect_rate"] == pytest.approx(0.55, abs=1e-4)
    assert c8_c0["delta_detect_pp"] == pytest.approx(-25.0, abs=1e-2)
    assert c8_c0["baseline_false_alert_sensor_h"] == pytest.approx(6.4015, abs=1e-4)
    assert c8_c0["c8_false_alert_sensor_h"] == pytest.approx(0.6401, abs=1e-4)

    drift_08 = [
        r
        for r in comp["c2_physics_and_b3_realism"]["correlated_drift_sweep"]
        if r["pattern"] == "parallel_drift_0.80deg"
    ][0]
    assert drift_08["v3_rf_hazard_rate"] == pytest.approx(0.4894, abs=1e-4)
    assert drift_08["drift_parallel_rate"] == pytest.approx(0.9957, abs=1e-4)


def test_deterministic_reexport_and_frozen_artifacts_if_present() -> None:
    if not FROZEN_SIM_OUTPUTS.is_dir():
        pytest.skip("Standalone frozen ProjectCanary-Sim outputs not present on this checkout")

    p1 = EP.build_provenance_and_versions_payload(
        repo_root=REPO_ROOT,
        sim_outputs_root=FROZEN_SIM_OUTPUTS,
        local_outputs_root=SIM_DIR / "outputs",
        git_commit="fixedcommit1234",
    )
    p2 = EP.build_provenance_and_versions_payload(
        repo_root=REPO_ROOT,
        sim_outputs_root=FROZEN_SIM_OUTPUTS,
        local_outputs_root=SIM_DIR / "outputs",
        git_commit="fixedcommit1234",
    )
    assert EP.validate_export_payload(p1) == EP.validate_export_payload(p2)

    data = json.loads(EXPORT_PATH.read_text(encoding="utf-8"))
    for entry in data["provenance_hashes"]["frozen_models_and_operating_points"]:
        p = FROZEN_SIM_OUTPUTS.parent / entry["path"]
        assert p.is_file()
        assert entry["sha256"] == EP.sha256_file(p)
    for entry in data["provenance_hashes"]["frozen_datasets_v3"]:
        p = FROZEN_SIM_OUTPUTS.parent / entry["path"]
        assert p.is_file()
        assert entry["sha256"] == EP.sha256_file(p)
