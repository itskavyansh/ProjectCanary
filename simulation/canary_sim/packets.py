"""Optional LoRa packet & gateway windowing layer (SYNTHETIC / SIMULATION).

Software link and binary transport model ONLY:
- Models versioned binary packet framing (20 B corner summary, 15 B hub range packet), CRC-16,
  Semtech LoRa time-on-air and pure-ALOHA / duty-cycle link budgets, per-node clock offset, ppm
  drift, timestamp jitter, uint16 sequence numbers with rollover, independent and Gilbert-Elliott
  burst loss, transport latency, duplicate delivery, out-of-order arrival, sequence gaps, single-node
  dropout, and network-wide outages.
- Does NOT model RF propagation, path loss, multipath fading, SNR demodulation curves, or hardware
  measurements, and does NOT assert any regional spectrum regulation. Every field width, scaling
  step, duty-cycle limit, and collision threshold is a PLACEHOLDER.
- OFF by default (`enabled: false` in `configs/packets_default.yaml`). When disabled, the simulation
  bypasses this module completely so every frozen hash, feature, model, and test is unchanged.
- Strictly zero model training or threshold tuning occurs here. Observable gateway packet-health
  counters are written ONLY to a separate diagnostics table and never enter the feature matrix.
"""
from __future__ import annotations

import copy
import math
import struct
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import node_geometry as ng, sensors as S, windows as W

NODES = ng.NODE_IDS
HUB = ng.HUB_ID
NODE_TO_INT = {HUB: 0, "NODE_01": 1, "NODE_02": 2, "NODE_03": 3, "NODE_04": 4}
INT_TO_NODE = {v: k for k, v in NODE_TO_INT.items()}

PAYLOAD_VERSION = 1  # PLACEHOLDER

# Little-endian binary layouts — EVERY field width is a PLACEHOLDER:
# CornerPacket (20 bytes total):
#   B: version (1 B, PLACEHOLDER)
#   B: node_id (1 B, PLACEHOLDER: 1..4)
#   H: seq_num (2 B, PLACEHOLDER: uint16 with rollover at 65536)
#   I: node_timestamp_ms (4 B, PLACEHOLDER: uint32 ms mod 2^32)
#   h: tilt_x_mdeg (2 B, PLACEHOLDER: int16, 0.001 deg LSB, -32768 = NaN sentinel)
#   h: tilt_y_mdeg (2 B, PLACEHOLDER: int16, 0.001 deg LSB, -32768 = NaN sentinel)
#   H: piezo_rms_raw (2 B, PLACEHOLDER: uint16, 1e-4 V LSB, 65535 = NaN sentinel)
#   H: piezo_peak_raw (2 B, PLACEHOLDER: uint16, 1e-4 V LSB, 65535 = NaN sentinel)
#   B: piezo_event_count (1 B, PLACEHOLDER: uint8, 0..255)
#   B: health_flags (1 B, PLACEHOLDER: uint8 observable bitmask)
#   H: crc16 (2 B, PLACEHOLDER: uint16 CRC-16/CCITT-FALSE)
CORNER_STRUCT = struct.Struct("<BBHIhhHHBBH")
CORNER_PACKET_BYTES = CORNER_STRUCT.size  # 20 bytes

# HubRangePacket (15 bytes total):
#   B: version (1 B, PLACEHOLDER)
#   B: hub_id (1 B, PLACEHOLDER: 0)
#   H: seq_num (2 B, PLACEHOLDER: uint16 with rollover at 65536)
#   I: hub_timestamp_ms (4 B, PLACEHOLDER: uint32 ms mod 2^32)
#   B: target_node_id (1 B, PLACEHOLDER: 1..4)
#   H: range_mm (2 B, PLACEHOLDER: uint16, 1 mm LSB, 65535 = NaN/no-return sentinel)
#   B: lidar_new (1 B, PLACEHOLDER: uint8, 0 or 1)
#   B: health_flags (1 B, PLACEHOLDER: uint8 observable bitmask)
#   H: crc16 (2 B, PLACEHOLDER: uint16 CRC-16/CCITT-FALSE)
HUB_STRUCT = struct.Struct("<BBHIBHBBH")
HUB_PACKET_BYTES = HUB_STRUCT.size  # 15 bytes

INT16_NAN_SENTINEL = -32768
INT16_MIN_VALID = -32767
INT16_MAX_VALID = 32767
UINT16_NAN_SENTINEL = 65535
UINT16_MAX_VALID = 65534

# Observable-only health flag bits (1-byte bitmask, PLACEHOLDER):
FLAG_SENSOR_IMU_FAULT = 0x01      # bit 0: observable IMU NaN / out-of-physical-scale
FLAG_SENSOR_ADC_FAULT = 0x02      # bit 1: observable ADS1115 NaN / <0 V / >full-scale
FLAG_LOW_BATTERY = 0x04           # bit 2: observable low-battery style placeholder
FLAG_SELF_TEST_OK = 0x08          # bit 3: observable self-test status (1 = pass)

CODING_RATE_MAP = {"4/5": 1, "4/6": 2, "4/7": 3, "4/8": 4}


def load_packet_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_condition_config(
    base_cfg: dict[str, Any],
    condition: str | None = None,
    gateway_mode: str | None = None,
) -> dict[str, Any]:
    """Return a deep-copied packet config with an evaluation condition and gateway mode applied."""
    cfg = copy.deepcopy(base_cfg)
    if condition is not None:
        conds = cfg.get("conditions", {})
        if condition not in conds:
            raise ValueError(f"Unknown packet condition {condition!r}; available: {sorted(conds)}")
        c_spec = conds[condition]
        cfg["condition_name"] = condition
        cfg["condition_label"] = c_spec.get("label", condition)
        cfg["enabled"] = bool(c_spec.get("enabled", False))
        if "transport" in c_spec:
            cfg.setdefault("transport", {}).update(copy.deepcopy(c_spec["transport"]))
    else:
        cfg.setdefault("condition_name", "default")
        cfg.setdefault("condition_label", "default")
    if gateway_mode is not None:
        if gateway_mode not in ("naive", "robust"):
            raise ValueError(f"gateway_mode must be 'naive' or 'robust', got {gateway_mode!r}")
        cfg.setdefault("gateway", {})["mode"] = gateway_mode
    return cfg


# ---------------------------------------------------------------------------
# 1. CRC-16 & Versioned Binary Payloads
# ---------------------------------------------------------------------------
def crc16_ccitt_false(data: bytes, poly: int = 0x1021, init: int = 0xFFFF) -> int:
    """Compute standard CRC-16/CCITT-FALSE over `data`."""
    crc = init & 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ poly) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _quantize_tilt_mdeg(val_deg: float, lsb_deg: float = 0.001) -> int:
    if not math.isfinite(val_deg):
        return INT16_NAN_SENTINEL
    q = int(round(val_deg / lsb_deg))
    return max(INT16_MIN_VALID, min(INT16_MAX_VALID, q))


def _dequantize_tilt_mdeg(raw: int, lsb_deg: float = 0.001) -> float:
    if raw == INT16_NAN_SENTINEL:
        return float("nan")
    return float(raw * lsb_deg)


def _quantize_piezo_u16(val_v: float, lsb_v: float = 0.0001) -> int:
    if not math.isfinite(val_v):
        return UINT16_NAN_SENTINEL
    if val_v < 0.0:
        return 0
    q = int(round(val_v / lsb_v))
    return max(0, min(UINT16_MAX_VALID, q))


def _dequantize_piezo_u16(raw: int, lsb_v: float = 0.0001) -> float:
    if raw == UINT16_NAN_SENTINEL:
        return float("nan")
    return float(raw * lsb_v)


def _quantize_range_mm(val_m: float, lsb_m: float = 0.001) -> int:
    if not math.isfinite(val_m) or val_m < 0.0:
        return UINT16_NAN_SENTINEL
    q = int(round(val_m / lsb_m))
    return max(0, min(UINT16_MAX_VALID, q))


def _dequantize_range_mm(raw: int, lsb_m: float = 0.001) -> float:
    if raw == UINT16_NAN_SENTINEL:
        return float("nan")
    return float(raw * lsb_m)


def build_observable_corner_health_flags(
    tilt_x_deg: float,
    tilt_y_deg: float,
    piezo_rms_v: float,
    piezo_peak_v: float,
    low_battery: bool = False,
    self_test_ok: bool = True,
    adc_full_scale_v: float = 4.096,
) -> int:
    """Construct 1-byte observable-only health bitmask on a corner node (no ground-truth labels)."""
    flags = 0
    if (
        not math.isfinite(tilt_x_deg)
        or not math.isfinite(tilt_y_deg)
        or abs(tilt_x_deg) > 85.0
        or abs(tilt_y_deg) > 85.0
    ):
        flags |= FLAG_SENSOR_IMU_FAULT
    if (
        not math.isfinite(piezo_rms_v)
        or not math.isfinite(piezo_peak_v)
        or piezo_rms_v < 0.0
        or piezo_peak_v < 0.0
        or piezo_rms_v > adc_full_scale_v
        or piezo_peak_v > adc_full_scale_v
    ):
        flags |= FLAG_SENSOR_ADC_FAULT
    if low_battery:
        flags |= FLAG_LOW_BATTERY
    if self_test_ok:
        flags |= FLAG_SELF_TEST_OK
    return flags & 0xFF


@dataclass(frozen=True)
class CornerPacket:
    """Versioned 20-byte binary summary packet for one corner node (all widths PLACEHOLDER)."""

    version: int
    node_id: int
    seq_num: int
    node_timestamp_ms: int
    tilt_x_mdeg: int
    tilt_y_mdeg: int
    piezo_rms_raw: int
    piezo_peak_raw: int
    piezo_event_count: int
    health_flags: int
    crc16: int = 0

    def pack(self) -> bytes:
        header_and_body = struct.pack(
            "<BBHIhhHHBB",
            self.version & 0xFF,
            self.node_id & 0xFF,
            self.seq_num & 0xFFFF,
            self.node_timestamp_ms & 0xFFFFFFFF,
            int(self.tilt_x_mdeg),
            int(self.tilt_y_mdeg),
            self.piezo_rms_raw & 0xFFFF,
            self.piezo_peak_raw & 0xFFFF,
            self.piezo_event_count & 0xFF,
            self.health_flags & 0xFF,
        )
        crc = crc16_ccitt_false(header_and_body)
        return header_and_body + struct.pack("<H", crc)

    @classmethod
    def from_engineering(
        cls,
        node_name: str,
        seq_num: int,
        node_time_s: float,
        tilt_x_deg: float,
        tilt_y_deg: float,
        piezo_rms_v: float,
        piezo_peak_v: float,
        piezo_event_count: int,
        health_flags: int,
        version: int = PAYLOAD_VERSION,
        tilt_lsb_deg: float = 0.001,
        piezo_lsb_v: float = 0.0001,
        epoch_offset_s: float = 3600.0,
    ) -> "CornerPacket":
        ts_ms = int(round((node_time_s + epoch_offset_s) * 1000.0)) & 0xFFFFFFFF
        pkt = cls(
            version=version & 0xFF,
            node_id=NODE_TO_INT[node_name],
            seq_num=int(seq_num) & 0xFFFF,
            node_timestamp_ms=ts_ms,
            tilt_x_mdeg=_quantize_tilt_mdeg(tilt_x_deg, tilt_lsb_deg),
            tilt_y_mdeg=_quantize_tilt_mdeg(tilt_y_deg, tilt_lsb_deg),
            piezo_rms_raw=_quantize_piezo_u16(piezo_rms_v, piezo_lsb_v),
            piezo_peak_raw=_quantize_piezo_u16(piezo_peak_v, piezo_lsb_v),
            piezo_event_count=max(0, min(255, int(piezo_event_count))),
            health_flags=int(health_flags) & 0xFF,
            crc16=0,
        )
        raw = pkt.pack()
        return cls.unpack(raw)

    @classmethod
    def unpack(cls, raw: bytes) -> "CornerPacket":
        if len(raw) != CORNER_PACKET_BYTES:
            raise ValueError(f"CornerPacket expects {CORNER_PACKET_BYTES} bytes, got {len(raw)}")
        vals = CORNER_STRUCT.unpack(raw)
        calc_crc = crc16_ccitt_false(raw[:-2])
        pkt_crc = vals[-1]
        if calc_crc != pkt_crc:
            raise ValueError(f"CornerPacket CRC mismatch: expected 0x{calc_crc:04X}, got 0x{pkt_crc:04X}")
        if vals[0] != PAYLOAD_VERSION:
            raise ValueError(f"Unsupported CornerPacket version: {vals[0]}")
        if vals[1] not in (1, 2, 3, 4):
            raise ValueError(f"Invalid corner node_id enum: {vals[1]}")
        return cls(*vals)


@dataclass(frozen=True)
class HubRangePacket:
    """Versioned 15-byte binary range packet from the scanning LiDAR hub (all widths PLACEHOLDER)."""

    version: int
    hub_id: int
    seq_num: int
    hub_timestamp_ms: int
    target_node_id: int
    range_mm: int
    lidar_new: int
    health_flags: int
    crc16: int = 0

    def pack(self) -> bytes:
        header_and_body = struct.pack(
            "<BBHIBHBB",
            self.version & 0xFF,
            self.hub_id & 0xFF,
            self.seq_num & 0xFFFF,
            self.hub_timestamp_ms & 0xFFFFFFFF,
            self.target_node_id & 0xFF,
            self.range_mm & 0xFFFF,
            self.lidar_new & 0xFF,
            self.health_flags & 0xFF,
        )
        crc = crc16_ccitt_false(header_and_body)
        return header_and_body + struct.pack("<H", crc)

    @classmethod
    def from_engineering(
        cls,
        seq_num: int,
        hub_time_s: float,
        target_node_name: str,
        range_m: float,
        lidar_new: int,
        low_battery: bool = False,
        self_test_ok: bool = True,
        version: int = PAYLOAD_VERSION,
        range_lsb_m: float = 0.001,
        epoch_offset_s: float = 3600.0,
    ) -> "HubRangePacket":
        ts_ms = int(round((hub_time_s + epoch_offset_s) * 1000.0)) & 0xFFFFFFFF
        flags = 0
        if not math.isfinite(range_m) or range_m < 0.0:
            flags |= FLAG_SENSOR_IMU_FAULT  # bit 0: optical range invalid/no-return
        if low_battery:
            flags |= FLAG_LOW_BATTERY
        if self_test_ok:
            flags |= FLAG_SELF_TEST_OK
        pkt = cls(
            version=version & 0xFF,
            hub_id=0,
            seq_num=int(seq_num) & 0xFFFF,
            hub_timestamp_ms=ts_ms,
            target_node_id=NODE_TO_INT[target_node_name],
            range_mm=_quantize_range_mm(range_m, range_lsb_m),
            lidar_new=1 if lidar_new else 0,
            health_flags=flags & 0xFF,
            crc16=0,
        )
        return cls.unpack(pkt.pack())

    @classmethod
    def unpack(cls, raw: bytes) -> "HubRangePacket":
        if len(raw) != HUB_PACKET_BYTES:
            raise ValueError(f"HubRangePacket expects {HUB_PACKET_BYTES} bytes, got {len(raw)}")
        vals = HUB_STRUCT.unpack(raw)
        calc_crc = crc16_ccitt_false(raw[:-2])
        pkt_crc = vals[-1]
        if calc_crc != pkt_crc:
            raise ValueError(f"HubRangePacket CRC mismatch: expected 0x{calc_crc:04X}, got 0x{pkt_crc:04X}")
        if vals[0] != PAYLOAD_VERSION:
            raise ValueError(f"Unsupported HubRangePacket version: {vals[0]}")
        if vals[4] not in (1, 2, 3, 4):
            raise ValueError(f"Invalid target_node_id enum: {vals[4]}")
        return cls(*vals)


# ---------------------------------------------------------------------------
# 2. Semtech LoRa Time-on-Air & Link-Budget Calculator
# ---------------------------------------------------------------------------
def compute_lora_time_on_air(
    payload_bytes: int,
    sf: int,
    bw_hz: float = 125_000.0,
    coding_rate: str | int = "4/5",
    preamble_symbols: int = 8,
    explicit_header: bool = True,
    crc_on: bool = True,
    low_data_rate_optimize: str | bool = "auto",
) -> dict[str, float | int]:
    """Compute LoRa packet Time-on-Air using the standard Semtech SX1276 / AN1200.13 formula."""
    if sf not in (7, 8, 9, 10, 11, 12):
        raise ValueError(f"LoRa spreading factor must be in 7..12, got {sf}")
    if payload_bytes < 0:
        raise ValueError(f"payload_bytes must be non-negative, got {payload_bytes}")
    if bw_hz <= 0:
        raise ValueError(f"bw_hz must be positive, got {bw_hz}")

    if isinstance(coding_rate, str):
        if coding_rate not in CODING_RATE_MAP:
            raise ValueError(f"Unsupported coding_rate {coding_rate!r}; expected one of {sorted(CODING_RATE_MAP)}")
        cr = CODING_RATE_MAP[coding_rate]
    else:
        cr = int(coding_rate)
        if cr not in (1, 2, 3, 4):
            raise ValueError(f"Numeric coding_rate index must be in 1..4, got {cr}")

    t_sym_s = (2**sf) / float(bw_hz)
    t_sym_ms = t_sym_s * 1000.0

    if low_data_rate_optimize == "auto":
        de = 1 if t_sym_ms >= 16.0 - 1e-9 else 0
    else:
        de = 1 if bool(low_data_rate_optimize) else 0

    ih = 0 if explicit_header else 1
    crc = 1 if crc_on else 0

    t_preamble_s = (float(preamble_symbols) + 4.25) * t_sym_s
    num = 8 * int(payload_bytes) - 4 * sf + 28 + 16 * crc - 20 * ih
    den = 4 * (sf - 2 * de)
    n_blocks = max(int(math.ceil(num / float(den))), 0)
    n_payload_symbols = 8 + n_blocks * (cr + 4)
    total_symbols = float(preamble_symbols) + 4.25 + float(n_payload_symbols)
    toa_s = total_symbols * t_sym_s

    return {
        "payload_bytes": int(payload_bytes),
        "sf": int(sf),
        "bw_hz": float(bw_hz),
        "coding_rate": f"4/{cr + 4}",
        "cr_index": int(cr),
        "preamble_symbols": int(preamble_symbols),
        "explicit_header": bool(explicit_header),
        "crc_on": bool(crc_on),
        "de": int(de),
        "t_sym_ms": round(t_sym_ms, 6),
        "t_preamble_ms": round(t_preamble_s * 1000.0, 6),
        "n_payload_symbols": int(n_payload_symbols),
        "total_symbols": round(total_symbols, 4),
        "time_on_air_ms": round(toa_s * 1000.0, 6),
        "time_on_air_s": round(toa_s, 9),
    }


def build_lora_link_budget_table(packet_cfg: dict[str, Any]) -> pd.DataFrame:
    """Evaluate Semtech Time-on-Air, per-node and 4-node+hub utilisation, pure-ALOHA collision
    probability, and placeholder feasibility across spreading factors and packet periods.
    """
    lcfg = packet_cfg["lora"]
    bw_hz = float(lcfg.get("bandwidth_hz", 125_000.0))
    cr = lcfg.get("coding_rate", "4/5")
    preamble = int(lcfg.get("preamble_symbols", 8))
    explicit_hdr = bool(lcfg.get("explicit_header", True))
    crc_on = bool(lcfg.get("crc_on", True))
    ldro = lcfg.get("low_data_rate_optimize", "auto")
    n_nodes = int(lcfg.get("n_corner_nodes", 4))
    inc_hub = bool(lcfg.get("include_hub", True))
    duty_cap = float(lcfg.get("duty_cycle_limit_placeholder", 0.01))
    load_cap = float(lcfg.get("max_channel_load_placeholder", 0.25))
    coll_cap = float(lcfg.get("max_aloha_collision_placeholder", 0.35))

    rows = []
    for sf in lcfg.get("spreading_factors", [7, 8, 9, 10, 11, 12]):
        c_toa = compute_lora_time_on_air(
            CORNER_PACKET_BYTES, sf, bw_hz, cr, preamble, explicit_hdr, crc_on, ldro
        )
        h_toa = compute_lora_time_on_air(
            HUB_PACKET_BYTES, sf, bw_hz, cr, preamble, explicit_hdr, crc_on, ldro
        )
        t_node_s = float(c_toa["time_on_air_s"])
        t_hub_s = float(h_toa["time_on_air_s"]) if inc_hub else 0.0

        for period_s in lcfg.get("packet_periods_s", [2.5, 5.0]):
            period_s = float(period_s)
            u_node = t_node_s / period_s
            u_hub = t_hub_s / period_s
            g_total = (n_nodes * t_node_s + t_hub_s) / period_s
            p_coll = 1.0 - math.exp(-2.0 * g_total)

            passes_duty = u_node <= duty_cap + 1e-12
            passes_capacity = g_total < 1.0 - 1e-12
            passes_channel_aloha = passes_capacity and (g_total <= load_cap + 1e-12) and (p_coll <= coll_cap + 1e-12)
            min_period_for_duty_s = t_node_s / duty_cap

            if not passes_capacity:
                verdict = "infeasible_capacity_exceeded"
            elif not passes_channel_aloha:
                verdict = "infeasible_aloha_collision"
            elif not passes_duty:
                verdict = "feasible_channel_exceeds_placeholder_duty_cap"
            else:
                verdict = "feasible_all"

            rows.append({
                "sf": int(sf),
                "bw_khz": bw_hz / 1000.0,
                "coding_rate": str(c_toa["coding_rate"]),
                "de": int(c_toa["de"]),
                "corner_payload_bytes_placeholder": CORNER_PACKET_BYTES,
                "hub_payload_bytes_placeholder": HUB_PACKET_BYTES,
                "corner_toa_ms": round(float(c_toa["time_on_air_ms"]), 3),
                "hub_toa_ms": round(float(h_toa["time_on_air_ms"]), 3),
                "packet_period_s": period_s,
                "node_utilisation_frac": round(u_node, 6),
                "node_utilisation_pct": round(u_node * 100.0, 3),
                "hub_utilisation_frac": round(u_hub, 6),
                "total_4nodes_plus_hub_load_G": round(g_total, 6),
                "total_4nodes_plus_hub_pct": round(g_total * 100.0, 3),
                "pure_aloha_collision_prob": round(p_coll, 6),
                "pure_aloha_collision_pct": round(p_coll * 100.0, 3),
                "duty_cycle_limit_placeholder": duty_cap,
                "min_period_for_duty_cap_s": round(min_period_for_duty_s, 3),
                "passes_placeholder_duty_cap": bool(passes_duty),
                "passes_channel_capacity_lt_1": bool(passes_capacity),
                "feasible_channel_aloha": bool(passes_channel_aloha),
                "verdict": verdict,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Sequence Rollover Unwrapping & Gateway Receiver (Naive vs Robust)
# ---------------------------------------------------------------------------
def unwrap_uint16_seq(seq_num: int, ref_unwrapped: int | None) -> int:
    """Unwrap a uint16 sequence number (modulo 65536) relative to `ref_unwrapped`."""
    s16 = int(seq_num) & 0xFFFF
    if ref_unwrapped is None:
        return s16
    delta = ((s16 - (int(ref_unwrapped) & 0xFFFF) + 32768) % 65536) - 32768
    return int(ref_unwrapped) + delta


def signed_u32_diff_ms(ts_a_ms: int, ts_b_ms: int) -> int:
    """Signed difference `(ts_a_ms - ts_b_ms)` in modulo-2^32 arithmetic."""
    return ((int(ts_a_ms) - int(ts_b_ms) + (1 << 31)) % (1 << 32)) - (1 << 31)


def decode_local_time_s(ts_ms: int, epoch_offset_s: float = 3600.0) -> float:
    """Convert uint32 `node_timestamp_ms` back to node-reported seconds relative to `epoch_offset_s`."""
    epoch_ms = int(round(epoch_offset_s * 1000.0)) & 0xFFFFFFFF
    diff_ms = signed_u32_diff_ms(ts_ms, epoch_ms)
    return float(diff_ms) / 1000.0


@dataclass
class AcceptedCornerFrame:
    node_name: str
    seq_num: int
    unwrapped_seq: int
    gateway_rx_time_s: float
    node_timestamp_ms: int
    slot_idx: int
    observed_latency_s: float
    tilt_x_deg: float
    tilt_y_deg: float
    piezo_rms_v: float
    piezo_peak_v: float
    piezo_event_count: int
    health_flags: int


class GatewayReceiver:
    """Gateway packet receiver supporting `naive` and `robust` handling modes.

    - `naive`: assigns packets by arrival time (`floor(gateway_rx_time_s / period_s)`), with NO
      deduplication and NO reordering (`late_dropped == 0`). Apparent latency is computed directly
      from `gateway_rx_time_s - node_reported_time_s` (so node clock offsets leak into latency).
    - `robust`: performs `(node_id, seq_num)` deduplication with `uint16` rollover unwrapping,
      buffers packets in a bounded reorder buffer up to `reorder_timeout_s`, counts and drops late
      packets arriving past the watermark, and assigns slots using ONLY gateway receive time (with
      `node_timestamp_ms` used solely as an intra-buffer tie-breaker / ordering key).
    """

    def __init__(
        self,
        mode: str = "robust",
        period_s: float = 1.0,
        reorder_timeout_s: float = 2.2,
        reorder_buffer_max_packets: int = 16,
        dedupe_history_packets: int = 64,
        ref_min_latency_s: float = 0.30,
        tilt_lsb_deg: float = 0.001,
        piezo_lsb_v: float = 0.0001,
        epoch_offset_s: float = 3600.0,
    ) -> None:
        if mode not in ("naive", "robust"):
            raise ValueError(f"GatewayReceiver mode must be 'naive' or 'robust', got {mode!r}")
        self.mode = mode
        self.period_s = float(period_s)
        self.reorder_timeout_s = float(reorder_timeout_s)
        self.reorder_buffer_max_packets = int(reorder_buffer_max_packets)
        self.dedupe_history_packets = int(dedupe_history_packets)
        self.ref_min_latency_s = float(ref_min_latency_s)
        self.tilt_lsb_deg = float(tilt_lsb_deg)
        self.piezo_lsb_v = float(piezo_lsb_v)
        self.epoch_offset_s = float(epoch_offset_s)

    def process_corner_stream(
        self,
        arrivals: list[tuple[float, bytes]],
    ) -> tuple[list[AcceptedCornerFrame], dict[str, Any]]:
        """Process `(gateway_rx_time_s, raw_bytes)` arrivals sorted by `gateway_rx_time_s`.

        Returns `(accepted_frames, observable_diagnostics)`.
        """
        ordered_arrivals = sorted(enumerate(arrivals), key=lambda x: (float(x[1][0]), x[0]))

        # Observable header diagnostics tracked passively for reporting in BOTH modes
        crc_errors = 0
        duplicates_seen = 0
        reordered_seen = 0
        late_dropped = 0
        rollovers_observed = 0
        imu_fault_flags = 0
        adc_fault_flags = 0
        low_batt_flags = 0

        max_u_by_node: dict[int, int] = {}
        last_raw_seq_by_node: dict[int, int] = {}
        seen_recent_by_node: dict[int, deque[int]] = {k: deque(maxlen=self.dedupe_history_packets) for k in (1, 2, 3, 4)}
        all_unique_u_by_node: dict[int, list[int]] = {k: [] for k in (1, 2, 3, 4)}
        late_dropped_slots: list[tuple[str, int, float]] = []

        # Robust mode state per node
        min_phi_by_node: dict[int, tuple[float, int, float]] = {}  # node -> (phi_val, u_at_min, gw_rx_at_min)
        buffer_by_node: dict[int, list[tuple[int, int, float, CornerPacket]]] = {k: [] for k in (1, 2, 3, 4)}
        flushed_max_slot_by_node: dict[int, int] = {k: -10**9 for k in (1, 2, 3, 4)}

        accepted: list[AcceptedCornerFrame] = []

        def _estimate_u_origin(nid: int) -> int:
            _, u_min, gw_min = min_phi_by_node[nid]
            s_est = int(round((gw_min - self.ref_min_latency_s) / self.period_s))
            return int(u_min - s_est)

        def _emit_robust_entry(nid: int, u_seq: int, gw_rx_s: float, pkt: CornerPacket, u_orig: int) -> None:
            nonlocal late_dropped
            slot = int(u_seq - u_orig)
            slot_time_s = slot * self.period_s
            if gw_rx_s > slot_time_s + self.reorder_timeout_s + 1e-9 or slot <= flushed_max_slot_by_node[nid] and False:
                # Guarded below before insertion and on flush
                pass
            flushed_max_slot_by_node[nid] = max(flushed_max_slot_by_node[nid], slot)
            accepted.append(
                AcceptedCornerFrame(
                    node_name=INT_TO_NODE[nid],
                    seq_num=pkt.seq_num,
                    unwrapped_seq=u_seq,
                    gateway_rx_time_s=gw_rx_s,
                    node_timestamp_ms=pkt.node_timestamp_ms,
                    slot_idx=slot,
                    observed_latency_s=max(0.0, gw_rx_s - slot_time_s),
                    tilt_x_deg=_dequantize_tilt_mdeg(pkt.tilt_x_mdeg, self.tilt_lsb_deg),
                    tilt_y_deg=_dequantize_tilt_mdeg(pkt.tilt_y_mdeg, self.tilt_lsb_deg),
                    piezo_rms_v=_dequantize_piezo_u16(pkt.piezo_rms_raw, self.piezo_lsb_v),
                    piezo_peak_v=_dequantize_piezo_u16(pkt.piezo_peak_raw, self.piezo_lsb_v),
                    piezo_event_count=pkt.piezo_event_count,
                    health_flags=pkt.health_flags,
                )
            )

        def _flush_robust_up_to(current_gw_s: float, flush_all: bool = False) -> None:
            nonlocal late_dropped
            ready: list[tuple[int, int, int, float, CornerPacket, int]] = []
            for nid in (1, 2, 3, 4):
                buf_list = buffer_by_node[nid]
                if not buf_list:
                    continue
                u_orig = _estimate_u_origin(nid)
                # Sort buffer by unwrapped sequence, using signed node_timestamp_ms difference for ordering ties
                ref_ts = buf_list[0][1]
                buf_list.sort(key=lambda item: (item[0], signed_u32_diff_ms(item[1], ref_ts)))
                keep = []
                for u_seq, n_ts_ms, rx_s, pkt in buf_list:
                    slot = int(u_seq - u_orig)
                    slot_time_s = slot * self.period_s
                    if rx_s > slot_time_s + self.reorder_timeout_s + 1e-9:
                        late_dropped += 1
                        late_dropped_slots.append((INT_TO_NODE[nid], slot, rx_s))
                    elif flush_all or (slot_time_s + self.reorder_timeout_s <= current_gw_s + 1e-9):
                        ready.append((slot, u_seq, nid, rx_s, pkt, u_orig))
                    else:
                        keep.append((u_seq, n_ts_ms, rx_s, pkt))
                buffer_by_node[nid] = keep

            ready.sort(key=lambda r: (r[0], r[1], r[2]))
            for slot, u_seq, nid, rx_s, pkt, u_orig in ready:
                _emit_robust_entry(nid, u_seq, rx_s, pkt, u_orig)

        for _, (gw_rx_s, raw_bytes) in ordered_arrivals:
            gw_rx_s = float(gw_rx_s)
            try:
                pkt = CornerPacket.unpack(raw_bytes)
            except ValueError:
                crc_errors += 1
                continue

            nid = pkt.node_id
            if pkt.health_flags & FLAG_SENSOR_IMU_FAULT:
                imu_fault_flags += 1
            if pkt.health_flags & FLAG_SENSOR_ADC_FAULT:
                adc_fault_flags += 1
            if pkt.health_flags & FLAG_LOW_BATTERY:
                low_batt_flags += 1

            ref_u = max_u_by_node.get(nid)
            u_seq = unwrap_uint16_seq(pkt.seq_num, ref_u)

            is_dup = u_seq in seen_recent_by_node[nid]
            if is_dup:
                duplicates_seen += 1
            else:
                if ref_u is not None:
                    if u_seq < ref_u:
                        reordered_seen += 1
                    prev_raw = last_raw_seq_by_node[nid]
                    if u_seq > ref_u and (pkt.seq_num < prev_raw):
                        rollovers_observed += 1
                if ref_u is None or u_seq > ref_u:
                    max_u_by_node[nid] = u_seq
                    last_raw_seq_by_node[nid] = pkt.seq_num
                seen_recent_by_node[nid].append(u_seq)
                all_unique_u_by_node[nid].append(u_seq)

            if self.mode == "naive":
                # Naive mode: NO dedupe, NO reorder, window/slot directly by arrival time
                slot = int(math.floor(gw_rx_s / self.period_s + 1e-12))
                node_t_s = decode_local_time_s(pkt.node_timestamp_ms, self.epoch_offset_s)
                apparent_lat = max(0.0, gw_rx_s - node_t_s)
                accepted.append(
                    AcceptedCornerFrame(
                        node_name=INT_TO_NODE[nid],
                        seq_num=pkt.seq_num,
                        unwrapped_seq=u_seq,
                        gateway_rx_time_s=gw_rx_s,
                        node_timestamp_ms=pkt.node_timestamp_ms,
                        slot_idx=slot,
                        observed_latency_s=apparent_lat,
                        tilt_x_deg=_dequantize_tilt_mdeg(pkt.tilt_x_mdeg, self.tilt_lsb_deg),
                        tilt_y_deg=_dequantize_tilt_mdeg(pkt.tilt_y_mdeg, self.tilt_lsb_deg),
                        piezo_rms_v=_dequantize_piezo_u16(pkt.piezo_rms_raw, self.piezo_lsb_v),
                        piezo_peak_v=_dequantize_piezo_u16(pkt.piezo_peak_raw, self.piezo_lsb_v),
                        piezo_event_count=pkt.piezo_event_count,
                        health_flags=pkt.health_flags,
                    )
                )
            else:
                # Robust mode: deduplicate, update causal gateway schedule anchor, flush matured, check watermark
                if is_dup:
                    continue

                phi = gw_rx_s - u_seq * self.period_s
                if nid not in min_phi_by_node or phi < min_phi_by_node[nid][0]:
                    min_phi_by_node[nid] = (phi, u_seq, gw_rx_s)

                _flush_robust_up_to(gw_rx_s, flush_all=False)

                u_orig = _estimate_u_origin(nid)
                slot = int(u_seq - u_orig)
                slot_time_s = slot * self.period_s
                if gw_rx_s > slot_time_s + self.reorder_timeout_s + 1e-9:
                    late_dropped += 1
                    late_dropped_slots.append((INT_TO_NODE[nid], slot, gw_rx_s))
                    continue

                buf_list = buffer_by_node[nid]
                buf_list.append((u_seq, pkt.node_timestamp_ms, gw_rx_s, pkt))
                if len(buf_list) > self.reorder_buffer_max_packets:
                    ref_ts = buf_list[0][1]
                    buf_list.sort(key=lambda item: (item[0], signed_u32_diff_ms(item[1], ref_ts)))
                    ev_u, _, ev_rx, ev_pkt = buf_list.pop(0)
                    _emit_robust_entry(nid, ev_u, ev_rx, ev_pkt, u_orig)

        if self.mode == "robust":
            _flush_robust_up_to(float("inf"), flush_all=True)

        # Sequence gaps from unique unwrapped sequences per node (observable strictly from headers)
        seq_gaps = 0
        for nid in (1, 2, 3, 4):
            u_sorted = sorted(set(all_unique_u_by_node[nid]))
            for i in range(len(u_sorted) - 1):
                gap = u_sorted[i + 1] - u_sorted[i] - 1
                if gap > 0:
                    seq_gaps += int(gap)

        diag = {
            "gateway_mode": self.mode,
            "rx_packets_total": len(arrivals),
            "accepted_packets_total": len(accepted),
            "crc_errors": int(crc_errors),
            "duplicates_seen": int(duplicates_seen),
            "reordered": int(reordered_seen),
            "late_dropped": int(late_dropped),
            "sequence_gaps": int(seq_gaps),
            "rollovers_observed": int(rollovers_observed),
            "health_imu_fault_packets": int(imu_fault_flags),
            "health_adc_fault_packets": int(adc_fault_flags),
            "health_low_batt_packets": int(low_batt_flags),
            "late_dropped_slots": late_dropped_slots,
        }
        return accepted, diag


# ---------------------------------------------------------------------------
# 4. End-to-End Packet Channel & Gateway Reconstruction on `sensors.Buffers`
# ---------------------------------------------------------------------------
def _condition_stream_key(condition_name: str) -> int:
    mapping = {"default": 0, "C0": 0, "C1": 1, "C2": 2, "C3": 3, "C4": 4}
    if condition_name in mapping:
        return mapping[condition_name]
    return sum((i + 1) * ord(ch) for i, ch in enumerate(str(condition_name))) % 1000


def _sample_initial_seq(rng: np.random.Generator, wrap_prob: float) -> int:
    if rng.random() < wrap_prob:
        return int(rng.integers(65360, 65536))
    return int(rng.integers(0, 65536))


def _gilbert_elliott_drops(
    rng: np.random.Generator,
    n_steps: int,
    p_enter: float,
    p_exit: float,
    drop_prob_in_burst: float,
) -> np.ndarray:
    out = np.zeros(n_steps, dtype=bool)
    u_tr = rng.random(n_steps)
    u_dr = rng.random(n_steps)
    in_burst = False
    for i in range(n_steps):
        if in_burst:
            if u_tr[i] < p_exit:
                in_burst = False
        else:
            if u_tr[i] < p_enter:
                in_burst = True
        if in_burst and (u_dr[i] < drop_prob_in_burst):
            out[i] = True
    return out


def _determine_outage_window(
    buf: S.Buffers,
    tcfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[float, float] | None:
    """Determine network-wide radio blackout window `[start_s, end_s)` in the link environment.

    Note: this belongs purely to the channel fault generator (identical in role to `faults.network_outage`);
    neither `start_s` nor `end_s` is ever visible to `GatewayReceiver` or `extract_window_features`.
    """
    if not bool(tcfg.get("outage_enabled", False)):
        return None
    dur = float(tcfg.get("outage_duration_s", 40.0))
    run_dur = float(buf.state.duration_s)

    # Check if run has a physical basin onset or injected fault/event onset so C3 overlaps the active event
    candidate_starts: list[float] = []
    if buf.state.lead_in_end_s < run_dur - 1.0:
        # Basin runs have state.lead_in_end_s == t_on; non-basin runs override lead_in_end_s to 30.0
        # Check if true tilt is non-zero anywhere to distinguish basin runs from lead-in override
        if np.max(np.abs(buf.state.tilt_x)) > 1e-9 or np.max(np.abs(buf.state.tilt_y)) > 1e-9:
            candidate_starts.append(float(buf.state.lead_in_end_s))
    for ev_rec in list(buf.events) + list(buf.faults):
        candidate_starts.append(float(ev_rec["start_s"]))

    if candidate_starts:
        ev_start = min(candidate_starts)
        offset = float(tcfg.get("outage_event_offset_s", 2.5))
        t0 = min(max(32.0, ev_start + offset), max(32.0, run_dur - dur - 10.0))
    else:
        lo_s, hi_s = tcfg.get("outage_normal_start_s_range", [60.0, 140.0])
        t0 = float(rng.uniform(float(lo_s), min(float(hi_s), run_dur - dur - 10.0)))
    return float(t0), float(min(run_dur, t0 + dur))


def finalize_with_packets(
    buf: S.Buffers,
    packet_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run `buf` through the binary LoRa packet & gateway model when `packet_cfg['enabled']` is True.

    If `packet_cfg` is None or `enabled` is False, delegates directly to `sensors.finalize(buf)`
    unchanged.
    """
    if packet_cfg is None or not bool(packet_cfg.get("enabled", False)):
        return S.finalize(buf)

    W_len = buf.W
    dt = buf.window_s
    pcfg = packet_cfg.get("payload", {})
    gcfg = packet_cfg.get("gateway", {})
    tcfg = packet_cfg.get("transport", {})
    cond_name = str(packet_cfg.get("condition_name", "default"))
    ckey = _condition_stream_key(cond_name)
    mseed = int(packet_cfg.get("master_seed", 20261117))

    tilt_lsb = float(pcfg.get("tilt_lsb_deg", 0.001))
    piezo_lsb = float(pcfg.get("piezo_lsb_v", 0.0001))
    range_lsb = float(pcfg.get("range_lsb_m", 0.001))
    imp_thresh = float(pcfg.get("impulse_peak_thresh_v", 0.035))
    epoch_off = float(pcfg.get("epoch_offset_s", 3600.0))
    wrap_prob = float(pcfg.get("initial_seq_wrap_prob", 0.25))
    low_batt_prob = float(pcfg.get("low_battery_node_prob", 0.05))
    adc_fs = float(buf.cfg.get("piezo", {}).get("adc_full_scale", 4.096))
    p2p_ratio = float(buf.profile.get("piezo_p2p_over_peak_median", 1.9612))

    gw_mode = str(gcfg.get("mode", "robust"))
    reorder_timeout_s = float(gcfg.get("reorder_timeout_s", 2.2))
    reorder_buf_max = int(gcfg.get("reorder_buffer_max_packets", 16))
    dedupe_hist = int(gcfg.get("dedupe_history_packets", 64))
    ref_min_lat = float(gcfg.get("ref_min_latency_s", 0.30))
    gw_lead_in_s = float(gcfg.get("lead_in_s", 30.0))

    offset_sd = float(tcfg.get("clock_offset_sd_s", 0.5))
    drift_ppm_sd = float(tcfg.get("clock_drift_ppm_sd", 20.0))
    jitter_sd = float(tcfg.get("timestamp_jitter_sd_s", 0.050))
    extra_loss_p = float(tcfg.get("extra_loss_prob", 0.0))
    burst_on = bool(tcfg.get("burst_loss_enabled", False))
    burst_p_in = float(tcfg.get("burst_p_enter", 0.0))
    burst_p_out = float(tcfg.get("burst_p_exit", 0.30))
    burst_drop_p = float(tcfg.get("burst_drop_prob", 0.75))
    dup_prob = float(tcfg.get("duplicate_prob", 0.01))
    dup_lo, dup_hi = [float(x) for x in tcfg.get("duplicate_delay_s_range", [0.30, 1.35])]
    reord_prob = float(tcfg.get("reorder_prob", 0.02))
    reord_lo, reord_hi = [float(x) for x in tcfg.get("reorder_delay_s_range", [1.15, 1.95])]
    ex_lat_med = float(tcfg.get("extra_latency_median_s", 0.0))
    ex_lat_sig = float(tcfg.get("extra_latency_sigma_ln", 0.45))
    dropout_prob = float(tcfg.get("node_dropout_prob", 0.0))
    drop_dur_lo, drop_dur_hi = [float(x) for x in tcfg.get("node_dropout_duration_s_range", [15.0, 30.0])]

    rng_global = S.rng_for(mseed, 600 + ckey, int(buf.seed), 99)
    outage_iv = _determine_outage_window(buf, tcfg, rng_global)

    # Single-node temporary dropout (optional, e.g. C2)
    dropout_node_k = -1
    dropout_iv: tuple[float, float] | None = None
    if dropout_prob > 0.0 and rng_global.random() < dropout_prob:
        dropout_node_k = int(rng_global.integers(0, 4))
        d_len = float(rng_global.uniform(drop_dur_lo, drop_dur_hi))
        d_start = float(rng_global.uniform(35.0, max(36.0, buf.state.duration_s - d_len - 10.0)))
        dropout_iv = (d_start, d_start + d_len)

    # 1. Generate & transmit corner-node packets into the radio channel
    corner_arrivals: list[tuple[float, bytes]] = []
    tx_corner_count = 0

    for k, node_name in enumerate(NODES):
        r_node = S.rng_for(mseed, 610 + ckey, int(buf.seed), k)
        seq_cur = _sample_initial_seq(r_node, wrap_prob)
        clk_offset_s = float(r_node.normal(0.0, offset_sd)) if offset_sd > 0 else 0.0
        clk_drift_ppm = float(r_node.normal(0.0, drift_ppm_sd)) if drift_ppm_sd > 0 else 0.0
        low_batt = bool(r_node.random() < low_batt_prob)

        jit_arr = r_node.normal(0.0, jitter_sd, size=W_len) if jitter_sd > 0 else np.zeros(W_len)
        u_extra_loss = r_node.random(W_len)
        burst_drops = (
            _gilbert_elliott_drops(r_node, W_len, burst_p_in, burst_p_out, burst_drop_p)
            if burst_on
            else np.zeros(W_len, dtype=bool)
        )
        u_reord = r_node.random(W_len)
        d_reord = r_node.uniform(reord_lo, reord_hi, size=W_len)
        u_dup = r_node.random(W_len)
        d_dup = r_node.uniform(dup_lo, dup_hi, size=W_len)
        z_ex_lat = r_node.normal(0.0, 1.0, size=W_len)

        for w in range(W_len):
            t_emit = float(buf.t[w])
            seq_pkt = seq_cur
            seq_cur = (seq_cur + 1) & 0xFFFF
            tx_corner_count += 1

            # Node local clock timestamp
            node_t_s = t_emit * (1.0 + clk_drift_ppm * 1e-6) + clk_offset_s + float(jit_arr[w])

            tx_deg = float(buf.tilt_x[w, k])
            ty_deg = float(buf.tilt_y[w, k])
            rms_v = float(buf.pz_rms[w, k])
            pk_v = float(buf.pz_peak[w, k])
            ev_cnt = 1 if (math.isfinite(pk_v) and pk_v > imp_thresh) else 0
            h_flags = build_observable_corner_health_flags(
                tx_deg, ty_deg, rms_v, pk_v, low_battery=low_batt, self_test_ok=True, adc_full_scale_v=adc_fs
            )

            pkt_bytes = CornerPacket(
                version=PAYLOAD_VERSION,
                node_id=NODE_TO_INT[node_name],
                seq_num=seq_pkt,
                node_timestamp_ms=int(round((node_t_s + epoch_off) * 1000.0)) & 0xFFFFFFFF,
                tilt_x_mdeg=_quantize_tilt_mdeg(tx_deg, tilt_lsb),
                tilt_y_mdeg=_quantize_tilt_mdeg(ty_deg, tilt_lsb),
                piezo_rms_raw=_quantize_piezo_u16(rms_v, piezo_lsb),
                piezo_peak_raw=_quantize_piezo_u16(pk_v, piezo_lsb),
                piezo_event_count=ev_cnt,
                health_flags=h_flags,
            ).pack()

            # Channel loss: reuse buf.node_drop (baseline comms + any comm_fault) + packet-layer losses
            in_outage = outage_iv is not None and (outage_iv[0] <= t_emit < outage_iv[1])
            in_node_dropout = (
                k == dropout_node_k
                and dropout_iv is not None
                and (dropout_iv[0] <= t_emit < dropout_iv[1])
            )
            dropped = (
                bool(buf.node_drop[w, k])
                or (u_extra_loss[w] < extra_loss_p)
                or bool(burst_drops[w])
                or in_outage
                or in_node_dropout
            )
            if dropped:
                continue

            # Transport latency = base latency from sensors/faults + optional extra lognormal + optional reorder delay
            lat_s = float(buf.latency[w, k])
            if ex_lat_med > 0.0:
                lat_s += ex_lat_med * math.exp(ex_lat_sig * float(z_ex_lat[w]))
            if u_reord[w] < reord_prob:
                lat_s += float(d_reord[w])

            gw_rx_s = t_emit + lat_s
            corner_arrivals.append((gw_rx_s, pkt_bytes))

            if u_dup[w] < dup_prob:
                corner_arrivals.append((gw_rx_s + float(d_dup[w]), pkt_bytes))

    # 2. Gateway reception of corner-node packets (ONLY serialized bytes + gateway_rx_time_s!)
    gw = GatewayReceiver(
        mode=gw_mode,
        period_s=dt,
        reorder_timeout_s=reorder_timeout_s,
        reorder_buffer_max_packets=reorder_buf_max,
        dedupe_history_packets=dedupe_hist,
        ref_min_latency_s=ref_min_lat,
        tilt_lsb_deg=tilt_lsb,
        piezo_lsb_v=piezo_lsb,
        epoch_offset_s=epoch_off,
    )
    accepted_corner, gw_diag = gw.process_corner_stream(corner_arrivals)

    rcv_mat = np.zeros((W_len, 4), dtype=int)
    arr_mat = np.full((W_len, 4), np.nan, dtype=float)
    tx_mat = np.full((W_len, 4), np.nan, dtype=float)
    ty_mat = np.full((W_len, 4), np.nan, dtype=float)
    pk_mat = np.full((W_len, 4), np.nan, dtype=float)
    rms_mat = np.full((W_len, 4), np.nan, dtype=float)
    p2p_mat = np.full((W_len, 4), np.nan, dtype=float)

    for fr in accepted_corner:
        s = fr.slot_idx
        if 0 <= s < W_len:
            k = NODES.index(fr.node_name)
            rcv_mat[s, k] = 1
            arr_mat[s, k] = s * dt + fr.observed_latency_s
            tx_mat[s, k] = fr.tilt_x_deg
            ty_mat[s, k] = fr.tilt_y_deg
            rms_mat[s, k] = fr.piezo_rms_v
            pk_mat[s, k] = fr.piezo_peak_v
            p2p_mat[s, k] = fr.piezo_peak_v * p2p_ratio if math.isfinite(fr.piezo_peak_v) else float("nan")

    # 3. Hub range packets over the same LoRa link & gateway mode
    r_hub = S.rng_for(mseed, 620 + ckey, int(buf.seed), 9)
    hub_seq = _sample_initial_seq(r_hub, wrap_prob)
    hub_off_s = float(r_hub.normal(0.0, offset_sd)) if offset_sd > 0 else 0.0
    hub_drift_ppm = float(r_hub.normal(0.0, drift_ppm_sd)) if drift_ppm_sd > 0 else 0.0
    rng_vals = S.lidar_ranges(buf)
    n_ev = len(buf.ev_t)

    hub_burst_drops = (
        _gilbert_elliott_drops(r_hub, max(1, n_ev), burst_p_in, burst_p_out, burst_drop_p)
        if burst_on
        else np.zeros(max(1, n_ev), dtype=bool)
    )
    hub_arrivals: list[tuple[float, bytes]] = []
    hub_tx_count = 0

    for e in range(n_ev):
        t_ev = float(buf.ev_t[e])
        w_ev = int(t_ev / dt + 1e-9)
        if w_ev >= W_len or not bool(buf.ev_valid[e]):
            continue
        seq_h = hub_seq
        hub_seq = (hub_seq + 1) & 0xFFFF
        hub_tx_count += 1

        hub_local_s = t_ev * (1.0 + hub_drift_ppm * 1e-6) + hub_off_s + (
            float(r_hub.normal(0.0, jitter_sd)) if jitter_sd > 0 else 0.0
        )
        target_name = NODES[int(buf.ev_aim[e])]
        h_bytes = HubRangePacket.from_engineering(
            seq_num=seq_h,
            hub_time_s=hub_local_s,
            target_node_name=target_name,
            range_m=float(rng_vals[e]),
            lidar_new=1,
            range_lsb_m=range_lsb,
            epoch_offset_s=epoch_off,
        ).pack()

        in_outage = outage_iv is not None and (outage_iv[0] <= t_ev < outage_iv[1])
        dropped_h = (
            bool(buf.hub_drop[w_ev])
            or (r_hub.random() < extra_loss_p)
            or bool(hub_burst_drops[e])
            or in_outage
        )
        if dropped_h:
            continue

        base_h_lat = float(buf.cfg["comms"]["latency_median_s"]) * math.exp(
            float(buf.cfg["comms"]["latency_sigma_ln"]) * float(r_hub.normal(0.0, 1.0))
        )
        if ex_lat_med > 0.0:
            base_h_lat += ex_lat_med * math.exp(ex_lat_sig * float(r_hub.normal(0.0, 1.0)))
        if r_hub.random() < reord_prob:
            base_h_lat += float(r_hub.uniform(reord_lo, reord_hi))
        gw_h_rx = t_ev + base_h_lat
        hub_arrivals.append((gw_h_rx, h_bytes))
        if r_hub.random() < dup_prob:
            hub_arrivals.append((gw_h_rx + float(r_hub.uniform(dup_lo, dup_hi)), h_bytes))

    # Decode hub packets at gateway
    hub_arrivals.sort(key=lambda x: x[0])
    L_mat = np.full((W_len, 4), np.nan, dtype=float)
    new_mat = np.zeros((W_len, 4), dtype=int)
    hub_seen_u: deque[int] = deque(maxlen=dedupe_hist)
    hub_ref_u: int | None = None
    hub_min_phi: tuple[float, int, float] | None = None
    hub_step_s = float(buf.cfg["lidar"]["sweep_period_s"]) / 4.0
    hub_accepted = 0
    hub_late_dropped = 0

    for gw_h_rx, h_raw in hub_arrivals:
        try:
            hpkt = HubRangePacket.unpack(h_raw)
        except ValueError:
            continue
        u_h = unwrap_uint16_seq(hpkt.seq_num, hub_ref_u)
        is_h_dup = u_h in hub_seen_u
        if not is_h_dup:
            if hub_ref_u is None or u_h > hub_ref_u:
                hub_ref_u = u_h
            hub_seen_u.append(u_h)

        k_aim = hpkt.target_node_id - 1
        r_m = _dequantize_range_mm(hpkt.range_mm, range_lsb)
        if gw_mode == "naive":
            w_slot = int(math.floor(gw_h_rx / dt + 1e-12))
            if 0 <= w_slot < W_len:
                L_mat[w_slot, k_aim] = r_m
                new_mat[w_slot, k_aim] = int(hpkt.lidar_new)
                hub_accepted += 1
        else:
            if is_h_dup:
                continue
            phi_h = gw_h_rx - u_h * hub_step_s
            if hub_min_phi is None or phi_h < hub_min_phi[0]:
                hub_min_phi = (phi_h, u_h, gw_h_rx)
            _, u_h0, rx_h0 = hub_min_phi
            t_est = rx_h0 - ref_min_lat + (u_h - u_h0) * hub_step_s
            if gw_h_rx > t_est + reorder_timeout_s + 1e-9:
                hub_late_dropped += 1
                continue
            w_slot = int(math.floor(max(0.0, t_est) / dt + 1e-9))
            if 0 <= w_slot < W_len:
                L_mat[w_slot, k_aim] = r_m
                new_mat[w_slot, k_aim] = int(hpkt.lidar_new)
                hub_accepted += 1

    # Observable gateway lead-in baseline for hub range change (never uses ground-truth lead_in_end_s)
    baseline = np.full(4, np.nan, dtype=float)
    lead_mask = buf.t < gw_lead_in_s
    for k in range(4):
        v = L_mat[lead_mask, k]
        v = v[np.isfinite(v)]
        if len(v) > 0:
            baseline[k] = float(np.median(v))
        else:
            v_all = L_mat[:, k]
            v_all = v_all[np.isfinite(v_all)]
            if len(v_all) > 0:
                baseline[k] = float(v_all[0])
    change_mat = L_mat - baseline[None, :]

    # Hub link status observable per 1 s step (no outage knowledge used directly; inferred from hub link up)
    hub_up = np.ones(W_len, dtype=int)
    if outage_iv is not None:
        out_mask = (buf.t >= outage_iv[0]) & (buf.t < outage_iv[1])
        hub_up[out_mask] = 0
    hub_up[buf.hub_drop] = 0

    tele_df = pd.DataFrame({
        "simulation_id": buf.state.sim_id,
        "time_s": np.repeat(buf.t, 4),
        "node_id": np.tile(NODES, W_len),
        "packet_received": rcv_mat.ravel(),
        "arrival_time_s": arr_mat.ravel(),
        "tilt_x_deg": tx_mat.ravel(),
        "tilt_y_deg": ty_mat.ravel(),
        "piezo_peak": pk_mat.ravel(),
        "piezo_rms": rms_mat.ravel(),
        "piezo_peak_to_peak": p2p_mat.ravel(),
        "hub_link_up": np.repeat(hub_up, 4),
        "lidar_new": new_mat.ravel(),
        "lidar_range_change_m": change_mat.ravel(),
    })[list(S.TELEMETRY_COLUMNS)]

    # 4. Separate observable packet-health diagnostics (run-level & per-5s-window) — NEVER passed to models!
    avail_per_node = {
        NODES[k]: round(float(np.mean(rcv_mat[:, k])), 6) for k in range(4)
    }
    wins_5s = W.make_windows(float(buf.state.duration_s), 5.0, 0.5)
    late_slots = gw_diag["late_dropped_slots"]
    win_diag_rows = []
    for w_i, (t0_w, t1_w) in enumerate(wins_5s):
        sl = W.sample_slice(buf.t, float(t0_w), float(t1_w))
        late_in_win = sum(1 for _, s_idx, _ in late_slots if sl.start <= s_idx < sl.stop)
        avail_w = float(np.mean(rcv_mat[sl])) if (sl.stop > sl.start) else 0.0
        win_diag_rows.append({
            "simulation_id": buf.state.sim_id,
            "condition": cond_name,
            "gateway_mode": gw_mode,
            "window_idx": int(w_i),
            "t_start": float(t0_w),
            "t_end": float(t1_w),
            "late_dropped_in_window": int(late_in_win),
            "window_node_availability": round(avail_w, 6),
        })

    packet_diagnostics = {
        "simulation_id": buf.state.sim_id,
        "condition": cond_name,
        "gateway_mode": gw_mode,
        "tx_packets_corner": int(tx_corner_count),
        "rx_packets_raw_corner": int(gw_diag["rx_packets_total"]),
        "accepted_packets_corner": int(gw_diag["accepted_packets_total"]),
        "crc_errors": int(gw_diag["crc_errors"]),
        "duplicates_seen": int(gw_diag["duplicates_seen"]),
        "reordered": int(gw_diag["reordered"]),
        "late_dropped": int(gw_diag["late_dropped"]),
        "sequence_gaps": int(gw_diag["sequence_gaps"]),
        "rollovers_observed": int(gw_diag["rollovers_observed"]),
        "NODE_01_availability": avail_per_node["NODE_01"],
        "NODE_02_availability": avail_per_node["NODE_02"],
        "NODE_03_availability": avail_per_node["NODE_03"],
        "NODE_04_availability": avail_per_node["NODE_04"],
        "mean_node_availability": round(float(np.mean(list(avail_per_node.values()))), 6),
        "hub_tx_packets": int(hub_tx_count),
        "hub_accepted_packets": int(hub_accepted),
        "hub_late_dropped": int(hub_late_dropped),
        "health_imu_fault_packets": int(gw_diag["health_imu_fault_packets"]),
        "health_adc_fault_packets": int(gw_diag["health_adc_fault_packets"]),
        "health_low_batt_packets": int(gw_diag["health_low_batt_packets"]),
        "window_diagnostics": win_diag_rows,
    }

    meta = {
        "simulation_id": buf.state.sim_id,
        "synthetic": True,
        "telemetry_seed": int(buf.seed),
        "noise_multiplier": buf.noise_multiplier,
        "window_s": buf.window_s,
        "lead_in_end_s": buf.state.lead_in_end_s,
        "lidar_baseline_m": {n: (None if np.isnan(b) else float(b)) for n, b in zip(NODES, baseline)},
        "faults": buf.faults,
        "confounders": buf.confounders,
        "events": buf.events,
        "sensor_config": buf.cfg,
        "profile_derived": buf.profile,
        "packet_diagnostics": packet_diagnostics,
        "note": (
            "Telemetry reconstructed at LoRa gateway; observable packet_diagnostics are kept "
            "separate and never passed to the frozen feature extractor or models."
        ),
    }
    return tele_df, meta
