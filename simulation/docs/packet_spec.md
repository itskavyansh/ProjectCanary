# LoRa Binary Packet Specification & Link-Budget Reference (`docs/packet_spec.md`)

> [!CAUTION]
> **SYNTHETIC / SIMULATION — SOFTWARE LINK & PAYLOAD SPECIFICATION ONLY.**
> Every field width, scaling constant, duty-cycle threshold, and collision ceiling in this document is marked **`PLACEHOLDER`**. No physical LoRa radio hardware, antenna, path loss, multipath fading, or regional spectrum regulation has been measured or asserted. Neither `ProjectCanary`'s Supabase ingestion schema (`supabase/functions/sensor-data`) nor the frozen simulation state schema (`schema_v1`) is modified.

---

## 1. Comparison: Existing `ProjectCanary` Ingestion Schema vs. Proposed LoRa Binary Payload

We inspected `ProjectCanary`'s live cloud ingestion pipeline across:
- `supabase/functions/sensor-data/index.ts` (`SensorPayload` TypeScript contract and `validate()` handler),
- `supabase/functions/sensor-data/risk.ts` (`RawSensorReading` and `evaluateRisk()`),
- `API.md` (HTTPS `POST /functions/v1/sensor-data` request body reference),
- `schema.sql` (`public.sensor_readings` PostgreSQL table),
- `simulator.js` (Node.js ESP32 HTTP simulator), and
- `engine/sensor_health.py` (`evaluate_sensor_health()`).

**Neither schema was changed.** In a physical deployment, LoRa frames travel from the battery-powered corner nodes (`NODE_01..NODE_04`) and scanning hub (`HUB`) to an edge gateway over sub-GHz LoRa, and the edge gateway decodes/aggregates them before forwarding JSON over HTTPS/Wi-Fi/LTE to `supabase/functions/sensor-data`. Table 1 lists every structural and semantic difference between the two schemas:

| Aspect / Field | `ProjectCanary` Cloud Ingestion (`supabase/functions/sensor-data` & `schema.sql`) | Proposed LoRa Air-Interface Binary Payload (`canary_sim/packets.py`) | Why They Differ |
|---|---|---|---|
| **Transport & Framing** | UTF-8 JSON over HTTPS `POST` (`~220–340 B` JSON body + HTTP/TLS headers + Supabase JWT `apikey`) | Fixed-width little-endian binary structs (**`20 B`** corner node packet, **`15 B`** hub range packet) | Sending 250+ bytes of ASCII JSON + JWT headers over LoRa SF7–SF12 would take `0.35–9.8 s` of airtime per reading. |
| **Protocol Version** | None (implicit Phase-1 JSON contract) | `version`: `uint8` (`1 B`, `PLACEHOLDER`, value `1`) | Allows evolving binary frame layouts without silent struct mis-parsing at the gateway. |
| **Sequence Number** | None (`id bigint` is assigned only *after* PostgreSQL insert) | `seq_num`: `uint16` (`2 B`, `PLACEHOLDER`, `0..65535` with modulo-65536 rollover) | Essential at the radio gateway to detect duplicate deliveries, out-of-order arrivals, sequence gaps, and counter rollover. |
| **Node Identifier** | `node_id`: required non-empty JSON `string` (e.g., `"NODE_01"`, `7+ B` ASCII) | `node_id` / `hub_id`: `uint8` (`1 B`, `PLACEHOLDER`: `1..4` = `NODE_01..NODE_04`, `0` = `HUB`) | Saves 8–10 bytes per frame; gateway maps `1..4` back to `"NODE_01".."NODE_04"`. |
| **Timestamps & Clock Authority** | `timestamp`: optional ISO-8601 UTC string (`~20–24 B`); server defaults to `now()` and stores `created_at timestamptz` | `node_timestamp_ms`: `uint32` (`4 B`, `PLACEHOLDER`, local ms counter mod $2^{32}$); gateway stamps `gateway_rx_time_s` | Battery MCU crystals have offset, ppm drift, and jitter without GPS/NTP; **gateway receive time is the sole common clock**, with node timestamps used at most for intra-buffer ordering. |
| **Tilt Channels (`tilt_x`, `tilt_y`)** | Required JSON `number` (`float8` in PostgreSQL, degrees) | `tilt_x_mdeg`, `tilt_y_mdeg`: `int16` (`2 B` each, `PLACEHOLDER`, `0.001 deg` LSB, `±32.767°`, `-32768` = `NaN` sentinel) | Fixed-point millidegrees give `0.001°` precision (`~190×` finer than MPU6050 white noise `~0.19°`) in 4 bytes total instead of 16+ bytes. |
| **Vibration vs. Piezo Summary** | `vibration`: **required** JSON `number` (in `g`); `piezo_peak`, `piezo_rms`, `piezo_peak_to_peak`: **optional** JSON `number`s (`float8`) | `piezo_rms_raw` (`uint16`, `2 B`, `PLACEHOLDER`), `piezo_peak_raw` (`uint16`, `2 B`, `PLACEHOLDER`), `piezo_event_count` (`uint8`, `1 B`, `PLACEHOLDER`); omits `vibration` (`g`) and `piezo_peak_to_peak` | Summarises ADS1115 piezo energy (`0.1 mV` LSB) plus threshold-crossing impulse count in 5 bytes; `piezo_peak_to_peak` is reconstructed at the gateway via the nominal profile ratio rather than spending 2 extra air bytes. |
| **Range / Distance Topology** | `distance` (required JSON `number`, cm), `displacement` (optional, cm), and `hc_sr04_status` (`"ok"\|"fault"`, required) **on every node row** | Corner packet carries **no** range field; separate **`15 B` Hub Range Packet** carries `target_node_id` (`1 B`), `range_mm` (`uint16`, `2 B`, `1 mm` LSB), and `lidar_new` (`1 B`) | Cloud Phase-1 contract assumed per-node HC-SR04 ultrasonic sensors (`2–400 cm`); simulation models 4 corner IMU/piezo nodes plus 1 central sweeping LiDAR hub (`0–40 m`). |
| **Sensor & Power Health Flags** | Verbose ASCII strings `mpu6050_status` (`"ok"\|"fault"`), `hc_sr04_status` (`"ok"\|"fault"`), optional `ads1115_status` (`"ok"\|"fault"`); `schema.sql` explicitly omits `battery` in Phase 1 | `health_flags`: `uint8` (`1 B`, `PLACEHOLDER`) observable bitmask (`bit0`: IMU fault, `bit1`: ADC/piezo fault, `bit2`: low-battery placeholder, `bit3`: self-test ok, `bits4..7`: reserved) | Compresses 40+ bytes of JSON status keys/strings into 1 observable byte while adding low-battery and self-test bits; **never** carries simulation ground-truth `fault_flags`. |
| **Frame Integrity Check** | Relies on HTTPS/TLS/TCP transport checksums (no payload-level CRC field) | Explicit `crc16`: `uint16` (`2 B`, `PLACEHOLDER`, CRC-16/CCITT-FALSE `poly=0x1021, init=0xFFFF`) in addition to LoRa PHY CRC | Protects against UART/SPI buffer corruption between transceiver and host MCU as well as residual undetected bit errors. |

---

## 2. Versioned Binary Payload Layout (`version = 1`)

All multi-byte integers are **little-endian**. **Every field width and scaling factor below is a `PLACEHOLDER`.**

### 2.1 Corner Node Summary Packet (`CornerPacket` — **20 Bytes Total**, struct `<BBHIhhHHBBH`)

| Byte Offset | Field Name | Type | Width (`PLACEHOLDER`) | Units / Encoding (`PLACEHOLDER`) | Observable Meaning |
|---:|---|---|---:|---|---|
| `0` | `version` | `uint8` | `1 B` (`PLACEHOLDER`) | Unsigned integer (`1`) | Payload layout version (`1`). |
| `1` | `node_id` | `uint8` | `1 B` (`PLACEHOLDER`) | Enum `1..4` (`NODE_01..NODE_04`) | Originating corner sensor node ID. |
| `2..3` | `seq_num` | `uint16` | `2 B` (`PLACEHOLDER`) | `0..65535` (mod $2^{16}$ rollover) | Monotonic per-node transmit frame counter; increments on every TX attempt prior to channel loss. |
| `4..7` | `node_timestamp_ms` | `uint32` | `4 B` (`PLACEHOLDER`) | `1 ms` LSB (mod $2^{32}$) | Node local clock timestamp (affected by per-node initial offset, ppm drift, and per-packet jitter). |
| `8..9` | `tilt_x_mdeg` | `int16` | `2 B` (`PLACEHOLDER`) | `0.001 deg` LSB (`-32768` = `NaN`) | Quantised X-axis tilt (`[-32.767°, +32.767°]` saturating; `-32768` indicates disconnected/missing IMU sample). |
| `10..11` | `tilt_y_mdeg` | `int16` | `2 B` (`PLACEHOLDER`) | `0.001 deg` LSB (`-32768` = `NaN`) | Quantised Y-axis tilt (`[-32.767°, +32.767°]` saturating; `-32768` indicates disconnected/missing IMU sample). |
| `12..13` | `piezo_rms_raw` | `uint16` | `2 B` (`PLACEHOLDER`) | `0.1 mV` (`1e-4 V`) LSB (`65535` = `NaN`) | Quantised piezo RMS (`[0.0, 6.5534 V]`; `65535` indicates disconnected/missing ADC sample). |
| `14..15` | `piezo_peak_raw` | `uint16` | `2 B` (`PLACEHOLDER`) | `0.1 mV` (`1e-4 V`) LSB (`65535` = `NaN`) | Quantised piezo peak (`[0.0, 6.5534 V]`; `65535` indicates disconnected/missing ADC sample). |
| `16` | `piezo_event_count` | `uint8` | `1 B` (`PLACEHOLDER`) | Count `0..255` | Observable count of piezo threshold crossings (`piezo_peak > 0.035 V` `PLACEHOLDER`) in the summary interval. |
| `17` | `health_flags` | `uint8` | `1 B` (`PLACEHOLDER`) | Bitmask (`0x00..0x0F`) | **Observable only:** `bit0` (`0x01`) IMU status fault (`NaN` or `|tilt| > 85°`), `bit1` (`0x02`) ADS1115 status fault (`NaN`, `<0 V`, or `>4.096 V`), `bit2` (`0x04`) low-battery placeholder, `bit3` (`0x08`) self-test pass (`1`=ok). |
| `18..19` | `crc16` | `uint16` | `2 B` (`PLACEHOLDER`) | CRC-16/CCITT-FALSE | Computed over bytes `0..17` (`poly = 0x1021`, `init = 0xFFFF`, `xorout = 0x0000`). |
| **Total** | | | **20 B** | | **20 bytes per corner node packet** |

### 2.2 Central Hub LiDAR Range Packet (`HubRangePacket` — **15 Bytes Total**, struct `<BBHIBHBBH`)

| Byte Offset | Field Name | Type | Width (`PLACEHOLDER`) | Units / Encoding (`PLACEHOLDER`) | Observable Meaning |
|---:|---|---|---:|---|---|
| `0` | `version` | `uint8` | `1 B` (`PLACEHOLDER`) | Unsigned integer (`1`) | Payload layout version (`1`). |
| `1` | `hub_id` | `uint8` | `1 B` (`PLACEHOLDER`) | Enum `0` (`HUB`) | Central LiDAR hub identifier. |
| `2..3` | `seq_num` | `uint16` | `2 B` (`PLACEHOLDER`) | `0..65535` (mod $2^{16}$ rollover) | Monotonic hub transmit frame counter. |
| `4..7` | `hub_timestamp_ms` | `uint32` | `4 B` (`PLACEHOLDER`) | `1 ms` LSB (mod $2^{32}$) | Hub local clock timestamp. |
| `8` | `target_node_id` | `uint8` | `1 B` (`PLACEHOLDER`) | Enum `1..4` (`NODE_01..NODE_04`) | Corner target aimed at by the hub sweep schedule. |
| `9..10` | `range_mm` | `uint16` | `2 B` (`PLACEHOLDER`) | `1 mm` (`0.001 m`) LSB (`65535` = `NaN`) | Measured 3-D range (`0..65.534 m`; `65535` = out-of-range / no optical return). |
| `11` | `lidar_new` | `uint8` | `1 B` (`PLACEHOLDER`) | `0` or `1` | `1` when a dwell measurement completed in this step, `0` otherwise. |
| `12` | `health_flags` | `uint8` | `1 B` (`PLACEHOLDER`) | Bitmask (`0x00..0x0F`) | **Observable only:** `bit0` range no-return fault, `bit1` sweep status placeholder, `bit2` low-battery placeholder, `bit3` self-test pass (`1`=ok). |
| `13..14` | `crc16` | `uint16` | `2 B` (`PLACEHOLDER`) | CRC-16/CCITT-FALSE | Computed over bytes `0..12`. |
| **Total** | | | **15 B** | | **15 bytes per hub range packet** |

---

## 3. Semtech LoRa Time-on-Air & Link-Budget Feasibility (`SF7`–`SF12`)

### 3.1 Standard Semtech Time-on-Air Formula
Following Semtech AN1200.13 / SX1276 datasheet Section 4.1.1.6, with spreading factor $\text{SF} \in \{7, \dots, 12\}$, bandwidth $\text{BW} = 125\,000\text{ Hz}$, coding rate $4/5$ ($\text{CR} = 1$), preamble $N_{\text{pre}} = 8$ symbols, explicit header ($\text{IH} = 0$), PHY CRC enabled ($\text{CRC} = 1$), and low-data-rate optimization $\text{DE} = \mathbb{I}[T_{\text{sym}} \ge 16\text{ ms}]$ ($\text{DE}=0$ for $\text{SF7..10}$, $\text{DE}=1$ for $\text{SF11..12}$):

$$T_{\text{sym}} = \frac{2^{\text{SF}}}{\text{BW}}, \qquad T_{\text{preamble}} = (N_{\text{pre}} + 4.25)\,T_{\text{sym}}$$

$$N_{\text{payload}} = 8 + \max\!\left(\left\lceil \frac{8\,\text{PL} - 4\,\text{SF} + 28 + 16\,\text{CRC} - 20\,\text{IH}}{4\,(\text{SF} - 2\,\text{DE})} \right\rceil (\text{CR} + 4),\; 0\right)$$

$$\text{ToA}(\text{PL}) = (N_{\text{pre}} + 4.25 + N_{\text{payload}})\,T_{\text{sym}}$$

**Hand-Computed Verification Examples (20-byte `CornerPacket`):**
1. **$\text{SF7}, \text{BW}=125\text{ kHz}, \text{CR}=4/5, \text{PL}=20\text{ B}, \text{DE}=0$:**
   - $T_{\text{sym}} = 128 / 125000 = 1.024\text{ ms}$, $T_{\text{preamble}} = 12.25 \times 1.024 = 12.544\text{ ms}$.
   - $\lceil (160 - 28 + 28 + 16) / (4 \times 7) \rceil = \lceil 176 / 28 \rceil = 7 \implies N_{\text{payload}} = 8 + 7 \times 5 = 43$ symbols.
   - $\text{ToA}(20\text{ B}) = (12.25 + 43) \times 1.024\text{ ms} = 55.25 \times 1.024\text{ ms} = \mathbf{56.576\text{ ms}}$ (and for 15-byte `HubRangePacket`, $\lceil 136/28 \rceil = 5 \implies 45.25 \times 1.024 = \mathbf{46.336\text{ ms}}$).
2. **$\text{SF12}, \text{BW}=125\text{ kHz}, \text{CR}=4/5, \text{PL}=20\text{ B}, \text{DE}=1$:**
   - $T_{\text{sym}} = 4096 / 125000 = 32.768\text{ ms}$, $T_{\text{preamble}} = 12.25 \times 32.768 = 401.408\text{ ms}$.
   - $\lceil (160 - 48 + 28 + 16) / (4 \times (12 - 2)) \rceil = \lceil 156 / 40 \rceil = 4 \implies N_{\text{payload}} = 8 + 4 \times 5 = 28$ symbols.
   - $\text{ToA}(20\text{ B}) = (12.25 + 28) \times 32.768\text{ ms} = 40.25 \times 32.768\text{ ms} = \mathbf{1318.912\text{ ms}}$ (and for 15-byte `HubRangePacket`, $\lceil 116/40 \rceil = 3 \implies 35.25 \times 32.768 = \mathbf{1155.072\text{ ms}}$).

### 3.2 Utilisation, Pure-ALOHA Collision Estimate & Feasibility Table (`T_pkt = 2.5 s` and `5.0 s`)
For packet period $T_{\text{pkt}} \in \{2.5\text{ s}, 5.0\text{ s}\}$ across **4 corner nodes + 1 hub**:
- Per-node utilisation (airtime duty fraction): $u_{\text{node}} = \text{ToA}_{\text{corner}} / T_{\text{pkt}}$
- Hub utilisation (at 1 range packet per $T_{\text{pkt}}$): $u_{\text{hub}} = \text{ToA}_{\text{hub}} / T_{\text{pkt}}$
- Aggregate 5-transceiver channel load: $G = (4\,\text{ToA}_{\text{corner}} + \text{ToA}_{\text{hub}}) / T_{\text{pkt}}$
- Pure-ALOHA unslotted collision probability: $P_{\text{coll}} = 1 - \exp(-2 G)$
- Config-driven `PLACEHOLDER` thresholds (no regional regulation asserted):
  - `duty_cycle_limit_placeholder = 0.01` (`1.0%` per transceiver),
  - Channel-capacity & unslotted-ALOHA ceiling (`G <= 0.25` and $P_{\text{coll}} \le 0.35$, `PLACEHOLDER`).

| SF | `DE` | Corner ToA (`20 B`) | Hub ToA (`15 B`) | Period $T_{\text{pkt}}$ | 1-Node Utilisation $u_{\text{node}}$ | 4 Nodes + Hub Load $G$ | Pure-ALOHA $P_{\text{coll}}$ | Passes 1% Duty Cap (`PLACEHOLDER`)? | Channel / ALOHA Feasible ($G \le 0.25$)? | Overall Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **SF7** | 0 | `56.576 ms` | `46.336 ms` | `2.5 s` | `2.263%` | `10.906%` | `19.596%` | No (`>1%`; needs $T_{\text{pkt}} \ge 5.66\text{ s}$) | **Yes** | **Channel-feasible** (TDMA recommended; exceeds strict 1% placeholder cap) |
| **SF7** | 0 | `56.576 ms` | `46.336 ms` | `5.0 s` | `1.132%` | `5.453%` | `10.332%` | No (`1.13% > 1%` marginally) | **Yes** | **Channel-feasible** (`10.3%` ALOHA collision; nearly meets 1% cap) |
| **SF8** | 0 | `102.912 ms` | `92.672 ms` | `2.5 s` | `4.116%` | `20.173%` | `33.199%` | No | **Marginal / TDMA-only** | **Marginal at 2.5 s** (`33.2%` ALOHA collisions without TDMA; `4.1%` duty) |
| **SF8** | 0 | `102.912 ms` | `92.672 ms` | `5.0 s` | `2.058%` | `10.086%` | `18.268%` | No | **Yes** | **Channel-feasible at 5.0 s** (`18.3%` ALOHA collision; exceeds 1% duty cap) |
| **SF9** | 0 | `185.344 ms` | `164.864 ms` | `2.5 s` | `7.414%` | `36.250%` | `51.569%` | No | **No** (`G > 0.25`, $P_{\text{coll}} > 51\%$) | **Infeasible** |
| **SF9** | 0 | `185.344 ms` | `164.864 ms` | `5.0 s` | `3.707%` | `18.125%` | `30.407%` | No | **Marginal / TDMA-only** | **Infeasible under unslotted ALOHA / 1% cap** (`30.4%` collision) |
| **SF10** | 0 | `370.688 ms` | `329.728 ms` | `2.5 s` | `14.828%` | `72.499%` | `76.543%` | No | **No** (`72.5%` channel load) | **Infeasible** (severe ALOHA collapse) |
| **SF10** | 0 | `370.688 ms` | `329.728 ms` | `5.0 s` | `7.414%` | `36.250%` | `51.569%` | No | **No** (`>51%` collision) | **Infeasible** |
| **SF11** | 1 | `741.376 ms` | `659.456 ms` | `2.5 s` | `29.655%` | **`144.998%`** | `94.498%` | No | **Strictly Impossible ($G > 1$)** | **Strictly Infeasible** (5-node airtime `3.62 s` exceeds `2.5 s` period!) |
| **SF11** | 1 | `741.376 ms` | `659.456 ms` | `5.0 s` | `14.828%` | `72.499%` | `76.543%` | No | **No** (`72.5%` channel load) | **Infeasible** |
| **SF12** | 1 | `1318.912 ms` | `1155.072 ms` | `2.5 s` | `52.756%` | **`257.229%`** | `99.417%` | No | **Strictly Impossible ($G > 1$)** | **Strictly Infeasible** (5-node airtime `6.43 s` is `2.57×` the `2.5 s` period!) |
| **SF12** | 1 | `1318.912 ms` | `1155.072 ms` | `5.0 s` | `26.378%` | **`128.614%`** | `92.364%` | No | **Strictly Impossible ($G > 1$)** | **Strictly Infeasible** (5-node airtime `6.43 s` exceeds `5.0 s` period even with TDMA!) |
