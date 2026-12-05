# LoRa Packet Layer & Gateway Windowing Evaluation Report (`docs/report_packets.md`)

> [!CAUTION]
> **SYNTHETIC / SIMULATION — SOFTWARE LINK & TRANSPORT MODEL ONLY (NOT VALIDATED ON HARDWARE OR FIELD RF).**
> Every experiment in this report runs on synthetic subsidence/fault trajectories with time compression ($360\times$ for `gradual` and `normal` where $240\text{ s} = 24\text{ h}$; $1\times$ real-time for `rapid`) and a **software-only packet transport model** (`canary_sim/packets.py`).
> - **Not an RF propagation model:** No path loss, underground/surface shadowing, multipath fading, antenna pattern, receiver sensitivity, SINR capture effect, or hardware LoRa transceiver measurement is modelled.
> - **All widths and thresholds are `PLACEHOLDER`s:** Every binary field width (`20 B` corner packet, `15 B` hub packet), quantisation step, duty-cycle limit (`1%` `PLACEHOLDER`), collision ceiling, reorder timeout (`2.2 s`), and C1–C4 channel parameter is an uncalibrated placeholder; **no regional spectrum regulation is asserted**.
> - **100% Frozen Baseline & Zero Retraining:** `schema_v1`, `window_labels.csv`, `manifest.csv`, `features.py` ($81$ model features), `models.py`, `alarm.py`, `trained_models_v3.pkl`, `operating_points_v3.pkl`, and all earlier `outputs/` directories were kept strictly frozen (verified via SHA-256 checksums before and after evaluation, with `enabled: false` by default in `configs/packets_default.yaml`).

---

## 1. Payload Schema Comparison, Placeholder Inventory & Semtech LoRa Link Budget

### 1.1 Differences Between `ProjectCanary` Ingestion (`supabase/functions/sensor-data`) and Binary LoRa Frame
Full field-by-field details are documented in [packet_spec.md](packet_spec.md) (neither schema was modified):
1. **Wire format & size:** `supabase/functions/sensor-data/index.ts` ingests verbose UTF-8 JSON over HTTPS `POST` (`~220–340 B` body + HTTP/TLS headers + JWT `apikey`); `canary_sim/packets.py` packs little-endian fixed binary frames of **`20 bytes` per corner node** (`<BBHIhhHHBBH`) and **`15 bytes` per central LiDAR hub** (`<BBHIBHBBH`).
2. **Framing & integrity:** Adds `version` (`uint8`, `1 B`), monotonic `seq_num` (`uint16`, `2 B` with rollover at $65536$), and explicit payload `crc16` (`uint16`, `2 B`, CRC-16/CCITT-FALSE), none of which exist in the JSON edge function.
3. **Clock model:** Replaces optional ISO-8601 strings (`timestamp`) with local `uint32` milliseconds (`node_timestamp_ms`, `4 B`), treating **gateway receive time as the sole common clock**.
4. **Sensor channels & topology:** Quantises `tilt_x`, `tilt_y` as `int16` (`0.001 deg` LSB, `-32768` = `NaN` sentinel), encodes `piezo_rms`, `piezo_peak` (`uint16`, `0.1 mV` LSB) and `piezo_event_count` (`uint8`, omitting `vibration` in `g` and `piezo_peak_to_peak` over the air), moves range readings off the corner nodes into the separate `15 B` `HubRangePacket` (`range_mm` `uint16`, `1 mm` LSB), and compresses string status fields (`mpu6050_status`, `hc_sr04_status`, `ads1115_status`) into a 1-byte **observable-only** `health_flags` bitmask (IMU status, ADC status, low-battery placeholder, self-test ok).

### 1.2 Complete Assumptions & `PLACEHOLDER` Table (`configs/packets_default.yaml`)

| Category | Parameter | Value | Status / Plain Meaning |
|---|---|---|---|
| **Master Switch** | `enabled` | `false` | **OFF by default**; when `false`, `packets.py` is bypassed and C0 reproduces frozen hashes/metrics identically. |
| **Binary Widths** | `CornerPacket` / `HubRangePacket` | `20 B` / `15 B` | **Every field width is `PLACEHOLDER`** (`1+1+2+4+2+2+2+2+1+1+2 = 20 B`; `1+1+2+4+1+2+1+1+2 = 15 B`). |
| **Quantisation** | `tilt_lsb_deg`, `piezo_lsb_v`, `range_lsb_m` | `0.001°`, `0.1 mV`, `1 mm` | **`PLACEHOLDER`** fixed-point resolutions; `piezo_peak_to_peak` reconstructed at gateway via profile median ratio (`1.0155`). |
| **LoRa Link Budget** | `BW`, `CR`, `preamble`, `IH`, `CRC` | `125 kHz`, `4/5`, `8`, `0`, `1` | Semtech SX1276 / AN1200.13 standard formula (`DE=1` auto when $T_{\text{sym}} \ge 16\text{ ms}$ at `SF11, SF12`). |
| **Feasibility Caps** | `duty_cycle_limit_placeholder`, `load_cap`, `coll_cap` | `1.0%`, `G <= 0.25`, $P_{\text{coll}} \le 0.35$ | **`PLACEHOLDER`** design ceilings; **no regional RF regulation is asserted**. |
| **Gateway Robust** | `reorder_timeout_s`, `dedupe_history`, `lead_in_s` | `2.2 s`, `64 pkts`, `30.0 s` | **`PLACEHOLDER`** causal gateway watermark, sequence history window, and observable LiDAR baseline window. |
| **Conditions** | `C1` / `C2` / `C3` / `C4` | Fixed seed `20261117` | **`PLACEHOLDER`** synthetic link stress profiles (benign, harsh+Markov burst loss, 40 s event blackout, heavy lognormal latency). |

### 1.3 Evaluated Simulation Cadence vs. Radio-Budget Timing vs. `2.2 s` Receive-Time Deadline
Three distinct timing quantities appear across the packet-layer code, link-budget table, and gateway receiver and must not be conflated:
1. **Evaluated simulation cadence (`configs/sensor_default.yaml`, `canary_sim/packets.py::finalize_with_packets`):** Corner nodes transmit one `20 B` `CornerPacket` per `1.0 s` telemetry slot (`window_s = 1.0 s`, `period_s = 1.0 s` in `GatewayReceiver`; `240` slots × `4` nodes = **`960` corner TX packets per 240 s run**). The central hub transmits one `15 B` `HubRangePacket` per valid LiDAR dwell step (`sweep_period_s / 4 = 20.0 / 4 = 5.0 s`; `48` hub TX packets per run). Sliding feature windows (`configs/dataset_default.yaml`) aggregate the reconstructed `1.0 s` telemetry grid over **`5.0 s` windows with `50%` overlap (`2.5 s` step)** (`95` windows per run).
2. **Radio-budget timing (`outputs/eval_packets/lora_link_budget.csv`, `build_lora_link_budget_table`):** Table 1.4 below evaluates hypothetical **`T_pkt = 2.5 s` and `5.0 s`** packet periods (4 corner nodes + 1 hub each transmitting 1 packet per `T_pkt`), **not** the `1.0 s` corner cadence (with `5.0 s` hub dwell) replayed in C1–C4. At the evaluated `1.0 s` corner cadence (with `5.0 s` hub dwell), even `SF7` (`56.576 ms` corner / `46.336 ms` hub) would yield `5.658%` per-node duty, `23.56%` aggregate channel load $G$, and `37.6%` pure-ALOHA collision probability — confirming that the `2.5 s` / `5.0 s` link-budget table is a separate radio-sizing calculation aligned with feature-window step/width rather than the `1.0 s` telemetry slot rate.
3. **`2.2 s` causal receive-time deadline (`gateway.reorder_timeout_s = 2.2 s`, `GatewayReceiver`):** Distinct from both the `1.0 s` evaluated slot cadence and the `2.5 s` / `5.0 s` radio-budget periods, `2.2 s` in Robust mode is a **per-node receive-time deadline relative to the gateway's causal slot-origin estimate** `slot_time_s = (u_seq - u_orig) * period_s` (`period_s = 1.0 s`), where `u_orig = u_min - round((gw_min - ref_min_latency_s) / period_s)` is anchored causally from the minimum observed `phi = gw_rx_s - u_seq * period_s` (`ref_min_latency_s = 0.30 s`). Any unique corner packet arriving with `gw_rx_s > slot_time_s + 2.2 s` (checked on arrival and re-checked on buffer flush if a faster subsequent packet pulls `min_phi` earlier) is discarded as `late_dropped` (and analogously for hub packets on `hub_step_s = 5.0 s`).

### 1.4 Semtech LoRa Time-on-Air & Feasibility Summary (`outputs/eval_packets/lora_link_budget.csv`)

| SF | `DE` | Corner ToA (`20 B`) | Hub ToA (`15 B`) | Period $T_{\text{pkt}}$ | Per-Node Duty (%) | 4 Nodes + Hub Load $G$ (%) | Pure-ALOHA $P_{\text{coll}}$ (%) | Passes `1%` Duty Cap (`PLACEHOLDER`)? | Channel / ALOHA Feasible ($G \le 25\%$, $P_{\text{coll}} \le 35\%$)? |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **SF7** | 0 | `56.576 ms` | `46.336 ms` | `2.5 s` / `5.0 s` | `2.263%` / `1.132%` | `10.906%` / `5.453%` | `19.596%` / `10.332%` | No (min period `5.658 s`) | **Yes / Yes** |
| **SF8** | 0 | `102.912 ms` | `92.672 ms` | `2.5 s` / `5.0 s` | `4.116%` / `2.058%` | `20.173%` / `10.086%` | `33.199%` / `18.268%` | No (min period `10.291 s`) | **Yes (marginal at 2.5 s) / Yes** |
| **SF9** | 0 | `185.344 ms` | `164.864 ms` | `2.5 s` / `5.0 s` | `7.414%` / `3.707%` | `36.250%` / `18.125%` | `51.567%` / `30.406%` | No (min period `18.534 s`) | **No (2.5 s) / Marginal (5.0 s)** |
| **SF10** | 0 | `370.688 ms` | `329.728 ms` | `2.5 s` / `5.0 s` | `14.828%` / `7.414%` | `72.499%` / `36.250%` | `76.543%` / `51.567%` | No | **No / No** |
| **SF11** | 1 | `741.376 ms` | `659.456 ms` | `2.5 s` / `5.0 s` | `29.655%` / `14.828%` | **`144.998%`** / `72.499%` | `94.498%` / `76.543%` | No | **Impossible ($G>1$ at 2.5 s) / No** |
| **SF12** | 1 | `1318.912 ms` | `1155.072 ms` | `2.5 s` / `5.0 s` | `52.756%` / `26.378%` | **`257.229%` / `128.614%`** | `99.417%` / `92.364%` | No | **Impossible ($G>1$ at both!)** |

- **Takeaway:** Under a strict `1%` per-node duty-cycle placeholder, **no spreading factor meets $\le 1\%$ at $2.5\text{ s}$ or $5.0\text{ s}$** (even `SF7` at `5.0 s` is `1.132%`, requiring $T_{\text{pkt}} \ge 5.66\text{ s}$). From a physical channel-load and pure-ALOHA perspective, **`SF7` (`2.5 s, 5.0 s`) and `SF8` (`5.0 s`, or `2.5 s` with TDMA)** are feasible, whereas **`SF11` at `2.5 s` (`G = 145%`) and `SF12` at both `2.5 s` (`G = 257%`) and `5.0 s` (`G = 129%`) exceed 100% of channel airtime even under ideal zero-guard TDMA**.

---

## 2. Headline Evaluation Across C0–C4 (`Naive` vs. `Robust`, Frozen `test` Split, 95% Run-Bootstrap CIs)

All numbers below come from [packet_eval_headline.md](../outputs/eval_packets/packet_eval_headline.md) (generated in the canonical `ProjectCanary-Sim` checkout) on the frozen `test` split ($120$ runs, $300$ run-bootstrap replicates, fixed seed `20261117`) at the primary **`episode_fa<=1 (k=3, m=3)`** operating point:

| Condition & Mode | Model | Alarm Macro-F1 [95% CI] | Window Macro-F1 [95% CI] | Sensor-Time FA/h (Def B, 1×) [95% CI] | Slow-Process FA/h (Def A, 360×) [95% CI] | Run Exact Detect [95% CI] (Missed) | `gradual` / `rapid` Win Recall | Mean Exact Delay (s) [95% CI] | Late-Dropped / Run | `grad<->sf` / `grad<->comm` Win Conf. |
|---|---|---|---|---|---|---|---|---|---:|---:|
| **C0** (`flag_off`) | `random_forest` | **0.6215** [0.569, 0.672] | **0.6304** [0.582, 0.676] | **9.75** [3.36, 17.64] | **0.02708** [0.0093, 0.0490] | **0.690** [0.605, 0.770] (`0.310`) | `0.1583` / `0.2836` | `22.09` [15.55, 30.30] | `0.00` | `37` / `9` |
| **C1** (`naive`) | `random_forest` | **0.5226** [0.467, 0.581] | **0.5083** [0.458, 0.559] | **21.75** [12.75, 32.25] | **0.06042** [0.0354, 0.0896] | **0.640** [0.550, 0.730] (`0.360`) | `0.1380` / `0.2485` | `17.63` [12.89, 23.84] | `0.00` | `35` / `129` |
| **C1** (`robust`) | `random_forest` | **0.6116** [0.562, 0.661] | **0.6149** [0.567, 0.661] | **6.75** [1.86, 13.50] | **0.01875** [0.0052, 0.0375] | **0.670** [0.580, 0.755] (`0.330`) | `0.1478` / `0.2759` | `18.32` [13.88, 23.48] | `6.34` | `46` / `20` |
| **C2** (`naive`) | `random_forest` | **0.1877** [0.180, 0.196] | **0.1984** [0.191, 0.209] | **18.75** [15.75, 23.25] | **0.05208** [0.0438, 0.0646] | **0.410** [0.300, 0.500] (`0.590`) | `0.0135` / `0.0069` | `7.55` [4.24, 13.38] | `0.00` | `2` / `1270` |
| **C2** (`robust`) | `random_forest` | **0.2774** [0.253, 0.304] | **0.3128** [0.289, 0.338] | **49.50** [39.36, 60.00] | **0.13750** [0.1093, 0.1667] | **0.580** [0.480, 0.675] (`0.420`) | `0.0443` / `0.0925` | `20.79` [13.63, 30.85] | `59.51` | `7` / `952` |
| **C3** (`naive`) | `random_forest` | **0.4662** [0.416, 0.507] | **0.4732** [0.430, 0.514] | **24.75** [19.50, 30.75] | **0.06875** [0.0542, 0.0854] | **0.660** [0.570, 0.750] (`0.340`) | `0.1178` / `0.2074` | `26.39` [19.28, 34.44] | `0.00` | `31` / `409` |
| **C3** (`robust`) | `random_forest` | **0.4741** [0.426, 0.520] | **0.4956** [0.450, 0.534] | **21.75** [16.50, 28.50] | **0.06042** [0.0458, 0.0792] | **0.670** [0.590, 0.750] (`0.330`) | `0.1253` / `0.2254` | `28.20` [20.10, 37.50] | `5.70` | `35` / `364` |
| **C4** (`naive`) | `random_forest` | **0.1778** [0.172, 0.185] | **0.1795** [0.174, 0.187] | **15.00** [15.00, 15.00] | **0.04167** [0.0417, 0.0417] | **0.400** [0.300, 0.490] (`0.600`) | `0.0000` / `0.0000` | `5.84` [4.63, 7.10] | `0.00` | `0` / `1333` |
| **C4** (`robust`) | `random_forest` | **0.1763** [0.168, 0.184] | **0.1709** [0.164, 0.180] | **15.00** [15.00, 15.00] | **0.04167** [0.0417, 0.0417] | **0.400** [0.300, 0.490] (`0.600`) | `0.0000` / `0.0000` | `5.96` [4.59, 7.44] | **`468.61`** | `0` / `1333` |
| **C0** (`flag_off`) | `threshold_rule` | **0.6298** [0.581, 0.669] | **0.6547** [0.610, 0.689] | **9.00** [0.75, 18.00] | **0.02500** [0.0021, 0.0500] | **0.700** [0.600, 0.790] (`0.300`) | `0.1583` / `0.2742` | `27.15` [21.07, 34.14] | `0.00` | `47` / `7` |
| **C1** (`naive`) | `threshold_rule` | **0.6130** [0.566, 0.653] | **0.5897** [0.543, 0.630] | **10.50** [2.61, 19.89] | **0.02917** [0.0072, 0.0553] | **0.680** [0.585, 0.770] (`0.320`) | `0.1478` / `0.2682` | `25.15` [18.93, 32.82] | `0.00` | `40` / `83` |
| **C1** (`robust`) | `threshold_rule` | **0.6302** [0.581, 0.669] | **0.6504** [0.605, 0.684] | **9.00** [0.75, 18.00] | **0.02500** [0.0021, 0.0500] | **0.700** [0.600, 0.790] (`0.300`) | `0.1575` / `0.2734` | `27.04` [20.98, 34.09] | `6.34` | `46` / `9` |
| **C2** (`naive`) | `threshold_rule` | **0.0319** [0.026, 0.039] | **0.0491** [0.035, 0.066] | **19.50** [15.75, 24.00] | **0.05417** [0.0438, 0.0667] | **0.210** [0.140, 0.290] (`0.790`) | `0.0068` / `0.0189` | `5.43` [1.28, 13.36] | `0.00` | `4` / `1271` |
| **C2** (`robust`) | `threshold_rule` | **0.1922** [0.163, 0.218] | **0.2434** [0.219, 0.268] | **57.00** [49.11, 65.25] | **0.15833** [0.1364, 0.1813] | **0.530** [0.430, 0.620] (`0.470`) | `0.0608` / `0.0771` | `32.61` [22.71, 43.50] | `59.51` | `15` / `917` |
| **C0** (`flag_off`) | `logistic_regression` | **0.5589** [0.511, 0.606] | **0.5711** [0.528, 0.614] | **1.50** [0.00, 3.75] | **0.00417** [0.0000, 0.0104] | **0.610** [0.510, 0.710] (`0.390`) | `0.0848` / `0.2091` | `22.36` [16.45, 30.99] | `0.00` | `27` / `6` |
| **C1** (`naive`) | `logistic_regression` | **0.4288** [0.384, 0.471] | **0.4290** [0.389, 0.469] | **30.75** [19.86, 41.25] | **0.08542** [0.0552, 0.1146] | **0.580** [0.470, 0.680] (`0.420`) | `0.0825` / `0.1688` | `21.93` [15.37, 30.54] | `0.00` | `34` / `249` |
| **C1** (`robust`) | `logistic_regression` | **0.5402** [0.495, 0.585] | **0.5187** [0.475, 0.558] | **3.00** [0.00, 6.75] | **0.00833** [0.0000, 0.0188] | **0.600** [0.500, 0.700] (`0.400`) | `0.0825` / `0.1979` | `22.80` [16.13, 32.58] | `6.34` | `35` / `47` |
| **C2** (`naive`) | `logistic_regression` | **0.2193** [0.197, 0.246] | **0.2237** [0.200, 0.251] | **21.00** [15.75, 28.50] | **0.05833** [0.0438, 0.0792] | **0.450** [0.345, 0.545] (`0.550`) | `0.0278` / `0.0077` | `9.41` [5.15, 14.37] | `0.00` | `7` / `1191` |
| **C2** (`robust`) | `logistic_regression` | **0.2842** [0.248, 0.321] | **0.3050** [0.272, 0.336] | **41.25** [31.86, 50.25] | **0.11458** [0.0885, 0.1396] | **0.540** [0.435, 0.640] (`0.460`) | `0.0360` / `0.0883` | `20.72` [12.53, 31.18] | `59.51` | `7` / `907` |

*(Full 81-row table including `raw (k=1)` and `strict_window_fa<=1` regimes is in [packet_eval_headline.csv](../outputs/eval_packets/packet_eval_headline.csv) and [packet_confusions.csv](../outputs/eval_packets/packet_confusions.csv).)*

---

## 3. Separate Observable Gateway Diagnostics (`outputs/eval_packets/gateway_diagnostics_summary.csv`)

These counters are observed purely from arriving packet headers/watermarks at the gateway and stored in a **separate diagnostics table** (verified absent from the 81-column model feature matrix by `tests/test_packets.py`).

### 3.1 Per-Run Corner Packet Conservation & Reconciliation
Across C1–C4 (`0` CRC errors in all conditions, `960.00` corner packets sent per run across 4 nodes × 240 `1.0 s` slots):
- $\text{Naive Accepted (Raw Received)} = \text{Distinct Received} + \text{Duplicates Seen}$
- $\text{Distinct Received} = \text{Robust Accepted} + \text{Late-Discarded (Robust, past } 2.2\text{ s deadline)}$
- $\text{Naive Accepted} - \text{Robust Accepted} = \text{Duplicates Seen} + \text{Late-Discarded (Robust)}$
- $\text{Channel-Lost} = \text{Sent (960)} - \text{Distinct Received} \ge \text{Sequence Gaps}$ (the small gap difference `0.10–1.17/run` reflects drops at the start or end of a node's stream outside the first/last received sequence numbers).

| Condition | Gateway Mode | TX Sent / Run | Channel-Lost / Run | Distinct Received / Run | Accepted / Run | Duplicates Seen / Run [95% CI] (Total) | Reordered / Run [95% CI] | Late-Discarded / Run [95% CI] (Total) | Sequence Gaps / Run [95% CI] | Rollovers (120 Runs) | Mean Node Availability [95% CI] |
|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| **C0** | `flag_off` | `960` | `~25.47` | `934.38`* | `934.38`* | `0.00` (`0`) | `0.00` | `0.00` (`0`) | `0.00` | `0` | `0.9733` [0.9620, 0.9829] |
| **C1** | `naive` | `960` | `25.48` | `934.52` | `943.90` | `9.38` [8.91, 9.78] (`1,125`) | `19.15` [18.35, 20.08] | `0.00` (`0`) | `25.38` [16.86, 35.29] | `110` | `0.9437` [0.9333, 0.9525] |
| **C1** | `robust` | `960` | `25.48` | `934.52` | `928.18` | `9.38` [8.91, 9.78] (`1,125`) | `19.15` [18.35, 20.08] | **`6.34`** [4.57, 8.88] (`761`; `0.66%` sent / `0.68%` distinct) | `25.38` [16.86, 35.29] | `110` | **`0.9669`** [0.9561, 0.9758] |
| **C2** | `naive` | `960` | `131.50` | `828.50` | `869.96` | `41.46` [40.27, 42.57] (`4,975`) | `69.97` [68.38, 71.46] | `0.00` (`0`) | `130.33` [121.44, 138.79] | `138` | `0.7645` [0.7554, 0.7732] |
| **C2** | `robust` | `960` | `131.50` | `828.50` | `768.99` | `41.46` [40.27, 42.57] (`4,975`) | `69.97` [68.38, 71.46] | **`59.51`** [57.48, 61.97] (`7,141`; `6.20%` sent / `7.18%` distinct) | `130.33` [121.44, 138.79] | `138` | **`0.8010`** [0.7913, 0.8099] |
| **C3** | `naive` | `960` | `183.30` | `776.70` | `784.85` | `8.15` [7.65, 8.67] (`978`) | `14.76` [14.09, 15.50] | `0.00` (`0`) | `183.20` [174.89, 193.13] | `117` | `0.7855` [0.7753, 0.7943] |
| **C3** | `robust` | `960` | `183.30` | `776.70` | `771.00` | `8.15` [7.65, 8.67] (`978`) | `14.76` [14.09, 15.50] | **`5.70`** [3.90, 8.30] (`684`; `0.59%` sent / `0.73%` distinct) | `183.20` [174.89, 193.13] | `117` | **`0.8031`** [0.7923, 0.8122] |
| **C4** | `naive` | `960` | `25.47` | `934.53` | `944.31` | `9.78` [9.20, 10.43] (`1,174`) | `310.22` [306.12, 313.90] | `0.00` (`0`) | `25.38` [16.86, 35.29] | `114` | `0.6610` [0.6537, 0.6675] |
| **C4** | `robust` | `960` | `25.47` | `934.53` | `465.92` | `9.78` [9.20, 10.43] (`1,174`) | `310.22` [306.12, 313.90] | **`468.61`** [460.34, 476.29] (`56,233`; `48.81%` sent / `50.14%` distinct) | `25.38` [16.86, 35.29] | `114` | `0.4838` [0.4746, 0.4903] |

*\*In `C0` (`flag_off`), `run_eval_packets.py` approximates accepted packets per run from the `5.0 s` overlapping-window mean `1 - comm_missing_frac_net`, which differs by `~0.14` packets/run from the exact per-slot unique count (`934.52–934.53` in C1/C4) because overlapping `5.0 s` windows weight interior `1.0 s` slots twice and boundary slots once.*

Naive accepts more raw frames than Robust in every condition because it retains **both** un-deduped duplicates **and** packets arriving past the `2.2 s` receive-time deadline (`late_dropped`). Yet in **C1–C3**, Naive achieves **lower** unique slot availability (`0.9437` vs `0.9669` in C1; `0.7645` vs `0.8010` in C2; `0.7855` vs `0.8031` in C3) because arrival-time bucketing collides duplicates and reordered packets onto the same `1.0 s` slots (or beyond `240 s`) while leaving adjacent slots empty. Conversely, in **C4**, Robust discards `50.14%` of distinct received packets past the `2.2 s` deadline (`468.61/run`), dropping its unique slot availability (`0.4838`) below Naive (`0.6610`).

---

## 4. Mechanistic Findings: Which Class Suffers Most & How Often Missing/Late Data Reads as `"normal"`

### 4.1 Which Class Suffers Most (`outputs/eval_packets/per_class_metrics_by_condition.csv`)
Comparing C0 (`flag_off`) to C2 (`harsh`, `random_forest` at `episode_fa<=1`):
- **`gradual`, `rapid`, and `sensor_fault` recall collapse heavily under `comm_fault` hijacking:**
  - `gradual` window recall drops from `0.1583` (`C0`) to **`0.0135`** in C2 Naive (`-91.5%` relative drop; `1,270` of `1,333` trainable `gradual` windows hijacked into `comm_fault`!) and **`0.0443`** in C2 Robust (`-72.0%` relative drop; `952` windows hijacked into `comm_fault`).
  - `rapid` window recall drops from `0.2836` (`C0`) to **`0.0069`** in C2 Naive (`-97.6%` relative) and **`0.0925`** in C2 Robust (`-67.4%` relative), and `sensor_fault` recall drops from `0.4162` to **`0.0054`** (Naive) and **`0.0991`** (Robust).
  - Meanwhile, **`comm_fault` precision collapses from `0.8960` (`C0`) to `0.0508` (C2 Naive) and `0.0653` (C2 Robust)** (F1 `0.9109 -> 0.0968 / 0.1226`) because frozen models interpret Markov burst loss and uncalibrated latency on `normal`, `gradual`, `rapid`, and `sensor_fault` runs as `comm_fault`.
  - Contrast **`abnormal_vibration`**, which remains **almost immune** in Random Forest and Logistic Regression (`0.995` F1 in C2 Naive, `0.994` in C2 Robust!) because `piezo_rms_network_mean` is NaN-ignoring: as long as even 1–2 packets arrive in a 5 s window, high piezo RMS still separates `abnormal_vibration` cleanly (whereas `ThresholdRuleClassifier` evaluates `is_comm` *after* `is_abn_vib` on line 324 of `models.py`, overwriting `abnormal_vibration` with `comm_fault` and collapsing its F1 to `0.0505` in C2 Naive vs `0.4323` in C2 Robust!).

### 4.2 How Often Missing or Late Data Gets Read as `"normal"` (`outputs/eval_packets/missing_late_as_normal.csv`)
From [missing_late_as_normal.md](../outputs/eval_packets/missing_late_as_normal.md) (`random_forest`, `episode_fa<=1`):
1. **Benign partial loss / late drops (`C1`):** On physical non-comm event windows with at least one missing or late-dropped packet (`physical_non_comm_event_missing_or_late`), **`40.7%` [33.1%, 47.1%]** (Naive, $2,016$ windows) and **`44.5%` [35.2%, 53.2%]** (Robust, $926$ windows) are predicted as **`"normal"`** at the window level — and **`50.8%` / `51.0%`** read as **`"normal"`** at the persisted alarm level (`k=3, m=3`)! Under `strict_window_fa<=1`, **`59.6%`–`61.1%`** of partially degraded physical event windows read as `"normal"`.
2. **Network-wide event blackout (`C3`):** Across all $2,000$ missing/late active event windows in C3 Robust, **`15.0%` [11.5%, 18.1%]** read as `"normal"` at the window level and **`19.5%` [14.8%, 23.9%]** read as `"normal"` at the persisted alarm level (`65.8%` are masked as `"comm_fault"`). Even on **heavy missing windows ($\ge 20\%$ missing, including 100% blackout)** where raw window predictions are `0.0%` `"normal"` (`99.4%` `"comm_fault"`), **`7.4%` [6.1%, 8.7%]** (`16.4%` under Threshold Rule `strict_window_fa<=1`!) still output **`"normal"`** at the persisted alarm level during the `k=3` (`k=5`) persistence ramp-up at blackout onset!
3. **Harsh burst loss (`C2`) and high latency (`C4`):** Once missing fraction exceeds `12%`–`20%` (`C2` and `C4`, where `468.6` packets/run are late-dropped in C4 Robust), frozen models almost never read active windows as `"normal"` (`9.2%` in C2 Robust, `1.4%` in C2 Naive, `0.0%` in C4); instead, **`69.2%`–`89.3%` (`100%` for Threshold Rule in C4) are masked as `"comm_fault"`**, completely blinding basin (`gradual`/`rapid`) recall (`0.000` in C4!).

---

## 5. Verification Against Pre-Registered Predictions (`docs/packet_expectations.md`, Commit `e4444bb`)

| ID | Pre-Registered Hypothesis (`e4444bb`) | Empirical Result | Status |
|---|---|---|---|
| **PK1** | `SF11` (`2.5 s`) & `SF12` (`2.5 s, 5.0 s`) exceed 100% capacity ($G > 1$); all SFs exceed strict `1%` placeholder duty cap (`SF7` is `2.26%` / `1.13%`); `SF7` (`2.5 s, 5.0 s`) & `SF8` (`5.0 s`) are channel-feasible. | `SF11@2.5s` $G=145.0\%$, `SF12@2.5s` $G=257.2\%$, `SF12@5.0s` $G=128.6\%$; `SF7` duty is `2.263%` / `1.132%`; `SF7` (`2.5, 5.0 s`) and `SF8` (`5.0 s`, marginal `2.5 s`) pass channel/ALOHA caps. | **CONFIRMED** |
| **PK2** | `C0` (`enabled: false`) reproduces frozen hashes and v3 test metrics identically (`RF episode_fa<=1`: Win F1 `0.6304`, Alarm F1 `0.6215`, Detect `0.690`, FA/run `0.650`). | Features match `outputs/datasets_v3/features_test.csv` within $10^{-12}$; all 9 C0 model×regime rows (3 models × 3 regimes, out of 81 total rows across C0–C4) match `outputs/eval_v3/` to 4 decimal places. | **CONFIRMED** |
| **PK3** | `C1` Benign: Robust stays within $\le 0.015$ Macro-F1 and $\le 2\%$ ($\pm 2\text{ pp}$) detection of `C0`, FA within $\pm 0.10\text{ ep/run}$, `late_dropped < 0.5%`, and beats Naive on Macro-F1 and FA/h. | **C1 target misses retained:** While `C1 Robust` beats `C1 Naive` on Macro-F1, FA/h, and exact detect across all three models (`RF`: Alarm F1 `0.6116` vs `0.5226`, Detect `0.670` vs `0.640`, Sensor FA/h `6.75` vs `21.75`) and `Threshold Rule` meets all C1 targets, **`RF` misses the $\le 0.015$ Window Macro-F1 target (`0.6304 -> 0.6149`, $\Delta = -0.0155$; $-0.0174$ under `strict_window_fa<=1`) and drops `-5.0 pp` on `gradual` run detection (`0.400 -> 0.350`)**, **`LR` misses both Window (`-0.0524`, `0.5711 -> 0.5187`) and Alarm (`-0.0187`, `0.5589 -> 0.5402`) Macro-F1**, `RF` FA shifts `-0.20` ep/run (`0.65 -> 0.45`, favorable but outside $\pm 0.10$), and `late_dropped` is **`0.66%` of sent (`0.68%` of distinct received, `761` total)** vs `< 0.5%`. | **PARTIALLY CONFIRMED (C1 target misses)** |
| **PK4** | `C2` Harsh: Robust beats Naive on Macro-F1, `gradual` recall, confusions, **and** FA/h. | **C2 FA/h regression & episode lock-up retained:** Robust beats Naive on Alarm Macro-F1 (`0.2774` vs `0.1877`), Run Detect (`0.580` vs `0.410`), `gradual` recall (`0.0443` vs `0.0135`), and `grad<->comm` confusions (`952` vs `1,270`), while both modes still degrade steeply from C0. **However, C2 Robust regresses on FA/h across all three models** (`episode_fa<=1`: RF `49.50` vs `18.75/h` [`3.30` vs `1.25` ep/run], Threshold Rule `57.00` vs `19.50/h`, LR `41.25` vs `21.00/h`) and has longer conditional mean exact delay (`20.79 s` vs `7.55 s` RF) because Naive's `3 s` clock offset locks each `normal` run into **one continuous, never-clearing `comm_fault` alarm** (`normal` recall `0.025`), whereas Robust recovers to `"normal"` between Markov bursts (`normal` recall `0.238`) and re-triggers `normal -> comm_fault` episodes ~3.3 times per run. | **MIXED (C2 FA/h regression & episode lock-up)** |
| **PK5** | `C3` Outage increases detection delay; `C4` High Latency causes heavy `late_dropped` in Robust (`0` in Naive) and `comm_fault` hijacking. | `C3` RF mean exact delay rises from `22.09 s` (`C0`) to **`28.20 s`** (`+6.1 s`; Threshold Rule `27.15 -> 32.26 s`). Under the **synthetic `PLACEHOLDER` C4 profile** (`extra_latency_median_s = 1.90 s`, `sigma_ln = 0.70` atop `0.40 s` base latency), Robust late-discards **`468.61` packets/run** (`56,233` total = `50.14%` of distinct received / `48.81%` of sent vs `0` in Naive), drops availability to `0.4838`, and both modes collapse to `0.000` `gradual`/`rapid` recall (`0/40` basin detections, `1,333/1,333` `gradual` windows hijacked into `comm_fault`) and `15.00` FA/h. | **CONFIRMED (with synthetic C4 caveat)** |
| **PK6** | `gradual` suffers severely (`grad<->comm` surges) and missing/late event windows often read as `"normal"` or `"comm_fault"`. | `gradual` recall drops `72%–91%` in C2 (`0%` in C4) with `952–1,333` `grad->comm` confusions (alongside steep drops in `rapid` & `sensor_fault`, while `abnormal_vibration` stays at `0.994` F1); `40.7%–51.0%` (`C1`) and `15.0%–28.3%` (`C3`) of missing/late physical event windows read as `"normal"`, while heavy loss shifts them to `"comm_fault"`. | **CONFIRMED (with `rapid`/`sensor_fault` co-collapse)** |

---

## 6. Plain Limitations

1. **Software Link Model, Not RF Physics:** Packet loss (`Gilbert–Elliott` Markov chain) and latency (`lognormal` + uniform reorder/duplicate delays) are statistical software abstractions. Real mine/surface LoRa links depend on terrain obstruction, ground-plane detuning as a corner node tilts, moisture, interference, and capture effects when two LoRa packets of different power overlap at the gateway.
2. **No Hardware Measured & All Parameters `PLACEHOLDER`:** No SX1276/SX1262 transceiver, ESP32 crystal drift, battery discharge curve, or regional ISM band duty-cycle law was measured or asserted.
3. **Synthetic High-Latency `C4` Profile Caveat:** `C4` is an extreme synthetic `PLACEHOLDER` stress profile (`1.90 s` median extra lognormal delay with `sigma_ln = 0.70` atop `sensor_default.yaml`'s `0.40 s` base latency, not measured field RF latency). Because its delay distribution spans the `2.2 s` gateway receive-time deadline and the frozen v3 `comm_fault` latency threshold (`>= 3.0 s` / `+5 s` training fault), `C4` Robust discards `50.14%` of distinct received packets, shifts the causal `min_phi` origin estimate, and drives basin recall to `0.000` (`0/40` detections) in both modes.
4. **Single-Label Classifier Masking (`comm_fault` Hijacking):** Because the frozen v3 models are mutually-exclusive 6-class classifiers where `comm_fault` overrides physical classes under `>=12%–20%` packet loss or `>=3 s` latency, severe link degradation masks concurrent `gradual` or `rapid` ground movement as `"comm_fault"` rather than reporting link health and physical hazard orthogonally.
5. **Artifact Storage Boundary:** Generated tables, figures, and `metadata.json` under `outputs/eval_packets/` reside in the canonical `ProjectCanary-Sim` checkout and are excluded from the `ProjectCanary` product repository.
