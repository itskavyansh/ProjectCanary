# Pre-Registered Expectations: LoRa Packet Layer & Gateway Windowing Evaluation (SYNTHETIC / SIMULATION)

> [!CAUTION]
> **SYNTHETIC / SIMULATION — PRE-REGISTERED HYPOTHESES (WRITTEN & COMMITTED ALONE BEFORE ANY EVALUATION RUN).**
> This document records our quantitative and mechanistic predictions for the optional LoRa packet layer (`canary_sim/packets.py`, `configs/packets_default.yaml`, `docs/packet_spec.md`) **before** writing or executing any evaluation script or scoring any condition in `outputs/eval_packets/`. All existing items (`schema_v1`, labels, splits, manifests, classifiers, features, thresholds, operating points, trained v3 models, and all existing outputs/results) are **100% frozen** with zero retraining or retuning. The packet layer is a **software link and transport model only** (no RF propagation, path loss, fading, or hardware measurement).

---

## 1. Experimental Setup & Link-Budget Context

1. **Frozen v3 Pipeline Under Test:**
   - Classifiers: `threshold_rule`, `logistic_regression`, and `random_forest` (`outputs/eval_v3/trained_models_v3.pkl`) with their frozen v3 operating points (`episode_fa_le_1` with $k=3, m=3$, and `strict_window_fa_le_1` with $k=3, m=2$ for RF/LR and $k=5, m=2$ for Threshold Rule; `outputs/eval_v3/operating_points_v3.pkl`).
   - Evaluation runs: Frozen `test` split ($120$ runs: $20$ per class across `normal`, `gradual`, `rapid`, `abnormal_vibration`, `sensor_fault`, `comm_fault`, $240\text{ s}$ duration per run).
   - Feature extractor: Frozen `canary_sim/features.py::extract_window_features` ($81$ observable model features). Observable packet-health counters (`duplicates_seen`, `reordered`, `late_dropped`, `sequence_gaps`, `node_availability`) are written exclusively to a separate gateway diagnostics table and are **never** passed to the frozen models.
2. **Binary Payload & LoRa Link Budget (Semtech Standard Formula):**
   - Corner node per-sample/per-window summary payload (all field widths marked `PLACEHOLDER`): `version` (`uint8`, 1 B), `node_id` (`uint8`, 1 B), `seq_num` (`uint16` with rollover at 65536, 2 B), `node_timestamp_ms` (`uint32`, 4 B), `tilt_x_mdeg` (`int16`, $0.001^\circ$, 2 B), `tilt_y_mdeg` (`int16`, $0.001^\circ$, 2 B), `piezo_rms_mv` (`uint16`, 2 B), `piezo_peak_mv` (`uint16`, 2 B), `piezo_event_count` (`uint8`, 1 B), `health_flags` (`uint8` bitmask: MPU6050 status, ADS1115 status, low-battery placeholder, self-test status, 1 B), and `crc16` (`uint16`, 2 B) $\implies$ **20 bytes per corner node packet** (and **15 bytes per hub range packet**: version 1 B, hub_id 1 B, seq 2 B, timestamp 4 B, target_node 1 B, range_mm 2 B, lidar_new 1 B, health_flags 1 B, crc16 2 B; all widths `PLACEHOLDER`).
   - LoRa PHY parameters: $\text{SF} \in \{7, 8, 9, 10, 11, 12\}$, $\text{BW} = 125\text{ kHz}$, coding rate $4/5$ ($\text{CR}=1$), preamble $8$ symbols, explicit header ($\text{IH}=0$), payload CRC on ($\text{CRC}=1$), low-data-rate optimization $\text{DE}=1$ when $T_{\text{sym}} \ge 16\text{ ms}$ ($\text{SF} \in \{11, 12\}$).
3. **Two Gateway Windowing & Handling Modes:**
   - **Naive Mode:** Assigns arriving packets to $1\text{ s}$ telemetry grid slots directly by gateway arrival time (`arrival_time_s`), with **no deduplication** and **no reordering**. Out-of-order arrivals overwrite or shift adjacent slots, duplicates inflate sample counts or overwrite slot values, and node clock offsets/jitter leak directly into slot assignment.
   - **Robust Mode:** Performs sequence-number deduplication (`(node_id, seq_num)` with $\text{uint16}$ rollover handling), buffers packets in a small reorder buffer with configurable timeout (`reorder_timeout_s`), counts and drops packets arriving past the watermark/timeout (`late_dropped`), and assigns accepted packets to canonical gateway time slots while using the node timestamp (or sequence order) solely for within-buffer ordering.
4. **Five Evaluation Conditions (Fixed Seeds):**
   - **C0 (`enabled: false`, Flag Off):** Bypasses the packet layer completely; must reproduce frozen `test` hashes and metrics **exactly** (bitwise/100% identical).
   - **C1 (Benign Link):** $\sim 1\%$ duplicate delivery, $\sim 2\%$ packet reordering, per-node initial clock offset $\text{SD} = 0.5\text{ s}$, drift $\sim 20\text{ ppm}$, timestamp jitter $\text{SD} = 50\text{ ms}$.
   - **C2 (Harsh Link):** $\sim 5\%$ duplicate delivery, $\sim 10\%$ packet reordering, per-node initial clock offset $\text{SD} = 3.0\text{ s}$, drift $\sim 100\text{ ppm}$, timestamp jitter $\text{SD} = 300\text{ ms}$, plus elevated Markov burst loss ($\sim 10\%\text{--}15\%$ effective drop rate during bursts) and wider transport latency spread.
   - **C3 (Network-Wide Outage During Event):** Deterministic network-wide packet blackout across all 4 corner nodes and the hub overlapping the active event window (e.g., $30\text{--}45\text{ s}$ total outage starting near event onset).
   - **C4 (High-Latency Link):** Elevated transport latency (mean/median $\sim 2.0\text{--}3.5\text{ s}$ with heavy lognormal tail exceeding the reorder buffer timeout and $5\text{ s}$ feature window).

---

## 2. Pre-Registered Link-Budget & LoRa Feasibility Predictions

For a **20-byte corner payload** (and 15-byte hub packet) at $\text{BW}=125\text{ kHz}, \text{CR}=4/5, N_{\text{pre}}=8, \text{IH}=0, \text{CRC}=1$, evaluated against packet period $T_{\text{pkt}} = 2.5\text{ s}$ (default one packet per $2.5\text{ s}$ window step) and $T_{\text{pkt}} = 5.0\text{ s}$, using a `PLACEHOLDER` per-node duty-cycle limit of **$1.0\%$ ($0.01$)** and a pure-ALOHA unslotted collision probability $P_{\text{coll}} = 1 - \exp(-2 G)$ where $G = \sum_i \text{ToA}_i / T_{\text{pkt}}$ is the aggregate 5-transceiver offered channel load ($4$ corner nodes + $1$ hub):

| Spreading Factor | Est. Time-on-Air (20 B Node Pkt) | Single-Node Duty Cycle at $T_{\text{pkt}}=2.5\text{ s}$ / $5.0\text{ s}$ | Total 5-Node Channel Load $G$ ($2.5\text{ s}$ / $5.0\text{ s}$) | Pure-ALOHA Collision Prob. ($2.5\text{ s}$ / $5.0\text{ s}$) | Predicted Feasibility (1% Duty Cap & Collision Cap) |
|---|---:|---:|---:|---:|---|
| **SF7** | $\sim 56.6\text{ ms}$ | $2.26\%$ / $1.13\%$ | $11.1\%$ / $5.6\%$ | $19.9\%$ / $10.5\%$ | **Channel-feasible** at $2.5\text{ s}$ & $5.0\text{ s}$ ($G \ll 0.5$), but **exceeds strict 1% per-node duty-cycle placeholder** ($2.26\%$ at $2.5\text{ s}$, $1.13\%$ at $5.0\text{ s}$; passes a $2.5\%$ duty cap or requires $T_{\text{pkt}} \ge 5.7\text{ s}$ for $1\%$). |
| **SF8** | $\sim 102.9\text{ ms}$ | $4.12\%$ / $2.06\%$ | $20.2\%$ / $10.1\%$ | $33.2\%$ / $18.3\%$ | **Infeasible under 1% duty cap** ($>2\%$ even at $5\text{ s}$); moderate ALOHA collision risk ($33\%$) at $2.5\text{ s}$ without TDMA scheduling. |
| **SF9** | $\sim 185.3\text{ ms}$ | $7.41\%$ / $3.71\%$ | $36.2\%$ / $18.1\%$ | $51.6\%$ / $30.4\%$ | **Infeasible** under 1% duty cap and unslotted ALOHA at $2.5\text{ s}$ ($>50\%$ collision rate). |
| **SF10** | $\sim 370.7\text{ ms}$ | $14.83\%$ / $7.41\%$ | $72.5\%$ / $36.2\%$ | $76.5\%$ / $51.6\%$ | **Infeasible** ($>72\%$ channel occupancy at $2.5\text{ s}$; severe ALOHA collapse). |
| **SF11** ($\text{DE}=1$) | $\sim 741.4\text{ ms}$ | $29.66\%$ / $14.83\%$ | $145.0\%$ / $72.5\%$ | $94.5\%$ / $76.5\%$ | **Strictly Infeasible** ($G > 1.0$ at $2.5\text{ s}$: total airtime of 5 nodes exceeds the $2.5\text{ s}$ period even with perfect TDMA!). |
| **SF12** ($\text{DE}=1$) | $\sim 1482.8\text{ ms}$ | $59.31\%$ / $29.66\%$ | $290.0\%$ / $145.0\%$ | $99.7\%$ / $94.5\%$ | **Strictly Infeasible** ($G > 1.0$ at both $2.5\text{ s}$ and $5.0\text{ s}$: single packet takes $\sim 1.48\text{ s}$). |

- **Key Link-Budget Prediction:**
  1. Under a strict **$1\%$ per-node duty-cycle placeholder**, **no spreading factor ($\text{SF7}\text{--}\text{SF12}$) satisfies $\text{ToA} / T_{\text{pkt}} \le 0.01$ at $T_{\text{pkt}} = 2.5\text{ s}$ or $5.0\text{ s}$** because even SF7 requires $56.58\text{ ms}$ ($1.13\%$ at $5.0\text{ s}$ and $2.26\%$ at $2.5\text{ s}$). To meet a $1\%$ duty cap at SF7 requires $T_{\text{pkt}} \ge 5.66\text{ s}$ (or a $2.5\%\text{--}10\%$ duty-cycle limit placeholder).
  2. From a **channel-capacity and collision standpoint** (e.g., $\le 10\%$ duty cap and pure-ALOHA collision probability $< 25\%$, or TDMA scheduling with $G < 0.25$), **SF7 is feasible at both $2.5\text{ s}$ and $5.0\text{ s}$, and SF8 is feasible at $5.0\text{ s}$**, whereas **SF9–SF12 at $2.5\text{ s}$ and SF10–SF12 at $5.0\text{ s}$ are infeasible** (with SF11 at $2.5\text{ s}$ and SF12 at both $2.5\text{ s}$ and $5.0\text{ s}$ exceeding $100\%$ total channel capacity $G > 1$).

---

## 3. Pre-Registered Predictions for Classifier & Alarm Metrics (C0–C4, Naive vs. Robust)

### 3.1 C0 (Flag Off — Exact Baseline Reproduction)
- **Prediction:** With `enabled: false`, `canary_sim` bypasses the packet layer completely. Every metric on `test` will match the frozen v3 evaluation (`outputs/eval_v3/` and `outputs/eval_extras_v2/`) to 4+ decimal places:
  - **Random Forest (`episode_fa<=1`, $k=3, m=3$):** Window Macro-F1 $= \mathbf{0.6304}$, Alarm Macro-F1 $= \mathbf{0.6213}$, FA episodes/run $= \mathbf{0.650}$ (Definition A slow-process time: **$0.02708\text{ FA/h}$** at $360\times$; Definition B sensor time: **$9.750\text{ FA/h}$** at $1\times$), Run exact detection rate $= \mathbf{0.690}$ (missed-event rate $= \mathbf{0.310}$), `gradual` window recall $= \mathbf{0.1573}$, `rapid` window recall $= \mathbf{0.2783}$, mean exact delay $\approx \mathbf{26.7\text{ s}}$, and `gradual <-> sensor_fault` window confusions $= \mathbf{30}$.
  - **Threshold Rule (`episode_fa<=1`, $k=3, m=3$):** Window Macro-F1 $= \mathbf{0.6547}$, Alarm Macro-F1 $= \mathbf{0.6443}$, FA episodes/run $= \mathbf{0.600}$ (Def A: **$0.02500\text{ FA/h}$**; Def B: **$9.000\text{ FA/h}$**), Run exact detection rate $= \mathbf{0.700}$, `gradual <-> sensor_fault` window confusions $= \mathbf{47}$.
  - **Logistic Regression (`episode_fa<=1`, $k=3, m=3$):** Window Macro-F1 $= \mathbf{0.5711}$, Alarm Macro-F1 $= \mathbf{0.5583}$, FA episodes/run $= \mathbf{0.100}$ (Def A: **$0.00417\text{ FA/h}$**; Def B: **$1.500\text{ FA/h}$**), Run exact detection rate $= \mathbf{0.610}$, `gradual <-> sensor_fault` window confusions $= \mathbf{15}$.

### 3.2 C1 (Benign Link: ~1% Duplicates, ~2% Reordering, 0.5 s Offset SD, 50 ms Jitter)
- **Mechanistic Analysis:**
  - Under C1, transport latency ($\sim 0.4\text{ s}$) plus $50\text{ ms}$ jitter rarely crosses a $5\text{ s}$ window boundary.
  - However, in **Naive mode**, a $1\%$ duplicate rate and $2\%$ reordering rate without deduplication or sequence-based slot assignment occasionally causes a packet to overwrite an adjacent $1\text{ s}$ telemetry slot (leaving the original slot empty/missing or duplicating a sample so within-window `{node}_std == 0` on 2 identical samples). An artificial missing slot increases `comm_missing_frac_net`, and an overwritten sample slightly perturbs within-window slope and std.
  - In **Robust mode**, sequence-number deduplication eliminates all $1\%$ duplicates, the reorder buffer resolves the $2\%$ out-of-order arrivals within timeout with near-zero `late_dropped` packets ($< 0.5\%$), and gateway-time window assignment keeps all 4 nodes aligned on the common gateway clock regardless of the $0.5\text{ s}$ per-node clock offset.
- **Predictions for C1 (Naive vs. Robust):**
  1. **Robust mode will stay nearly identical to C0:** Alarm Macro-F1 and Window Macro-F1 within $\le 0.015$ of C0, false alarms per hour (both Def A and Def B) within $\pm 0.10\text{ episodes/run}$ of C0, and `gradual` recall / run detection within $\pm 2\text{ percentage points}$ of C0.
  2. **Naive mode will show a small but measurable degradation relative to Robust mode:** Slightly higher false alarms per hour on normal runs (due to occasional slot collisions/gaps from un-deduped duplicates and reordered packets triggering `comm_fault` or `sensor_fault`) and a $\sim 0.005\text{--}0.025$ dip in Window/Alarm Macro-F1.

### 3.3 C2 (Harsh Link: ~5% Duplicates, ~10% Reordering, 3 s Offset SD, 300 ms Jitter, Burst Loss)
- **Mechanistic Analysis:**
  - **Why Naive Mode Degrades Severely:**
    1. With $10\%$ out-of-order packets, $300\text{ ms}$ jitter, and $5\%$ duplicates mapped purely by arrival time without deduplication or sequence-slot tracking, multiple packets collide into the same $1\text{ s}$ arrival slot while leaving adjacent slots empty (`packet_received = 0`), or duplicate payloads create identical back-to-back readings (`{node}_std` artificially depressed).
    2. If Naive mode relies on unaligned arrival slots or skewed timestamps ($\text{SD} = 3\text{ s}$ across nodes), the 4 corner nodes' tilt vectors in a $5\text{ s}$ window are sampled from asynchronous physical times (shifted by up to $\pm 3\text{--}6\text{ s}$) and have higher missing-sample fractions.
    3. Combined with Markov burst loss, `comm_missing_frac_net` and `comm_max_burst_len` jump across all runs (including `normal`, `gradual`, `rapid`, `sensor_fault`, and `abnormal_vibration` runs!).
  - **What Frozen Models Do When Link Loss/Latency Spikes on Non-Comm Runs:**
    - In `ThresholdRuleClassifier` (`canary_sim/models.py` line 318), **`is_comm` is evaluated LAST and overwrites `out[is_comm] = "comm_fault"`** whenever `comm_missing_frac_net >= 0.12` or `comm_max_burst_len >= 2` or `comm_nodes_unavailable >= 1` or `comm_latency_max_s >= 3.0`! Similarly, in `RandomForest` and `LogisticRegression`, `comm_missing_frac_net` and `comm_max_burst_len` are the #1 and #2 most important features (`docs/report_eval_extras.md`).
    - Therefore, under C2 burst loss and Naive slot collisions, **many `normal`, `gradual`, `rapid`, and `sensor_fault` windows will be hijacked into `comm_fault`!**
  - **How Robust Mode Mitigates C2 (and Where Physical Loss Still Bites):**
    - Robust mode deduplicates the $5\%$ duplicates, reorders the $10\%$ out-of-order packets within the reorder buffer, and uses the gateway receive clock for window assignment so the $3\text{ s}$ node clock offset does not desynchronize the 4 nodes across windows.
    - This prevents artificial slot-collision dropouts and duplicate-sample corruption, giving **Robust mode significantly higher Window/Alarm Macro-F1, lower false alarms per hour, higher `gradual` recall, and fewer `gradual <-> comm_fault` and `gradual <-> sensor_fault` confusions than Naive mode**.
    - However, because true Markov burst packet loss and packets exceeding the reorder buffer timeout (`late_dropped`) still genuinely remove packets from the $5\text{ s}$ window, even Robust mode will experience elevated `comm_missing_frac_net` compared to C0, causing a real drop in Macro-F1 and a rise in false `comm_fault` alarms on `normal` runs relative to C0.
- **Predictions for C2:**
  1. **Alarm Macro-F1 & Window Macro-F1:** Drop substantially from C0 ($\sim 0.63 \to 0.35\text{--}0.52$), with **Robust mode outperforming Naive mode by $+0.03\text{ to }+0.12$ Macro-F1**.
  2. **False Alarms per Hour (Def A Slow-Process & Def B Sensor Time):** Increase significantly on `normal` runs in both modes because burst loss and late/missing packets trigger `comm_fault` alarms during normal runs (`fa_episodes_per_run` rising from $\sim 0.65$ in C0 to $\sim 1.5\text{--}4.0+$ in C2), with **Naive mode producing more false alarms per hour than Robust mode**.
  3. **Run Detection Rate & `gradual` Window Recall:** Decrease relative to C0 (because active `gradual` windows overlapping burst loss or slot drops are misclassified as `comm_fault`, `sensor_fault`, or `normal`), with **Robust mode preserving higher `gradual` window recall and higher exact run detection than Naive mode**.
  4. **Confusions:** **`gradual <-> comm_fault` confusions will surge dramatically in C2** (from near $0$ in C0 to dozens/hundreds of windows, especially in Threshold Rule where `is_comm` overwrites `gradual`), and **`gradual <-> sensor_fault` confusions will increase in Naive mode** when 1–2 nodes lose packets in a window (making a 4-node basin look like a 1–2 node tilt anomaly with degraded radial convergence).

### 3.4 C3 (Network-Wide Outage During an Event) & How Often Missing/Late Data Is Read as `"normal"`
- **Mechanistic Analysis of Missing Data in `canary_sim/features.py`:**
  - Look at lines 25–38 and 288–437 of `canary_sim/features.py`: when all 4 corner nodes have $100\%$ missing packets in a $5\text{ s}$ window (`packet_received == 0`, all sensor channels `NaN`):
    - `{node}_mean`, `{node}_std`, `{node}_slope`, `coherence`, `{node}_tilt_angle_rad`, `dir_pairwise_cos_mean`, `dir_win_convergence_align_cos`, `coherence_signed_*`, and all `piezo_*` features **fall back to `0.0`** (`dir_circular_spread = 1.0`, `dir_win_convergence_residual_m = 20.0`) — **the exact same feature values as a dead-calm `normal` window!**
    - The **only** features indicating that the window is actually a total blackout rather than calm `"normal"` ground are the communication features: `comm_missing_frac_net = 1.0`, `comm_max_burst_len = 5`, `comm_nodes_unavailable = 4`, and `comm_latency_mean_s = comm_latency_max_s = 5.0`.
  - **What Happens During C3 (Network Outage Overlapping Event Onset):**
    1. **During the 100% blackout windows:** All physical tilt and piezo signals are `NaN` ($\to 0.0$). The frozen models see zero tilt and $100\%$ packet loss, so they classify the active event windows as **`comm_fault`** (or **`normal`** when the `comm_fault` probability in RF/LR falls below the operating-point threshold $\tau_{\text{comm}}$ or during the $k=3$ persistence ramp-up before an alarm locks in!).
    2. **Partial-outage / boundary windows & trailing-horizon dilution:** On windows at the edges of the outage (or when late packets are dropped so only 1–2 samples arrive), `{node}_mean` and `{node}_long_slope_deg_s` are diluted toward `0.0`. As a result, **missing or late data during physical events frequently gets read as `"normal"` (silent miss) or `"comm_fault"` (masked event)**!
    3. **Effect on Run Detection & Detection Delay:** Because the physical event cannot be observed while packets are blacked out, **mean detection delay (`mean_delay_exact_s`) increases substantially** (by roughly the outage overlap duration, $+15\text{ to }+35\text{ s}$), and **exact run detection rate drops** (especially for `rapid` runs whose high-slope ramp finishes during the outage, and low-to-moderate SNR `gradual` runs).

### 3.5 C4 (High-Latency Link)
- **Mechanistic Analysis:**
  - In `features.py` line 430, `lat = arr_seg - ts[:, None]`, and in `models.py` line 161 & 322, `comm_latency_max_s >= 3.0 s` immediately triggers `comm_fault` in `ThresholdRuleClassifier` (and carries heavy weight in `RandomForest` and `LogisticRegression`, where `comm_latency_mean_s` and `comm_latency_max_s` are Top-5 permutation importance features!).
  - Furthermore, in **Robust mode**, when packet latency exceeds `reorder_timeout_s` (e.g., $2.5\text{--}3.0\text{ s}$), those packets are counted as `late_dropped` and discarded before windowing, turning excessive latency into missing packets (`packet_received = 0`).
  - In **Naive mode**, high-latency packets are not dropped by a watermark; instead, they arrive $2\text{--}5\text{ s}$ late and get bucketed into *later* arrival-time windows with a large recorded `arrival_time_s - time_s` latency (or shifted sample values).
- **Predictions for C4:**
  1. **Massive `comm_fault` hijacking & false alarms:** Because the frozen models were trained to classify `added_latency` ($+5\text{ s}$) and missing packets as `comm_fault`, high link latency in C4 causes both Naive and Robust modes to classify a large fraction of `normal`, `gradual`, `rapid`, and `sensor_fault` windows as **`comm_fault`** (or **`normal`** when latency-dropped packets erase weak tilt signals).
  2. **`late_dropped` packet count:** Will be **high in C4 Robust mode** (since many packets exceed `reorder_timeout_s`), whereas `late_dropped` is $0$ by definition in Naive mode (which has no watermark and instead suffers stale/shifted window assignments and high `comm_latency_max_s`).
  3. **Missing/late data read as `"normal"`:** In C4 Robust mode, dropping late packets at the gateway watermark leaves sparse or empty windows whose physical sensor features default to `0.0`, increasing the rate at which active event windows are predicted as `"normal"` (at the operating points where `comm_fault` is thresholded) or `"comm_fault"`.

---

## 4. Which Class Suffers Most & Why

- **Pre-Registered Prediction: `gradual` (slow subsidence) suffers most across harsh packet conditions (C2, C3, C4), followed by `sensor_fault` (and `rapid` onset under C3 outage).**
- **Three Mechanistic Reasons Why `gradual` Suffers Most:**
  1. **Multi-Node Spatial Coherence & Radial Convergence Fragility:** Detecting `gradual` subsidence and separating it from `sensor_fault` relies on 4-node radial convergence (`dir_convergence_weighted_cos`, `dir_convergence_residual_m`) and 12-window trailing slopes (`{node}_long_slope_deg_s`). When packet loss, late drops, or naive clock/reorder misalignment drops 1–2 corner nodes in a window, `_fit_radial_convergence` has fewer valid rays (or misaligned rays), degrading convergence alignment and causing active `gradual` windows to be misclassified as `sensor_fault` or `normal`.
  2. **Low SNR Margin & Fallback-to-Zero Dilution:** Half of `gradual` runs have low-to-moderate SNR ($\text{SNR} < 2$), where true tilt is barely above IMU white noise ($\sim 0.19^\circ$). Missing samples default to `0.0` when a node drops out for a window, flattening the 12-window trailing slope `long_slope_max_deg_s` and pulling `gradual` probability below the v3 operating-point threshold ($\tau_{\text{basin}} = 0.343$ for RF, $0.481$ for LR), so the window reverts to `"normal"`.
  3. **Priority Override by `comm_fault`:** In the frozen models (especially `ThresholdRuleClassifier`, where `out[is_comm] = "comm_fault"` overwrites `out[is_basin] = "gradual"`), any window with $\ge 2$ missing samples (`comm_missing_frac_net >= 0.12`), burst length $\ge 2$, or latency $\ge 3.0\text{ s}$ is overwritten as `comm_fault`, directly cannibalizing `gradual` recall and inflating `gradual -> comm_fault` confusions.

---

## 5. Summary Checklist of Pre-Registered Predictions to Verify in `docs/report_packets.md`

| ID | Pre-Registered Prediction | Target Table / Verification |
|---|---|---|
| **PK1** | **LoRa Link Budget:** For the 20-byte corner payload ($\text{BW}=125\text{ kHz}, \text{CR}=4/5$), $\text{SF11}$ ($2.5\text{ s}$) and $\text{SF12}$ ($2.5\text{ s}, 5.0\text{ s}$) exceed $100\%$ total channel capacity ($G > 1$); under a strict $1\%$ duty-cycle placeholder, all SFs exceed $1\%$ at $2.5\text{ s}$ and $5.0\text{ s}$ ($\text{SF7}$ is $2.26\%$ at $2.5\text{ s}$ and $1.13\%$ at $5.0\text{ s}$), while from a channel/ALOHA collision perspective ($G < 0.25$), only **SF7 ($2.5\text{ s}, 5.0\text{ s}$) and SF8 ($5.0\text{ s}$)** are feasible. | `outputs/eval_packets/lora_link_budget.csv` |
| **PK2** | **C0 Exact Reproduction:** With `enabled: false`, every hash and metric matches the frozen v3 `test` evaluation identically (`RF episode_fa<=1`: Window Macro-F1 $= 0.6304$, Alarm Macro-F1 $= 0.6213$, Exact Run Detect $= 0.690$, FA/run $= 0.650$). | `outputs/eval_packets/packet_eval_headline.csv` & `tests/test_packets.py` |
| **PK3** | **C1 Benign Link (Naive vs. Robust):** Robust mode recovers C0 performance within $\le 0.015$ Macro-F1 and $\le 2\%$ detection rate by eliminating the $1\%$ duplicates and reordering the $2\%$ out-of-order packets; Naive mode suffers a small Macro-F1 dip and slight FA increase due to arrival-slot collisions. | C1 Naive vs. Robust rows in `packet_eval_headline.csv` |
| **PK4** | **C2 Harsh Link (Naive vs. Robust):** Both modes degrade relative to C0 due to burst loss, but **Robust mode achieves higher Window & Alarm Macro-F1, lower false alarms per hour (both Def A and Def B), higher `gradual` recall, and fewer `gradual <-> sensor_fault` / `gradual <-> comm_fault` confusions than Naive mode**. | C2 Naive vs. Robust in `packet_eval_headline.csv` & `packet_confusions.csv` |
| **PK5** | **C3 Network Outage & C4 High Latency:** C3 increases mean detection delay (`mean_delay_exact_s`) and reduces run detection during the blackout; C4 causes heavy `late_dropped` counts in Robust mode and high `comm_latency_max_s` in Naive mode, driving `comm_fault` hijacking and false alarms. | C3 & C4 rows in `packet_eval_headline.csv` & `packet_diagnostics_summary.csv` |
| **PK6** | **Class Suffering Most & Missing Data Read as `"normal"`:** `gradual` suffers the largest recall and F1 drop across harsh conditions (due to radial-convergence dropout, 12-window slope dilution, and `comm_fault` overwrite), and a substantial fraction of active event windows with missing/late data are predicted as `"normal"` (or `"comm_fault"`). | Per-class recall table & `missing_late_as_normal.csv` |
