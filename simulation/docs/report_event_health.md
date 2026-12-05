# C4 Separate Physical Event & Health Outputs — Evaluation Report (`docs/report_event_health.md`)

> [!CAUTION]
> **SYNTHETIC / SIMULATION — EXPERIMENTAL EVALUATION ONLY (NOT FIELD-VALIDATED).**
> Every threshold, hyperparameter grid, and dropout augmentation parameter in [event_health_default.yaml](../configs/event_health_default.yaml) is an engineering **`PLACEHOLDER`** selected strictly on `train`/`val` splits of frozen `datasets_v3`. All frozen baseline artifacts (`schema_v1`, `features.py`, `labels.py`, `models.py`, `alarm.py`, `packets.py`, `trained_models_v3.pkl`, and all 346 pinned hashes in `ProjectCanary-Sim`) remained strictly frozen with zero edits and zero retraining (`bad_or_missing=0`).

---

## 1. Architecture Summary (`canary_sim/event_health.py`)

Instead of forcing a single 6-class classifier to choose between physical ground movement (`gradual`, `rapid`, `abnormal_vibration`) and infrastructure/hardware problems (`sensor_fault`, `comm_fault`), C4 decomposes inference into three independent heads plus explicit telemetry observability:

1. **Physical event head (`event_class` in `{normal, gradual, rapid, abnormal_vibration}`, plus `event_hazard_score`):**
   - Uses `EVENT_FEATURE_COLUMNS` ONLY: top-3 node-permutation-invariant tilt & piezo order statistics (`r0 >= r1 >= r2`, intentionally omitting the zero-padded 4th rank `r3`), symmetric direction/radial-convergence features, and symmetric coherence features.
   - Contains **zero** `comm_*`, `*_missing_frac`, `*_latency*`, `hub_*`, `*_lidar_*`, raw per-node `{NODE_k}_*`, or `diag_*` columns, preventing packet loss or LiDAR faults from overwriting physical events.
   - Evaluated in two RF variants: **`c4_rf_vA`** (frozen `features_train.csv` only) and **`c4_rf_vB`** (adds `train`-split-only seeded 1-node and 2-node dropout copies of non-`comm_fault` windows), alongside interpretable **`c4_rule`** and linear **`c4_lr`**.
2. **Sensor health head (`sensor_health` in `{OK, SENSOR_DEGRADED}`):**
   - Uses `SENSOR_HEALTH_FEATURE_COLUMNS`: sorted hub LiDAR range/residual/staleness statistics plus **active-node-masked IMU statistics** (`missing_frac < 0.80`). When `0` IMU nodes deliver packets in a window, IMU health features become `NaN` (`node_stuck_count = 0`) so network outages never fabricate `stuck_at` or single-node IMU faults.
3. **Network health & observability (`network_health` in `{OK, NETWORK_DEGRADED, BLACKOUT}` and `event_observability` in `{OBSERVABLE, PARTIAL_COVERAGE, BLIND_BLACKOUT}`):**
   - Uses `NETWORK_HEALTH_FEATURE_COLUMNS` and deterministic blackout/partial-coverage contracts (`BLIND_BLACKOUT` when all 4 nodes are unavailable or `comm_missing_frac_net >= 0.99`, forcing `network_health = BLACKOUT` with `p_network_degraded = 1.0`).

### Validation Selection Summary (`event_health_val_selection.csv`)

| Model | Val Event Macro-F1 | Val Sensor Health F1 (Normal FPR) | Val Network Health F1 (Normal FPR) | Selected Params (`val`) |
| --- | ---: | ---: | ---: | --- |
| `c4_rule` | 0.5642 | 0.5352 (N/A) | 0.9240 (N/A) | Train quantiles + `val` grid |
| `c4_lr` | 0.5812 | 0.6345 (0.0063) | 0.9335 (0.0042) | Event `C=5.0`; Sensor `C=0.1, th=0.75`; Net `C=1.0, th=0.70` |
| `c4_rf_vA` | **0.6436** | **0.6354** (0.0034) | **0.9356** (0.0033) | Event `depth=None, leaf=3`; Sensor `th=0.60`; Net `th=0.45` |
| `c4_rf_vB` | 0.6402 | **0.6354** (0.0034) | **0.9356** (0.0033) | Event `depth=18, leaf=3` (+dropout aug); Sensor `th=0.60`; Net `th=0.45` |

---

## 2. Clean, Shifted, and Broad-Basin Cohorts (`event_health_clean_cohorts.csv`)

For frozen 6-class v3 models, any prediction of `sensor_fault` or `comm_fault` is projected to physical `event_class = normal` and mapped to `sensor_health = SENSOR_DEGRADED` or `network_health = NETWORK_DEGRADED`. All metrics are evaluated on trainable (`label != "transition"`) windows.

### Held-Out `test` Cohort (`n = 11,241` all SNR; `n = 9,266` `SNR >= 2` + non-basin)

| Model | `test` Event Macro-F1 (All SNR) | `test` Event Macro-F1 (`SNR >= 2`) | `gradual` Recall (`SNR >= 2`) | `rapid` Recall (`SNR >= 2`) | `abn_vib` Recall | `normal` False Hazard Rate | Sensor Health F1 (False Rate) | Network Health F1 (False Rate) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_threshold_rule` | 0.6026 | 0.6718 | 0.2745 | 0.5086 | 0.9980 | 0.1005 | 0.6176 (0.0016) | 0.9296 (0.0037) |
| `v3_logistic_regression` | 0.5714 | 0.5771 | 0.2685 | 0.5219 | 0.9980 | 0.3142 | 0.1844 (0.1453) | 0.8163 (0.0137) |
| `v3_random_forest` (frozen) | 0.6063 | 0.6547 | 0.2790 | 0.5429 | **1.0000** | 0.1142 | 0.5071 (0.0021) | 0.9312 (0.0042) |
| `c4_rule` | 0.5876 | 0.6666 | 0.2459 | 0.4019 | **1.0000** | 0.0395 | 0.5164 (**0.0000**) | 0.9296 (0.0037) |
| `c4_lr` | 0.5565 | 0.5545 | 0.2851 | **0.6914** | **1.0000** | 0.4353 | **0.6382** (0.0011) | 0.9408 (**0.0026**) |
| **`c4_rf_vA`** | 0.6377 | **0.7379** | 0.3213 | 0.6495 | 0.9980 | **0.0321** | 0.5995 (**0.0000**) | **0.9420** (**0.0026**) |
| **`c4_rf_vB`** | **0.6394** | 0.7313 | **0.3439** | 0.6590 | **1.0000** | 0.0526 | 0.5995 (**0.0000**) | **0.9420** (**0.0026**) |

### Generalisation Cohorts (`shifted_test`, `n = 8,431`; `broad_basin`, `n = 3,762` / `n = 1,882` `SNR >= 2`)

| Model | `shifted_test` Event Macro-F1 | `shifted_test` `normal` False Hazard | `shifted_test` Sensor Health F1 | `broad_basin` Event Macro-F1 (All) | `broad_basin` Event Macro-F1 (`SNR >= 2`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v3_threshold_rule` | 0.5423 | 0.4547 | 0.5990 | 0.4076 | 0.5454 |
| `v3_logistic_regression` | 0.5252 | 0.5600 | 0.1462 | 0.4797 | 0.5117 |
| `v3_random_forest` (frozen) | 0.5603 | 0.3256 | 0.5167 | **0.4814** | 0.5870 |
| `c4_rule` | 0.5677 | 0.2147 | 0.4803 | 0.3759 | 0.5214 |
| `c4_lr` | 0.4742 | 0.7502 | 0.5437 | 0.4761 | 0.5023 |
| **`c4_rf_vA`** | **0.6002** | **0.0498** | **0.6168** | 0.4299 | 0.5842 |
| **`c4_rf_vB`** | 0.5968 | 0.0947 | **0.6168** | 0.4520 | **0.6030** |

*Note on linear models:* Both `v3_logistic_regression` (`0.3142` `test` / `0.5600` `shifted_test`) and `c4_lr` (`0.4353` `test` / `0.7502` `shifted_test`) incur high `normal` false physical hazard rates due to balanced linear class weights across overlapping low-SNR tilt distributions; tree-based `c4_rf_vA` and `c4_rf_vB` cut `normal` false hazards by `3.5x–6.5x` on `test` and `shifted_test` relative to frozen `v3_random_forest`.

---

## 3. Compound `stress` Evaluation (`event_health_stress_compounds.csv` & `event_health_stress_fault_split.csv`)

### Compound Event + `comm_fault` (Non-Blackout vs Blackout, `stress`)

Note from `datasets_v3/manifest.csv`: `gradual|comm_fault` contains `8/15` runs with `SNR >= 2` (and `7/15` sub-noise `SNR < 2`); `rapid|comm_fault` contains `7/14` runs with `SNR >= 2`. All C4 models report `frac_blind_blackout = 1.0000` (`event_observability = BLIND_BLACKOUT`, `network_health = BLACKOUT`) on every blackout window (`67` gradual, `51` rapid, `47` `abnormal_vibration`).

| Slice (`subset`) | Metric | `v3_rule` | `v3_lr` | `v3_rf` | `c4_rule` | `c4_lr` | `c4_rf_vA` | `c4_rf_vB` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gradual\|comm_fault` (`non_blackout`, `n=301`) | Event recall (`comm` mask) | 0.0133 (0.8738) | 0.0465 (0.8638) | 0.0033 (0.9037) | 0.0532 (**0**) | **0.3654** (**0**) | 0.0399 (**0**) | 0.0532 (**0**) |
| `gradual\|comm_fault` (`non_blackout`, `n=301`) | Network recall / Joint all-3 | 0.8738 / 0 | 0.8638 / 0 | 0.9037 / 0 | 0.8738 / 0.0465 | **0.9302** / **0.3256** | 0.9070 / 0.0399 | 0.9070 / 0.0532 |
| `rapid\|comm_fault` (`non_blackout`, `n=225`) | Event recall (`comm` mask) | 0.0089 (0.8444) | 0.0933 (0.7778) | 0.0578 (0.8533) | 0.1067 (**0**) | **0.3644** (**0**) | 0.3378 (**0**) | 0.3378 (**0**) |
| `rapid\|comm_fault` (`non_blackout`, `n=225`) | Network recall / Joint all-3 | 0.8444 / 0 | 0.7778 / 0 | 0.8533 / 0 | 0.8444 / 0.1022 | **0.9156** / **0.3289** | 0.9111 / 0.3200 | 0.9111 / 0.3156 |
| `abnormal_vibration\|comm_fault` (`non_blackout`, `n=178`) | Event recall (`comm` mask) | 0.1067 (0.8933) | 0.9101 (0.0899) | 0.9213 (0.0787) | 0.9944 (**0**) | 0.9888 (**0**) | 0.9270 (**0**) | **1.0000** (**0**) |
| `abnormal_vibration\|comm_fault` (`non_blackout`, `n=178`) | Network recall / Joint all-3 | 0.8933 / 0 | 0.0899 / 0 | 0.0787 / 0 | 0.8933 / 0.8876 | **0.9213** / **0.9045** | 0.9045 / 0.8315 | 0.9045 / **0.9045** |
| Combined `partial_comm_fault` (`n=692`) | Event recall / Joint all-3 | 0.0361 / 0 | 0.2818 / 0 | 0.2543 / 0 | 0.3078 / 0.2760 | **0.5289** / **0.4783** | 0.3627 / 0.3324 | 0.3858 / 0.3540 |
| Combined `network_outage` (`n=177`) | `BLACKOUT` (`net_recall` / `blind`) | 1.0000 / 0.9322 | 0.9887 / 0.9322 | 0.9887 / 0.9322 | **1.0000** / 0.9322 | **1.0000** / 0.9322 | **1.0000** / 0.9322 | **1.0000** / 0.9322 |

*(Note: 12 windows (`6.78%`) in `network_outage` `stress` runs lie at outage boundaries with `0.5 <= overlap < 1.0`, making those 12 boundary windows `PARTIAL_COVERAGE` rather than `BLIND_BLACKOUT`; within pure `blackout_only` slices (`n=67, 51, 47`), `frac_blind_blackout = 1.0000` across all three.)*

### Compound Event + `sensor_fault` (Hub-LiDAR vs IMU Subtypes) and Dual Fault (`sensor_fault|comm_fault`)

| Slice (`n`) | Metric | `v3_rule` | `v3_lr` | `v3_rf` | `c4_rule` | `c4_lr` | `c4_rf_vA` | `c4_rf_vB` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gradual\|sensor_fault` (`379`) | Event recall / Sensor recall / Joint | 0.1530 / 0.4617 / 0 | 0.2718 / 0.3694 / 0 | 0.1741 / 0.3087 / 0 | 0.1082 / 0.3456 / 0.0132 | **0.3061** / **0.4142** / **0.1029** | 0.0976 / 0.4011 / 0.0343 | 0.1293 / 0.4011 / 0.0528 |
| `rapid\|sensor_fault` (`349`) | Event recall / Sensor recall / Joint | 0.1261 / **0.5387** / 0 | 0.4155 / 0.3037 / 0 | 0.3553 / 0.1719 / 0 | 0.2493 / 0.4441 / 0.1089 | **0.4957** / 0.5358 / **0.2693** | 0.3238 / 0.5072 / 0.1576 | 0.3610 / 0.5072 / 0.1862 |
| `abn_vib\|sensor_fault` (`230`) | Event recall / Sensor recall / Joint | 0.9957 / 0 / 0 | 0.9043 / 0.0522 / 0 | **1.0000** / 0 / 0 | **1.0000** / 0.4478 / 0.4435 | 0.9130 / **0.4870** / 0.4000 | **1.0000** / 0.4696 / **0.4652** | **1.0000** / 0.4696 / **0.4652** |
| **Subtype: `hub_lidar_fault`** (`444`) | Event recall / Sensor recall / Joint | 0.3941 / 0.3243 / 0 | 0.4820 / 0.3153 / 0 | 0.4347 / 0.2297 / 0 | 0.4144 / 0.4369 / 0.1644 | **0.5878** / **0.4459** / **0.2680** | 0.4617 / 0.4324 / 0.1869 | 0.4977 / 0.4324 / 0.2117 |
| **Subtype: `imu_fault`** (`514`) | Event recall / Sensor recall / Joint | 0.3035 / 0.4261 / 0 | **0.4708** / 0.2296 / 0 | 0.4416 / 0.1459 / 0 | 0.3385 / 0.3794 / 0.1401 | 0.4630 / **0.5019** / **0.2062** | 0.3405 / 0.4767 / 0.1790 | 0.3580 / 0.4767 / 0.1907 |
| **`sensor_fault\|comm_fault`** (`216`) | `normal` Acc / False Hazard | **0.9861** / 0.0139 | 0.9676 / 0.0324 | 0.9815 / 0.0185 | 0.9583 / 0.0417 | 0.8472 / 0.1528 | 0.9167 / 0.0833 | 0.9074 / 0.0926 |
| **`sensor_fault\|comm_fault`** (`216`) | Sensor recall / Net recall / **Joint all-3** | 0.0278 / 0.9444 / **0** | 0.1296 / 0.8241 / **0** | 0.0093 / 0.9676 / **0** | 0.2593 / 0.9444 / 0.2500 | **0.5046** / **0.9815** / 0.4074 | 0.4213 / 0.9676 / **0.4213** | 0.4213 / 0.9676 / **0.4213** |

---

## 4. Packet-Layer Replay Across `C0–C4` (`event_health_packet_conditions.csv`)

Replayed over all 120 frozen `test` run specs (`11,241` trainable windows per condition/mode).

| Condition (`mode`) | Model | Event Macro-F1 | `gradual` (`SNR >= 2`) | `rapid` (`SNR >= 2`) | `abn_vib` | `comm` Mask Rate (Events) | `normal` False Hazard | `normal` False Sensor | Network Degraded+Blackout |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` (`flag_off`) | `v3_random_forest` | 0.6063 | 0.2790 | 0.5429 | **1.0000** | 0.0013 | 0.1142 | 0.0021 | 0.0459 |
| `C0` (`flag_off`) | `c4_rf_vA` / `c4_rf_vB` | 0.6377 / **0.6394** | 0.3213 / **0.3439** | 0.6495 / **0.6590** | 0.9980 / **1.0000** | **0** / **0** | **0.0321** / 0.0526 | **0** / **0** | 0.0463 / 0.0463 |
| `C1` (`naive`) | `v3_random_forest` | 0.6025 | 0.2534 | 0.5048 | **1.0000** | 0.0460 | 0.0805 | 0.0016 | 0.1435 |
| `C1` (`naive`) | `c4_rf_vA` / `c4_rf_vB` | 0.6375 / **0.6389** | 0.3243 / **0.3575** | 0.6476 / **0.6571** | 0.9980 / **1.0000** | **0** / **0** | **0.0300** / 0.0500 | **0** / **0** | 0.0882 / 0.0882 |
| `C1` (`robust`) | `v3_random_forest` | 0.6043 | 0.2790 | 0.5429 | **1.0000** | 0.0040 | 0.1053 | 0.0021 | 0.0494 |
| `C1` (`robust`) | `c4_rf_vA` / `c4_rf_vB` | 0.6327 / **0.6378** | 0.3122 / **0.3514** | 0.6419 / **0.6667** | 0.9980 / **1.0000** | **0** / **0** | **0.0279** / 0.0474 | **0** / **0** | 0.0472 / 0.0472 |
| `C2` (`naive`) | `v3_random_forest` | 0.4800 | 0.0407 | 0.0171 | 0.9920 | 0.7811 | 0.0084 | **0** | 0.9092 |
| `C2` (`naive`) | `c4_rf_vA` / `c4_rf_vB` | 0.6310 / **0.6340** | 0.3499 / **0.3891** | 0.5771 / **0.5867** | 0.9980 / **1.0000** | **0** / **0** | 0.0332 / 0.0463 | 0.0058 / 0.0058 | 0.8541 / 0.8541 |
| `C2` (`robust`) | `v3_random_forest` | 0.5393 | 0.1101 | 0.2305 | 0.9861 | 0.5573 | 0.0221 | **0** | 0.6635 |
| `C2` (`robust`) | `c4_rf_vA` / `c4_rf_vB` | 0.6301 / **0.6325** | 0.3213 / **0.3544** | **0.5962** / 0.5867 | 0.9980 / **1.0000** | **0** / **0** | **0.0226** / 0.0358 | **0** / **0** | 0.5310 / 0.5310 |
| `C3` (`naive`) | `v3_random_forest` | 0.5738 | 0.2066 | 0.4000 | 0.9323 | 0.2748 | 0.0726 | 0.0016 | 0.2774 |
| `C3` (`naive`) | `c4_rf_vA` / `c4_rf_vB` | 0.6035 / **0.6043** | 0.2760 / **0.2836** | 0.5086 / **0.5257** | 0.9323 / 0.9323 | **0** / **0** | **0.0195** / 0.0358 | **0** / **0** | 0.2421 / 0.2421 |
| `C3` (`robust`) | `v3_random_forest` | 0.5769 | 0.2081 | 0.4324 | 0.9323 | 0.2478 | 0.0900 | 0.0026 | 0.2271 |
| `C3` (`robust`) | `c4_rf_vA` / `c4_rf_vB` | 0.6017 / **0.6034** | 0.2624 / **0.2805** | 0.5162 / **0.5333** | 0.9323 / 0.9323 | **0** / **0** | **0.0237** / 0.0363 | **0** / **0** | 0.2247 / 0.2247 |
| `C4` (`naive`) | `v3_random_forest` | 0.4631 | 0.0000 | 0.0000 | 0.9801 | 0.8361 | **0** | **0** | 0.9558 |
| `C4` (`naive`) | `c4_rf_vA` / `c4_rf_vB` | **0.6306** / 0.6281 | 0.3394 / **0.3710** | **0.6057** / 0.5962 | 0.9841 / **0.9900** | **0** / **0** | 0.0284 / 0.0416 | 0.0005 / 0.0005 | 0.9996 / 0.9996 |
| `C4` (`robust`) | `v3_random_forest` | 0.4505 | 0.0000 | 0.0000 | 0.8805 | 0.8528 | **0** | **0** | 0.9577 |
| `C4` (`robust`) | `c4_rf_vA` / `c4_rf_vB` | 0.6086 / **0.6167** | 0.3167 / **0.3620** | **0.4724** / 0.4629 | 0.9681 / **0.9920** | **0** / **0** | 0.0226 / 0.0300 | 0.0016 / 0.0016 | 0.9950 / 0.9950 |

*(Full 7-model rows across `c4_rule`, `c4_lr`, `v3_threshold_rule`, and `v3_logistic_regression` are saved in gitignored `outputs/eval_event_health/event_health_packet_conditions.md`.)*

---

## 5. Pre-Registered Hypothesis Verdicts (`EH1–EH6`)

| ID | Verdict | Summary of Observed Evidence |
| --- | --- | --- |
| **`EH1`** | **Partially Confirmed** | `c4_rf_vA` (`0.6377` / `0.7379` `SNR >= 2`) and `c4_rf_vB` (`0.6394` / `0.7313` `SNR >= 2`) outperform `v3_random_forest` (`0.6063` / `0.6547`) on clean `test` and cut `normal` false physical hazards by `>2x–3.5x` (`0.0321`/`0.0526` vs `0.1142`), with `network_health` F1 `0.9420` (`0.0026` normal FPR) and `sensor_health` `0.0000` normal FPR. `sensor_health` F1 (`0.5995` RF / `0.6382` LR) beats `v3_rf` (`0.5071`) cleanly but stops below the pre-registered `0.70` bar because small IMU `bias_step`/`slow_drift` faults overlap baseline `0.19°` IMU noise. |
| **`EH2`** | **Partially Confirmed** | `comm_fault` overwrites drop from `85.3%–90.4%` (`v3_rf` on `gradual|comm_fault`, `rapid|comm_fault`) to `0.00%` in all C4 models. Non-blackout RF gains `+28.0 pp` on `rapid|comm_fault` (`0.3378` vs `0.0578`), reaches `1.0000` on `abnormal_vibration|comm_fault` (`+7.9 pp` vs `v3_rf`, `+89.3 pp` vs `v3_rule`), and lifts combined `partial_comm_fault` (`n=692`) from `0.2543` -> `0.3858` (`+13.15 pp` vs `v3_rf`, `+34.97 pp` vs `v3_rule`, slightly shy of the `+15 pp` `v3_rf` bar mainly due to `7/15` sub-noise `SNR < 2` `gradual\|comm_fault` runs) while flagging `network_health != OK` on `90.45%–91.11%`. `blackout_only` windows surface `BLIND_BLACKOUT` and `BLACKOUT` on `100.0%`. |
| **`EH3`** | **Confirmed (with IMU-channel caveat)** | Joint 3-head correctness improves from `0.0000` (all frozen v3 models) to `0.4652` (`abn_vib|sensor_fault`), `0.2117` (`hub_lidar_fault`), and `0.1907` (`imu_fault`) in `c4_rf_vB`, doubling-to-tripling `sensor_health_recall` (`0.4324`/`0.4767` vs `0.2297`/`0.1459`) while preserving `0%` `sensor_fault` masking. As warned in `EH3`, when an IMU tilt fault directly corrupts the tilt channel during `gradual|sensor_fault` (`8/15` runs `SNR < 2`), event-only RF recall drops (`0.3580` vs `0.4416` on `imu_fault`). |
| **`EH4`** | **Confirmed** | On `sensor_fault\|comm_fault` (`n=216`), all frozen 6-class v3 models achieve `0.0000` joint all-3 accuracy, whereas `c4_rf_vA/B` achieve **`0.4213`** joint accuracy (`42.13%` sensor health + `96.76%` network health simultaneously) and keep physical `event_class = normal` on `91.67%` / `90.74%`. |
| **`EH5`** | **Partially Confirmed (near threshold on `normal` FPR)** | Across `C1–C4`, C4 eliminates `comm_fault` event hijacking (`55.7%–85.3%` in `v3_rf` -> `0.00%`), restores `C4 Robust` `event_macro_f1` (`0.6167` vs `0.4505`, recovering `gradual` `0.0000 -> 0.3620` and `rapid` `0.0000 -> 0.4629`), keeps `normal` false `SENSOR_DEGRADED <= 0.0058`, and surfaces `0.9950` `network_health != OK` on `C4 Robust`. `normal` false physical hazard rate for `c4_rf_vA` (`0.0195–0.0321`) stays `3.5x–5.8x` below `C0` `v3_rf` (`0.1142`) and is `<= 0.0300` on every lossy arm except `C0` (`0.0321`) and `C2 naive` (`0.0332`); `c4_rf_vB` sits at `0.0300–0.0526`. Note also that `C2` (`15%` burst loss on all nodes) triggers more `network_health` flags (`53.1%–85.4%`) than `C3` (`22.5%–24.2%`, 1 dead node + lighter background loss). |
| **`EH6`** | **Confirmed** | `c4_rf_vB` stays within `+0.0017` (`-0.0066` `SNR >= 2`) of `c4_rf_vA` on `test`, lifts `broad_basin` (`0.6030` vs `0.5842`), `partial_comm_fault` (`0.3858` vs `0.3627`), `C2 naive` `gradual` (`0.3891` vs `0.3499`), and `C4 robust` `gradual` (`0.3620` vs `0.3167`) at a modest `+0.007–0.020` `normal` false-hazard cost. Permutation, timestamp-shift, determinism, and split-leakage checks all pass in `tests/test_event_health.py`. |
