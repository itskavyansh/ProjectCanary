import { useMemo, useState } from "react";
import { Check, Copy, FileCheck2, GitCompare, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  ProvenanceHashEntry,
  SimProvenanceAndVersionsData,
} from "../types/simulation";

type ComparisonView = "v2_v3" | "v3_c4" | "v3_c8" | "c2_b3";
type ProvenanceScopeFilter =
  | "all"
  | "product_config"
  | "frozen_model"
  | "frozen_dataset"
  | "stage3_report";

const MODEL_NAMES: Record<string, string> = {
  threshold_rule: "Threshold Rule",
  logistic_regression: "Logistic Regression",
  random_forest: "Random Forest",
  v3_threshold_rule: "v3 Threshold Rule",
  v3_random_forest: "v3 Random Forest",
  c4_rule: "C4 Decoupled Rule",
  c4_rf_vA: "C4 RF vA",
  c4_rf_vB: "C4 RF vB",
};

const SCOPE_LABELS: Record<string, string> = {
  product_config: "Config",
  frozen_model: "Frozen Model",
  frozen_dataset: "Frozen Dataset",
  stage3_report: "Stage 3 Report",
  frozen_bundle: "Frozen Bundle",
};

const STATUS_BADGE_CLASS: Record<string, string> = {
  SYNTHETIC_FROZEN:
    "bg-[var(--brand-teal-bg)] text-[var(--brand-teal)] border-[var(--brand-teal)]",
  STAGE3_SYNTHETIC:
    "bg-[var(--surface)] text-[var(--brand-green)] border-[var(--brand-green)]",
  BENCH_BASELINE_ONLY:
    "bg-[var(--status-warning-bg)] text-[var(--status-warning)] border-[var(--status-warning-border)]",
  BLOCKED_ON_HARDWARE_LOGS:
    "bg-[var(--alert-critical-bg)] text-[var(--alert-critical-text)] border-[var(--alert-critical-border)]",
};

function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
  return v.toFixed(digits);
}

function fmtSigned(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
  const sign = v > 0 ? "+" : "";
  return `${sign}${v.toFixed(digits)}`;
}

function fmtBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export function SimulationProvenanceSection({
  data,
}: {
  data: SimProvenanceAndVersionsData;
}) {
  const [compView, setCompView] = useState<ComparisonView>("v2_v3");
  const [v23Split, setV23Split] = useState<string>("broad_basin");
  const [v23Regime, setV23Regime] = useState<string>("episode_fa<=1 (k=3,m=3)");
  const [scopeFilter, setScopeFilter] = useState<ProvenanceScopeFilter>("all");
  const [copiedPath, setCopiedPath] = useState<string | null>(null);

  const hashes = data.provenance_hashes;
  const comparisons = data.version_comparisons;

  const allHashEntries: ProvenanceHashEntry[] = useMemo(
    () => [
      ...hashes.product_configs,
      ...hashes.frozen_models_and_operating_points,
      ...hashes.frozen_datasets_v3,
      ...hashes.stage3_reports_and_bundle.reports,
      hashes.stage3_reports_and_bundle.frozen_diagnostics_bundle,
    ],
    [hashes]
  );

  const filteredHashes = useMemo(() => {
    if (scopeFilter === "all") return allHashEntries;
    if (scopeFilter === "stage3_report") {
      return allHashEntries.filter(
        (e) => e.scope === "stage3_report" || e.scope === "frozen_bundle"
      );
    }
    return allHashEntries.filter((e) => e.scope === scopeFilter);
  }, [allHashEntries, scopeFilter]);

  const v23AllRows = useMemo(
    () =>
      comparisons.v2_vs_v3.all_snr_paired.filter(
        (r) => r.split === v23Split && r.regime === v23Regime
      ),
    [comparisons.v2_vs_v3.all_snr_paired, v23Split, v23Regime]
  );

  const v23Snr2Rows = useMemo(
    () =>
      comparisons.v2_vs_v3.snr_gt_2_paired.filter(
        (r) => r.split === v23Split && r.regime === v23Regime
      ),
    [comparisons.v2_vs_v3.snr_gt_2_paired, v23Split, v23Regime]
  );

  const v23ChartData = useMemo(
    () =>
      v23AllRows.map((r) => ({
        model: MODEL_NAMES[r.model] || r.model,
        "v2 (old features)": r.v2_alarm_macro_f1,
        "v3 (new features)": r.v3_alarm_macro_f1,
        "v2 Detect Rate": r.v2_detect_rate,
        "v3 Detect Rate": r.v3_detect_rate,
      })),
    [v23AllRows]
  );

  const c4PacketChartData = useMemo(() => {
    const conds: Array<[string, string]> = [
      ["C0", "flag_off"],
      ["C1", "robust"],
      ["C2", "robust"],
      ["C3", "robust"],
      ["C4", "robust"],
    ];
    return conds.map(([cond, mode]) => {
      const sub = comparisons.v3_vs_c4_decoupled.packet_conditions.filter(
        (r) => r.condition === cond && r.gateway_mode === mode
      );
      const v3Rf = sub.find((r) => r.model === "v3_random_forest");
      const c4Vb = sub.find((r) => r.model === "c4_rf_vB");
      const v3Th = sub.find((r) => r.model === "v3_threshold_rule");
      return {
        condition: `${cond} (${mode})`,
        "v3 Threshold Rule": v3Th?.event_macro_f1 ?? 0,
        "v3 Random Forest": v3Rf?.event_macro_f1 ?? 0,
        "C4 RF vB (Decoupled)": c4Vb?.event_macro_f1 ?? 0,
      };
    });
  }, [comparisons.v3_vs_c4_decoupled.packet_conditions]);

  const c8ChartData = useMemo(() => {
    const targets = new Set([
      "test:C0:flag_off",
      "test:C1:robust",
      "test:C2:robust",
      "test:C3:robust",
      "shifted_test:native:flag_off",
      "stress:native:flag_off",
    ]);
    return comparisons.v3_baseline_vs_c8_experimental.paired_rows
      .filter((r) => targets.has(`${r.cohort}:${r.condition}:${r.gateway_mode}`))
      .map((r) => ({
        label:
          r.cohort === "test" ? `${r.condition} (${r.gateway_mode})` : r.cohort,
        "Baseline Detect Rate": r.baseline_detect_rate,
        "C8 Detect Rate (Experimental)": r.c8_detect_rate,
        "Baseline False ALERT/h (scaled /20)": Number(
          (r.baseline_false_alert_sensor_h / 20).toFixed(4)
        ),
        "C8 False ALERT/h (scaled /20)": Number(
          (r.c8_false_alert_sensor_h / 20).toFixed(4)
        ),
      }));
  }, [comparisons.v3_baseline_vs_c8_experimental.paired_rows]);

  const driftChartData = useMemo(
    () =>
      comparisons.c2_physics_and_b3_realism.correlated_drift_sweep.map((r) => ({
        pattern: r.pattern
          .replace("parallel_drift_", "Parallel ")
          .replace("converging_gradual_basin_", "Converging "),
        "v3 RF Hazard Rate": r.v3_rf_hazard_rate,
        "C2 INCONSISTENT Rate": r.c2_inconsistent_rate,
        "C2 CONSISTENT Rate": r.c2_consistent_rate,
        "B4 Parallel-Drift Flag": r.drift_parallel_rate,
      })),
    [comparisons.c2_physics_and_b3_realism.correlated_drift_sweep]
  );

  async function handleCopyHash(path: string, sha256: string) {
    try {
      await navigator.clipboard.writeText(sha256);
      setCopiedPath(path);
      window.setTimeout(() => {
        setCopiedPath((prev) => (prev === path ? null : prev));
      }, 1500);
    } catch {
      setCopiedPath(null);
    }
  }

  return (
    <div className="space-y-8">
      <p
        data-testid="start-here-provenance"
        className="rounded-lg border border-[var(--border)] bg-[var(--surface-alt)] px-4 py-2.5 text-xs font-medium text-[var(--text-primary)]"
      >
        <strong className="font-bold text-[var(--brand-green)]">
          Start here:
        </strong>{" "}
        Check the 4 Evidence Boundary cards to separate frozen synthetic v2/v3
        benchmarks, Stage 3 experimental diagnostics, and bench hardware noise,
        then switch the Side-by-Side Version Comparison views and expand the
        SHA-256 registry at the bottom.
      </p>

      {/* Evidence Boundary Cards */}
      <section className="panel-surface rounded-2xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <p className="eyebrow">Evidence Scope &amp; Calibration Status</p>
            <h2 className="section-title mt-1">
              Synthetic Benchmarks vs. Stage 3 Extensions vs. Bench Hardware
            </h2>
          </div>
          <span className="rounded-md border border-[var(--border)] bg-[var(--surface-alt)] px-3 py-1 font-mono text-xs font-semibold text-[var(--text-primary)]">
            {data.banner}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {data.evidence_boundaries.map((item) => (
            <article
              key={item.id}
              className="rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-4 space-y-2"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-[var(--text-primary)]">
                  {item.title}
                </h3>
                <span
                  className={`rounded-full border px-2.5 py-0.5 font-mono text-[0.65rem] font-bold ${
                    STATUS_BADGE_CLASS[item.status_tag] ??
                    "border-[var(--border)] bg-[var(--surface)] text-[var(--text-primary)]"
                  }`}
                >
                  {item.status_tag}
                </span>
              </div>
              <p className="font-mono text-[0.7rem] text-[var(--brand-teal)]">
                {item.scope}
              </p>
              <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                {item.summary}
              </p>
              <p className="rounded border-l-4 border-l-[var(--status-warning)] bg-[var(--surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)]">
                <strong>Boundary:</strong> {item.limitation}
              </p>
            </article>
          ))}
        </div>
      </section>

      {/* Side-by-Side Version Comparison */}
      <section className="panel-surface rounded-2xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-2.5">
            <GitCompare
              className="mt-0.5 h-5 w-5 shrink-0 text-[var(--brand-teal)]"
              aria-hidden="true"
            />
            <div>
              <p className="eyebrow">Side-by-Side Version Comparison</p>
              <h2 className="section-title mt-0.5">
                Evolution Across v2, v3, Stage 3 C4/C2/B3-B5, and Experimental C8
              </h2>
            </div>
          </div>

          <div
            role="group"
            aria-label="Version comparison selector"
            className="flex flex-wrap gap-1.5"
          >
            {(
              [
                ["v2_v3", "v2 vs v3 Features"],
                ["v3_c4", "v3 vs C4 Decoupled"],
                ["v3_c8", "v3 vs Experimental C8"],
                ["c2_b3", "C2 & B3-B5 Drift"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                aria-pressed={compView === key}
                onClick={() => setCompView(key)}
                className={`rounded-lg px-3 py-1.5 font-mono text-xs font-bold transition ${
                  compView === key
                    ? "bg-[var(--brand-green)] text-white shadow-xs"
                    : "border border-[var(--border)] bg-[var(--surface-alt)] text-[var(--text-primary)] hover:bg-[var(--surface-muted)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Panel 1: v2 vs v3 */}
        {compView === "v2_v3" && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-end justify-between gap-4 rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-3.5">
              <div className="flex flex-wrap gap-3">
                <label className="block">
                  <span className="eyebrow mb-1 block">Cohort Split</span>
                  <select
                    value={v23Split}
                    onChange={(e) => setV23Split(e.target.value)}
                    className="rounded-lg border border-[var(--input-border)] bg-[var(--input-bg)] px-3 py-1.5 font-mono text-xs font-semibold text-[var(--input-text)]"
                  >
                    <option value="broad_basin">broad_basin (40 runs)</option>
                    <option value="test">test (120 runs)</option>
                    <option value="shifted_test">shifted_test (90 runs)</option>
                    <option value="stress">stress (100 runs)</option>
                  </select>
                </label>

                <label className="block">
                  <span className="eyebrow mb-1 block">Operating Regime</span>
                  <select
                    value={v23Regime}
                    onChange={(e) => setV23Regime(e.target.value)}
                    className="rounded-lg border border-[var(--input-border)] bg-[var(--input-bg)] px-3 py-1.5 font-mono text-xs font-semibold text-[var(--input-text)]"
                  >
                    <option value="episode_fa<=1 (k=3,m=3)">
                      episode_fa&lt;=1 (k=3, m=3)
                    </option>
                    <option value="raw (k=1)">raw (k=1)</option>
                  </select>
                </label>
              </div>
              <span className="font-mono text-[0.7rem] text-[var(--text-muted)]">
                Sources: {comparisons.v2_vs_v3.source_files.join(" · ")}
              </span>
            </div>

            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={v23ChartData}
                  margin={{ top: 10, right: 20, left: 0, bottom: 8 }}
                >
                  <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
                  <XAxis
                    dataKey="model"
                    tick={{ fontSize: 11, fill: "var(--chart-labels)" }}
                  />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fontSize: 11, fill: "var(--chart-labels)" }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--chart-tooltip-bg)",
                      borderColor: "var(--chart-tooltip-border)",
                      color: "var(--chart-tooltip-text)",
                    }}
                  />
                  <Legend />
                  <Bar
                    dataKey="v2 (old features)"
                    fill="var(--chart-series-4)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="v3 (new features)"
                    fill="var(--chart-series-1)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="v2 Detect Rate"
                    fill="var(--chart-series-5)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="v3 Detect Rate"
                    fill="var(--chart-series-3)"
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto rounded-xl border border-[var(--table-border)]">
              <table className="w-full text-left text-xs">
                <thead className="bg-[var(--table-header-bg)] font-mono text-[0.68rem] uppercase text-[var(--table-header-text)]">
                  <tr>
                    <th className="px-3 py-2.5">Model ({v23Split})</th>
                    <th className="px-3 py-2.5">v2 Alarm F1</th>
                    <th className="px-3 py-2.5">v3 Alarm F1</th>
                    <th className="px-3 py-2.5">Delta F1</th>
                    <th className="px-3 py-2.5">v2 Detect</th>
                    <th className="px-3 py-2.5">v3 Detect</th>
                    <th className="px-3 py-2.5">Delta Detect</th>
                    <th className="px-3 py-2.5">SNR&gt;=2 Grad-SF Conf (v2-&gt;v3)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--table-border)] font-mono">
                  {v23AllRows.map((row) => {
                    const s2 = v23Snr2Rows.find((r) => r.model === row.model);
                    return (
                      <tr
                        key={`${row.split}-${row.regime}-${row.model}`}
                        className="bg-[var(--table-row-bg)] hover:bg-[var(--surface-alt)]"
                      >
                        <td className="px-3 py-2 font-sans font-bold text-[var(--text-primary)]">
                          {MODEL_NAMES[row.model] || row.model}
                        </td>
                        <td className="px-3 py-2">{fmt(row.v2_alarm_macro_f1, 4)}</td>
                        <td className="px-3 py-2 font-bold text-[var(--brand-green)]">
                          {fmt(row.v3_alarm_macro_f1, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {fmtSigned(row.delta_alarm_macro_f1, 4)}
                        </td>
                        <td className="px-3 py-2">{fmt(row.v2_detect_rate, 3)}</td>
                        <td className="px-3 py-2 font-bold text-[var(--brand-teal)]">
                          {fmt(row.v3_detect_rate, 3)}
                        </td>
                        <td className="px-3 py-2">
                          {fmtSigned(row.delta_detect_rate, 3)}
                        </td>
                        <td className="px-3 py-2">
                          {s2
                            ? `${s2.v2_gradual_sf_confusions} -> ${s2.v3_gradual_sf_confusions} (${fmtSigned(s2.delta_gradual_sf_confusions, 0)})`
                            : "N/A (stress has mixed combos)"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <p className="rounded-lg border-l-4 border-l-[var(--status-warning)] bg-[var(--status-warning-bg)] px-3 py-2 text-xs text-[var(--text-primary)]">
              <strong>Caveat:</strong> {comparisons.v2_vs_v3.caveat}
            </p>
          </div>
        )}

        {/* Panel 2: v3 vs C4 Decoupled */}
        {compView === "v3_c4" && (
          <div className="space-y-5">
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={c4PacketChartData}
                  margin={{ top: 10, right: 20, left: 0, bottom: 8 }}
                >
                  <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
                  <XAxis
                    dataKey="condition"
                    tick={{ fontSize: 11, fill: "var(--chart-labels)" }}
                  />
                  <YAxis
                    domain={[0, 0.8]}
                    tick={{ fontSize: 11, fill: "var(--chart-labels)" }}
                    label={{
                      value: "4-Class Physical Event Macro-F1",
                      angle: -90,
                      position: "insideLeft",
                      style: { fill: "var(--chart-labels)", fontSize: 11 },
                    }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--chart-tooltip-bg)",
                      borderColor: "var(--chart-tooltip-border)",
                      color: "var(--chart-tooltip-text)",
                    }}
                  />
                  <Legend />
                  <Bar
                    dataKey="v3 Threshold Rule"
                    fill="var(--chart-series-4)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="v3 Random Forest"
                    fill="var(--chart-series-3)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="C4 RF vB (Decoupled)"
                    fill="var(--chart-series-1)"
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto rounded-xl border border-[var(--table-border)]">
              <table className="w-full text-left text-xs">
                <thead className="bg-[var(--table-header-bg)] font-mono text-[0.68rem] uppercase text-[var(--table-header-text)]">
                  <tr>
                    <th className="px-3 py-2.5">Packet Condition</th>
                    <th className="px-3 py-2.5">Model</th>
                    <th className="px-3 py-2.5">Event Macro-F1</th>
                    <th className="px-3 py-2.5">Gradual SNR&gt;=2</th>
                    <th className="px-3 py-2.5">Rapid SNR&gt;=2</th>
                    <th className="px-3 py-2.5">Comm-Mask Rate on Events</th>
                    <th className="px-3 py-2.5">Normal False Hazard</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--table-border)] font-mono">
                  {comparisons.v3_vs_c4_decoupled.packet_conditions
                    .filter((r) =>
                      [
                        "v3_threshold_rule",
                        "v3_random_forest",
                        "c4_rule",
                        "c4_rf_vB",
                      ].includes(r.model)
                    )
                    .map((r) => (
                      <tr
                        key={`${r.condition}-${r.gateway_mode}-${r.model}`}
                        className="bg-[var(--table-row-bg)] hover:bg-[var(--surface-alt)]"
                      >
                        <td className="px-3 py-2 font-bold">
                          {r.condition} ({r.gateway_mode})
                        </td>
                        <td className="px-3 py-2 font-sans font-semibold text-[var(--text-primary)]">
                          {MODEL_NAMES[r.model] || r.model}
                        </td>
                        <td className="px-3 py-2 font-bold text-[var(--brand-green)]">
                          {fmt(r.event_macro_f1, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.gradual_recall_snr_ge2, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.rapid_recall_snr_ge2, 4)}
                        </td>
                        <td
                          className={`px-3 py-2 font-bold ${
                            r.comm_mask_rate_on_events > 0.1
                              ? "text-[var(--status-danger)]"
                              : "text-[var(--brand-teal)]"
                          }`}
                        >
                          {fmt(r.comm_mask_rate_on_events, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.normal_false_hazard_rate, 4)}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>

            <details className="rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-3.5">
              <summary className="cursor-pointer font-mono text-xs font-bold text-[var(--text-primary)]">
                How do clean cohorts and compound stress pairs (e.g., gradual|comm_fault, gradual|sensor_fault) compare between v3 RF and C4?
              </summary>
              <div className="mt-3 overflow-x-auto rounded-xl border border-[var(--table-border)]">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[var(--table-header-bg)] font-mono text-[0.68rem] uppercase text-[var(--table-header-text)]">
                    <tr>
                      <th className="px-3 py-2">Compound Label Set</th>
                      <th className="px-3 py-2">Model</th>
                      <th className="px-3 py-2">Windows</th>
                      <th className="px-3 py-2">Event Recall / Acc</th>
                      <th className="px-3 py-2">Comm Mask Rate</th>
                      <th className="px-3 py-2">Sensor Health Recall</th>
                      <th className="px-3 py-2">Network Health Recall</th>
                      <th className="px-3 py-2">Joint All-3 Correct</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--table-border)] font-mono">
                    {comparisons.v3_vs_c4_decoupled.compound_stress.map((r) => (
                      <tr
                        key={`${r.label_set}-${r.model}`}
                        className="bg-[var(--table-row-bg)] hover:bg-[var(--surface-alt)]"
                      >
                        <td className="px-3 py-2 font-bold">{r.label_set}</td>
                        <td className="px-3 py-2 font-sans font-semibold text-[var(--text-primary)]">
                          {MODEL_NAMES[r.model] || r.model}
                        </td>
                        <td className="px-3 py-2">{r.n_windows}</td>
                        <td className="px-3 py-2 font-bold">
                          {fmt(r.event_acc_or_recall, 4)}
                        </td>
                        <td className="px-3 py-2">{fmt(r.comm_mask_rate, 4)}</td>
                        <td className="px-3 py-2">
                          {fmt(r.sensor_health_recall, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.network_health_recall, 4)}
                        </td>
                        <td className="px-3 py-2 font-bold text-[var(--brand-teal)]">
                          {fmt(r.joint_all_3_correct, 4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>

            <p className="rounded-lg border-l-4 border-l-[var(--status-warning)] bg-[var(--status-warning-bg)] px-3 py-2 text-xs text-[var(--text-primary)]">
              <strong>Caveat:</strong> {comparisons.v3_vs_c4_decoupled.caveat}
            </p>
          </div>
        )}

        {/* Panel 3: v3 Baseline vs Experimental C8 */}
        {compView === "v3_c8" && (
          <div className="space-y-5">
            <div className="rounded-xl border border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] p-3.5 text-xs text-[var(--text-primary)] flex items-start gap-2.5">
              <ShieldAlert
                className="mt-0.5 h-4 w-4 shrink-0 text-[var(--status-warning)]"
                aria-hidden="true"
              />
              <div>
                <strong>Experimental Policy Notice (Not Deployed on Default /simulation):</strong>{" "}
                {comparisons.v3_baseline_vs_c8_experimental.caveat}
              </div>
            </div>

            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={c8ChartData}
                  margin={{ top: 10, right: 20, left: 0, bottom: 8 }}
                >
                  <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 11, fill: "var(--chart-labels)" }}
                  />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fontSize: 11, fill: "var(--chart-labels)" }}
                    label={{
                      value: "Detection Rate / Scaled False ALERT",
                      angle: -90,
                      position: "insideLeft",
                      style: { fill: "var(--chart-labels)", fontSize: 11 },
                    }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--chart-tooltip-bg)",
                      borderColor: "var(--chart-tooltip-border)",
                      color: "var(--chart-tooltip-text)",
                    }}
                  />
                  <Legend />
                  <Bar
                    dataKey="Baseline Detect Rate"
                    fill="var(--chart-series-3)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="C8 Detect Rate (Experimental)"
                    fill="var(--chart-series-1)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="Baseline False ALERT/h (scaled /20)"
                    fill="var(--status-danger)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="C8 False ALERT/h (scaled /20)"
                    fill="var(--chart-series-4)"
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto rounded-xl border border-[var(--table-border)]">
              <table className="w-full text-left text-xs">
                <thead className="bg-[var(--table-header-bg)] font-mono text-[0.68rem] uppercase text-[var(--table-header-text)]">
                  <tr>
                    <th className="px-3 py-2.5">Cohort / Condition</th>
                    <th className="px-3 py-2.5">Base Detect</th>
                    <th className="px-3 py-2.5">C8 Detect</th>
                    <th className="px-3 py-2.5">Delta (pp)</th>
                    <th className="px-3 py-2.5">Base FA/sensor-h</th>
                    <th className="px-3 py-2.5">C8 FA/sensor-h</th>
                    <th className="px-3 py-2.5">C8 False WATCH/h</th>
                    <th className="px-3 py-2.5">Delay Base -&gt; C8 (s)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--table-border)] font-mono">
                  {comparisons.v3_baseline_vs_c8_experimental.paired_rows.map(
                    (r) => (
                      <tr
                        key={`${r.cohort}-${r.condition}-${r.gateway_mode}`}
                        className="bg-[var(--table-row-bg)] hover:bg-[var(--surface-alt)]"
                      >
                        <td className="px-3 py-2 font-bold">
                          {r.cohort} · {r.condition} ({r.gateway_mode})
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.baseline_detect_rate, 3)}
                        </td>
                        <td className="px-3 py-2 font-bold text-[var(--brand-teal)]">
                          {fmt(r.c8_detect_rate, 3)}
                        </td>
                        <td className="px-3 py-2 font-bold text-[var(--status-danger)]">
                          {fmtSigned(r.delta_detect_pp, 1)} pp
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.baseline_false_alert_sensor_h, 2)}
                        </td>
                        <td className="px-3 py-2 font-bold text-[var(--brand-green)]">
                          {fmt(r.c8_false_alert_sensor_h, 2)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.c8_false_watch_sensor_h, 2)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.baseline_delay_s, 1)} -&gt;{" "}
                          {fmt(r.c8_delay_s, 1)}
                        </td>
                      </tr>
                    )
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Panel 4: C2 Physics Monitor & B3-B5 Drift/Realism */}
        {compView === "c2_b3" && (
          <div className="space-y-5">
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={driftChartData}
                  margin={{ top: 10, right: 20, left: 0, bottom: 8 }}
                >
                  <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
                  <XAxis
                    dataKey="pattern"
                    tick={{ fontSize: 10, fill: "var(--chart-labels)" }}
                  />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fontSize: 11, fill: "var(--chart-labels)" }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--chart-tooltip-bg)",
                      borderColor: "var(--chart-tooltip-border)",
                      color: "var(--chart-tooltip-text)",
                    }}
                  />
                  <Legend />
                  <Bar
                    dataKey="v3 RF Hazard Rate"
                    fill="var(--status-danger)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="C2 INCONSISTENT Rate"
                    fill="var(--chart-series-4)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="C2 CONSISTENT Rate"
                    fill="var(--brand-green)"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="B4 Parallel-Drift Flag"
                    fill="var(--chart-series-1)"
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto rounded-xl border border-[var(--table-border)]">
              <table className="w-full text-left text-xs">
                <thead className="bg-[var(--table-header-bg)] font-mono text-[0.68rem] uppercase text-[var(--table-header-text)]">
                  <tr>
                    <th className="px-3 py-2.5">Pattern</th>
                    <th className="px-3 py-2.5">Windows</th>
                    <th className="px-3 py-2.5">v3 RF Hazard</th>
                    <th className="px-3 py-2.5">C4 RF Hazard</th>
                    <th className="px-3 py-2.5">C2 CONSISTENT</th>
                    <th className="px-3 py-2.5">C2 INCONSISTENT</th>
                    <th className="px-3 py-2.5">B4 Parallel Flag</th>
                    <th className="px-3 py-2.5">B4 Converging Flag</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--table-border)] font-mono">
                  {comparisons.c2_physics_and_b3_realism.correlated_drift_sweep.map(
                    (r) => (
                      <tr
                        key={r.pattern}
                        className="bg-[var(--table-row-bg)] hover:bg-[var(--surface-alt)]"
                      >
                        <td className="px-3 py-2 font-bold">{r.pattern}</td>
                        <td className="px-3 py-2">{r.n_windows}</td>
                        <td className="px-3 py-2 font-bold text-[var(--status-danger)]">
                          {fmt(r.v3_rf_hazard_rate, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.c4_rf_hazard_rate, 4)}
                        </td>
                        <td className="px-3 py-2 font-bold text-[var(--brand-green)]">
                          {fmt(r.c2_consistent_rate, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.c2_inconsistent_rate, 4)}
                        </td>
                        <td className="px-3 py-2 font-bold text-[var(--brand-teal)]">
                          {fmt(r.drift_parallel_rate, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {fmt(r.drift_converging_rate, 4)}
                        </td>
                      </tr>
                    )
                  )}
                </tbody>
              </table>
            </div>

            <details className="rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-3.5">
              <summary className="cursor-pointer font-mono text-xs font-bold text-[var(--text-primary)]">
                Inspect C2 physics-monitor cohort summary &amp; optional B3 realism stress arms
              </summary>
              <div className="mt-3 space-y-4">
                <div className="overflow-x-auto rounded-xl border border-[var(--table-border)]">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[var(--table-header-bg)] font-mono text-[0.68rem] uppercase text-[var(--table-header-text)]">
                      <tr>
                        <th className="px-3 py-2">C2 Cohort / Slice</th>
                        <th className="px-3 py-2">Subgroup</th>
                        <th className="px-3 py-2">CONSISTENT</th>
                        <th className="px-3 py-2">INCONSISTENT</th>
                        <th className="px-3 py-2">UNRELIABLE</th>
                        <th className="px-3 py-2">QUIET</th>
                        <th className="px-3 py-2">Mean Score</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--table-border)] font-mono">
                      {comparisons.c2_physics_and_b3_realism.c2_cohorts.map(
                        (r) => (
                          <tr
                            key={`${r.cohort}-${r.slice}-${r.subgroup}`}
                            className="bg-[var(--table-row-bg)]"
                          >
                            <td className="px-3 py-2 font-bold">
                              {r.cohort} · {r.slice}
                            </td>
                            <td className="px-3 py-2">{r.subgroup}</td>
                            <td className="px-3 py-2 font-bold text-[var(--brand-green)]">
                              {fmt(r.frac_consistent, 4)}
                            </td>
                            <td className="px-3 py-2">
                              {fmt(r.frac_inconsistent, 4)}
                            </td>
                            <td className="px-3 py-2">
                              {fmt(r.frac_unreliable, 4)}
                            </td>
                            <td className="px-3 py-2">{fmt(r.frac_quiet, 4)}</td>
                            <td className="px-3 py-2">
                              {fmt(r.mean_consistency_score, 4)}
                            </td>
                          </tr>
                        )
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </details>

            <p className="rounded-lg border-l-4 border-l-[var(--status-warning)] bg-[var(--status-warning-bg)] px-3 py-2 text-xs text-[var(--text-primary)]">
              <strong>Caveat:</strong>{" "}
              {comparisons.c2_physics_and_b3_realism.caveat}
            </p>
          </div>
        )}
      </section>

      {/* SHA-256 Provenance Registry */}
      <section className="panel-surface rounded-2xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <FileCheck2
              className="h-5 w-5 text-[var(--brand-green)]"
              aria-hidden="true"
            />
            <div>
              <p className="eyebrow">Cryptographic Artifact Provenance</p>
              <h2 className="section-title mt-0.5">
                Config, Frozen Model &amp; Dataset SHA-256 Manifest
              </h2>
            </div>
          </div>
          <span className="font-mono text-xs text-[var(--text-muted)]">
            Pinned Diagnostics Bundle:{" "}
            {
              hashes.stage3_reports_and_bundle.frozen_diagnostics_bundle
                .total_pinned_inputs
            }{" "}
            files · Bundle SHA{" "}
            {hashes.stage3_reports_and_bundle.frozen_diagnostics_bundle.sha256.slice(
              0,
              12
            )}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-3">
            <span className="font-mono text-[0.65rem] font-bold uppercase text-[var(--text-muted)]">
              Product Configs
            </span>
            <div className="mt-1 font-mono text-xl font-extrabold text-[var(--text-primary)]">
              {hashes.product_configs.length} hashed
            </div>
          </div>
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-3">
            <span className="font-mono text-[0.65rem] font-bold uppercase text-[var(--text-muted)]">
              Frozen Models
            </span>
            <div className="mt-1 font-mono text-xl font-extrabold text-[var(--text-primary)]">
              {hashes.frozen_models_and_operating_points.length} hashed
            </div>
          </div>
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-3">
            <span className="font-mono text-[0.65rem] font-bold uppercase text-[var(--text-muted)]">
              Frozen v3 Datasets
            </span>
            <div className="mt-1 font-mono text-xl font-extrabold text-[var(--text-primary)]">
              {hashes.frozen_datasets_v3.length} hashed
            </div>
          </div>
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-3">
            <span className="font-mono text-[0.65rem] font-bold uppercase text-[var(--text-muted)]">
              Stage 3 Reports + Bundle
            </span>
            <div className="mt-1 font-mono text-xl font-extrabold text-[var(--text-primary)]">
              {hashes.stage3_reports_and_bundle.reports.length} +{" "}
              {
                hashes.stage3_reports_and_bundle.frozen_diagnostics_bundle
                  .total_pinned_inputs
              }
            </div>
          </div>
        </div>

        <details className="rounded-xl border border-[var(--border)] bg-[var(--surface-alt)] p-4">
          <summary className="cursor-pointer font-mono text-xs font-bold text-[var(--text-primary)]">
            Inspect full SHA-256 hash table for all {allHashEntries.length} tracked config, frozen model, dataset, and Stage 3 report artifacts (Click to expand)
          </summary>

          <div className="mt-4 space-y-3">
            <div
              role="group"
              aria-label="Filter provenance artifacts by scope"
              className="flex flex-wrap gap-1.5"
            >
              {(
                [
                  ["all", `All (${allHashEntries.length})`],
                  ["product_config", `Configs (${hashes.product_configs.length})`],
                  [
                    "frozen_model",
                    `Frozen Models (${hashes.frozen_models_and_operating_points.length})`,
                  ],
                  [
                    "frozen_dataset",
                    `Frozen Datasets (${hashes.frozen_datasets_v3.length})`,
                  ],
                  [
                    "stage3_report",
                    `Stage 3 Reports & Bundle (${hashes.stage3_reports_and_bundle.reports.length + 1})`,
                  ],
                ] as const
              ).map(([filterKey, label]) => (
                <button
                  key={filterKey}
                  type="button"
                  aria-pressed={scopeFilter === filterKey}
                  onClick={() => setScopeFilter(filterKey)}
                  className={`rounded-md px-2.5 py-1 font-mono text-xs font-semibold ${
                    scopeFilter === filterKey
                      ? "bg-[var(--brand-teal)] text-white"
                      : "border border-[var(--border)] bg-[var(--surface)] text-[var(--text-primary)]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="overflow-x-auto rounded-xl border border-[var(--table-border)]">
              <table className="w-full text-left text-xs">
                <thead className="bg-[var(--table-header-bg)] font-mono text-[0.68rem] uppercase text-[var(--table-header-text)]">
                  <tr>
                    <th className="px-3 py-2.5">Scope</th>
                    <th className="px-3 py-2.5">Artifact Path (POSIX)</th>
                    <th className="px-3 py-2.5">Size</th>
                    <th className="px-3 py-2.5">SHA-256 (Prefix)</th>
                    <th className="px-3 py-2.5">Role</th>
                    <th className="px-3 py-2.5">Copy</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--table-border)]">
                  {filteredHashes.map((entry) => (
                    <tr
                      key={entry.path}
                      className="bg-[var(--table-row-bg)] hover:bg-[var(--surface-alt)]"
                    >
                      <td className="px-3 py-2 font-mono text-[0.68rem] font-bold">
                        {SCOPE_LABELS[entry.scope] ?? entry.scope}
                      </td>
                      <td className="px-3 py-2 font-mono text-[0.72rem] text-[var(--text-primary)]">
                        {entry.path}
                      </td>
                      <td className="px-3 py-2 font-mono text-[0.72rem]">
                        {fmtBytes(entry.bytes)}
                      </td>
                      <td
                        className="px-3 py-2 font-mono text-[0.72rem] text-[var(--brand-green)]"
                        title={entry.sha256}
                      >
                        {entry.sha256.slice(0, 16)}...
                      </td>
                      <td className="px-3 py-2 text-[var(--text-secondary)]">
                        {entry.role}
                      </td>
                      <td className="px-3 py-2">
                        <button
                          type="button"
                          onClick={() =>
                            void handleCopyHash(entry.path, entry.sha256)
                          }
                          aria-label={`Copy SHA-256 for ${entry.path}`}
                          className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1 font-mono text-[0.68rem] font-semibold text-[var(--text-primary)] hover:bg-[var(--surface-alt)]"
                        >
                          {copiedPath === entry.path ? (
                            <>
                              <Check className="h-3 w-3 text-[var(--brand-green)]" />
                              Copied
                            </>
                          ) : (
                            <>
                              <Copy className="h-3 w-3" />
                              Copy
                            </>
                          )}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </details>
      </section>
    </div>
  );
}
