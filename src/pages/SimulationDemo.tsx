import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ArrowUpRight, CircleDot, Pause, Play, RotateCcw, Waypoints } from "lucide-react";
import {
  CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, XAxis, YAxis,
} from "recharts";
import { type ReplayWindowRecord, type SimReplayData } from "../types/simulation";
import { SimulationStudy } from "./SimulationStudy";
import { fetchAndValidateSimJson, JUDGE_EXAMPLES, keyMomentIndex, REPLAY_FRAME_MS, REPLAY_LABELS } from "./simulationReplay";
import "./simulationDemo.css";

type Example = (typeof JUDGE_EXAMPLES)[number];

const STORIES = {
  rapid: {
    condition: "The simulator introduced rapid vertical ground settlement.",
    reading: "The chart plots simulated hub-to-corner LiDAR range change relative to baseline (including placeholder range noise), while the alarm triggers from multi-node tilt convergence.",
    chart: "Hub LiDAR range change",
    caption: "Simulated average hub-to-corner range change relative to baseline (includes placeholder LiDAR range noise); multi-node tilt convergence drives the alarm.",
    unit: "cm",
    getValue: (window: ReplayWindowRecord) => window.lidar_range_change_m.hub_common_mode_m * 100,
  },
  sensor_fault: {
    condition: "The simulator injected sudden tilt bias steps on both Node 2 and Node 3 while the ground stayed still.",
    reading: "The bias shifted tilt readings on Node 2 and Node 3; this chart tracks Node 3’s mean tilt.",
    chart: "Node 3 mean tilt",
    caption: "Node 3 reported a higher tilt after bias steps were injected on Node 2 and Node 3 (shown here for Node 3 in degrees).",
    unit: "°",
    getValue: (window: ReplayWindowRecord) => window.node_mean_tilt_deg.NODE_03,
  },
};

function SensorLayout({ fault }: { fault: boolean }) {
  return (
    <figure className="sim-demo-card sim-demo-layout">
      <h2>Sensor layout</h2>
      <div className="sim-demo-diagram" role="img" aria-label={
        fault ? "Four corner sensors around a central hub, with Node 3 highlighted."
          : "Four corner sensors around a central hub, with the hub highlighted."
      }>
        <div className="sim-demo-links" aria-hidden="true" />
        {[1, 2, 3, 4].map((node) => (
          <div key={node} className={`sim-demo-node sim-demo-node-${node}`} aria-hidden="true">
            <span className={fault && node === 3 ? "sim-demo-selected" : undefined}>
              <CircleDot size={17} />
            </span>
            {fault && node === 3 && <strong>Node 3</strong>}
          </div>
        ))}
        <div className="sim-demo-node sim-demo-hub" aria-hidden="true">
          <span className={!fault ? "sim-demo-selected" : undefined}><Waypoints size={20} /></span>
          <strong>LiDAR hub</strong>
        </div>
      </div>
      <figcaption>Four corner sensors and one central hub.</figcaption>
    </figure>
  );
}

function DemoClip({ example, replay }: { example: Example; replay: SimReplayData }) {
  const keyIndex = keyMomentIndex(replay, example.key);
  if (replay.run_class !== example.key || keyIndex === undefined ||
      replay.windows[keyIndex]?.t_end !== example.alarmTime ||
      replay.windows[keyIndex - 1]?.alarm_state !== "normal" ||
      replay.windows[keyIndex]?.alarm_state !== example.key ||
      replay.windows[keyIndex + 1]?.alarm_state !== example.key) {
    return <p role="alert">The verified alarm change is missing from this saved replay.</p>;
  }

  return <ClipPlayback example={example} windows={replay.windows} keyIndex={keyIndex} />;
}

function ClipPlayback({ example, windows, keyIndex }: {
  example: Example;
  windows: ReplayWindowRecord[];
  keyIndex: number;
}) {
  const start = Math.max(0, keyIndex - 6);
  const end = Math.min(windows.length - 1, keyIndex + 6);
  const [cursor, setCursor] = useState(start);
  const [playing, setPlaying] = useState(false);
  const [keyPauseSeen, setKeyPauseSeen] = useState(false);
  const current = windows[cursor];
  const keyMoment = windows[keyIndex];
  const story = STORIES[example.key];
  const atKeyPause = cursor === keyIndex && keyPauseSeen && !playing;

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => {
      const next = cursor + 1;
      setCursor(next);
      if (next === keyIndex && !keyPauseSeen) {
        setKeyPauseSeen(true);
        setPlaying(false);
      } else if (next === end) {
        setPlaying(false);
      }
    }, REPLAY_FRAME_MS);
    return () => window.clearTimeout(timer);
  }, [playing, cursor, keyIndex, keyPauseSeen, end]);

  function restart() {
    setPlaying(false);
    setCursor(start);
    setKeyPauseSeen(false);
  }

  function togglePlayback() {
    if (cursor === end) {
      setCursor(start);
      setKeyPauseSeen(false);
    }
    setPlaying(!playing);
  }

  const chart = windows.slice(0, end + 1)
    .filter((window) => window.t_end >= example.chartStart)
    .map((window) => {
      const value = story.getValue(window);
      return { time: window.t_end, value, played: window.t_end <= current.t_end ? value : null };
    });
  const ticks = [example.chartStart, windows[start].t_end, keyMoment.t_end, windows[end].t_end];
  const alarm = REPLAY_LABELS[current.alarm_state] ?? current.alarm_state;
  const reading = story.getValue(current).toFixed(2) + (story.unit === "°" ? "°" : " cm");

  return (
    <>
      <div className="sim-demo-workspace">
        <SensorLayout fault={example.key === "sensor_fault"} />
        <figure className="sim-demo-card sim-demo-chart">
          <div className="sim-demo-chart-head">
            <h2>{story.chart} ({story.unit})</h2>
            <span className="sim-demo-time">{current.t_end} s</span>
          </div>
          <div className="sim-demo-plot">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chart} margin={{ top: 8, right: 20, bottom: 1, left: 0 }}
                accessibilityLayer={false} aria-hidden="true">
                <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
                <XAxis type="number" dataKey="time" domain={[ticks[0], ticks[3]]} ticks={ticks}
                  interval={0} tickFormatter={(value) => `${value} s`}
                  tick={{ fontSize: 11, fill: "var(--chart-labels)" }} tickLine={false} />
                <YAxis domain={["auto", "auto"]} width={32} tickLine={false}
                  tick={{ fontSize: 11, fill: "var(--chart-labels)" }} />
                <Line dataKey="value" stroke="var(--chart-axis)" strokeWidth={2}
                  strokeDasharray="3 4" dot={false} isAnimationActive={false} />
                <Line dataKey="played" stroke="var(--brand-teal)" strokeWidth={3}
                  dot={false} isAnimationActive={false} />
                <ReferenceLine x={keyMoment.t_end} stroke="var(--sim-demo-marker)" strokeWidth={2}
                  strokeDasharray="5 4" />
                <ReferenceDot x={current.t_end} y={story.getValue(current)} r={5}
                  fill="var(--brand-teal)" stroke="var(--surface)" strokeWidth={2} />
                <ReferenceDot x={keyMoment.t_end} y={story.getValue(keyMoment)} r={5}
                  fill="var(--sim-demo-marker)" stroke="var(--surface)" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="sim-demo-controls" role="group" aria-label="Playback controls">
            <button type="button" className="btn-primary" onClick={togglePlayback}>
              {playing ? <Pause size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
              {playing ? "Pause" : cursor === end ? "Play again" : atKeyPause ? "Resume" : "Play"}
            </button>
            <button type="button" className="btn-secondary" onClick={restart}>
              <RotateCcw size={15} aria-hidden="true" /> Restart
            </button>
            <span className="sim-demo-playback-state" role="status">
              {atKeyPause ? "Paused at alarm change" : cursor === end ? "Clip complete" : ""}
            </span>
          </div>
          <figcaption>
            <span className="sim-demo-marker-label">Persisted alarm changes at {keyMoment.t_end} s</span>
            <span>{story.caption}</span>
          </figcaption>
        </figure>
      </div>
      <dl className="sim-demo-story">
        <div className="sim-demo-card">
          <dt>What the simulator introduced</dt>
          <dd>{story.condition}</dd>
        </div>
        <div className="sim-demo-card">
          <dt>What changed in the readings</dt>
          <dd>{story.reading} The saved reading for this window is <strong>{reading}</strong>.</dd>
        </div>
        <div className="sim-demo-card" data-alarm={current.alarm_state !== "normal"}>
          <dt>Persisted alarm</dt>
          <dd aria-live="polite">{alarm}</dd>
          <dd className="sim-demo-alarm-note">Frozen v3 baseline (k=3, m=3) software output for this synthetic replay window (not experimental C8).</dd>
        </div>
      </dl>
    </>
  );
}

function SimulationDemo() {
  const [example, setExample] = useState<Example>(JUDGE_EXAMPLES[0]);
  const [replays, setReplays] = useState<Partial<Record<Example["key"], SimReplayData>>>({});
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const replay = replays[example.key];

  useEffect(() => {
    if (replay) return;
    let active = true;
    void fetchAndValidateSimJson<SimReplayData>(`replay_${example.key}.json`, ["windows", "run_metadata"])
      .then((data) => {
        if (active) setReplays((previous) => ({ ...previous, [example.key]: data }));
      })
      .catch((reason: unknown) => {
        if (active) setError(reason instanceof Error ? reason.message : "Could not load saved replay.");
      });
    return () => { active = false; };
  }, [example.key, replay, attempt]);

  return (
    <main id="main-content" className="dashboard-shell sim-demo">
      <header className="sim-demo-header">
        <div>
          <p className="eyebrow">ProjectCanary · Stage 3</p>
          <h1>Ground monitoring demo</h1>
          <p className="sim-demo-disclaimer">Synthetic simulation replay — not validated on real data. Simulated decision support, not a safety interlock.</p>
        </div>
        <Link to="/simulation/overview" className="btn-secondary sim-demo-study-link">
          Open technical study <ArrowUpRight size={16} aria-hidden="true" />
        </Link>
      </header>
      <div className="sim-demo-examples" role="group" aria-label="Simulation examples">
        {JUDGE_EXAMPLES.map((option) => (
          <button key={option.key} type="button" aria-pressed={option.key === example.key} onClick={() => {
            if (option.key === example.key) return;
            setError(null);
            setExample(option);
          }}>{option.title}</button>
        ))}
      </div>
      {error ? (
        <div role="alert" className="sim-demo-card">
          <p>{error}</p>
          <button className="btn-secondary mt-3" type="button" onClick={() => {
            setError(null);
            setAttempt((previous) => previous + 1);
          }}>Retry loading replay</button>
        </div>
      ) : replay ? (
        <DemoClip key={example.key} example={example} replay={replay} />
      ) : (
        <p className="sim-demo-card" role="status">Loading saved replay…</p>
      )}
    </main>
  );
}

export function Simulation() {
  const [searchParams] = useSearchParams();
  return searchParams.has("tab") || searchParams.has("simulateError")
    ? <SimulationStudy />
    : <SimulationDemo />;
}
