import { validateSimEnvelope, type ReplayClassKey, type SimReplayData } from "../types/simulation";

export const REPLAY_FRAME_MS = 450;

export const JUDGE_EXAMPLES = [
  { key: "rapid", title: "Rapid ground movement", windowId: 34, alarmTime: 90, chartStart: 45 },
  { key: "sensor_fault", title: "Sensor tilt fault", windowId: 41, alarmTime: 107.5, chartStart: 87.5 },
] as const;

export const REPLAY_LABELS: Record<string, string> = {
  normal: "Normal",
  transition: "Transition",
  gradual: "Gradual ground movement",
  rapid: "Rapid ground movement",
  abnormal_vibration: "Abnormal vibration",
  sensor_fault: "Sensor fault",
  comm_fault: "Communications fault",
};

export function keyMomentIndex(replay: SimReplayData | null, selectedClass: ReplayClassKey) {
  const example = JUDGE_EXAMPLES.find((item) => item.key === selectedClass);
  if (!replay || !example) return undefined;
  const index = replay.windows.findIndex((window) => window.window_idx === example.windowId);
  return index < 0 ? undefined : index;
}

export async function fetchAndValidateSimJson<T>(
  fileName: string,
  requiredKeys: string[]
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/sim/${fileName}`);
  } catch (err) {
    throw new Error(
      `Failed to load simulation file "/sim/${fileName}": ${
        err instanceof Error ? err.message : "Network error"
      }`
    );
  }
  if (!response.ok) {
    throw new Error(
      `Missing simulation data file "/sim/${fileName}" (HTTP ${response.status}). Run "python simulation/scripts/export_dashboard_data.py" to regenerate.`
    );
  }
  const contentType = response.headers.get("content-type") || "";
  const text = await response.text();
  if (contentType.includes("text/html") || text.trim().startsWith("<!DOCTYPE")) {
    throw new Error(
      `Simulation data file "/sim/${fileName}" was not found (server returned HTML fallback instead of JSON).`
    );
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (err) {
    throw new Error(
      `Malformed JSON in "/sim/${fileName}": ${
        err instanceof Error ? err.message : "Parse error"
      }`
    );
  }
  validateSimEnvelope(parsed, fileName, requiredKeys);
  return parsed as T;
}
