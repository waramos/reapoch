// Types and calls for the tracker API. The contract is docs/api.md.

import { useEffect, useState } from "react";
import type {
  CustomTheme,
  Density,
  DivergingMap,
  SequentialMap,
  SeriesSetting,
  ThemeMode,
  UiCharts,
  UiColors,
  UiSettings,
  UiViews,
} from "./colors";

export type {
  CustomTheme,
  Density,
  DivergingMap,
  SequentialMap,
  SeriesSetting,
  ThemeMode,
  UiCharts,
  UiColors,
  UiSettings,
  UiViews,
};

export interface PartialUiSettings {
  theme?: ThemeMode;
  accent?: string;
  density?: Density;
  custom_theme?: Partial<CustomTheme>;
  colors?: Partial<UiColors>;
  views?: Partial<UiViews>;
  charts?: Partial<UiCharts>;
}

export interface ConfigLayer {
  name: string;
  exists: boolean;
  tracked: boolean;
  trusted: boolean;
}

export interface CaptureSettings {
  telemetry: boolean;
  telemetry_interval: number;
  step_timing: boolean;
  timing_every: number;
  stdout: boolean;
  git_patch: boolean;
  packages: boolean;
  env_vars: boolean;
  host_details: boolean;
}

export interface CheckpointSettings {
  keep_last: number;
  best_metric: string;
  mode: string;
}

export interface GcSettings {
  older_than_days: number;
  keep_last: number;
  keep_best: boolean;
  trash_days: number;
}

export interface SettingsResponse {
  ui: UiSettings;
  ui_defaults: UiSettings;
  overrides: {
    global: PartialUiSettings;
    project: PartialUiSettings;
  };
  project_ui: PartialUiSettings;
  palettes: Record<string, string[]>;
  capture: CaptureSettings;
  checkpoints: CheckpointSettings;
  gc: GcSettings;
  layers: ConfigLayer[];
  warnings: string[];
  store_free_bytes: number | null;
}

export type RunState = "created" | "running" | "finished" | "failed" | "stopped" | "stale";

export interface MetricSummary {
  last?: number | null;
  last_step?: number;
  count: number;
  min?: number;
  max?: number;
  mean?: number;
}

export interface RunRow {
  id: string;
  name: string | null;
  project: string | null;
  group: string | null;
  tags: string[];
  note: string;
  archived: boolean;
  created: number | null;
  started_at: number | null;
  ended_at: number | null;
  duration_s: number | null;
  state: RunState;
  exit_code: number | null;
  failure: { type?: string; message?: string; stderr?: string } | null;
  last_step: number | null;
  peaks: Record<string, number>;
  question: string | null;
  prediction: string | null;
  baseline: string | null;
  instrumented: boolean;
  backend: string | null;
  backend_requested: string | null;
  fallback_from: string | null;
  device_name: string | null;
  framework: string | null;
  gpu: string | null;
  hardware_fingerprint: string | null;
  environment: string | null;
  environment_kind: string | null;
  environment_fingerprint: string | null;
  commit: string | null;
  dirty: boolean | null;
  flags: string[];
  params?: Record<string, unknown>;
  metrics?: Record<string, MetricSummary>;
}

export interface MetricSeries {
  step: number[];
  t: number[];
  value: (number | null)[];
}
export interface SystemSeries {
  t: number[];
  value: number[];
}

export interface Breakdown {
  profiled_steps?: number;
  total?: number;
  data?: number;
  phases?: Record<string, number>;
  other?: number;
  outside_compute?: number | null;
  synced?: boolean;
}
export interface TimingRecord {
  step: number;
  t: number;
  total: number;
  data: number;
  phases: Record<string, number>;
  other: number;
  synced: boolean;
  warmup?: boolean;
}

export interface RunEvent {
  t: number;
  type: string;
  [key: string]: unknown;
}

export interface Provenance {
  code?: { available?: boolean; commit?: string | null; branch?: string | null; dirty?: boolean };
  command?: { argv?: string[]; entry?: string | null };
  environment?: Record<string, unknown>;
  hardware?: Record<string, unknown>;
  datasets?: Record<string, { sha256?: string; files?: number; bytes?: number }>;
  seed?: { value: number; generators: string[] } | null;
  backend?: (Record<string, unknown> & { capabilities?: Record<string, unknown> }) | null;
  backend_history?: Record<string, unknown>[];
  config_sources?: { overrides?: Record<string, unknown> };
}

export interface RunDetail {
  run: RunRow | null;
  config: Record<string, unknown>;
  provenance: Provenance;
  status: Record<string, unknown>;
  timing: Breakdown;
  checkpoints: { file: string; step: number; size: number; metrics: Record<string, number> }[];
  artifacts: { file: string; kind: string; step: number | null; size: number }[];
  events: RunEvent[];
  metric_keys: string[];
  system_keys: string[];
}

export interface DiffRow {
  key: string;
  values: unknown[];
  differs: boolean;
}
export interface Comparison {
  runs: RunRow[];
  what_changed: string[];
  config: DiffRow[];
  provenance: Record<string, DiffRow[]>;
  metrics: { key: string; values: (MetricSummary | null)[] }[];
  timing: Breakdown[];
}

export interface Meta {
  version: string;
  /** Final directory name of the store. The server never sends its path. */
  store_name: string;
  hardware: Record<string, unknown>;
}

export interface Job {
  id: string;
  created: number;
  state: "queued" | "running" | "done" | "failed" | "stopped" | "cancelled";
  request: { command: string[]; backend: string | null; name: string | null; group: string | null };
  run_id: string | null;
  run_state: string | null;
  exit_code: number | null;
  started_at: number | null;
  ended_at: number | null;
  sweep: { id: string; params: Record<string, string> } | null;
  note?: string;
}
export interface QueueState {
  jobs: Job[];
  worker: { started: number | null } | null;
}

export interface ModelVersion {
  name: string;
  version: number;
  created: number;
  note: string;
  file: string;
  size: number;
  run_id: string;
  run_name: string | null;
  step: number;
  metrics: Record<string, number>;
  selected_by: string;
  lineage: {
    commit: string | null;
    dirty: boolean | null;
    backend: string | null;
    framework: string | null;
    environment?: { name?: string; fingerprint?: string };
  };
}
export interface Model {
  name: string;
  versions: ModelVersion[];
}

export interface AnalysisSummary {
  name: string;
  kind: string;
  title: string;
  step: number | null;
  created: number;
}
export interface AnalysisRecord extends AnalysisSummary {
  checkpoint: string | null;
  params: Record<string, unknown>;
  data: Record<string, unknown>;
  images: string[];
  seconds: number | null;
  backend: string | null;
}

export interface LineageNode {
  type: "run" | "model";
  id?: string;
  name?: string | null;
  version?: number;
  state?: string;
  backend?: string | null;
  commit?: string | null;
  dirty?: boolean | null;
  missing?: boolean;
  via?: string;
  step?: number;
  run_id?: string;
  datasets?: string[];
  parents?: LineageNode[];
  from_run?: LineageNode;
}
export interface Lineage {
  run: LineageNode;
  inputs: {
    datasets: { alias: string; files?: number; bytes?: number; sha256?: string }[];
    declared: { type: string; file?: string; sha256?: string; name?: string; version?: number; run_id?: string }[];
    code: { commit?: string | null; dirty?: boolean };
    environment: Record<string, unknown>;
  };
  parents: LineageNode[];
  outputs: {
    checkpoints: { file: string; step: number; sha256: string }[];
    artifacts: { file: string; kind: string; sha256: string }[];
    analyses: AnalysisSummary[];
    models: LineageNode[];
  };
  children: LineageNode[];
  ancestry: LineageNode;
}
export interface VerifyResult {
  files_checked: number;
  problems: string[];
  ok: boolean;
}
export interface ReproResult {
  command: string[];
  seed: number | null;
  reproducible: boolean;
  checks: { name: string; recorded: unknown; current: unknown; status: string; note: string | null }[];
}

export type StreamMessage =
  | { type: "run"; run: string; row: RunRow }
  | { type: "scalars"; run: string; records: { step: number; t: number; m: Record<string, number | null> }[] }
  | { type: "system"; run: string; records: { t: number; m: Record<string, number> }[] }
  | { type: "events"; run: string; records: RunEvent[] }
  | { type: "removed"; run: string }
  | { type: "error"; error: string; run?: string };

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()) as { detail?: unknown; problems?: unknown; error?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map(String).join("; ");
      else if (Array.isArray(body.problems)) detail = body.problems.map(String).join("; ");
      else if (typeof body.error === "string") detail = body.error;
    } catch {
      // keep the status text
    }
    throw new Error(`${response.status}: ${detail}`);
  }
  return (await response.json()) as T;
}

const enc = encodeURIComponent;

export const api = {
  meta: () => request<Meta>("api/meta"),
  projects: () => request<{ project: string; runs: number; running: number }[]>("api/projects"),
  runs: (params: Record<string, string | boolean | number | undefined>) => {
    const query = Object.entries(params)
      .filter(([, value]) => value !== undefined && value !== "" && value !== false)
      .map(([key, value]) => `${key}=${enc(String(value))}`)
      .join("&");
    return request<{ runs: RunRow[]; total: number; metric_keys: string[]; param_keys: string[] }>(
      `api/runs?${query}`,
    );
  },
  detail: (id: string) => request<RunDetail>(`api/runs/${enc(id)}`),
  metrics: (id: string, maxPoints = 2000) =>
    request<{ series: Record<string, MetricSeries> }>(`api/runs/${enc(id)}/metrics?max_points=${maxPoints}`),
  system: (id: string, maxPoints = 1000) =>
    request<{ series: Record<string, SystemSeries> }>(`api/runs/${enc(id)}/system?max_points=${maxPoints}`),
  timing: (id: string) =>
    request<{ records: TimingRecord[]; breakdown: Breakdown }>(`api/runs/${enc(id)}/timing`),
  logs: (id: string, stream: "stdout" | "stderr") =>
    request<{ text: string; size: number }>(`api/runs/${enc(id)}/logs?stream=${stream}&tail=200000`),
  compare: (ids: string[]) => request<Comparison>(`api/compare?runs=${ids.map(enc).join(",")}`),
  stop: (id: string) => request<{ ok: boolean }>(`api/runs/${enc(id)}/stop`, { method: "POST" }),
  annotate: (id: string, change: Record<string, unknown>) =>
    request<{ tags: string[]; note: string; archived: boolean }>(`api/runs/${enc(id)}/annotations`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(change),
    }),
  analyses: (id: string) => request<AnalysisSummary[]>(`api/runs/${enc(id)}/analysis`),
  analysis: (id: string, name: string) => request<AnalysisRecord>(`api/runs/${enc(id)}/analysis/${enc(name)}`),
  lineage: (id: string) => request<Lineage>(`api/runs/${enc(id)}/lineage`),
  verify: (id: string) => request<VerifyResult>(`api/runs/${enc(id)}/verify`),
  repro: (id: string) => request<ReproResult>(`api/runs/${enc(id)}/repro`),
  queue: () => request<QueueState>("api/queue"),
  cancelJob: (id: string) => request<Job>(`api/queue/${enc(id)}/cancel`, { method: "POST" }),
  models: () => request<Model[]>("api/models"),
  artifactUrl: (id: string, file: string) =>
    `api/runs/${enc(id)}/artifacts/${file.split("/").map(enc).join("/")}`,
  settings: (project?: string | null) =>
    request<SettingsResponse>(project ? `api/settings?project=${enc(project)}` : "api/settings"),
  saveUiSettings: (body: { scope: "global" | "project"; project?: string; values: PartialUiSettings | null }) =>
    request<SettingsResponse>("api/settings/ui", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
};

// --- live event stream -------------------------------------------------------
// One EventSource is shared by every component when ui.charts.live is enabled.

type Listener = (message: StreamMessage) => void;
const listeners = new Set<Listener>();
const statusListeners = new Set<(connected: boolean) => void>();
let source: EventSource | null = null;
let connected = false;
let streamEnabled = false;

function setConnected(value: boolean): void {
  connected = value;
  statusListeners.forEach((listener) => listener(value));
}

function ensureStream(): void {
  if (source || !streamEnabled) return;
  source = new EventSource("api/stream");
  source.onopen = () => setConnected(true);
  source.onerror = () => setConnected(false);
  source.onmessage = (event: MessageEvent<string>) => {
    try {
      const message = JSON.parse(event.data) as StreamMessage;
      listeners.forEach((listener) => listener(message));
    } catch {
      // ignore a malformed message rather than break the stream
    }
  };
}

/** Enable or disable the shared EventSource according to `ui.charts.live`. */
export function setStreamEnabled(enabled: boolean): void {
  streamEnabled = enabled;
  if (!enabled) {
    if (source) {
      source.close();
      source = null;
    }
    setConnected(false);
  } else if (listeners.size > 0 || statusListeners.size > 0) {
    ensureStream();
  }
}

/** Subscribe to live messages for the lifetime of a component. */
export function useStream(listener: Listener, enabled = true): void {
  useEffect(() => {
    if (!enabled) return;
    listeners.add(listener);
    ensureStream();
    return () => {
      listeners.delete(listener);
    };
  }, [listener, enabled]);
}

export function useStreamStatus(enabled = true): boolean {
  const [value, setValue] = useState(connected);
  useEffect(() => {
    statusListeners.add(setValue);
    setValue(connected);
    if (enabled) ensureStream();
    return () => {
      statusListeners.delete(setValue);
    };
  }, [enabled]);
  return enabled && value;
}

/** Fetch on mount and whenever `deps` change, with loading and error states. */
export function useFetch<T>(
  load: () => Promise<T>,
  deps: unknown[],
): { data: T | null; error: string | null; loading: boolean; setData: (value: T) => void } {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    load()
      .then((value) => {
        if (!cancelled) setData(value);
      })
      .catch((reason: unknown) => {
        if (!cancelled) setError(reason instanceof Error ? reason.message : String(reason));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return { data, error, loading, setData };
}
