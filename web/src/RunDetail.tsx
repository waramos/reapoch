import {
  Archive,
  ControlSlider,
  Cpu,
  EmptyPage,
  Folder,
  GitBranch,
  GraphUp,
  List,
  Microscope,
  OpenNewWindow,
  Pause,
  Refresh,
  ShieldCheck,
  TerminalTag,
  Timer,
  WarningCircle,
  WarningTriangle,
  Xmark,
} from "iconoir-react";
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type MetricSeries,
  type RunDetail as Detail,
  type RunRow,
  type StreamMessage,
  type SystemSeries,
  useFetch,
  useStream,
} from "./api";
import { AnalysisTab, LineageTab } from "./Analysis";
import { Chart, type Line } from "./Chart";
import type { ViewKey } from "./colors";
import { EnergyTab } from "./Energy";
import { flatten, fmtBytes, fmtDuration, fmtMs, fmtNum, fmtTime, show } from "./format";
import { useSettings } from "./settings";
import {
  BackendChip,
  backendUnverifiedNote,
  breakdownParts,
  ChartControls,
  Flags,
  fmtStepWithCount,
  groupKeys,
  hasTiming,
  KeyValues,
  PhaseLegend,
  ProjectMarker,
  Section,
  segmentLabel,
  StateBadge,
  Status,
  StepBar,
} from "./ui";

const TABS = ["Metrics", "System", "Step time", "Energy", "Analysis", "Logs", "Config", "Provenance", "Lineage", "Files", "Events"] as const;
type Tab = (typeof TABS)[number];

const TAB_DEFS: { name: Tab; view?: ViewKey; icon: ReactNode }[] = [
  { name: "Metrics", view: "metrics", icon: <GraphUp className="icon" aria-hidden="true" /> },
  { name: "System", view: "system", icon: <Cpu className="icon" aria-hidden="true" /> },
  { name: "Step time", view: "step_time", icon: <Timer className="icon" aria-hidden="true" /> },
  { name: "Energy", icon: <Cpu className="icon" aria-hidden="true" /> },
  { name: "Analysis", view: "analysis", icon: <Microscope className="icon" aria-hidden="true" /> },
  { name: "Logs", view: "logs", icon: <TerminalTag className="icon" aria-hidden="true" /> },
  { name: "Config", view: "config", icon: <ControlSlider className="icon" aria-hidden="true" /> },
  { name: "Provenance", view: "provenance", icon: <ShieldCheck className="icon" aria-hidden="true" /> },
  { name: "Lineage", view: "lineage", icon: <GitBranch className="icon" aria-hidden="true" /> },
  { name: "Files", view: "files", icon: <Folder className="icon" aria-hidden="true" /> },
  { name: "Events", view: "events", icon: <List className="icon" aria-hidden="true" /> },
];

const SYSTEM_CHARTS: { title: string; keys: string[]; unit: string }[] = [
  { title: "GPU utilisation", keys: ["gpu/util", "proc/gpu_util"], unit: "%" },
  {
    title: "GPU memory",
    keys: ["proc/vram_mb", "gpu/vram_used_mb", "gpu/torch_allocated_mb", "gpu/torch_reserved_mb", "gpu/vram_total_mb"],
    unit: "MB",
  },
  { title: "CPU utilisation", keys: ["cpu/util"], unit: "%" },
  { title: "Process memory", keys: ["proc/rss_mb"], unit: "MB" },
  {
    title: "GPU temperature",
    keys: ["gpu/temp_c", "gpu/temp_hotspot_c", "gpu/temp_mem_c"],
    unit: "°C",
  },
  { title: "GPU power", keys: ["gpu/power_w"], unit: "W" },
  { title: "GPU clocks", keys: ["gpu/clock_mhz", "gpu/mem_clock_mhz"], unit: "MHz" },
  { title: "GPU fan", keys: ["gpu/fan_pct"], unit: "%" },
];

const fmtElapsed = (seconds: number) => fmtDuration(seconds);

function RunElapsed({ run }: { run: RunRow }) {
  const running = run.state === "running";
  const [, tick] = useState(0);
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => tick((n) => n + 1), 1000);
    return () => window.clearInterval(timer);
  }, [running]);
  const duration =
    run.duration_s ?? (running && run.started_at ? Date.now() / 1000 - run.started_at : null);
  return <span>ran {fmtDuration(duration)}</span>;
}

export function RunDetail({ id, theme }: { id: string; theme: string }) {
  const { scope, setScope, scopeLoaded, offlineError, views, charts } = useSettings();
  const [refreshTick, setRefreshTick] = useState(0);
  const detail = useFetch(() => api.detail(id), [id, refreshTick]);
  const [tab, setTab] = useState<Tab>("Metrics");
  const [metrics, setMetrics] = useState<Record<string, MetricSeries>>({});
  const [metricsLoaded, setMetricsLoaded] = useState(false);
  const [system, setSystem] = useState<Record<string, SystemSeries>>({});
  const [systemLoaded, setSystemLoaded] = useState(false);
  const [row, setRow] = useState<RunRow | null>(null);
  const [xMode, setXMode] = useState<"step" | "time">("step");
  const [smooth, setSmooth] = useState(() => charts.smoothing);
  const [logY, setLogY] = useState(false);
  const [stopAsked, setStopAsked] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const metricsLoadedRef = useRef(false);
  metricsLoadedRef.current = metricsLoaded;
  const systemLoadedRef = useRef(false);
  systemLoadedRef.current = systemLoaded;

  useEffect(() => {
    setSmooth(charts.smoothing);
  }, [charts.smoothing]);

  useEffect(() => {
    setRow(null);
    setStopAsked(false);
  }, [id]);

  useEffect(() => {
    setMetrics({});
    setMetricsLoaded(false);
    setSystem({});
    setSystemLoaded(false);
  }, [id, charts.max_points]);

  const { data, setData } = detail;
  const run = row ?? data?.run ?? null;

  const targetScope = run?.project && run.project.trim() !== "" ? run.project.trim() : null;
  useEffect(() => {
    if (run) setScope(targetScope);
    else if (detail.error) setScope(null);
  }, [run, detail.error, targetScope, setScope]);

  const visibleTabs = useMemo(() => TAB_DEFS.filter((t) => !t.view || views[t.view]), [views]);
  const activeTab: Tab | null = visibleTabs.some((t) => t.name === tab) ? tab : (visibleTabs[0]?.name ?? null);
  const scopeReady = Boolean(data && run) && scope === targetScope && (scopeLoaded || offlineError !== null);

  // Fetch metrics only when the Metrics tab is first shown (or refreshed).
  useEffect(() => {
    if (!scopeReady || activeTab !== "Metrics" || !views.metrics || metricsLoaded) return;
    let cancelled = false;
    api
      .metrics(id, charts.max_points)
      .then((body) => {
        if (!cancelled) {
          setMetrics(body.series);
          setMetricsLoaded(true);
        }
      })
      .catch(() => {
        if (!cancelled) setMetricsLoaded(true);
      });
    return () => {
      cancelled = true;
    };
  }, [id, scopeReady, activeTab, views.metrics, metricsLoaded, charts.max_points]);

  // Fetch system telemetry only when the System tab is first shown (or refreshed).
  useEffect(() => {
    if (!scopeReady || activeTab !== "System" || !views.system || systemLoaded) return;
    let cancelled = false;
    api
      .system(id, charts.max_points)
      .then((body) => {
        if (!cancelled) {
          setSystem(body.series);
          setSystemLoaded(true);
        }
      })
      .catch(() => {
        if (!cancelled) setSystemLoaded(true);
      });
    return () => {
      cancelled = true;
    };
  }, [id, scopeReady, activeTab, views.system, systemLoaded, charts.max_points]);

  const onMessage = useCallback(
    (message: StreamMessage) => {
      if (message.type === "error" || message.run !== id) return;
      if (message.type === "run") {
        setRow(message.row);
      } else if (message.type === "scalars") {
        if (!metricsLoadedRef.current || !views.metrics) return;
        setMetrics((current) => appendScalars(current, message.records));
      } else if (message.type === "system") {
        if (!systemLoadedRef.current || !views.system) return;
        setSystem((current) => appendSystem(current, message.records));
      } else if (message.type === "events" && data) {
        if (!views.events) return;
        setData({ ...data, events: [...data.events, ...message.records] });
      }
    },
    [id, data, setData, views.metrics, views.system, views.events],
  );
  useStream(onMessage, scopeReady && charts.live);

  const running = run?.state === "running";

  if (detail.error) {
    return (
      <main>
        <div className="notice error">
          <WarningCircle className="icon" aria-hidden="true" /> Run <code>{id}</code> could not be loaded (
          {detail.error}). <a href="#/">Back to runs</a>
        </div>
      </main>
    );
  }
  if (!data || !run) {
    return (
      <main>
        <Status loading error={null} />
      </main>
    );
  }

  const act = (promise: Promise<unknown>) => {
    setActionError(null);
    promise.catch((reason: unknown) => setActionError(reason instanceof Error ? reason.message : String(reason)));
  };
  const annotate = (change: Record<string, unknown>) =>
    act(api.annotate(id, change).then((result) => setRow({ ...run, ...result })));

  const refreshManual = () => {
    setRefreshTick((n) => n + 1);
    if (metricsLoaded || activeTab === "Metrics") setMetricsLoaded(false);
    if (systemLoaded || activeTab === "System") setSystemLoaded(false);
  };

  const fallbackOps = [
    ...new Set(data.events.filter((e) => e.type === "op_cpu_fallback").map((e) => String(e.op))),
  ];

  return (
    <main>
      <div className="run-head">
        <div className="run-title">
          <a href="#/" className="muted">
            Runs
          </a>
          <span className="muted"> / </span>
          <h1>{run.name ?? run.id}</h1>
          <StateBadge state={run.state} />
          <BackendChip run={run} />
          {run.remote && (
            <span className="chip" title="Copied from a remote store by tt pull; updates while it is followed">
              pulled from {run.remote}
            </span>
          )}
          {run.backend_status === "unverified" && <span className="muted small">{backendUnverifiedNote(run)}</span>}
          <Flags flags={run.flags.filter((f) => f !== "backend_fallback")} />
        </div>
        <div className="run-actions">
          {!charts.live && (
            <button onClick={refreshManual}>
              <Refresh className="icon" aria-hidden="true" />
              Refresh
            </button>
          )}
          {running && (
            <button disabled={stopAsked} onClick={() => { setStopAsked(true); act(api.stop(id)); }}>
              <Pause className="icon" aria-hidden="true" />
              {stopAsked ? "Stop requested" : "Stop"}
            </button>
          )}
          <button onClick={() => annotate({ archived: !run.archived })}>
            <Archive className="icon" aria-hidden="true" />
            {run.archived ? "Unarchive" : "Archive"}
          </button>
        </div>
      </div>
      <div className="run-sub muted">
        <span className="mono">{run.id}</span>
        {run.project && (
          <span>
            <ProjectMarker project={run.project} />
            {run.project}
          </span>
        )}
        {run.group && <span>group {run.group}</span>}
        <span>{run.device_name ?? "device not recorded"}</span>
        <span>{run.framework}</span>
        <span>started {fmtTime(run.started_at)}</span>
        <RunElapsed run={run} />
        <span>last step {fmtNum(run.last_step)}</span>
      </div>

      {actionError && (
        <div className="notice error">
          <WarningCircle className="icon" aria-hidden="true" /> {actionError}
        </div>
      )}
      {run.fallback_from && (
        <div className="notice warn">
          <WarningTriangle className="icon" aria-hidden="true" /> <strong>Backend fallback.</strong> This run asked for{" "}
          <code>{run.fallback_from}</code>, which was not available in its environment, and ran on{" "}
          <code>{run.backend}</code> instead.
        </div>
      )}
      {fallbackOps.length > 0 && (
        <div className="notice warn">
          <WarningTriangle className="icon" aria-hidden="true" /> <strong>Some operators ran on the CPU.</strong> The
          backend does not support{" "}
          {fallbackOps.map((op, index) => (
            <span key={op}>
              {index > 0 && ", "}
              <code>{op}</code>
            </span>
          ))}
          , so those steps left the GPU. Timings for this run include that cost.
        </div>
      )}
      {run.flags.includes("oom") && (
        <div className="notice error">
          <WarningCircle className="icon" aria-hidden="true" /> <strong>Out of memory.</strong> The run failed with an
          out-of-memory error. Peak process VRAM was{" "}
          {fmtNum(run.peaks["proc/vram_mb"] ?? run.peaks["gpu/vram_used_mb"])} MB.
        </div>
      )}
      {run.failure && (
        <div className="notice error">
          <WarningCircle className="icon" aria-hidden="true" /> <strong>{run.failure.type}:</strong>{" "}
          {run.failure.message}
          {run.failure.stderr && <pre className="log small">{run.failure.stderr}</pre>}
        </div>
      )}

      {(run.question || run.prediction) && (
        <div className="question">
          {run.question && (
            <p>
              <span className="label">Question</span> {run.question}
            </p>
          )}
          {run.prediction && (
            <p>
              <span className="label">Prediction</span> {run.prediction}
            </p>
          )}
        </div>
      )}

      <Annotations run={run} annotate={annotate} />

      {!scopeReady ? (
        <Status loading error={null} />
      ) : (
        <>
          {visibleTabs.length > 0 ? (
            <nav className="tabs" aria-label="Run sections">
              {visibleTabs.map(({ name, icon }) => (
                <button key={name} className={activeTab === name ? "active" : undefined} onClick={() => setTab(name)}>
                  {icon}
                  {name}
                </button>
              ))}
            </nav>
          ) : (
            <div className="notice">
              <EmptyPage className="icon" aria-hidden="true" /> All run tabs are turned off in{" "}
              <a href="#/settings">Settings</a>.
            </div>
          )}

          {activeTab === "Metrics" && (
            <MetricsTab
              metrics={metrics}
              startedAt={run.started_at}
              xMode={xMode}
              setXMode={setXMode}
              smooth={smooth}
              setSmooth={setSmooth}
              logY={logY}
              setLogY={setLogY}
              theme={theme}
              running={running}
            />
          )}
          {activeTab === "System" && <SystemTab system={system} run={run} theme={theme} />}
          {activeTab === "Step time" && <TimingTab id={id} theme={theme} running={running} live={charts.live} />}
          {activeTab === "Energy" && <EnergyTab id={id} running={running} />}
          {activeTab === "Analysis" && <AnalysisTab id={id} theme={theme} />}
          {activeTab === "Lineage" && <LineageTab id={id} />}
          {activeTab === "Logs" && <LogsTab id={id} running={running} live={charts.live} />}
          {activeTab === "Config" && <ConfigTab detail={data} />}
          {activeTab === "Provenance" && <ProvenanceTab detail={data} />}
          {activeTab === "Files" && <FilesTab id={id} detail={data} />}
          {activeTab === "Events" && <EventsTab detail={data} />}
        </>
      )}
    </main>
  );
}

function Annotations({ run, annotate }: { run: RunRow; annotate: (change: Record<string, unknown>) => void }) {
  const [tag, setTag] = useState("");
  const [note, setNote] = useState(run.note);
  useEffect(() => setNote(run.note), [run.note]);
  return (
    <div className="annotations">
      <div className="tags">
        {run.tags.map((name) => (
          <span key={name} className="chip">
            {name}
            <button
              aria-label={`Remove tag ${name}`}
              title={`Remove tag ${name}`}
              onClick={() => annotate({ remove_tags: [name] })}
            >
              <Xmark className="icon" aria-hidden="true" />
            </button>
          </span>
        ))}
        <form
          onSubmit={(event) => {
            event.preventDefault();
            if (tag.trim()) annotate({ add_tags: [tag.trim()] });
            setTag("");
          }}
        >
          <input value={tag} onChange={(e) => setTag(e.target.value)} placeholder="add tag" aria-label="Add tag" size={10} />
        </form>
      </div>
      <input
        className="note"
        value={note}
        placeholder="Add a note…"
        aria-label="Note"
        onChange={(e) => setNote(e.target.value)}
        onBlur={() => note !== run.note && annotate({ note })}
        onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      />
    </div>
  );
}

type ScalarRecords = Extract<StreamMessage, { type: "scalars" }>["records"];
type SystemRecords = Extract<StreamMessage, { type: "system" }>["records"];

// One live message can carry many records. Each series it touches is copied once and then
// appended to, not copied again for every record: over a long run that was a full copy of
// the series' history per record. Series it does not touch keep their identity.
export function appendScalars(
  current: Record<string, MetricSeries>,
  records: ScalarRecords,
): Record<string, MetricSeries> {
  const next = { ...current };
  const copied = new Set<string>();
  for (const record of records) {
    for (const [key, value] of Object.entries(record.m)) {
      if (!copied.has(key)) {
        const old = next[key];
        next[key] = old ? { step: [...old.step], t: [...old.t], value: [...old.value] } : { step: [], t: [], value: [] };
        copied.add(key);
      }
      const series = next[key];
      series.step.push(record.step);
      series.t.push(record.t);
      series.value.push(value);
    }
  }
  return next;
}

export function appendSystem(
  current: Record<string, SystemSeries>,
  records: SystemRecords,
): Record<string, SystemSeries> {
  const next = { ...current };
  const copied = new Set<string>();
  for (const record of records) {
    for (const [key, value] of Object.entries(record.m)) {
      if (!copied.has(key)) {
        const old = next[key];
        next[key] = old ? { t: [...old.t], value: [...old.value] } : { t: [], value: [] };
        copied.add(key);
      }
      next[key].t.push(record.t);
      next[key].value.push(value);
    }
  }
  return next;
}

export function MetricsTab(props: {
  metrics: Record<string, MetricSeries>;
  startedAt: number | null;
  xMode: "step" | "time";
  setXMode: (mode: "step" | "time") => void;
  smooth: number;
  setSmooth: (value: number) => void;
  logY: boolean;
  setLogY: (value: boolean) => void;
  theme: string;
  running: boolean;
}) {
  const { seriesColor } = useSettings();
  const keys = useMemo(() => Object.keys(props.metrics).sort(), [props.metrics]);
  const origin = props.startedAt ?? Math.min(...keys.map((key) => props.metrics[key].t[0] ?? Infinity));
  // Stable inputs let Chart keep its sorted and smoothed data during unrelated live updates.
  const curves = useMemo(() => Object.fromEntries(keys.filter((key) => props.metrics[key].value.length >= 2).map((key) => {
    const series = props.metrics[key];
    const x = props.xMode === "step" ? series.step : series.t.map((t) => t - origin);
    const line: Line = { label: key, color: seriesColor(0), x, y: series.value };
    const last = [...series.value].reverse().find((v) => v !== null);
    return [key, { lines: [line], last }];
  })), [keys, props.metrics, props.xMode, origin, seriesColor]);
  if (keys.length === 0) {
    return (
      <div className="notice">
        <EmptyPage className="icon" aria-hidden="true" />{" "}
        {props.running ? "Waiting for the first metric…" : "This run logged no metrics."} Log them with{" "}
        <code>run.log({"{"}"train/loss": loss{"}"})</code>
      </div>
    );
  }
  return (
    <>
      <ChartControls {...props} />
      {groupKeys(keys.filter((key) => props.metrics[key].value.length >= 2)).map(([group, members]) => (
        <Section key={group} title={group}>
          <div className="chart-grid">
            {members.map((key) => {
              const { lines, last } = curves[key];
              return (
                <figure key={key} className="chart-card">
                  <figcaption>
                    <span>{key}</span>
                    <span className="num muted">{fmtNum(last)}</span>
                  </figcaption>
                  <Chart
                    lines={lines}
                    xLabel={props.xMode === "step" ? "step" : "elapsed"}
                    xFormat={props.xMode === "time" ? fmtElapsed : undefined}
                    logY={props.logY}
                    smooth={props.smooth}
                    theme={props.theme}
                  />
                </figure>
              );
            })}
          </div>
        </Section>
      ))}
      {groupKeys(keys.filter((key) => props.metrics[key].value.length === 1)).map(([group, members]) => (
        <Section key={group} title={group}><LoggedOnce metrics={Object.fromEntries(members.map((key) => [key, props.metrics[key]]))} /></Section>
      ))}
    </>
  );
}

export function LoggedOnce({ metrics }: { metrics: Record<string, MetricSeries> }) {
  const rows = Object.entries(metrics).filter(([, series]) => series.value.length === 1);
  if (!rows.length) return null;
  return <details><summary>Logged once · {rows.length} {rows.length === 1 ? "number" : "numbers"}</summary><table><thead><tr><th>Name</th><th>Value</th><th>Step</th></tr></thead>
    <tbody>{rows.map(([name, series]) => <tr key={name}><td>{name}</td><td>{fmtNum(series.value[0])}</td><td>{fmtNum(series.step[0])}</td></tr>)}</tbody></table></details>;
}

const PEAK_LABELS: Record<string, string> = {
  "proc/vram_mb": "Peak process VRAM",
  "gpu/vram_used_mb": "Peak adapter VRAM",
  "proc/rss_mb": "Peak process RAM",
  "gpu/torch_peak_mb": "Peak PyTorch allocation",
  "gpu/temp_c": "Peak GPU temperature",
  "gpu/temp_hotspot_c": "Peak hotspot temperature",
  "gpu/power_w": "Peak GPU power",
};

/** The unit of a peak, from the suffix every telemetry key carries. */
function peakUnit(key: string): string {
  if (key.endsWith("_mb")) return "MB";
  if (key.endsWith("_c")) return "°C";
  if (key.endsWith("_w")) return "W";
  return "";
}

function SystemTab({ system, run, theme }: { system: Record<string, SystemSeries>; run: RunRow; theme: string }) {
  const { seriesColor } = useSettings();
  const keys = Object.keys(system);
  const origin = run.started_at ?? Math.min(...keys.map((key) => system[key].t[0] ?? Infinity));
  const charts = SYSTEM_CHARTS.filter((chart) => chart.keys.some((key) => system[key]?.t.length));
  return (
    <>
      {Object.keys(run.peaks).length > 0 && (
        <div className="tiles">
          {Object.entries(run.peaks).map(([key, value]) => (
            <div key={key} className="tile">
              <div className="tile-label">{PEAK_LABELS[key] ?? key}</div>
              <div className="tile-value num">
                {fmtNum(value)} {peakUnit(key)}
              </div>
            </div>
          ))}
        </div>
      )}
      {charts.length === 0 && (
        <div className="notice">
          <EmptyPage className="icon" aria-hidden="true" /> No telemetry was recorded for this run.
        </div>
      )}
      <div className="chart-grid">
        {charts.map((chart) => {
          const lines: Line[] = chart.keys
            .filter((key) => system[key]?.t.length)
            .map((key, index) => ({
              label: key,
              color: key === "gpu/vram_total_mb" ? "#999999" : seriesColor(index),
              dash: key === "gpu/vram_total_mb",
              x: system[key].t.map((t) => t - origin),
              y: system[key].value,
            }));
          return (
            <figure key={chart.title} className="chart-card">
              <figcaption>
                <span>
                  {chart.title}
                  {chart.unit && <span className="muted"> ({chart.unit})</span>}
                </span>
              </figcaption>
              <Chart lines={lines} xLabel="elapsed" xFormat={fmtElapsed} theme={theme} />
            </figure>
          );
        })}
      </div>
      {!system["proc/vram_mb"] && system["gpu/vram_used_mb"] && (
        <p className="muted small">Per-process GPU memory is not available on this platform; adapter totals are shown.</p>
      )}
    </>
  );
}

function TimingTab({ id, theme, running, live }: { id: string; theme: string; running: boolean; live: boolean }) {
  const { phaseColor } = useSettings();
  const [refresh, setRefresh] = useState(0);
  const timing = useFetch(() => api.timing(id), [id, refresh]);
  useEffect(() => {
    if (!running || !live) return;
    const timer = window.setInterval(() => setRefresh((n) => n + 1), 5000);
    return () => window.clearInterval(timer);
  }, [running, live]);
  const lines = useMemo<Line[]>(() => {
    const records = (timing.data?.records ?? []).filter((record) => !record.warmup);
    const names = [...new Set(records.flatMap((record) => Object.keys(record.phases)))];
    const steps = records.map((record) => record.step);
    return [
      { label: "data", color: phaseColor("data", 0), x: steps, y: records.map((r) => r.data * 1000) },
      ...names.map((name, index) => ({
        label: name,
        color: phaseColor(name, index),
        x: steps,
        y: records.map((r) => (r.phases[name] ?? 0) * 1000),
      })),
      { label: "other", color: phaseColor("other", 0), x: steps, y: records.map((r) => r.other * 1000) },
    ];
  }, [timing.data, phaseColor]);

  if (!timing.data) return <Status loading={timing.loading} error={timing.error} />;
  const breakdown = timing.data.breakdown;
  if (!hasTiming(breakdown)) {
    return (
      <div className="notice">
        <EmptyPage className="icon" aria-hidden="true" /> No step timing was recorded. Wrap the loop with{" "}
        <code>for batch in run.timed(loader)</code> and the step body with <code>with run.phase("transfer")</code> and{" "}
        <code>with run.phase("compute")</code>.
      </div>
    );
  }
  const isMixed = Boolean(breakdown.mixed_backends && (breakdown.segments?.length ?? 0) > 0);
  const segments = isMixed ? (breakdown.segments ?? []) : [];
  const parts = breakdownParts(breakdown);
  const phaseNames = isMixed
    ? [...new Set(segments.flatMap((seg) => breakdownParts(seg).map((part) => part.name)))]
    : parts.map((part) => part.name);
  const segmentScale = isMixed ? Math.max(0, ...segments.map((seg) => seg.total ?? 0)) : 0;
  const total = breakdown.total ?? 0;
  const outside = breakdown.outside_compute;
  return (
    <>
      {!live && (
        <div className="controls">
          <button onClick={() => setRefresh((n) => n + 1)}>
            <Refresh className="icon" aria-hidden="true" />
            Refresh
          </button>
        </div>
      )}
      {!isMixed && (
        <div className="tiles">
          <div className="tile">
            <div className="tile-label">profiled step (synchronised)</div>
            <div className="tile-value num">{fmtMs(breakdown.total)}</div>
            <div className="tile-note">{fmtNum(breakdown.profiled_steps)} steps</div>
          </div>
          <div className="tile">
            <div className="tile-label">wall time per step (not synchronised)</div>
            <div className="tile-value num">{fmtMs(breakdown.step_time_unprofiled)}</div>
            <div className="tile-note">{fmtNum(breakdown.unprofiled_steps)} steps</div>
          </div>
          {outside !== null && outside !== undefined && (
            <div className={`tile${outside > 0.3 ? " warn" : ""}`}>
              <div className="tile-label">Time outside compute</div>
              <div className="tile-value num">{(100 * outside).toFixed(1)}%</div>
              <div className="tile-note">
                {outside > 0.3
                  ? "Data loading, transfer and overhead take a large share. A faster GPU will not fix that."
                  : "Most of each step is spent computing."}
              </div>
            </div>
          )}
        </div>
      )}
      <Section title="Mean step breakdown" aside={<PhaseLegend names={phaseNames} />}>
        {isMixed ? (
          <>
            {segments.map((seg, index) => (
              <StepBar key={index} breakdown={seg} scale={segmentScale} label={segmentLabel(seg)} />
            ))}
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>Segment</th>
                    <th className="num">profiled step (synchronised)</th>
                    <th className="num">wall time per step (not synchronised)</th>
                    {phaseNames.map((name) => (
                      <th key={name} className="num">
                        {name}
                      </th>
                    ))}
                    <th className="num">time outside compute</th>
                  </tr>
                </thead>
                <tbody>
                  {segments.map((seg, index) => {
                    const segParts = breakdownParts(seg);
                    return (
                      <tr key={index}>
                        <td>{segmentLabel(seg)}</td>
                        <td className="num">{fmtStepWithCount(seg.total, seg.profiled_steps)}</td>
                        <td className="num">{fmtStepWithCount(seg.step_time_unprofiled, seg.unprofiled_steps)}</td>
                        {phaseNames.map((name) => (
                          <td key={name} className="num">
                            {fmtMs(segParts.find((part) => part.name === name)?.seconds)}
                          </td>
                        ))}
                        <td className="num">
                          {seg.outside_compute === null || seg.outside_compute === undefined
                            ? "–"
                            : `${(100 * seg.outside_compute).toFixed(1)}%`}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <>
            <StepBar breakdown={breakdown} />
            {parts.length > 0 && total > 0 && (
              <table className="data narrow">
                <thead>
                  <tr>
                    <th>Phase</th>
                    <th className="num">Time</th>
                    <th className="num">Share</th>
                  </tr>
                </thead>
                <tbody>
                  {parts.map((part) => (
                    <tr key={part.name}>
                      <td>{part.name}</td>
                      <td className="num">{fmtMs(part.seconds)}</td>
                      <td className="num">{((100 * part.seconds) / total).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {breakdown.synced === false && (
              <p className="muted small">
                These timings were not synchronised with the device because no backend was registered, so GPU work may be
                attributed to a later phase. Call <code>select_device(run)</code> for honest numbers.
              </p>
            )}
          </>
        )}
      </Section>
      <Section title="Per profiled step (ms)">
        <Chart lines={lines} xLabel="step" theme={theme} height={240} />
      </Section>
    </>
  );
}

function LogsTab({ id, running, live }: { id: string; running: boolean; live: boolean }) {
  const [stream, setStream] = useState<"stdout" | "stderr">("stdout");
  const [refresh, setRefresh] = useState(0);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const box = useRef<HTMLPreElement>(null);
  const follow = useRef(true);

  useEffect(() => {
    let cancelled = false;
    const load = () =>
      api
        .logs(id, stream)
        .then((body) => {
          if (!cancelled) {
            setText(body.text);
            setError(null);
          }
        })
        .catch((reason: unknown) => !cancelled && setError(String(reason)));
    load();
    const timer = running && live ? window.setInterval(load, 2000) : undefined;
    return () => {
      cancelled = true;
      if (timer) window.clearInterval(timer);
    };
  }, [id, stream, running, live, refresh]);

  useEffect(() => {
    const element = box.current;
    if (element && follow.current) element.scrollTop = element.scrollHeight;
  }, [text]);

  return (
    <>
      <div className="controls">
        {(["stdout", "stderr"] as const).map((name) => (
          <button key={name} className={stream === name ? "active" : undefined} onClick={() => setStream(name)}>
            {name}
          </button>
        ))}
        {running && live && <span className="muted small">refreshing every 2 s</span>}
        {!live && (
          <button onClick={() => setRefresh((n) => n + 1)}>
            <Refresh className="icon" aria-hidden="true" />
            Refresh
          </button>
        )}
      </div>
      {error && (
        <div className="notice error">
          <WarningCircle className="icon" aria-hidden="true" /> {error}
        </div>
      )}
      <pre
        className="log"
        ref={box}
        tabIndex={0}
        onScroll={(event) => {
          const el = event.currentTarget;
          follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
        }}
      >
        {text || <span className="muted">Nothing written to {stream} yet.</span>}
      </pre>
    </>
  );
}

function ConfigTab({ detail }: { detail: Detail }) {
  const flat = flatten(detail.config);
  const overrides = detail.provenance.config_sources?.overrides ?? {};
  if (Object.keys(flat).length === 0) {
    return (
      <div className="notice">
        <EmptyPage className="icon" aria-hidden="true" /> This run has no config.
      </div>
    );
  }
  return (
    <table className="data narrow">
      <thead>
        <tr>
          <th>Key</th>
          <th>Value</th>
          <th />
        </tr>
      </thead>
      <tbody>
        {Object.entries(flat).map(([key, value]) => (
          <tr key={key}>
            <td className="mono">{key}</td>
            <td className="mono">{show(value)}</td>
            <td className="muted small">{key in overrides ? "overridden at launch" : ""}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// The patch is named only where the server found it: a dirty run has none when its only
// changes were untracked files, its patch was over 5 MB, capture.git_patch was off, it was
// imported without --include-patch, or the launcher reported its changes.
function uncommittedChanges(detail: Detail): string {
  const code = detail.provenance.code;
  if (!code?.dirty) return "no";
  if (detail.patch_saved) return "yes (saved as artifacts/dirty.patch)";
  if (code.source === "launcher") return "yes, as the launching machine reported (no patch saved)";
  return "yes (no patch saved)";
}

export function ProvenanceTab({ detail }: { detail: Detail }) {
  const { code, environment, hardware, backend, datasets, seed, command } = detail.provenance;
  const capabilities = (backend?.capabilities ?? {}) as Record<string, unknown>;
  const errors = (capabilities.errors ?? {}) as Record<string, string>;
  return (
    <div className="columns">
      <Section title="Backend">
        {backend ? (
          <>
            <KeyValues
              rows={[
                ["backend", detail.run ? <BackendChip run={detail.run} /> : show(backend.backend)],
                ["requested", show(backend.requested ?? detail.run?.backend_requested)],
                ["selected by", show(backend.selected_by)],
                ["fallback from", show(backend.fallback_from)],
                ["device", show(backend.device_name)],
                ["driver", show(backend.driver)],
                ["VRAM", backend.vram_total_mb ? `${fmtNum(backend.vram_total_mb)} MB` : "–"],
                ["framework", show(backend.framework)],
              ]}
            />
            <div className="caps">
              {Object.entries(capabilities)
                .filter(([, value]) => typeof value === "boolean")
                .map(([name, value]) => (
                  <span key={name} className={`chip ${value ? "ok" : "off"}`} title={errors[name] ?? ""}>
                    {name}: {value ? "yes" : "no"}
                  </span>
                ))}
            </div>
            <p className="muted small">
              Capabilities are measured on this machine for this driver and framework build, not looked up.
            </p>
            {(detail.provenance.backend_history ?? []).map((previous, index) => (
              <p key={index} className="small">
                Earlier in this run: <code>{show(previous.backend)}</code> with {show(previous.framework)}
              </p>
            ))}
          </>
        ) : detail.run?.backend_status === "unverified" ? (
          <p className="muted">
            <BackendChip run={detail.run} /> {backendUnverifiedNote(detail.run)}
          </p>
        ) : (
          <p className="muted">Not recorded. The script did not call select_device(run).</p>
        )}
      </Section>
      <Section title="Code">
        <KeyValues
          rows={[
            ["commit", <span className="mono">{code?.commit ? show(code.commit) : "no commits"}</span>],
            ["branch", show(code?.branch)],
            ["uncommitted changes", uncommittedChanges(detail)],
            ["command", <span className="mono">{(command?.argv ?? []).join(" ")}</span>],
            ["seed", seed ? `${seed.value} (${seed.generators.join(", ")})` : "not recorded"],
          ]}
        />
      </Section>
      <Section title="Environment">
        <KeyValues rows={Object.entries(environment ?? {}).map(([key, value]) => [key, <span className="mono">{show(value)}</span>])} />
      </Section>
      <Section title="Hardware">
        <KeyValues rows={Object.entries(hardware ?? {}).map(([key, value]) => [key, show(value)])} />
      </Section>
      {datasets && Object.keys(datasets).length > 0 && (
        <Section title="Datasets">
          <KeyValues
            rows={Object.entries(datasets).map(([alias, info]) => [
              alias,
              <span>
                {fmtNum(info.files)} files, {fmtBytes(info.bytes ?? 0)},{" "}
                <span className="mono">{(info.sha256 ?? "").slice(0, 12)}</span>
              </span>,
            ])}
          />
        </Section>
      )}
    </div>
  );
}

// The formats the server sends with a media type a browser will display. It
// sends every other artifact as a download; see `_INLINE_ARTIFACT_TYPES` in
// server/app.py.
const INLINE_ARTIFACT = /\.(png|jpe?g|gif|webp|wav|flac|mp3|ogg)$/i;

function shownInline(file: string): boolean {
  return INLINE_ARTIFACT.test(file);
}

function FilesTab({ id, detail }: { id: string; detail: Detail }) {
  return (
    <>
      <Section title="Checkpoints">
        {detail.checkpoints.length === 0 ? (
          <p className="muted">None.</p>
        ) : (
          <table className="data narrow">
            <thead>
              <tr>
                <th className="num">Step</th>
                <th>File</th>
                <th className="num">Size</th>
                <th>Metrics</th>
              </tr>
            </thead>
            <tbody>
              {detail.checkpoints.map((entry) => (
                <tr key={entry.file}>
                  <td className="num">{fmtNum(entry.step)}</td>
                  <td className="mono">{entry.file}</td>
                  <td className="num">{fmtBytes(entry.size)}</td>
                  <td className="small">
                    {Object.entries(entry.metrics ?? {})
                      .map(([key, value]) => `${key}=${fmtNum(value)}`)
                      .join("  ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>
      <Section title="Artifacts">
        {detail.artifacts.some((entry) => !shownInline(entry.file)) && (
          <p className="muted small">
            Only common image and audio formats are previewed. Everything else, including SVG and
            HTML, is offered as a download, because an artifact may come from an imported run.
          </p>
        )}
        {detail.artifacts.length === 0 ? (
          <p className="muted">
            None. Add one with <code>run.log_artifact(path)</code>.
          </p>
        ) : (
          <div className="artifacts">
            {detail.artifacts.map((entry) => {
              const url = api.artifactUrl(id, entry.file);
              return (
                <figure key={entry.file} className="artifact">
                  {entry.kind === "image" && shownInline(entry.file) && (
                    <a href={url} target="_blank" rel="noreferrer">
                      <img src={url} alt={entry.file} loading="lazy" />
                    </a>
                  )}
                  {entry.kind === "audio" && shownInline(entry.file) && (
                    <audio controls preload="none" src={url} />
                  )}
                  <figcaption>
                    <a href={url} target="_blank" rel="noreferrer" className="mono">
                      {entry.file} <OpenNewWindow className="icon" aria-hidden="true" />
                    </a>{" "}
                    <span className="muted small">
                      {entry.kind} · {fmtBytes(entry.size)}
                      {entry.step !== null && ` · step ${entry.step}`}
                    </span>
                  </figcaption>
                </figure>
              );
            })}
          </div>
        )}
      </Section>
    </>
  );
}

function EventsTab({ detail }: { detail: Detail }) {
  return (
    <table className="data">
      <thead>
        <tr>
          <th>Time</th>
          <th>Event</th>
          <th>Details</th>
        </tr>
      </thead>
      <tbody>
        {detail.events.map((event, index) => {
          const { t, type, ...rest } = event;
          return (
            <tr key={index}>
              <td className="mono nowrap">{fmtTime(t)}</td>
              <td>{type}</td>
              <td className="mono small">{Object.keys(rest).length ? JSON.stringify(rest) : ""}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
