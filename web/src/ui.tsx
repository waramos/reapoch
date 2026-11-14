import {
  CheckCircle,
  Clock,
  InfoCircle,
  Pause,
  Play,
  WarningCircle,
  WarningTriangle,
  XmarkCircle,
} from "iconoir-react";
import { Component, type ErrorInfo, type ReactNode } from "react";
import type { Breakdown, RunRow, RunState } from "./api";
import { isHexColor } from "./colors";
import { fmtMs } from "./format";
import { useSettings } from "./settings";

interface ErrorBoundaryProps {
  fallback?: ReactNode;
  resetKey?: unknown;
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false });
    }
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Keep the rest of the dashboard working when one record or view fails to render.
  }

  render(): ReactNode {
    if (this.state.hasError) {
      return (
        this.props.fallback ?? (
          <div className="notice small muted">
            <WarningTriangle className="icon" aria-hidden="true" /> Cannot show this block.
          </div>
        )
      );
    }
    return this.props.children;
  }
}

export function ProjectMarker({ project }: { project?: string | null }) {
  const { scope, projectAccent, projectAccents } = useSettings();
  if (!project) return null;
  const color = scope === project ? projectAccent : projectAccents[project];
  if (!color || !isHexColor(color)) return null;
  return <i className="project-dot" style={{ background: color }} aria-hidden="true" />;
}

export function DisabledViewNotice({ name }: { name: string }) {
  return (
    <main>
      <div className="notice info">
        <InfoCircle className="icon" aria-hidden="true" /> The <strong>{name}</strong> view is turned off in{" "}
        <a href="#/settings">Settings</a>.
      </div>
    </main>
  );
}

export function StateBadge({ state }: { state: RunState | string }) {
  let icon = <Clock className="icon" aria-hidden="true" />;
  if (state === "running") icon = <Play className="icon" aria-hidden="true" />;
  else if (state === "finished" || state === "done") icon = <CheckCircle className="icon" aria-hidden="true" />;
  else if (state === "failed" || state === "timeout") icon = <XmarkCircle className="icon" aria-hidden="true" />;
  else if (state === "stopped" || state === "cancelled" || state === "skipped")
    icon = <Pause className="icon" aria-hidden="true" />;
  return (
    <span className={`badge state-${state}`}>
      {icon}
      {state}
    </span>
  );
}

/** The backend that actually ran. A fallback is shown on the chip itself. */
export function BackendChip({ run }: { run: Pick<RunRow, "backend" | "fallback_from"> }) {
  if (!run.backend) return <span className="muted">–</span>;
  if (run.fallback_from) {
    return (
      <span className="chip warn" title={`${run.fallback_from} was requested but was not available`}>
        <WarningTriangle className="icon" aria-hidden="true" />
        {run.backend} ← {run.fallback_from}
      </span>
    );
  }
  return <span className={`chip backend-${run.backend}`}>{run.backend}</span>;
}

const FLAG_LABELS: Record<string, string> = {
  backend_fallback: "backend fallback",
  op_cpu_fallback: "ops on CPU",
  oom: "out of memory",
  nonfinite_metric: "NaN/inf",
  stop_forced: "killed",
  backend_changed: "backend changed",
  onnx_fidelity_failed: "ONNX mismatch",
};

export function Flags({ flags }: { flags: string[] }) {
  if (flags.length === 0) return null;
  return (
    <span className="flags">
      {flags.map((flag) => (
        <span key={flag} className="chip warn">
          <WarningTriangle className="icon" aria-hidden="true" />
          {FLAG_LABELS[flag] ?? flag}
        </span>
      ))}
    </span>
  );
}

export function Status({ loading, error }: { loading: boolean; error: string | null }) {
  if (error) {
    return (
      <div className="notice error">
        <WarningCircle className="icon" aria-hidden="true" /> Could not load: {error}
      </div>
    );
  }
  if (loading) {
    return (
      <div className="notice">
        <Clock className="icon" aria-hidden="true" /> Loading…
      </div>
    );
  }
  return null;
}

export function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="section">
      <div className="section-head">
        <h2>{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

export function KeyValues({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <table className="kv">
      <tbody>
        {rows.map(([key, value]) => (
          <tr key={key}>
            <th scope="row">{key}</th>
            <td>{value}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function breakdownParts(breakdown: Breakdown): { name: string; seconds: number }[] {
  if (!breakdown.total) return [];
  return [
    { name: "data", seconds: breakdown.data ?? 0 },
    ...Object.entries(breakdown.phases ?? {}).map(([name, seconds]) => ({ name, seconds })),
    { name: "other", seconds: breakdown.other ?? 0 },
  ];
}

/** One horizontal stacked bar of mean step time. `scale` is the widest total on the page. */
export function StepBar({ breakdown, scale, label }: { breakdown: Breakdown; scale?: number; label?: ReactNode }) {
  const { phaseColor } = useSettings();
  const parts = breakdownParts(breakdown);
  const total = breakdown.total ?? 0;
  if (parts.length === 0) return <div className="muted">no step timing recorded</div>;
  const width = (100 * total) / (scale ?? total);
  return (
    <div className="stepbar-row">
      {label !== undefined && <div className="stepbar-label">{label}</div>}
      <div className="stepbar-track">
        <div className="stepbar" style={{ width: `${width}%` }} role="img" aria-label={`mean step ${fmtMs(total)}`}>
          {parts.map((part, index) => (
            <div
              key={part.name}
              className="stepbar-part"
              style={{ width: `${(100 * part.seconds) / total}%`, background: phaseColor(part.name, index) }}
              title={`${part.name}: ${fmtMs(part.seconds)} (${((100 * part.seconds) / total).toFixed(1)}%)`}
            />
          ))}
        </div>
      </div>
      <div className="stepbar-total num">{fmtMs(total)}</div>
    </div>
  );
}

export function PhaseLegend({ names }: { names: string[] }) {
  const { phaseColor } = useSettings();
  return (
    <div className="legend">
      {names.map((name, index) => (
        <span key={name}>
          <i style={{ background: phaseColor(name, index - 1) }} />
          {name}
        </span>
      ))}
    </div>
  );
}

export function ChartControls(props: {
  xMode: "step" | "time";
  setXMode: (mode: "step" | "time") => void;
  smooth: number;
  setSmooth: (value: number) => void;
  logY: boolean;
  setLogY: (value: boolean) => void;
}) {
  return (
    <div className="controls">
      <label>
        x axis{" "}
        <select value={props.xMode} onChange={(e) => props.setXMode(e.target.value as "step" | "time")}>
          <option value="step">step</option>
          <option value="time">elapsed time</option>
        </select>
      </label>
      <label>
        smoothing{" "}
        <input
          type="range"
          min={0}
          max={0.98}
          step={0.02}
          value={props.smooth}
          onChange={(e) => props.setSmooth(Number(e.target.value))}
        />{" "}
        <span className="num">{props.smooth.toFixed(2)}</span>
      </label>
      <label>
        <input type="checkbox" checked={props.logY} onChange={(e) => props.setLogY(e.target.checked)} /> log y
      </label>
    </div>
  );
}

/** Group metric keys by the part before the first slash. */
export function groupKeys(keys: string[]): [string, string[]][] {
  const groups = new Map<string, string[]>();
  for (const key of keys) {
    const group = key.includes("/") ? key.split("/")[0] : "other";
    groups.set(group, [...(groups.get(group) ?? []), key]);
  }
  const rank = (name: string) => (name === "train" ? 0 : name === "val" ? 1 : name === "other" ? 9 : 5);
  return [...groups.entries()].sort((a, b) => rank(a[0]) - rank(b[0]) || a[0].localeCompare(b[0]));
}
