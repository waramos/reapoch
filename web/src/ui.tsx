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
import type { Breakdown, RunRow, RunState, TimingSegment } from "./api";
import { isHexColor } from "./colors";
import { fmtMs, fmtNum } from "./format";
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

export function backendUnverifiedNote(run: Pick<RunRow, "backend_requested">): string {
  return run.backend_requested
    ? `The script never reported which device it used. Requested: ${run.backend_requested}.`
    : "The script never reported which device it used.";
}

/** The backend that actually ran, with its verification status in words. */
export function BackendChip({
  run,
}: {
  run: Pick<RunRow, "backend" | "fallback_from" | "backend_requested" | "backend_status">;
}) {
  const status = run.backend_status;
  if (status === "unverified") {
    return (
      <span className="chip warn" title={backendUnverifiedNote(run)}>
        <WarningTriangle className="icon" aria-hidden="true" />
        not verified
      </span>
    );
  }
  if (!run.backend) return <span className="muted">–</span>;
  if (status === "fallback" || run.fallback_from) {
    const from = run.fallback_from ?? run.backend_requested;
    return (
      <span
        className="chip warn"
        title={from ? `${from} was requested but was not available` : "Requested backend was not available"}
      >
        <WarningTriangle className="icon" aria-hidden="true" />
        {run.backend} ({from ? `fallback from ${from}` : "fallback"})
      </span>
    );
  }
  if (status === "mixed") {
    return (
      <span className="chip warn" title="The run was resumed on a different backend">
        <WarningTriangle className="icon" aria-hidden="true" />
        {run.backend} (changed during the run)
      </span>
    );
  }
  if (status === "failed") {
    return (
      <span
        className="chip warn"
        title="A small FP32 computation on the device raised an error or did not match the CPU"
      >
        <WarningTriangle className="icon" aria-hidden="true" />
        {run.backend} (failed its device check)
      </span>
    );
  }
  if (status === "reported") {
    return (
      <span
        className={`chip backend-${run.backend}`}
        title="The script registered a device; no check ran on it"
      >
        {run.backend} <span className="muted">(reported, not checked)</span>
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
  backend_arch_unsupported: "no GPU code for this card",
  hsa_override: "arch override set",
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
  if (!breakdown.total || breakdown.total <= 0) return [];
  return [
    { name: "data", seconds: breakdown.data ?? 0 },
    ...Object.entries(breakdown.phases ?? {}).map(([name, seconds]) => ({ name, seconds: seconds ?? 0 })),
    { name: "other", seconds: breakdown.other ?? 0 },
  ];
}

export function hasTiming(breakdown: Breakdown): boolean {
  if (breakdown.mixed_backends && (breakdown.segments?.length ?? 0) > 0) {
    return breakdown.segments!.some(
      (seg) =>
        (seg.total !== null && seg.total !== undefined && seg.total > 0) ||
        (seg.step_time_unprofiled !== null && seg.step_time_unprofiled !== undefined),
    );
  }
  return (
    (breakdown.total !== null && breakdown.total !== undefined && breakdown.total > 0) ||
    (breakdown.step_time_unprofiled !== null && breakdown.step_time_unprofiled !== undefined)
  );
}

export function segmentLabel(seg: TimingSegment): string {
  const backend = seg.backend || "unverified";
  return seg.framework ? `${backend} · ${seg.framework}` : backend;
}

export function fmtStepWithCount(seconds: number | null | undefined, steps: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return "–";
  }
  const base = fmtMs(seconds);
  return steps !== null && steps !== undefined ? `${base} (${fmtNum(steps)} steps)` : base;
}

/** One horizontal stacked bar of mean step time. `scale` is the widest total on the page. */
export function StepBar({ breakdown, scale, label }: { breakdown: Breakdown; scale?: number; label?: ReactNode }) {
  const { phaseColor } = useSettings();
  const parts = breakdownParts(breakdown);
  const total = breakdown.total ?? null;
  if (parts.length === 0 && (breakdown.step_time_unprofiled === null || breakdown.step_time_unprofiled === undefined)) {
    return <div className="muted">no step timing recorded</div>;
  }
  const denom = scale && scale > 0 ? scale : total && total > 0 ? total : 1;
  const width = total && total > 0 ? Math.min(100, (100 * total) / denom) : 0;
  return (
    <div className={label !== undefined ? "stepbar-row" : "stepbar-row no-label"}>
      {label !== undefined && <div className="stepbar-label">{label}</div>}
      <div className="stepbar-track">
        {parts.length > 0 && total && total > 0 ? (
          <div className="stepbar" style={{ width: `${width}%` }} role="img" aria-label={`profiled step (synchronised) ${fmtMs(total)}`}>
            {parts.map((part, index) => (
              <div
                key={part.name}
                className="stepbar-part"
                style={{ width: `${(100 * part.seconds) / total}%`, background: phaseColor(part.name, index) }}
                title={`${part.name}: ${fmtMs(part.seconds)} (${((100 * part.seconds) / total).toFixed(1)}%)`}
              />
            ))}
          </div>
        ) : (
          <span className="muted small">–</span>
        )}
      </div>
      <div className="stepbar-totals">
        <span className="stepbar-total">
          <span className="muted small">profiled step (synchronised): </span>
          <span className="num">{fmtStepWithCount(breakdown.total, breakdown.profiled_steps)}</span>
        </span>
        <span className="stepbar-total">
          <span className="muted small">wall time per step (not synchronised): </span>
          <span className="num">{fmtStepWithCount(breakdown.step_time_unprofiled, breakdown.unprofiled_steps)}</span>
        </span>
      </div>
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
