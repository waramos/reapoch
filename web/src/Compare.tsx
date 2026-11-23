import { EmptyPage, InfoCircle, WarningTriangle } from "iconoir-react";
import { type ReactNode, useEffect, useState } from "react";
import { api, type Breakdown, type Caution, type DiffRow, type MetricSeries, useFetch } from "./api";
import { Chart, type Line } from "./Chart";
import { fmtDuration, fmtMs, fmtNum, shortId, show } from "./format";
import { useSettings } from "./settings";
import {
  BackendChip,
  breakdownParts,
  ChartControls,
  Flags,
  fmtStepWithCount,
  groupKeys,
  hasTiming,
  PhaseLegend,
  Section,
  segmentLabel,
  StateBadge,
  Status,
  StepBar,
} from "./ui";

const CAUTION_SECTIONS = ["backend", "timing", "code", "data"];
const PROVENANCE_SECTIONS = ["code", "data", "environment", "hardware", "backend", "seed"];

function groupCautions(cautions: Caution[]): [string, Caution[]][] {
  const bySection = new Map<string, Caution[]>();
  for (const caution of cautions) {
    const section = caution.section || "other";
    bySection.set(section, [...(bySection.get(section) ?? []), caution]);
  }
  return [...bySection.entries()].sort(([a], [b]) => {
    const ia = CAUTION_SECTIONS.indexOf(a);
    const ib = CAUTION_SECTIONS.indexOf(b);
    if (ia === -1 && ib === -1) return 0;
    if (ia === -1) return 1;
    if (ib === -1) return -1;
    return ia - ib;
  });
}

function orderProvenance(provenance: Record<string, DiffRow[]>): [string, DiffRow[]][] {
  return Object.entries(provenance).sort(([a], [b]) => {
    const ia = PROVENANCE_SECTIONS.indexOf(a);
    const ib = PROVENANCE_SECTIONS.indexOf(b);
    if (ia === -1 && ib === -1) return 0;
    if (ia === -1) return 1;
    if (ib === -1) return -1;
    return ia - ib;
  });
}

export function DiffTable({ rows, labels, onlyDiffs }: { rows: DiffRow[]; labels: ReactNode[]; onlyDiffs: boolean }) {
  const shown = onlyDiffs ? rows.filter((row) => row.differs) : rows;
  // Rows that are empty for every run do not differ, and "no differences" would then claim
  // more than is known: say that nothing was recorded.
  const recorded = rows.some((row) => row.values.some((value) => value !== null && value !== undefined));
  if (rows.length > 0 && !recorded) return <p className="muted">Not recorded for any of these runs.</p>;
  if (shown.length === 0) return <p className="muted">No differences.</p>;
  return (
    <div className="table-wrap">
      <table className="data">
        <thead>
          <tr>
            <th>Key</th>
            {labels.map((label, index) => (
              <th key={index}>{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {shown.map((row) => (
            <tr key={row.key} className={row.differs ? "differs" : undefined}>
              <td className="mono">{row.key}</td>
              {row.values.map((value, index) => {
                const formatted = show(value);
                const fullTitle = typeof value === "string" && value !== formatted ? value : undefined;
                return (
                  <td key={index} className="mono" title={fullTitle}>
                    {formatted}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The metrics that at least one run logged twice or more, so that a line can be drawn. */
export function keysWithCurves(keys: string[], series: Record<string, Record<string, MetricSeries>>): string[] {
  return keys.filter((key) => Object.values(series).some((byKey) => (byKey[key]?.step.length ?? 0) >= 2));
}

export function Compare({ ids, theme }: { ids: string[]; theme: string }) {
  const { seriesColor, charts, setScope } = useSettings();
  const comparison = useFetch(() => api.compare(ids), [ids.join(",")]);
  const [series, setSeries] = useState<Record<string, Record<string, MetricSeries>>>({});
  const [xMode, setXMode] = useState<"step" | "time">("step");
  const [smooth, setSmooth] = useState(() => charts.smoothing);
  const [logY, setLogY] = useState(false);
  const [onlyDiffs, setOnlyDiffs] = useState(true);

  useEffect(() => {
    setScope(null);
  }, [setScope]);

  useEffect(() => {
    setSmooth(charts.smoothing);
  }, [charts.smoothing]);

  useEffect(() => {
    let cancelled = false;
    setSeries({});
    Promise.all(ids.map((id) => api.metrics(id, charts.max_points).then((body) => [id, body.series] as const)))
      .then((entries) => !cancelled && setSeries(Object.fromEntries(entries)))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ids.join(","), charts.max_points]);

  if (ids.length < 2) {
    return (
      <main>
        <div className="notice">
          <EmptyPage className="icon" aria-hidden="true" /> Select two or more runs on the <a href="#/">runs page</a> to
          compare them.
        </div>
      </main>
    );
  }
  const data = comparison.data;
  if (!data) {
    return (
      <main>
        <Status loading={comparison.loading} error={comparison.error} />
      </main>
    );
  }

  const labels = data.runs.map((run, index) => (
    <a key={run.id} href={`#/runs/${run.id}`} className="run-label">
      <i style={{ background: seriesColor(index) }} />
      {run.name ?? shortId(run.id)}
    </a>
  ));
  const metricKeys = [...new Set(Object.values(series).flatMap((byKey) => Object.keys(byKey)))].sort();
  // A number that every run logged once (a test score, a count) has no curve: a chart of it
  // is an empty box. Four fine-tuning runs compared this way showed 25 empty boxes before the
  // table that holds their values (2026-11-18). Such a metric is left to that table.
  const curveKeys = keysWithCurves(metricKeys, series);
  const onceCount = metricKeys.length - curveKeys.length;
  const timingEntries: { key: string; label: ReactNode; breakdown: Breakdown }[] = data.timing.flatMap(
    (timing, index) => {
      if (timing.mixed_backends && (timing.segments?.length ?? 0) > 0) {
        return timing.segments!.map((seg, segIndex) => ({
          key: `${index}-${segIndex}`,
          label: (
            <span>
              {labels[index]} <span className="muted small">{segmentLabel(seg)}</span>
            </span>
          ),
          breakdown: seg,
        }));
      }
      return [{ key: `${index}`, label: labels[index], breakdown: timing }];
    },
  );
  const anyTiming = data.timing.some((timing) => hasTiming(timing));
  const scale = Math.max(0, ...timingEntries.map((entry) => entry.breakdown.total ?? 0));
  const phaseNames = [
    ...new Set(timingEntries.flatMap((entry) => breakdownParts(entry.breakdown).map((part) => part.name))),
  ];
  const cautionGroups = groupCautions(data.cautions ?? []);
  const provenanceSections = orderProvenance(data.provenance);

  return (
    <main>
      <div className="run-head">
        <div className="run-title">
          <a href="#/" className="muted">
            Runs
          </a>
          <span className="muted"> / </span>
          <h1>Compare {data.runs.length} runs</h1>
        </div>
      </div>
      <div className={`notice ${data.what_changed.length ? "info" : ""}`}>
        <InfoCircle className="icon" aria-hidden="true" />{" "}
        {data.what_changed.length ? (
          <>
            These runs differ in: <strong>{data.what_changed.join(", ")}</strong>. Everything else that was recorded
            is the same.
          </>
        ) : (
          "No recorded difference in config, code, data, environment, hardware or backend."
        )}
      </div>
      {cautionGroups.length > 0 && (
        <div className="notice warn">
          <div>
            <WarningTriangle className="icon" aria-hidden="true" /> <strong>Cautions</strong>
          </div>
          {cautionGroups.map(([section, items]) => (
            <div key={section} className="caution-group">
              <span className="label">{section}</span>
              <ul className="caution-list">
                {items.map((caution, index) => {
                  const runIndex = data.runs.findIndex((run) => run.id === caution.run);
                  const runLabel =
                    runIndex >= 0 ? labels[runIndex] : <span className="mono">{shortId(caution.run)}</span>;
                  return (
                    <li key={`${caution.run}-${caution.kind}-${index}`}>
                      {runLabel}: {caution.text}
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </div>
      )}

      <div className="table-wrap">
        <table className="data">
          <thead>
            <tr>
              <th />
              {labels.map((label, index) => (
                <th key={index}>{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">State</th>
              {data.runs.map((run) => (
                <td key={run.id}>
                  <StateBadge state={run.state} />
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">Backend</th>
              {data.runs.map((run) => (
                <td key={run.id}>
                  <BackendChip run={run} />
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">Device</th>
              {data.runs.map((run) => (
                <td key={run.id}>{run.device_name ?? "–"}</td>
              ))}
            </tr>
            <tr>
              <th scope="row">Framework</th>
              {data.runs.map((run) => (
                <td key={run.id}>{run.framework ?? "–"}</td>
              ))}
            </tr>
            <tr>
              <th scope="row">Time</th>
              {data.runs.map((run) => (
                <td key={run.id}>{fmtDuration(run.duration_s)}</td>
              ))}
            </tr>
            <tr>
              <th scope="row">Flags</th>
              {data.runs.map((run) => (
                <td key={run.id}>
                  <Flags flags={run.flags} />
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>

      <Section title="Metrics" aside={<ChartControls {...{ xMode, setXMode, smooth, setSmooth, logY, setLogY }} />}>
        {curveKeys.length === 0 && <p className="muted">No metrics to plot.</p>}
        {onceCount > 0 && (
          <p className="muted small">
            {onceCount} {onceCount === 1 ? "metric was" : "metrics were"} logged once by every run and{" "}
            {onceCount === 1 ? "has" : "have"} no curve: the table of last values below has{" "}
            {onceCount === 1 ? "it" : "them"}.
          </p>
        )}
        {groupKeys(curveKeys).map(([group, members]) => (
          <div key={group}>
            <h3>{group}</h3>
            <div className="chart-grid">
              {members.map((key) => {
                const lines: Line[] = data.runs.flatMap((run, index) => {
                  const found = series[run.id]?.[key];
                  if (!found || found.step.length === 0) return [];
                  const origin = run.started_at ?? found.t[0];
                  return [
                    {
                      label: run.name ?? shortId(run.id),
                      color: seriesColor(index),
                      x: xMode === "step" ? found.step : found.t.map((t) => t - origin),
                      y: found.value,
                    },
                  ];
                });
                return (
                  <figure key={key} className="chart-card">
                    <figcaption>
                      <span>{key}</span>
                    </figcaption>
                    <Chart
                      lines={lines}
                      xLabel={xMode === "step" ? "step" : "elapsed"}
                      xFormat={xMode === "time" ? fmtDuration : undefined}
                      logY={logY}
                      smooth={smooth}
                      theme={theme}
                    />
                  </figure>
                );
              })}
            </div>
          </div>
        ))}
      </Section>

      <Section title="Last value per metric">
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>Metric</th>
                {labels.map((label, index) => (
                  <th key={index} className="num">
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.metrics.map((metric) => {
                const lasts = metric.values.map((value) => value?.last ?? null);
                const finite = lasts.filter((value): value is number => value !== null);
                const best = metric.key.toLowerCase().includes("loss") && finite.length > 1 ? Math.min(...finite) : null;
                return (
                  <tr key={metric.key}>
                    <td className="mono">{metric.key}</td>
                    {lasts.map((value, index) => (
                      <td key={index} className={`num${value !== null && value === best ? " best" : ""}`}>
                        {fmtNum(value)}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title="Step time" aside={<PhaseLegend names={phaseNames} />}>
        {!anyTiming ? (
          <p className="muted">No step timing recorded.</p>
        ) : (
          <>
            {timingEntries.map((entry) => (
              <StepBar key={entry.key} breakdown={entry.breakdown} scale={scale} label={entry.label} />
            ))}
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>Phase (mean)</th>
                    {timingEntries.map((entry) => (
                      <th key={entry.key} className="num">
                        {entry.label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>profiled step (synchronised)</td>
                    {timingEntries.map((entry) => (
                      <td key={entry.key} className="num">
                        {fmtStepWithCount(entry.breakdown.total, entry.breakdown.profiled_steps)}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td>wall time per step (not synchronised)</td>
                    {timingEntries.map((entry) => (
                      <td key={entry.key} className="num">
                        {fmtStepWithCount(entry.breakdown.step_time_unprofiled, entry.breakdown.unprofiled_steps)}
                      </td>
                    ))}
                  </tr>
                  {phaseNames.map((name) => (
                    <tr key={name}>
                      <td>{name}</td>
                      {timingEntries.map((entry) => (
                        <td key={entry.key} className="num">
                          {fmtMs(breakdownParts(entry.breakdown).find((part) => part.name === name)?.seconds)}
                        </td>
                      ))}
                    </tr>
                  ))}
                  <tr>
                    <td>time outside compute</td>
                    {timingEntries.map((entry) => (
                      <td key={entry.key} className="num">
                        {entry.breakdown.outside_compute === null || entry.breakdown.outside_compute === undefined
                          ? "–"
                          : `${(100 * entry.breakdown.outside_compute).toFixed(1)}%`}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </>
        )}
      </Section>

      <Section
        title="Config"
        aside={
          <label className="small">
            <input type="checkbox" checked={onlyDiffs} onChange={(e) => setOnlyDiffs(e.target.checked)} /> differences
            only
          </label>
        }
      >
        <DiffTable rows={data.config} labels={labels} onlyDiffs={onlyDiffs} />
      </Section>
      {provenanceSections.map(([section, rows]) => (
        <Section key={section} title={section ? section[0].toUpperCase() + section.slice(1) : section}>
          <DiffTable rows={rows} labels={labels} onlyDiffs={onlyDiffs} />
        </Section>
      ))}
    </main>
  );
}
