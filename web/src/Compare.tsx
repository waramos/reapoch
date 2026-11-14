import { EmptyPage, InfoCircle } from "iconoir-react";
import { useEffect, useState } from "react";
import { api, type DiffRow, type MetricSeries, useFetch } from "./api";
import { Chart, type Line } from "./Chart";
import { fmtDuration, fmtMs, fmtNum, shortId, show } from "./format";
import { useSettings } from "./settings";
import {
  BackendChip,
  breakdownParts,
  ChartControls,
  Flags,
  groupKeys,
  PhaseLegend,
  Section,
  StateBadge,
  Status,
  StepBar,
} from "./ui";

function DiffTable({ rows, labels, onlyDiffs }: { rows: DiffRow[]; labels: React.ReactNode[]; onlyDiffs: boolean }) {
  const shown = onlyDiffs ? rows.filter((row) => row.differs) : rows;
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
              {row.values.map((value, index) => (
                <td key={index} className="mono">
                  {show(value)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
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
  const timings = data.timing;
  const scale = Math.max(0, ...timings.map((timing) => timing.total ?? 0));
  const phaseNames = [...new Set(timings.flatMap((timing) => breakdownParts(timing).map((part) => part.name)))];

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
          "No recorded difference in config, code, environment, hardware or backend."
        )}
      </div>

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
        {metricKeys.length === 0 && <p className="muted">No metrics to plot.</p>}
        {groupKeys(metricKeys).map(([group, members]) => (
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
        {scale === 0 ? (
          <p className="muted">No step timing recorded.</p>
        ) : (
          <>
            {timings.map((timing, index) => (
              <StepBar key={index} breakdown={timing} scale={scale} label={labels[index]} />
            ))}
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>Phase (mean)</th>
                    {labels.map((label, index) => (
                      <th key={index} className="num">
                        {label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {phaseNames.map((name) => (
                    <tr key={name}>
                      <td>{name}</td>
                      {timings.map((timing, index) => (
                        <td key={index} className="num">
                          {fmtMs(breakdownParts(timing).find((part) => part.name === name)?.seconds)}
                        </td>
                      ))}
                    </tr>
                  ))}
                  <tr>
                    <td>time outside compute</td>
                    {timings.map((timing, index) => (
                      <td key={index} className="num">
                        {timing.outside_compute === null || timing.outside_compute === undefined
                          ? "–"
                          : `${(100 * timing.outside_compute).toFixed(1)}%`}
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
      {Object.entries(data.provenance).map(([section, rows]) => (
        <Section key={section} title={section[0].toUpperCase() + section.slice(1)}>
          <DiffTable rows={rows} labels={labels} onlyDiffs={onlyDiffs} />
        </Section>
      ))}
    </main>
  );
}
