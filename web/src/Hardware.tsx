import { EmptyPage } from "iconoir-react";
import { useEffect, useMemo, useState } from "react";
import { api, type RunRow, useFetch } from "./api";
import { fmtNum, median, show } from "./format";
import { useSettings } from "./settings";
import { BackendChip, Flags, KeyValues, Section, Status } from "./ui";

interface Group {
  key: string;
  gpu: string;
  backend: string | null;
  framework: string;
  runs: RunRow[];
}

export function Hardware() {
  const { seriesColor, setScope } = useSettings();
  useEffect(() => {
    setScope(null);
  }, [setScope]);
  const meta = useFetch(() => api.meta(), []);
  const runs = useFetch(() => api.runs({ limit: 2000 }), []);
  const metricKeys = runs.data?.metric_keys ?? [];
  const [metric, setMetric] = useState<string | null>(null);
  const chosen = metric ?? metricKeys.find((key) => key.startsWith("perf/")) ?? metricKeys[0] ?? null;

  const groups = useMemo<Group[]>(() => {
    const map = new Map<string, Group>();
    for (const run of runs.data?.runs ?? []) {
      if (!run.backend) continue;
      const key = [run.hardware_fingerprint, run.backend, run.framework].join("|");
      const group = map.get(key) ?? {
        key,
        gpu: run.gpu ?? run.device_name ?? "unknown",
        backend: run.backend,
        framework: run.framework ?? "–",
        runs: [],
      };
      group.runs.push(run);
      map.set(key, group);
    }
    return [...map.values()];
  }, [runs.data]);

  const figure = (group: Group): number | null => {
    if (!chosen) return null;
    const values = group.runs
      .map((run) => run.metrics?.[chosen]?.last)
      .filter((value): value is number => typeof value === "number");
    return median(values);
  };
  const ranked = [...groups].sort((a, b) => (figure(b) ?? -Infinity) - (figure(a) ?? -Infinity));
  const top = Math.max(0, ...ranked.map((group) => figure(group) ?? 0));
  const hardware = meta.data?.hardware ?? {};

  return (
    <main>
      <div className="run-head">
        <div className="run-title">
          <h1>Hardware</h1>
        </div>
      </div>
      <Status loading={runs.loading && !runs.data} error={runs.error ?? meta.error} />
      <div className="columns">
        <Section title="This machine">
          <KeyValues
            rows={["gpu", "gpu_driver", "gpu_vram_mb", "cpu", "cpu_threads", "ram_gb", "os_name", "fingerprint"]
              .filter((key) => hardware[key] !== undefined && hardware[key] !== null)
              .map((key) => [key.replace(/_/g, " "), show(hardware[key])])}
          />
        </Section>
        <Section title="How to read this">
          <p className="small">
            Runs are grouped by machine state, backend and framework build. The figure is the median of each run's last
            value for the chosen metric. Comparing groups only means something when the runs share a config, so use{" "}
            <code>tt run --backend rocm,directml,cpu</code> to run one config on each backend.
          </p>
        </Section>
      </div>

      <Section
        title="Backends on record"
        aside={
          <label className="small">
            metric{" "}
            <select value={chosen ?? ""} onChange={(e) => setMetric(e.target.value)}>
              {metricKeys.map((key) => (
                <option key={key}>{key}</option>
              ))}
            </select>
          </label>
        }
      >
        {ranked.length === 0 && runs.data && (
          <div className="notice">
            <EmptyPage className="icon" aria-hidden="true" /> No run has recorded a backend yet. Call{" "}
            <code>select_device(run)</code> in the training script.
          </div>
        )}
        {ranked.length > 0 && (
          <>
            <div className="bars" role="img" aria-label={`Median ${chosen ?? "metric"} per backend`}>
              {ranked.map((group, index) => {
                const value = figure(group);
                return (
                  <div key={group.key} className="bar-row">
                    <div className="bar-label">
                      {group.backend} <span className="muted small">{group.framework}</span>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar"
                        style={{ width: `${value && top ? (100 * value) / top : 0}%`, background: seriesColor(index) }}
                      />
                    </div>
                    <div className="bar-value num">{fmtNum(value)}</div>
                  </div>
                );
              })}
            </div>
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>GPU</th>
                    <th>Backend</th>
                    <th>Framework</th>
                    <th className="num">Runs</th>
                    <th className="num">Median {chosen}</th>
                    <th>Flags seen</th>
                  </tr>
                </thead>
                <tbody>
                  {ranked.map((group) => (
                    <tr key={group.key}>
                      <td>{group.gpu}</td>
                      <td>
                        <BackendChip run={{ backend: group.backend, fallback_from: null }} />
                      </td>
                      <td className="mono small">{group.framework}</td>
                      <td className="num">{group.runs.length}</td>
                      <td className="num">{fmtNum(figure(group))}</td>
                      <td>
                        <Flags flags={[...new Set(group.runs.flatMap((run) => run.flags))].sort()} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </Section>
    </main>
  );
}
