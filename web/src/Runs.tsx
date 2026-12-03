import {
  EmptyPage,
  GitCompare,
  NavArrowDown,
  NavArrowUp,
  Refresh,
  Search,
  ViewColumns3,
} from "iconoir-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type RunRow, type StreamMessage, useFetch, useStream } from "./api";
import { fmtDuration, fmtNum, loadSetting, saveSetting, shortId } from "./format";
import { useSettings } from "./settings";
import { BackendChip, Flags, ProjectMarker, StateBadge, Status } from "./ui";

type SortKey = { column: string; descending: boolean };

function cell(row: RunRow, column: string): unknown {
  if (column.startsWith("m:")) return row.metrics?.[column.slice(2)]?.last ?? null;
  if (column.startsWith("p:")) return row.params?.[column.slice(2)] ?? null;
  if (column === "result") return row.result?.value ?? null;
  if (column === "duration") return liveDuration(row);
  return (row as unknown as Record<string, unknown>)[column] ?? null;
}

function liveDuration(row: RunRow): number | null {
  if (row.duration_s !== null) return row.duration_s;
  if (row.state === "running" && row.started_at) return Date.now() / 1000 - row.started_at;
  return null;
}

export function defaultColumns(metricKeys: string[]): string[] {
  const losses = metricKeys.filter((key) => key.toLowerCase().includes("loss"));
  const rest = metricKeys.filter((key) => !losses.includes(key) && key !== "epoch");
  return ["result", ...[...losses, ...rest].slice(0, 3).map((key) => `m:${key}`)];
}

export function Runs() {
  const { setScope, charts } = useSettings();
  const [project, setProject] = useState<string>(() => loadSetting("project", ""));
  const [state, setState] = useState("");
  const [query, setQuery] = useState("");
  const [archived, setArchived] = useState(false);
  const [sort, setSort] = useState<SortKey>({ column: "id", descending: true });
  const [selected, setSelected] = useState<string[]>([]);
  const [chosen, setChosen] = useState<string[] | null>(() => loadSetting<string[] | null>("columns", null));
  const [choosing, setChoosing] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [, tick] = useState(0);

  useEffect(() => {
    setScope(project || null);
  }, [project, setScope]);

  const projects = useFetch(() => api.projects(), []);
  const runs = useFetch(
    () => api.runs({ project, state, q: query, archived, limit: 500 }),
    [project, state, query, archived, refresh],
  );
  const { data, setData } = runs;

  const onMessage = useCallback(
    (message: StreamMessage) => {
      if (!data) return;
      if (message.type === "removed") {
        setData({ ...data, runs: data.runs.filter((row) => row.id !== message.run) });
      } else if (message.type === "run") {
        const row = message.row;
        const matches =
          (!project || row.project === project) && (!state || row.state === state) && (archived || !row.archived);
        const others = data.runs.filter((existing) => existing.id !== row.id);
        const next = matches ? [...others, row] : others;
        const metricKeys = new Set([...data.metric_keys, ...Object.keys(row.metrics ?? {})]);
        const paramKeys = new Set([...data.param_keys, ...Object.keys(row.params ?? {})]);
        setData({ ...data, runs: next, metric_keys: [...metricKeys].sort(), param_keys: [...paramKeys].sort() });
      }
    },
    [data, setData, project, state, archived],
  );
  useStream(onMessage, charts.live);

  // Running durations tick once a second without refetching anything.
  const anyRunning = data?.runs.some((row) => row.state === "running") ?? false;
  useEffect(() => {
    if (!anyRunning) return;
    const timer = window.setInterval(() => tick((n) => n + 1), 1000);
    return () => window.clearInterval(timer);
  }, [anyRunning]);

  const columns = chosen ?? defaultColumns(data?.metric_keys ?? []);
  const rows = useMemo(() => {
    const list = [...(data?.runs ?? [])];
    list.sort((a, b) => {
      const left = cell(a, sort.column) as string | number | null;
      const right = cell(b, sort.column) as string | number | null;
      if (left === right) return a.id < b.id ? 1 : -1;
      if (left === null) return 1; // runs without a value sort last either way
      if (right === null) return -1;
      const order = left < right ? -1 : 1;
      return sort.descending ? -order : order;
    });
    return list;
  }, [data, sort]);

  const sortArrow = (column: string) =>
    sort.column === column ? (
      sort.descending ? (
        <NavArrowDown className="icon" aria-hidden="true" />
      ) : (
        <NavArrowUp className="icon" aria-hidden="true" />
      )
    ) : null;

  const header = (column: string, label: string, numeric = false) => (
    <th
      className={numeric ? "num sortable" : "sortable"}
      aria-sort={sort.column === column ? (sort.descending ? "descending" : "ascending") : "none"}
    >
      <button
        className="th-button"
        onClick={() => setSort({ column, descending: sort.column === column ? !sort.descending : true })}
      >
        {label} {sortArrow(column)}
      </button>
    </th>
  );

  const toggleColumn = (column: string) => {
    const next = columns.includes(column) ? columns.filter((c) => c !== column) : [...columns, column];
    setChosen(next);
    saveSetting("columns", next);
  };
  const toggleSelected = (id: string) =>
    setSelected((current) => (current.includes(id) ? current.filter((x) => x !== id) : [...current, id]));

  return (
    <main>
      <div className="toolbar">
        <label>
          project <ProjectMarker project={project || null} />
          <select
            value={project}
            onChange={(e) => {
              setProject(e.target.value);
              saveSetting("project", e.target.value);
            }}
          >
            <option value="">All projects</option>
            {(projects.data ?? []).map((p) => (
              <option key={p.project} value={p.project}>
                {p.project} ({p.runs})
              </option>
            ))}
          </select>
        </label>
        <label>
          state{" "}
          <select value={state} onChange={(e) => setState(e.target.value)}>
            <option value="">any</option>
            {["running", "finished", "failed", "stopped", "stale"].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
        <span className="search-wrap">
          <Search className="icon" aria-hidden="true" />
          <input
            type="search"
            placeholder="Search name, id, config…"
            aria-label="Search runs"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </span>
        <label>
          <input type="checkbox" checked={archived} onChange={(e) => setArchived(e.target.checked)} /> archived
        </label>
        <span className="spacer" />
        {!charts.live && (
          <button onClick={() => setRefresh((n) => n + 1)}>
            <Refresh className="icon" aria-hidden="true" />
            Refresh
          </button>
        )}
        <button onClick={() => setChoosing(!choosing)} aria-expanded={choosing}>
          <ViewColumns3 className="icon" aria-hidden="true" />
          Columns
        </button>
        <a
          className={`button primary${selected.length < 2 ? " disabled" : ""}`}
          aria-disabled={selected.length < 2}
          href={selected.length < 2 ? undefined : `#/compare?runs=${selected.join(",")}`}
        >
          <GitCompare className="icon" aria-hidden="true" />
          Compare{selected.length ? ` (${selected.length})` : ""}
        </a>
      </div>

      {choosing && data && (
        <div className="column-chooser">
          <div>
            <label><input type="checkbox" checked={columns.includes("result")} onChange={() => toggleColumn("result")} /> Result</label>
            <strong>Metrics</strong>
            {data.metric_keys.map((key) => (
              <label key={key}>
                <input type="checkbox" checked={columns.includes(`m:${key}`)} onChange={() => toggleColumn(`m:${key}`)} />{" "}
                {key}
              </label>
            ))}
          </div>
          <div>
            <strong>Config</strong>
            {data.param_keys.map((key) => (
              <label key={key}>
                <input type="checkbox" checked={columns.includes(`p:${key}`)} onChange={() => toggleColumn(`p:${key}`)} />{" "}
                {key}
              </label>
            ))}
          </div>
        </div>
      )}

      <Status loading={runs.loading && !data} error={runs.error} />
      {data && rows.length === 0 && (
        <div className="notice">
          <EmptyPage className="icon" aria-hidden="true" /> No runs match. Start one with{" "}
          <code>tt run -- python train.py</code>
        </div>
      )}
      {data && rows.length > 0 && (
        <div className="table-wrap">
          <table className="runs">
            <thead>
              <tr>
                <th aria-label="Select" />
                {header("state", "State")}
                {header("name", "Name")}
                {header("id", "Run")}
                {header("backend", "Backend")}
                {header("device_name", "Device")}
                {header("duration", "Time", true)}
                {header("last_step", "Steps", true)}
                {columns.map((column) => (
                  <th key={column} className="num sortable">
                    <button
                      className="th-button"
                      onClick={() => setSort({ column, descending: sort.column === column ? !sort.descending : true })}
                    >
                      {column === "result" ? "Result" : column.slice(2)} {sortArrow(column)}
                    </button>
                  </th>
                ))}
                <th>Flags</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id} className={selected.includes(row.id) ? "selected" : undefined}>
                  <td>
                    <input
                      type="checkbox"
                      aria-label={`Select ${row.name ?? row.id}`}
                      checked={selected.includes(row.id)}
                      onChange={() => toggleSelected(row.id)}
                    />
                  </td>
                  <td>
                    <StateBadge state={row.state} />
                  </td>
                  <td className="run-name">
                    <a href={`#/runs/${row.id}`}>{row.name ?? row.id}</a>
                    <div className="muted small">
                      {row.remote && (
                        <span className="chip small" title={`Pulled from the remote ${row.remote}`}>
                          @{row.remote}
                        </span>
                      )}
                      {row.project && (
                        <span>
                          {row.remote ? " · " : ""}
                          <ProjectMarker project={row.project} />
                          {row.project}
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="mono" title={row.id}>
                    {shortId(row.id)}
                  </td>
                  <td>
                    <BackendChip run={row} />
                  </td>
                  <td className="clip" title={row.device_name ?? ""}>
                    {row.device_name ?? "–"}
                  </td>
                  <td className="num">{fmtDuration(liveDuration(row))}</td>
                  <td className="num">{fmtNum(row.last_step)}</td>
                  {columns.map((column) => (
                    <td key={column} className={column === "result" ? "num result" : "num"}>
                      {column === "result" ? <RunResult row={row} /> : fmtNum(cell(row, column))}
                    </td>
                  ))}
                  <td>
                    <Flags flags={row.flags} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data && <p className="muted small">{data.total} run(s)</p>}
    </main>
  );
}

export function RunResult({ row }: { row: RunRow }) {
  // Significant digits, not decimal places: two losses of 0.0004 and 0.004 must not both read 0.
  return row.result ? <>{row.result.metric} {fmtNum(row.result.value)}</> : null;
}
