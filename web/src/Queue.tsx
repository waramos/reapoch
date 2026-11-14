import {
  Clock,
  EmptyPage,
  Play,
  Refresh,
  WarningCircle,
  WarningTriangle,
  Xmark,
} from "iconoir-react";
import { useEffect, useState } from "react";
import { api, type Model, useFetch } from "./api";
import { fmtBytes, fmtDuration, fmtNum, fmtTime, shortId } from "./format";
import { useSettings } from "./settings";
import { Section, StateBadge, Status } from "./ui";

export function Queue() {
  const { setScope, charts } = useSettings();
  const [refresh, setRefresh] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const queue = useFetch(() => api.queue(), [refresh]);

  useEffect(() => {
    setScope(null);
  }, [setScope]);

  // The queue is not part of the event stream, so this page polls while live updates are on.
  useEffect(() => {
    if (!charts.live) return;
    const timer = window.setInterval(() => setRefresh((n) => n + 1), 3000);
    return () => window.clearInterval(timer);
  }, [charts.live]);

  const jobs = [...(queue.data?.jobs ?? [])].reverse();
  const waiting = jobs.filter((job) => job.state === "queued").length;
  const cancel = (id: string) =>
    api
      .cancelJob(id)
      .then(() => setRefresh((n) => n + 1))
      .catch((reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason)));

  return (
    <main>
      <div className="run-head">
        <div className="run-title">
          <h1>Queue</h1>
          {queue.data &&
            (queue.data.worker ? (
              <span className="badge state-running">
                <Play className="icon" aria-hidden="true" />
                worker running
              </span>
            ) : (
              <span className="badge state-stale">
                <Clock className="icon" aria-hidden="true" />
                no worker
              </span>
            ))}
        </div>
        {!charts.live && (
          <div className="run-actions">
            <button onClick={() => setRefresh((n) => n + 1)}>
              <Refresh className="icon" aria-hidden="true" />
              Refresh
            </button>
          </div>
        )}
      </div>
      <Status loading={queue.loading && !queue.data} error={queue.error} />
      {error && (
        <div className="notice error">
          <WarningCircle className="icon" aria-hidden="true" /> {error}
        </div>
      )}
      {queue.data && !queue.data.worker && waiting > 0 && (
        <div className="notice warn">
          <WarningTriangle className="icon" aria-hidden="true" /> {waiting} job(s) are waiting and no worker is running.
          Start one with <code>tt queue run</code>
        </div>
      )}
      {queue.data && jobs.length === 0 && (
        <div className="notice">
          <EmptyPage className="icon" aria-hidden="true" /> The queue is empty. Add a job with{" "}
          <code>tt queue add -- python train.py</code> or a sweep with{" "}
          <code>tt sweep --grid lr=1e-3,3e-4 -- python train.py</code>
        </div>
      )}
      {jobs.length > 0 && (
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>State</th>
                <th>Job</th>
                <th>Backend</th>
                <th>Sweep</th>
                <th>Command</th>
                <th>Run</th>
                <th className="num">Time</th>
                <th>Queued</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {jobs.map((job) => (
                <tr key={job.id}>
                  <td>
                    <StateBadge state={job.state} />
                  </td>
                  <td className="mono" title={job.id}>
                    {shortId(job.id)}
                  </td>
                  <td>{job.request.backend ?? "–"}</td>
                  <td className="mono small">
                    {job.sweep
                      ? Object.entries(job.sweep.params)
                          .map(([key, value]) => `${key}=${value}`)
                          .join(" ")
                      : "–"}
                  </td>
                  <td className="mono small clip" title={job.request.command.join(" ")}>
                    {job.request.command.join(" ")}
                  </td>
                  <td>{job.run_id ? <a href={`#/runs/${job.run_id}`}>{shortId(job.run_id)}</a> : "–"}</td>
                  <td className="num">
                    {job.started_at ? fmtDuration((job.ended_at ?? Date.now() / 1000) - job.started_at) : "–"}
                  </td>
                  <td className="nowrap small">{fmtTime(job.created)}</td>
                  <td>
                    {job.state === "queued" && (
                      <button onClick={() => cancel(job.id)}>
                        <Xmark className="icon" aria-hidden="true" />
                        Cancel
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </main>
  );
}

export function Models() {
  const { setScope } = useSettings();
  useEffect(() => {
    setScope(null);
  }, [setScope]);
  const models = useFetch<Model[]>(() => api.models(), []);
  return (
    <main>
      <div className="run-head">
        <div className="run-title">
          <h1>Models</h1>
        </div>
      </div>
      <Status loading={models.loading} error={models.error} />
      {models.data && models.data.length === 0 && (
        <div className="notice">
          <EmptyPage className="icon" aria-hidden="true" /> No models registered. Promote a run's checkpoint with{" "}
          <code>tt promote &lt;run&gt; --as &lt;name&gt; --metric val/loss</code>
        </div>
      )}
      {(models.data ?? []).map((model) => (
        <Section key={model.name} title={model.name}>
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Version</th>
                  <th>From run</th>
                  <th className="num">Step</th>
                  <th>Chosen by</th>
                  <th>Backend</th>
                  <th>Framework</th>
                  <th>Commit</th>
                  <th>Metrics</th>
                  <th className="num">Size</th>
                  <th>Registered</th>
                </tr>
              </thead>
              <tbody>
                {[...model.versions].reverse().map((version) => (
                  <tr key={version.version}>
                    <td>
                      <strong>v{version.version}</strong>
                      {version.note && <div className="muted small">{version.note}</div>}
                    </td>
                    <td>
                      <a href={`#/runs/${version.run_id}`}>{version.run_name ?? shortId(version.run_id)}</a>
                    </td>
                    <td className="num">{fmtNum(version.step)}</td>
                    <td className="small">{version.selected_by}</td>
                    <td>{version.lineage.backend ?? "–"}</td>
                    <td className="mono small">{version.lineage.framework ?? "–"}</td>
                    <td className="mono small">
                      {version.lineage.commit ? version.lineage.commit.slice(0, 10) : "none"}
                      {version.lineage.dirty ? " +" : ""}
                    </td>
                    <td className="mono small">
                      {Object.entries(version.metrics)
                        .map(([key, value]) => `${key}=${fmtNum(value)}`)
                        .join("  ")}
                    </td>
                    <td className="num">{fmtBytes(version.size)}</td>
                    <td className="nowrap small">{fmtTime(version.created)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      ))}
    </main>
  );
}
