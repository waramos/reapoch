import {
  CheckCircle,
  EmptyPage,
  RefreshDouble,
  ShieldCheck,
  WarningCircle,
  WarningTriangle,
} from "iconoir-react";
import { memo, useEffect, useRef, useState, type ReactNode } from "react";
import { api, type AnalysisRecord, type Lineage, type LineageNode, type ReproResult, useFetch, type VerifyResult } from "./api";
import { isSafeKey, ReportView } from "./Blocks";
import { Chart, type Line } from "./Chart";
import { categoricalPalette, gradientCss, textOn } from "./colors";
import { fmtBytes, fmtNum, fmtTime, shortId, show } from "./format";
import { useSettings } from "./settings";
import { ErrorBoundary, KeyValues, Section, Status } from "./ui";

const num = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);

// --- loss surface --------------------------------------------------------------

interface Surface {
  x: number[];
  y: number[];
  loss: (number | null)[][];
  trajectory?: { x: number; y: number; step: number }[];
  directions?: string;
  explained?: number[];
}

function SurfaceMap({ surface }: { surface: Surface }) {
  const { sequential } = useSettings();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [logScale, setLogScale] = useState(true);
  const [hover, setHover] = useState<string | null>(null);
  const flat = surface.loss.flat().filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  let low = Infinity;
  let high = -Infinity;
  for (const v of flat) {
    if (v < low) low = v;
    if (v > high) high = v;
  }
  if (flat.length === 0) {
    low = 0;
    high = 1;
  }
  const width = 440;
  const height = 380;

  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const rows = surface.y.length;
    const cols = surface.x.length;
    const cellW = width / cols;
    const cellH = height / rows;
    const scale = (value: number) => {
      if (high <= low) return 0;
      const linear = (value - low) / (high - low);
      // A log scale shows the structure near the minimum, which a linear one hides.
      return logScale ? Math.log1p(linear * 99) / Math.log(100) : linear;
    };
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const value = surface.loss[i][j];
        context.fillStyle = value === null ? "#888888" : sequential(scale(value));
        // Row 0 is the smallest y, drawn at the bottom so the y axis points up.
        context.fillRect(j * cellW, height - (i + 1) * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
    const px = (x: number) => ((x - surface.x[0]) / (surface.x[cols - 1] - surface.x[0])) * (width - cellW) + cellW / 2;
    const py = (y: number) => height - (((y - surface.y[0]) / (surface.y[rows - 1] - surface.y[0])) * (height - cellH) + cellH / 2);
    const path = surface.trajectory ?? [];
    if (path.length > 0) {
      context.strokeStyle = "#ffffff";
      context.lineWidth = 2;
      context.beginPath();
      path.forEach((point, index) => (index === 0 ? context.moveTo(px(point.x), py(point.y)) : context.lineTo(px(point.x), py(point.y))));
      context.stroke();
      path.forEach((point, index) => {
        context.fillStyle = index === path.length - 1 ? "#ff3b30" : "#ffffff";
        context.beginPath();
        context.arc(px(point.x), py(point.y), 4, 0, 2 * Math.PI);
        context.fill();
        context.strokeStyle = "#000000";
        context.lineWidth = 1;
        context.stroke();
      });
    } else {
      // No trajectory: mark the weights the surface is centred on.
      context.strokeStyle = "#ffffff";
      context.lineWidth = 2;
      context.beginPath();
      context.moveTo(px(0) - 6, py(0));
      context.lineTo(px(0) + 6, py(0));
      context.moveTo(px(0), py(0) - 6);
      context.lineTo(px(0), py(0) + 6);
      context.stroke();
    }
  }, [surface, logScale, low, high, sequential]);

  const onMove = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const j = Math.min(surface.x.length - 1, Math.floor(((event.clientX - box.left) / box.width) * surface.x.length));
    const i = Math.min(surface.y.length - 1, Math.floor((1 - (event.clientY - box.top) / box.height) * surface.y.length));
    const value = surface.loss[i]?.[j];
    setHover(`x ${fmtNum(surface.x[j], 3)}, y ${fmtNum(surface.y[i], 3)}: loss ${fmtNum(value)}`);
  };

  return (
    <div className="surface">
      <div className="surface-plot">
        <canvas
          ref={canvas}
          width={width}
          height={height}
          onMouseMove={onMove}
          onMouseLeave={() => setHover(null)}
          role="img"
          aria-label={`Loss surface from ${fmtNum(low)} to ${fmtNum(high)}`}
        />
        <div className="surface-axis muted small">
          <span>{fmtNum(surface.x[0], 3)}</span>
          <span>direction 1</span>
          <span>{fmtNum(surface.x[surface.x.length - 1], 3)}</span>
        </div>
      </div>
      <div className="surface-side small">
        <div className="colorbar" style={{ background: gradientCss(sequential, "to top") }} />
        <div className="colorbar-labels num">
          <span>{fmtNum(high)}</span>
          <span>{fmtNum(low)}</span>
        </div>
        <div className="surface-notes">
          <label>
            <input type="checkbox" checked={logScale} onChange={(e) => setLogScale(e.target.checked)} /> log colour scale
          </label>
          <p className="muted">{hover ?? "Hover for values."}</p>
          <p className="muted">
            Directions: {surface.directions ?? "–"}.
            {surface.explained && ` They explain ${surface.explained.map((v) => `${(100 * v).toFixed(0)}%`).join(" and ")} of the path.`}
          </p>
          {(surface.trajectory?.length ?? 0) > 0 ? (
            <p className="muted">White line: the path training took, ending at the red point.</p>
          ) : (
            <p className="muted">White cross: the trained weights.</p>
          )}
        </div>
      </div>
    </div>
  );
}

// --- scatter -------------------------------------------------------------------

export function Scatter({ points, labels, names }: { points: number[][]; labels: number[] | null; names?: string[] | null }) {
  const { palette } = useSettings();
  const canvas = useRef<HTMLCanvasElement>(null);
  const width = 720;
  const height = 622;
  const classes = labels ? [...new Set(labels)].sort((a, b) => a - b) : [];
  const colors = categoricalPalette(palette, classes.length);
  const seriesColor = (index: number) => colors[index % colors.length];
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context || points.length === 0) return;
    context.clearRect(0, 0, width, height);
    let x0 = Infinity;
    let x1 = -Infinity;
    let y0 = Infinity;
    let y1 = -Infinity;
    for (const p of points) {
      if (p[0] < x0) x0 = p[0];
      if (p[0] > x1) x1 = p[0];
      if (p[1] < y0) y0 = p[1];
      if (p[1] > y1) y1 = p[1];
    }
    const pad = 10;
    points.forEach((point, index) => {
      const x = pad + ((point[0] - x0) / (x1 - x0 || 1)) * (width - 2 * pad);
      const y = height - pad - ((point[1] - y0) / (y1 - y0 || 1)) * (height - 2 * pad);
      context.fillStyle = labels ? seriesColor(classes.indexOf(labels[index])) : seriesColor(0);
      context.globalAlpha = 0.7;
      context.beginPath();
      context.arc(x, y, 2.2, 0, 2 * Math.PI);
      context.fill();
    });
    context.globalAlpha = 1;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [points, labels, palette]);
  return (
    <div className="surface scatter-surface">
      <canvas style={{ width: "100%", maxWidth: 720, height: "auto" }} ref={canvas} width={width} height={height} className="scatter" role="img" aria-label="Embedding scatter plot" />
      <ScatterLegend classes={classes} names={names} color={seriesColor} />
      {classes.length > 20 && <p className="muted small">Colours repeat beyond 20 classes.</p>}
    </div>
  );
}

/** A scatter's legend: a group's name where the result has one, otherwise its number. */
export function ScatterLegend({ classes, names, color }: { classes: number[]; names?: string[] | null; color: (index: number) => string }) {
  if (classes.length === 0) return null;
  return (
    <div className="legend column">
      {classes.map((label, index) => (
        <span key={label}>
          <i style={{ background: color(index) }} />
          {names?.[label] ?? `class ${label}`}
        </span>
      ))}
    </div>
  );
}

// --- one renderer per result kind ------------------------------------------------

function Tiles({ items }: { items: [string, string, string?][] }) {
  return (
    <div className="tiles">
      {items.map(([label, value, note]) => (
        <div key={label} className="tile">
          <div className="tile-label">{label}</div>
          <div className="tile-value num">{value}</div>
          {note && <div className="tile-note">{note}</div>}
        </div>
      ))}
    </div>
  );
}

export const Result = memo(function Result({ id, record, theme }: { id: string; record: AnalysisRecord; theme: string }) {
  const { sequential, diverging, seriesColor } = useSettings();
  const data = record.data;
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    return (
      <div className="notice small muted">
        <WarningTriangle className="icon" aria-hidden="true" /> Cannot show this block.
      </div>
    );
  }
  const safeRecordName = isSafeKey(record.name) ? record.name : "";
  const image = (key: string) =>
    safeRecordName && isSafeKey(key) ? api.artifactUrl(id, `analysis/${safeRecordName}/${key}.png`) : "";

  switch (record.kind) {
    case "landscape_1d": {
      const x = data.x as number[];
      const loss = data.loss as (number | null)[];
      const markers = (data.markers ?? []) as { x: number; label: string }[];
      const line: Line = { label: "loss", color: seriesColor(0), x, y: loss };
      const barrier = num(data.barrier);
      return (
        <>
          <Chart lines={[line]} xLabel={String(data.x_label ?? "x")} theme={theme} height={240} />
          <p className="muted small">
            {String(data.direction ?? "")}. {markers.map((m) => `${m.label} at ${fmtNum(m.x, 3)}`).join("; ")}.
            {barrier !== null && ` Barrier between the two: ${fmtNum(barrier)}${barrier < 1e-6 ? " (none: they sit in one connected basin along this line)" : ""}.`}
          </p>
        </>
      );
    }
    case "landscape_2d":
      return <SurfaceMap surface={data as unknown as Surface} />;
    case "sharpness": {
      const notes = (data.notes ?? []) as string[];
      return (
        <>
          <Tiles
            items={[
              ["Largest Hessian eigenvalue", fmtNum(data.top_eigenvalue), data.top_eigenvalue_converged === false ? "power iteration did not converge" : "curvature along the sharpest direction"],
              ["Hessian trace", fmtNum(data.trace), `± ${fmtNum(data.trace_std)} (Hutchinson estimate)`],
              ["SAM sharpness", fmtNum(data.sam_sharpness), `loss rise after one ascent step of radius ${fmtNum(data.rho)}`],
              ["Loss", fmtNum(data.loss), `${fmtNum(data.parameters)} parameters`],
            ]}
          />
          {data.double_backward === false && (
            <div className="notice warn">
              <WarningTriangle className="icon" aria-hidden="true" /> This backend could not differentiate twice, so the
              Hessian figures are missing. The first-order sharpness is still valid.
            </div>
          )}
          {notes.map((note) => (
            <p key={note} className="muted small">
              {note}
            </p>
          ))}
        </>
      );
    }
    case "attribution": {
      const items = data.items as { index: number; target: number | null; score: number; label: string | null; image_key: string; input_key: string }[];
      const delta = num(data.completeness_delta);
      return (
        <>
          <div className="attributions">
            {items.map((item) => {
              const inUrl = image(item.input_key);
              const outUrl = image(item.image_key);
              return (
                <figure key={item.index} className="attribution">
                  <div>
                    {inUrl && <img src={inUrl} alt={`Input ${item.index}`} loading="lazy" />}
                    {outUrl && <img src={outUrl} alt={`Attribution for input ${item.index}`} loading="lazy" />}
                  </div>
                  <figcaption className="small">
                    {typeof item.label === "string" ? item.label : item.target !== null ? `target ${String(item.target)}` : "output"}{" "}
                    <span className="muted num">score {fmtNum(item.score, 3)}</span>
                  </figcaption>
                </figure>
              );
            })}
          </div>
          <p className="muted small">
            Left: the input. Right: where the {typeof data.method === "string" ? data.method.replace(/_/g, " ") : ""} attribution is strongest (yellow).
            {delta !== null && ` Completeness error ${fmtNum(delta, 2)}: the attributions sum to the output change within this margin.`}
          </p>
        </>
      );
    }
    case "token_attribution": {
      const items = data.items as { index: number; tokens: string[]; scores: number[]; label: string | null; target: number | null; score: number }[];
      return (
        <>
          {items.map((item) => {
            const pads = new Set(["[PAD]", "<pad>", data.pad_token as string, (item as typeof item & { pad_token?: string }).pad_token]);
            let end = item.tokens.length;
            while (end > 0 && pads.has(item.tokens[end - 1])) end--;
            const omitted = item.tokens.length - end;
            let peak = 1;
            for (const s of item.scores) {
              const a = Math.abs(s ?? 0);
              if (a > peak) peak = a;
            }
            return (
              <p key={item.index} className="tokens">
                <span className="label">{typeof item.label === "string" ? item.label : item.target !== null ? `target ${String(item.target)}` : "output"}</span>
                {item.tokens.slice(0, end).map((token, index) => {
                  const score = item.scores[index] ?? 0;
                  const t = 0.5 + 0.5 * (score / peak);
                  const colour = diverging(t);
                  return (
                    <span key={index} style={{ background: colour, color: textOn(colour) }} title={`${fmtNum(score, 3)}`}>
                      {typeof token === "string" || typeof token === "number" ? String(token) : ""}
                    </span>
                  );
                })}
                {omitted > 0 && <small className="muted">{omitted} trailing padding tokens omitted</small>}
              </p>
            );
          })}
          <p className="muted small">Positive scores push the output up, negative scores push it down. Hover for the value.</p>
        </>
      );
    }
    case "cka": {
      const rows = data.rows as string[];
      const cols = data.cols as string[];
      const matrix = data.matrix as number[][];
      return (
        <>
          <div className="table-wrap narrow-wrap">
            <table className="data matrix">
              <thead>
                <tr>
                  <th />
                  {cols.map((col) => (
                    <th key={col} className="num">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, i) => (
                  <tr key={row}>
                    <th scope="row">{row}</th>
                    {matrix[i].map((value, j) => {
                      const bg = sequential(value);
                      return (
                        <td key={j} className="num" style={{ background: bg, color: textOn(bg) }}>
                          {value.toFixed(2)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">Linear CKA: 1 means two layers represent the inputs the same way up to rotation and scale; 0 means unrelated.</p>
        </>
      );
    }
    case "probe": {
      const probes = data.probes as { layer: string; kind: string; accuracy: number; n_train: number; n_test: number; classes: number; chance: number }[];
      return (
        <>
          <table className="data narrow">
            <thead>
              <tr>
                <th>Layer</th>
                <th>Probe</th>
                <th className="num">Accuracy</th>
                <th className="num">Chance</th>
                <th className="num">Train / test</th>
              </tr>
            </thead>
            <tbody>
              {probes.map((probe) => (
                <tr key={`${probe.layer}-${probe.kind}`}>
                  <td className="mono">{probe.layer}</td>
                  <td>{probe.kind === "knn" ? "k-nearest neighbours" : "linear"}</td>
                  <td className="num">{(100 * probe.accuracy).toFixed(1)}%</td>
                  <td className="num">{(100 * probe.chance).toFixed(1)}%</td>
                  <td className="num">
                    {probe.n_train} / {probe.n_test}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">How well labels can be read from frozen features. Chance is the share of the most common class.</p>
        </>
      );
    }
    case "representation": {
      const layers = data.layers as { layer: string; dim: number; samples: number; effective_rank: number; participation_ratio: number; attainable_rank?: number; collapsed: boolean | null }[];
      const spectrum = (data.spectrum ?? {}) as Record<string, number[]>;
      const lines: Line[] = Object.entries(spectrum).map(([layer, values], index) => ({
        label: layer,
        color: seriesColor(index),
        x: values.map((_, i) => i + 1),
        y: values,
      }));
      return (
        <>
          <table className="data narrow">
            <thead>
              <tr>
                <th>Layer</th>
                <th className="num">Dimensions</th>
                <th className="num">Effective rank</th>
                <th className="num">Participation ratio</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {layers.map((layer) => (
                <tr key={layer.layer}>
                  <td className="mono">{layer.layer}</td>
                  <td className="num">{layer.dim}</td>
                  <td className="num">{fmtNum(layer.effective_rank, 3)}{layer.attainable_rank !== undefined && ` / ${layer.attainable_rank} attainable (${layer.samples} examples)`}</td>
                  <td className="num">{fmtNum(layer.participation_ratio, 3)}</td>
                  <td>
                    {layer.collapsed === null && <span className="muted">Insufficient examples for a collapse verdict</span>}
                    {layer.collapsed && (
                      <span className="chip warn">
                        <WarningTriangle className="icon" aria-hidden="true" /> collapsed
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {lines.length > 0 && (
            <>
              <h3>Singular value spectrum</h3>
              <Chart lines={lines} xLabel="component" logY theme={theme} height={220} />
            </>
          )}
          <p className="muted small">Effective rank is how many dimensions the features really use. Collapse means effective rank below 5% of the layer's width. No verdict is given when the sample's attainable rank (at most examples minus one) is below that threshold.</p>
        </>
      );
    }
    case "embedding_2d": {
      const explained = (data.explained ?? []) as number[];
      if (data.method === "m_phate") {
        const steps = (data.steps ?? []) as number[];
        const units = (data.units ?? []) as unknown[];
        return (
          <>
            <Scatter points={data.points as number[][]} labels={(data.labels as number[] | null) ?? null} names={(data.label_names as string[] | null) ?? null} />
            <p className="muted small">
              M-PHATE of {units.length} hidden units at {steps.length} points in training, from {String(data.source)}. Each dot is one unit at one point in training. Dots are close when the units respond alike to the probe inputs, or when they are the same unit at nearby times, so a unit traces a path. Layers: <span className="mono">{String(data.layer)}</span>.
            </p>
          </>
        );
      }
      return (
        <>
          <Scatter points={data.points as number[][]} labels={(data.labels as number[] | null) ?? null} names={(data.label_names as string[] | null) ?? null} />
          <p className="muted small">
            PCA of layer <span className="mono">{String(data.layer)}</span>. The two axes explain {explained.map((v) => `${(100 * v).toFixed(0)}%`).join(" and ")} of the variance.
          </p>
        </>
      );
    }
    case "ssl":
      return (
        <Tiles
          items={[
            ["Alignment", fmtNum(data.alignment), "distance between two views of one input; lower is better"],
            ["Uniformity", fmtNum(data.uniformity), "how evenly embeddings cover the sphere; lower is better"],
            ["Effective rank", fmtNum(data.effective_rank, 3), `of ${fmtNum(data.dim)} dimensions${data.collapsed === null ? ": insufficient examples for a collapse verdict" : data.collapsed ? ": collapsed" : ""}`],
          ]}
        />
      );
    case "latent": {
      const kl = data.kl_per_dim as number[];
      let peak = 1e-9;
      for (const v of kl) {
        if (typeof v === "number" && Number.isFinite(v) && v > peak) peak = v;
      }
      const traversalUrl = isSafeKey(data.traversal_key) ? image(data.traversal_key) : "";
      return (
        <>
          <Tiles
            items={[
              ["Active latent dimensions", `${fmtNum(data.active_units)} of ${fmtNum(data.latent_dim)}`, data.posterior_collapse ? "posterior collapse: most dimensions carry nothing" : "the model is using its latent space"],
            ]}
          />
          <h3>KL divergence per latent dimension</h3>
          <div className="bars">
            {kl.map((value, index) => (
              <div key={index} className="bar-row">
                <div className="bar-label short">z{index}</div>
                <div className="bar-track">
                  <div className="bar" style={{ width: `${(100 * value) / peak}%`, background: seriesColor(0) }} />
                </div>
                <div className="bar-value num">{fmtNum(value, 3)}</div>
              </div>
            ))}
          </div>
          {traversalUrl && (
            <>
              <h3>Latent traversal</h3>
              <img className="traversal" src={traversalUrl} alt="Latent traversal" loading="lazy" />
              <p className="muted small">
                Each row sweeps one latent dimension ({((data.traversal_dims ?? []) as number[]).map((d) => `z${d}`).join(", ")}) while the rest stay fixed.
              </p>
            </>
          )}
        </>
      );
    }
    case "report":
      return <ReportView data={data} imageUrl={image} theme={theme} />;
    default:
      return <pre className="log small">{JSON.stringify(data, null, 2)}</pre>;
  }
});

const KIND_TITLES: Record<string, string> = {
  sharpness: "Sharpness",
  landscape_1d: "Loss along a line",
  landscape_2d: "Loss surface",
  attribution: "Attribution",
  token_attribution: "Token attribution",
  representation: "Representation quality",
  cka: "Layer similarity (CKA)",
  probe: "Probes",
  embedding_2d: "Embedding",
  ssl: "Self-supervised quality",
  latent: "Latent space",
  report: "Report",
};

// One analysis result. It starts closed, so that the page opens as a list of what was
// analysed and the reader chooses where to look; its charts are built the first time it opens.
export function ReportSection({ id, heading, meta, children }: {
  id: string;
  heading: string;
  meta: ReactNode;
  children: ReactNode;
}) {
  const [seen, setSeen] = useState(false);
  return (
    <details
      id={id}
      className="section analysis-report"
      onToggle={(event) => {
        if (event.currentTarget.open) setSeen(true);
      }}
    >
      <summary>
        <h2>{heading}</h2>
        <span className="muted small">{meta}</span>
      </summary>
      {seen && children}
    </details>
  );
}

export const AnalysisTab = memo(function AnalysisTab({ id, theme }: { id: string; theme: string }) {
  const list = useFetch(() => api.analyses(id), [id]);
  const reports = useRef<HTMLDivElement>(null);
  const [records, setRecords] = useState<AnalysisRecord[]>([]);
  useEffect(() => {
    let cancelled = false;
    setRecords([]);
    const validEntries = (list.data ?? []).filter((entry) => entry && isSafeKey(entry.name));
    Promise.all(validEntries.map((entry) => api.analysis(id, entry.name)))
      .then((loaded) => !cancelled && setRecords(loaded))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [id, list.data]);

  if (!list.data) return <Status loading={list.loading} error={list.error} />;
  if (list.data.length === 0) {
    return (
      <div className="notice">
        <EmptyPage className="icon" aria-hidden="true" /> No analyses yet. Run them against this run's checkpoint with{" "}
        <code>tt analyze {shortId(id)} --spec analysis_spec.py</code>. The spec file rebuilds the model and says which
        loss and data to study.
      </div>
    );
  }
  return (
    <div ref={reports}>
      <div className="controls">
        <button onClick={() => reports.current?.querySelectorAll<HTMLDetailsElement>("details.analysis-report").forEach((el) => { el.open = true; })}>
          Expand all
        </button>
        <button onClick={() => reports.current?.querySelectorAll<HTMLDetailsElement>("details.analysis-report").forEach((el) => { el.open = false; })}>
          Collapse all
        </button>
      </div>
      {records.map((record, index) => {
        if (!record || typeof record !== "object") return null;
        const kind = typeof record.kind === "string" ? record.kind : "unknown";
        const title = typeof record.title === "string" ? record.title : "";
        const name = isSafeKey(record.name) ? record.name : `result-${index}`;
        const step = typeof record.step === "number" && Number.isFinite(record.step) ? String(record.step) : "–";
        const backend = typeof record.backend === "string" && record.backend ? record.backend : "–";
        const seconds = typeof record.seconds === "number" && Number.isFinite(record.seconds) ? record.seconds : null;
        const created = typeof record.created === "number" && Number.isFinite(record.created) ? record.created : null;
        const method =
          kind === "attribution" &&
          record.data &&
          typeof record.data === "object" &&
          !Array.isArray(record.data) &&
          typeof record.data.method === "string"
            ? `: ${record.data.method.replace(/_/g, " ")}`
            : "";
        // An M-PHATE result is stored as an embedding and says in its title how it is coloured.
        const mPhate =
          kind === "embedding_2d" &&
          record.data &&
          typeof record.data === "object" &&
          !Array.isArray(record.data) &&
          record.data.method === "m_phate";
        const heading =
          kind === "report" || mPhate
            ? title || KIND_TITLES[kind] || "Report"
            : `${KIND_TITLES[kind] ?? kind}${method}`;
        return (
          <ReportSection
            key={name}
            id={`analysis-report-${index}`}
            heading={heading}
            meta={
              <>
                {name} · step {step} · {backend}
                {seconds !== null && ` · ${seconds.toFixed(1)} s`} · {fmtTime(created)}
              </>
            }
          >
            <ErrorBoundary
              fallback={
                <div className="notice small muted">
                  <WarningTriangle className="icon" aria-hidden="true" /> Cannot show this block.
                </div>
              }
            >
              <Result id={id} record={record} theme={theme} />
            </ErrorBoundary>
          </ReportSection>
        );
      })}
    </div>
  );
});

// --- lineage -------------------------------------------------------------------

function NodeLink({ node }: { node: LineageNode }) {
  if (node.type === "model") {
    return (
      <span>
        model <a href="#/models">{node.name} v{node.version}</a>
        {node.missing && <span className="muted"> (no longer registered)</span>}
      </span>
    );
  }
  if (node.missing || !node.id) return <span className="muted">run {node.id} (no longer in the store)</span>;
  return (
    <span>
      run <a href={`#/runs/${node.id}`}>{node.name ?? shortId(node.id)}</a>{" "}
      <span className="muted small">
        {node.state} · {node.backend ?? "–"} · {(node.commit ?? "no commit").slice(0, 10)}
        {node.dirty ? "+" : ""}
      </span>
    </span>
  );
}

function Ancestry({ node, depth = 0 }: { node: LineageNode; depth?: number }) {
  return (
    <li>
      <NodeLink node={node} />
      {node.via && <span className="muted small"> ({node.via})</span>}
      {(node.datasets ?? []).map((alias) => (
        <span key={alias} className="chip dataset">
          dataset {alias}
        </span>
      ))}
      {((node.parents?.length ?? 0) > 0 || node.from_run) && depth < 6 && (
        <ul className="tree">
          {node.from_run && <Ancestry node={node.from_run} depth={depth + 1} />}
          {(node.parents ?? []).map((parent, index) => (
            <Ancestry key={index} node={parent} depth={depth + 1} />
          ))}
        </ul>
      )}
    </li>
  );
}

export function LineageTab({ id }: { id: string }) {
  const lineage = useFetch<Lineage>(() => api.lineage(id), [id]);
  const [verify, setVerify] = useState<VerifyResult | null>(null);
  const [repro, setRepro] = useState<ReproResult | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  if (!lineage.data) return <Status loading={lineage.loading} error={lineage.error} />;
  const { inputs, outputs, children, ancestry } = lineage.data;
  const act = <T,>(name: string, call: () => Promise<T>, done: (value: T) => void) => {
    setBusy(name);
    setError(null);
    call()
      .then(done)
      .catch((reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason)))
      .finally(() => setBusy(null));
  };
  const plainArtifacts = outputs.artifacts.filter((entry) => !entry.file.startsWith("analysis/"));

  return (
    <>
      {error && (
        <div className="notice error">
          <WarningCircle className="icon" aria-hidden="true" /> {error}
        </div>
      )}
      <div className="columns">
        <Section title="Built from">
          <ul className="tree root">
            <Ancestry node={ancestry} />
          </ul>
          <KeyValues
            rows={[
              ...inputs.datasets.map((dataset): [string, React.ReactNode] => [
                `dataset ${dataset.alias}`,
                <span>
                  {fmtNum(dataset.files)} files, {fmtBytes(dataset.bytes ?? 0)}, <span className="mono">{(dataset.sha256 ?? "").slice(0, 12)}</span>
                </span>,
              ]),
              ...inputs.declared
                .filter((record) => record.type === "checkpoint")
                .map((record): [string, React.ReactNode] => ["checkpoint", <span className="mono">{record.file} {(record.sha256 ?? "").slice(0, 12)}</span>]),
              ["code", <span className="mono">{(inputs.code.commit ?? "no commit").slice(0, 12)}{inputs.code.dirty ? " + uncommitted changes" : ""}</span>],
              ["environment", <span className="mono">{show(inputs.environment.kind)}:{show(inputs.environment.name)} [{show(inputs.environment.fingerprint)}]</span>],
            ]}
          />
        </Section>
        <Section title="Produced">
          <KeyValues
            rows={[
              ["checkpoints", outputs.checkpoints.length ? outputs.checkpoints.map((entry) => `step ${entry.step}`).join(", ") : "none"],
              ["artifacts", plainArtifacts.length ? plainArtifacts.map((entry) => entry.file).join(", ") : "none"],
              ["analyses", outputs.analyses.length ? `${outputs.analyses.length} result(s)` : "none"],
              [
                "registered models",
                outputs.models.length
                  ? outputs.models.map((model, index) => (
                      <span key={index}>
                        {index > 0 && ", "}
                        <a href="#/models">
                          {model.name} v{model.version}
                        </a>
                      </span>
                    ))
                  : "none",
              ],
            ]}
          />
          <h3>Used by</h3>
          {children.length === 0 ? (
            <p className="muted">No other run has declared this one as an input.</p>
          ) : (
            <ul className="tree root">
              {children.map((child, index) => (
                <li key={index}>
                  <NodeLink node={child} /> <span className="muted small">(as {child.via})</span>
                </li>
              ))}
            </ul>
          )}
        </Section>
      </div>

      <Section
        title="Integrity"
        aside={
          <button disabled={busy !== null} onClick={() => act("verify", () => api.verify(id), setVerify)}>
            <ShieldCheck className="icon" aria-hidden="true" />
            {busy === "verify" ? "Checking…" : "Verify files"}
          </button>
        }
      >
        {verify === null ? (
          <p className="muted">Recomputes the hash of every checkpoint, artifact and registered copy and compares it with the hash recorded when it was written.</p>
        ) : verify.ok ? (
          <div className="notice ok">
            <CheckCircle className="icon" aria-hidden="true" /> {verify.files_checked} file(s) checked. All match their
            recorded hashes.
          </div>
        ) : (
          <div className="notice error">
            <WarningCircle className="icon" aria-hidden="true" /> {verify.problems.length} problem(s) in{" "}
            {verify.files_checked} file(s):
            <ul>
              {verify.problems.map((problem) => (
                <li key={problem}>{problem}</li>
              ))}
            </ul>
          </div>
        )}
      </Section>

      <Section
        title="Reproducibility"
        aside={
          <button disabled={busy !== null} onClick={() => act("repro", () => api.repro(id), setRepro)}>
            <RefreshDouble className="icon" aria-hidden="true" />
            {busy === "repro" ? "Checking…" : "Check against now"}
          </button>
        }
      >
        {repro === null ? (
          <p className="muted">Compares the code, hardware, environment and data this run recorded with their state now.</p>
        ) : (
          <>
            <table className="data narrow">
              <thead>
                <tr>
                  <th>Check</th>
                  <th>Status</th>
                  <th>Recorded</th>
                  <th>Now</th>
                </tr>
              </thead>
              <tbody>
                {repro.checks.map((check) => (
                  <tr key={check.name} className={check.status === "differs" ? "differs" : undefined}>
                    <td>{check.name}</td>
                    <td>
                      <span className={`chip ${check.status === "same" ? "ok" : check.status === "differs" ? "warn" : "off"}`}>{check.status}</span>
                    </td>
                    <td className="mono small clip" title={show(check.recorded)}>
                      {show(check.recorded)}
                    </td>
                    <td className="mono small clip" title={show(check.current)}>
                      {show(check.current)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small">
              To run it again{repro.seed !== null && ` (seed ${repro.seed})`}: <code>{repro.command.join(" ")}</code>
            </p>
          </>
        )}
      </Section>
    </>
  );
}
