// Renderer for `report` analysis results (`src/training_tracker/analysis/blocks.py`).
// Each block type has its own component, and malformed or unknown blocks render a
// short note instead of breaking the page.

import { WarningTriangle } from "iconoir-react";
import { Chart, type Line } from "./Chart";
import { textOn } from "./colors";
import { fmtNum, show } from "./format";
import { useSettings } from "./settings";

interface BlockProps {
  block: Record<string, unknown>;
  imageUrl: (key: string) => string;
  sequential: (t: number) => string;
  diverging: (t: number) => string;
  seriesColor: (index: number) => string;
  theme: string;
}

function MalformedBlock({ kind }: { kind?: string }) {
  return (
    <div className="notice small muted">
      <WarningTriangle className="icon" aria-hidden="true" /> Cannot show this {kind ? `${kind} ` : ""}block.
    </div>
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function finiteOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function TilesBlock({ block }: { block: Record<string, unknown> }) {
  const rawItems = block.items;
  if (!Array.isArray(rawItems)) return <MalformedBlock kind="tiles" />;
  const items = rawItems.filter((item): item is Record<string, unknown> => isRecord(item) && "label" in item && "value" in item);
  if (items.length !== rawItems.length) return <MalformedBlock kind="tiles" />;
  if (items.length === 0) return null;

  return (
    <div className="tiles">
      {items.map((item, index) => {
        const val = item.value;
        const formatted = typeof val === "number" ? fmtNum(val) : String(val ?? "–");
        const note = item.note !== undefined && item.note !== null && item.note !== "" ? String(item.note) : null;
        return (
          <div key={`${String(item.label)}-${index}`} className="tile">
            <div className="tile-label">{String(item.label)}</div>
            <div className="tile-value num">{formatted}</div>
            {note && <div className="tile-note">{note}</div>}
          </div>
        );
      })}
    </div>
  );
}

export function CurvesBlock({
  block,
  seriesColor,
  theme,
}: {
  block: Record<string, unknown>;
  seriesColor: (index: number) => string;
  theme: string;
}) {
  const rawSeries = block.series;
  if (!Array.isArray(rawSeries) || rawSeries.length === 0) return <MalformedBlock kind="curves" />;

  const lines: Line[] = [];
  for (let i = 0; i < rawSeries.length; i++) {
    const entry = rawSeries[i];
    if (!isRecord(entry) || !Array.isArray(entry.x) || !Array.isArray(entry.y) || entry.x.length !== entry.y.length) {
      return <MalformedBlock kind="curves" />;
    }
    const x: number[] = [];
    const y: (number | null)[] = [];
    for (let j = 0; j < entry.x.length; j++) {
      const xv = finiteOrNull(entry.x[j]);
      if (xv === null) return <MalformedBlock kind="curves" />;
      x.push(xv);
      y.push(finiteOrNull(entry.y[j]));
    }
    lines.push({
      label: entry.label !== undefined && entry.label !== null ? String(entry.label) : `series ${i + 1}`,
      color: seriesColor(i),
      x,
      y,
    });
  }

  const title = typeof block.title === "string" && block.title ? block.title : "";
  const yLabel = typeof block.y_label === "string" && block.y_label ? block.y_label : "";
  const xLabel = typeof block.x_label === "string" && block.x_label ? block.x_label : "x";
  const logY = Boolean(block.log_y);
  const rawMarkers = Array.isArray(block.markers) ? block.markers.filter(isRecord) : [];

  return (
    <div className="report-block">
      {(title || yLabel) && (
        <h3>
          {title}
          {title && yLabel ? ` (${yLabel})` : yLabel}
        </h3>
      )}
      <Chart lines={lines} xLabel={xLabel} logY={logY} theme={theme} />
      {rawMarkers.length > 0 && (
        <p className="muted small">
          {rawMarkers
            .map((m) => `${String(m.label ?? "marker")} at ${fmtNum(m.x, 3)}`)
            .join("; ")}
        </p>
      )}
    </div>
  );
}

export function HeatmapBlock({
  block,
  sequential,
  diverging,
}: {
  block: Record<string, unknown>;
  sequential: (t: number) => string;
  diverging: (t: number) => string;
}) {
  const rows = block.rows;
  const cols = block.cols;
  const matrix = block.matrix;
  if (!Array.isArray(rows) || !Array.isArray(cols) || !Array.isArray(matrix)) {
    return <MalformedBlock kind="heatmap" />;
  }
  if (matrix.length !== rows.length || matrix.some((r) => !Array.isArray(r) || r.length !== cols.length)) {
    return <MalformedBlock kind="heatmap" />;
  }

  const signed = Boolean(block.signed);
  const showValues =
    typeof block.show_values === "boolean" ? block.show_values : rows.length <= 16 && cols.length <= 16;
  const title = typeof block.title === "string" ? block.title : "";
  const rowLabel = typeof block.row_label === "string" ? block.row_label : "";
  const colLabel = typeof block.col_label === "string" ? block.col_label : "";

  const finite: number[] = [];
  for (const row of matrix as unknown[][]) {
    for (const cell of row) {
      const v = finiteOrNull(cell);
      if (v !== null) finite.push(v);
    }
  }

  const minVal = finite.length > 0 ? Math.min(...finite) : 0;
  const maxVal = finite.length > 0 ? Math.max(...finite) : 1;
  const maxAbs = finite.length > 0 ? Math.max(1e-9, ...finite.map((v) => Math.abs(v))) : 1;

  const cellColor = (value: number | null): string => {
    if (value === null) return "#888888";
    if (signed) {
      return diverging(0.5 + 0.5 * (value / maxAbs));
    }
    const t = maxVal > minVal ? (value - minVal) / (maxVal - minVal) : 0.5;
    return sequential(t);
  };

  return (
    <div className="report-block">
      {title && <h3>{title}</h3>}
      {(rowLabel || colLabel) && (
        <p className="muted small">
          {rowLabel && <span>Rows: {rowLabel}. </span>}
          {colLabel && <span>Columns: {colLabel}.</span>}
        </p>
      )}
      <div className="table-wrap narrow-wrap">
        <table className="data matrix">
          <thead>
            <tr>
              <th />
              {cols.map((col, j) => (
                <th key={`${String(col)}-${j}`} className="num">
                  {String(col)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => {
              const rowCells = matrix[i] as unknown[];
              return (
                <tr key={`${String(row)}-${i}`}>
                  <th scope="row">{String(row)}</th>
                  {rowCells.map((raw, j) => {
                    const value = finiteOrNull(raw);
                    const bg = cellColor(value);
                    const fg = textOn(bg);
                    return (
                      <td
                        key={j}
                        className="num"
                        style={{ background: bg, color: fg }}
                        title={`${String(row)} × ${String(cols[j])}: ${fmtNum(value)}`}
                      >
                        {showValues ? (value === null ? "–" : fmtNum(value, 3)) : ""}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function BarsBlock({
  block,
  seriesColor,
  diverging,
}: {
  block: Record<string, unknown>;
  seriesColor: (index: number) => string;
  diverging: (t: number) => string;
}) {
  const rawItems = block.items;
  if (!Array.isArray(rawItems)) return <MalformedBlock kind="bars" />;
  const items = rawItems.filter(
    (item): item is Record<string, unknown> => isRecord(item) && "label" in item && "value" in item,
  );
  if (items.length !== rawItems.length) return <MalformedBlock kind="bars" />;

  const signed = Boolean(block.signed);
  const title = typeof block.title === "string" ? block.title : "";
  const valueLabel = typeof block.value_label === "string" ? block.value_label : "";
  const values = items.map((item) => finiteOrNull(item.value) ?? 0);
  const peak = Math.max(1e-9, ...values.map((v) => Math.abs(v)));

  return (
    <div className="report-block">
      {(title || valueLabel) && (
        <h3>
          {title}
          {title && valueLabel ? ` (${valueLabel})` : valueLabel}
        </h3>
      )}
      <div className="bars">
        {items.map((item, index) => {
          const value = finiteOrNull(item.value);
          const numVal = value ?? 0;
          const widthPct = Math.min(100, (100 * Math.abs(numVal)) / peak);
          const bg = signed ? diverging(0.5 + 0.5 * (numVal / peak)) : seriesColor(0);
          const note = item.note !== undefined && item.note !== null && item.note !== "" ? String(item.note) : null;
          return (
            <div key={`${String(item.label)}-${index}`} className="bar-row">
              <div className="bar-label" title={note ? `${String(item.label)} (${note})` : String(item.label)}>
                {String(item.label)}
                {note && <span className="muted small"> · {note}</span>}
              </div>
              <div className="bar-track">
                <div className="bar" style={{ width: `${widthPct}%`, background: bg }} />
              </div>
              <div className="bar-value num">{fmtNum(value)}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function GalleryBlock({
  block,
  imageUrl,
}: {
  block: Record<string, unknown>;
  imageUrl: (key: string) => string;
}) {
  const rawGroups = block.groups;
  if (!Array.isArray(rawGroups)) return <MalformedBlock kind="gallery" />;
  const groups = rawGroups.filter(isRecord);
  if (groups.length !== rawGroups.length) return <MalformedBlock kind="gallery" />;

  const title = typeof block.title === "string" ? block.title : "";

  return (
    <div className="report-block">
      {title && <h3>{title}</h3>}
      {groups.map((group, gIndex) => {
        const rawItems = group.items ?? [];
        if (!Array.isArray(rawItems)) return <MalformedBlock key={gIndex} kind="gallery" />;
        const items = rawItems.filter((it): it is Record<string, unknown> => isRecord(it) && typeof it.image_key === "string");
        if (items.length !== rawItems.length) return <MalformedBlock key={gIndex} kind="gallery" />;
        const groupTitle = typeof group.title === "string" ? group.title : "";
        const groupNote = typeof group.note === "string" ? group.note : "";
        return (
          <div key={`${groupTitle}-${gIndex}`} className="gallery-group">
            {groupTitle && <h3>{groupTitle}</h3>}
            {groupNote && <p className="muted small">{groupNote}</p>}
            <div className="artifacts">
              {items.map((item, iIndex) => {
                const key = String(item.image_key);
                const caption = item.caption !== undefined && item.caption !== null ? String(item.caption) : "";
                return (
                  <figure key={`${key}-${iIndex}`} className="artifact">
                    <img src={imageUrl(key)} alt={caption || key} loading="lazy" />
                    {caption && <figcaption className="small">{caption}</figcaption>}
                  </figure>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function TokensBlock({
  block,
  sequential,
  diverging,
}: {
  block: Record<string, unknown>;
  sequential: (t: number) => string;
  diverging: (t: number) => string;
}) {
  const rawItems = block.items;
  if (!Array.isArray(rawItems)) return <MalformedBlock kind="tokens" />;

  for (const item of rawItems) {
    if (
      !isRecord(item) ||
      !Array.isArray(item.tokens) ||
      !Array.isArray(item.scores) ||
      item.tokens.length !== item.scores.length
    ) {
      return <MalformedBlock kind="tokens" />;
    }
  }

  const items = rawItems as Record<string, unknown>[];
  const signed = block.signed !== false;
  const title = typeof block.title === "string" ? block.title : "";

  return (
    <div className="report-block">
      {title && <h3>{title}</h3>}
      {items.map((item, index) => {
        const tokens = item.tokens as unknown[];
        const scores = (item.scores as unknown[]).map((s) => finiteOrNull(s) ?? 0);
        const peak = Math.max(1e-9, ...scores.map((s) => Math.abs(s)), 1);
        const label = item.label !== undefined && item.label !== null && item.label !== "" ? String(item.label) : null;
        return (
          <p key={index} className="tokens">
            {label && <span className="label">{label}</span>}
            {tokens.map((token, tIndex) => {
              const score = scores[tIndex] ?? 0;
              const bg = signed
                ? diverging(0.5 + 0.5 * (score / peak))
                : sequential(Math.min(1, Math.max(0, score / peak)));
              return (
                <span
                  key={tIndex}
                  style={{ background: bg, color: textOn(bg) }}
                  title={fmtNum(score, 3)}
                >
                  {String(token)}
                </span>
              );
            })}
          </p>
        );
      })}
    </div>
  );
}

export function TableBlock({ block }: { block: Record<string, unknown> }) {
  const columns = block.columns;
  const rows = block.rows;
  if (!Array.isArray(columns) || !Array.isArray(rows)) return <MalformedBlock kind="table" />;
  if (rows.some((row) => !Array.isArray(row) || row.length !== columns.length)) {
    return <MalformedBlock kind="table" />;
  }

  const title = typeof block.title === "string" ? block.title : "";

  return (
    <div className="report-block">
      {title && <h3>{title}</h3>}
      <div className="table-wrap">
        <table className="data narrow">
          <thead>
            <tr>
              {columns.map((col, index) => (
                <th key={`${String(col)}-${index}`}>{String(col)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(rows as unknown[][]).map((row, rIndex) => (
              <tr key={rIndex}>
                {row.map((cell, cIndex) => (
                  <td key={cIndex} className={typeof cell === "number" ? "num" : undefined}>
                    {typeof cell === "number" ? fmtNum(cell) : show(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function TextBlock({ block }: { block: Record<string, unknown> }) {
  if (typeof block.text !== "string") return <MalformedBlock kind="text" />;
  return <p className="report-text">{block.text}</p>;
}

function ReportBlock({ block, imageUrl, sequential, diverging, seriesColor, theme }: BlockProps) {
  const type = typeof block.type === "string" ? block.type : "";
  switch (type) {
    case "tiles":
      return <TilesBlock block={block} />;
    case "curves":
      return <CurvesBlock block={block} seriesColor={seriesColor} theme={theme} />;
    case "heatmap":
      return <HeatmapBlock block={block} sequential={sequential} diverging={diverging} />;
    case "bars":
      return <BarsBlock block={block} seriesColor={seriesColor} diverging={diverging} />;
    case "gallery":
      return <GalleryBlock block={block} imageUrl={imageUrl} />;
    case "tokens":
      return <TokensBlock block={block} sequential={sequential} diverging={diverging} />;
    case "table":
      return <TableBlock block={block} />;
    case "text":
      return <TextBlock block={block} />;
    default:
      return (
        <div className="notice small muted">
          Cannot show this block{type ? ` (${type})` : ""}.
        </div>
      );
  }
}

export function ReportView({
  data,
  imageUrl,
  theme,
}: {
  data: Record<string, unknown>;
  imageUrl: (key: string) => string;
  theme: string;
}) {
  const { sequential, diverging, seriesColor } = useSettings();
  if (!isRecord(data)) {
    return <div className="notice small muted">Cannot show this report.</div>;
  }
  const summary = typeof data.summary === "string" ? data.summary : "";
  const blocks = data.blocks;
  if (!Array.isArray(blocks)) {
    return <div className="notice small muted">Cannot show this report (missing blocks).</div>;
  }

  return (
    <div className="report-view">
      {summary && <p className="report-summary">{summary}</p>}
      {blocks.map((entry, index) => {
        if (!isRecord(entry)) {
          return <MalformedBlock key={index} />;
        }
        return (
          <ReportBlock
            key={index}
            block={entry}
            imageUrl={imageUrl}
            sequential={sequential}
            diverging={diverging}
            seriesColor={seriesColor}
            theme={theme}
          />
        );
      })}
    </div>
  );
}
