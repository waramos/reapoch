// Renderer for `report` analysis results (`src/training_tracker/analysis/blocks.py`).
// Each block type has its own component, and malformed or unknown blocks render a
// short note instead of breaking the page.

import { WarningTriangle } from "iconoir-react";
import { memo, useEffect, useRef, useState } from "react";
import { Chart, type Line } from "./Chart";
import { gradientCss, textOn } from "./colors";
import { fmtNum } from "./format";
import { useSettings } from "./settings";
import { ErrorBoundary } from "./ui";

const MAX_BLOCKS = 40;
const MAX_SERIES = 24;
const MAX_POINTS = 5000;
const MAX_MATRIX = 200;
const MAX_ITEMS = 400;
const MAX_TEXT = 2000;
const CANVAS_MATRIX_THRESHOLD = 32;

export const SAFE_KEY = /^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/;

export function isSafeKey(value: unknown): value is string {
  return typeof value === "string" && SAFE_KEY.test(value);
}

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

function isTextLike(value: unknown): value is string | number | boolean {
  return (
    typeof value === "string" ||
    (typeof value === "number" && Number.isFinite(value)) ||
    typeof value === "boolean"
  );
}

function asText(value: unknown, fallback = ""): string {
  if (typeof value === "string") return value;
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : fallback;
  if (typeof value === "boolean") return String(value);
  return fallback;
}

function optionalString(value: unknown, maxLen = MAX_TEXT): string | null {
  if (value === undefined || value === null || value === "") return "";
  if (typeof value === "string" && value.length <= maxLen) return value;
  return null;
}

export function TilesBlock({ block }: { block: Record<string, unknown> }) {
  const rawItems = block.items;
  if (!Array.isArray(rawItems) || rawItems.length > MAX_ITEMS) return <MalformedBlock kind="tiles" />;
  const items: Record<string, unknown>[] = [];
  for (const item of rawItems) {
    if (
      !isRecord(item) ||
      !("label" in item) ||
      !isTextLike(item.label) ||
      !("value" in item) ||
      (item.value !== null && !isTextLike(item.value)) ||
      (item.note !== undefined && item.note !== null && !isTextLike(item.note))
    ) {
      return <MalformedBlock kind="tiles" />;
    }
    items.push(item);
  }
  if (items.length === 0) return null;

  return (
    <div className="tiles">
      {items.map((item, index) => {
        const label = asText(item.label);
        const val = item.value;
        const formatted = typeof val === "number" ? fmtNum(val) : val === null ? "–" : asText(val, "–");
        const noteText = item.note !== undefined && item.note !== null ? asText(item.note) : "";
        return (
          <div key={`${label}-${index}`} className="tile">
            <div className="tile-label">{label}</div>
            <div className="tile-value num">{formatted}</div>
            {noteText && <div className="tile-note">{noteText}</div>}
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
  if (!Array.isArray(rawSeries) || rawSeries.length === 0 || rawSeries.length > MAX_SERIES) {
    return <MalformedBlock kind="curves" />;
  }
  const title = optionalString(block.title);
  const yLabel = optionalString(block.y_label);
  const xLabelRaw = optionalString(block.x_label);
  if (title === null || yLabel === null || xLabelRaw === null) {
    return <MalformedBlock kind="curves" />;
  }
  if (block.log_y !== undefined && block.log_y !== null && typeof block.log_y !== "boolean") {
    return <MalformedBlock kind="curves" />;
  }

  const lines: Line[] = [];
  for (let i = 0; i < rawSeries.length; i++) {
    const entry = rawSeries[i];
    if (
      !isRecord(entry) ||
      !Array.isArray(entry.x) ||
      !Array.isArray(entry.y) ||
      entry.x.length !== entry.y.length ||
      entry.x.length > MAX_POINTS ||
      (entry.label !== undefined && entry.label !== null && !isTextLike(entry.label))
    ) {
      return <MalformedBlock kind="curves" />;
    }
    const x: number[] = [];
    const y: (number | null)[] = [];
    for (let j = 0; j < entry.x.length; j++) {
      const xv = finiteOrNull(entry.x[j]);
      if (xv === null) return <MalformedBlock kind="curves" />;
      const rawY = entry.y[j];
      if (rawY !== null && finiteOrNull(rawY) === null) return <MalformedBlock kind="curves" />;
      x.push(xv);
      y.push(finiteOrNull(rawY));
    }
    lines.push({
      label: entry.label !== undefined && entry.label !== null ? asText(entry.label, `series ${i + 1}`) : `series ${i + 1}`,
      color: seriesColor(i),
      x,
      y,
    });
  }

  const markers: { x: number; label: string }[] = [];
  if (block.markers !== undefined && block.markers !== null) {
    if (!Array.isArray(block.markers) || block.markers.length > MAX_ITEMS) {
      return <MalformedBlock kind="curves" />;
    }
    for (const m of block.markers) {
      if (!isRecord(m)) return <MalformedBlock kind="curves" />;
      const mx = finiteOrNull(m.x);
      if (mx === null) return <MalformedBlock kind="curves" />;
      if (m.label !== undefined && m.label !== null && !isTextLike(m.label)) {
        return <MalformedBlock kind="curves" />;
      }
      markers.push({
        x: mx,
        label: m.label !== undefined && m.label !== null ? asText(m.label, "marker") : "marker",
      });
    }
  }

  const xLabel = xLabelRaw || "x";
  const logY = Boolean(block.log_y);

  return (
    <div className="report-block">
      {(title || yLabel) && (
        <h3>
          {title}
          {title && yLabel ? ` (${yLabel})` : yLabel}
        </h3>
      )}
      <Chart lines={lines} xLabel={xLabel} logY={logY} theme={theme} />
      {markers.length > 0 && (
        <p className="muted small">
          {markers.map((m) => `${m.label} at ${fmtNum(m.x, 3)}`).join("; ")}
        </p>
      )}
    </div>
  );
}

function CanvasHeatmap({
  rows,
  cols,
  matrix,
  title,
  rowLabel,
  colLabel,
  signed,
  minVal,
  maxVal,
  maxAbs,
  sequential,
  diverging,
}: {
  rows: string[];
  cols: string[];
  matrix: (number | null)[][];
  title: string;
  rowLabel: string;
  colLabel: string;
  signed: boolean;
  minVal: number;
  maxVal: number;
  maxAbs: number;
  sequential: (t: number) => string;
  diverging: (t: number) => string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<string | null>(null);
  const width = 440;
  const height = 380;

  useEffect(() => {
    const context = canvasRef.current?.getContext("2d");
    if (!context) return;
    const nRows = rows.length;
    const nCols = cols.length;
    const cellW = width / nCols;
    const cellH = height / nRows;
    for (let i = 0; i < nRows; i++) {
      const rowCells = matrix[i];
      for (let j = 0; j < nCols; j++) {
        const value = rowCells[j];
        if (value === null) {
          context.fillStyle = "#888888";
        } else if (signed) {
          context.fillStyle = diverging(0.5 + 0.5 * (value / maxAbs));
        } else {
          const t = maxVal > minVal ? (value - minVal) / (maxVal - minVal) : 0.5;
          context.fillStyle = sequential(t);
        }
        context.fillRect(j * cellW, i * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
  }, [rows, cols, matrix, signed, minVal, maxVal, maxAbs, sequential, diverging]);

  const onMove = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    if (box.width <= 0 || box.height <= 0) return;
    const j = Math.max(0, Math.min(cols.length - 1, Math.floor(((event.clientX - box.left) / box.width) * cols.length)));
    const i = Math.max(0, Math.min(rows.length - 1, Math.floor(((event.clientY - box.top) / box.height) * rows.length)));
    const value = matrix[i]?.[j] ?? null;
    setHover(`${rows[i]} × ${cols[j]}: ${fmtNum(value)}`);
  };

  const highBound = signed ? maxAbs : maxVal;
  const lowBound = signed ? -maxAbs : minVal;

  return (
    <div className="report-block">
      {title && <h3>{title}</h3>}
      <div className="surface">
        <div className="surface-plot">
          <canvas
            ref={canvasRef}
            width={width}
            height={height}
            onMouseMove={onMove}
            onMouseLeave={() => setHover(null)}
            role="img"
            aria-label={title || `Heat map (${rows.length} by ${cols.length})`}
          />
          <div className="surface-axis muted small">
            <span>{cols[0]}</span>
            <span>{colLabel || `${cols.length} columns`}</span>
            <span>{cols[cols.length - 1]}</span>
          </div>
        </div>
        <div className="surface-side small">
          <div className="colorbar" style={{ background: gradientCss(signed ? diverging : sequential, "to top") }} />
          <div className="colorbar-labels num">
            <span>{fmtNum(highBound)}</span>
            {signed && <span>0</span>}
            <span>{fmtNum(lowBound)}</span>
          </div>
          <div className="surface-notes">
            <p className="muted">{hover ?? "Hover for values."}</p>
            <p className="muted">
              {rowLabel ? `Rows (${rowLabel}): ` : "Rows: "}
              {rows[0]} … {rows[rows.length - 1]} ({rows.length}).
            </p>
            {colLabel && <p className="muted">Columns: {colLabel}.</p>}
          </div>
        </div>
      </div>
    </div>
  );
}

export const HeatmapBlock = memo(function HeatmapBlock({
  block,
  sequential,
  diverging,
}: {
  block: Record<string, unknown>;
  sequential: (t: number) => string;
  diverging: (t: number) => string;
}) {
  const rawRows = block.rows;
  const rawCols = block.cols;
  const rawMatrix = block.matrix;
  if (!Array.isArray(rawRows) || !Array.isArray(rawCols) || !Array.isArray(rawMatrix)) {
    return <MalformedBlock kind="heatmap" />;
  }
  if (
    rawRows.length === 0 ||
    rawCols.length === 0 ||
    rawRows.length > MAX_MATRIX ||
    rawCols.length > MAX_MATRIX ||
    rawMatrix.length !== rawRows.length
  ) {
    return <MalformedBlock kind="heatmap" />;
  }
  const title = optionalString(block.title);
  const rowLabel = optionalString(block.row_label);
  const colLabel = optionalString(block.col_label);
  if (title === null || rowLabel === null || colLabel === null) {
    return <MalformedBlock kind="heatmap" />;
  }
  if (block.signed !== undefined && block.signed !== null && typeof block.signed !== "boolean") {
    return <MalformedBlock kind="heatmap" />;
  }
  if (block.show_values !== undefined && block.show_values !== null && typeof block.show_values !== "boolean") {
    return <MalformedBlock kind="heatmap" />;
  }

  const rows: string[] = [];
  for (const r of rawRows) {
    if (!isTextLike(r)) return <MalformedBlock kind="heatmap" />;
    rows.push(asText(r));
  }
  const cols: string[] = [];
  for (const c of rawCols) {
    if (!isTextLike(c)) return <MalformedBlock kind="heatmap" />;
    cols.push(asText(c));
  }

  let minVal = Infinity;
  let maxVal = -Infinity;
  let maxAbs = 1e-9;
  let hasFinite = false;
  const matrix: (number | null)[][] = [];

  for (let i = 0; i < rawMatrix.length; i++) {
    const rawRow = rawMatrix[i];
    if (!Array.isArray(rawRow) || rawRow.length !== cols.length) {
      return <MalformedBlock kind="heatmap" />;
    }
    const parsedRow: (number | null)[] = [];
    for (let j = 0; j < rawRow.length; j++) {
      const cell = rawRow[j];
      if (cell === null) {
        parsedRow.push(null);
      } else {
        const v = finiteOrNull(cell);
        if (v === null) return <MalformedBlock kind="heatmap" />;
        parsedRow.push(v);
        hasFinite = true;
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
        const a = Math.abs(v);
        if (a > maxAbs) maxAbs = a;
      }
    }
    matrix.push(parsedRow);
  }

  if (!hasFinite) {
    minVal = 0;
    maxVal = 1;
  }

  const signed = Boolean(block.signed);
  if (rows.length > CANVAS_MATRIX_THRESHOLD || cols.length > CANVAS_MATRIX_THRESHOLD) {
    return (
      <CanvasHeatmap
        rows={rows}
        cols={cols}
        matrix={matrix}
        title={title}
        rowLabel={rowLabel}
        colLabel={colLabel}
        signed={signed}
        minVal={minVal}
        maxVal={maxVal}
        maxAbs={maxAbs}
        sequential={sequential}
        diverging={diverging}
      />
    );
  }

  const showValues =
    typeof block.show_values === "boolean" ? block.show_values : rows.length <= 16 && cols.length <= 16;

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
                <th key={`${col}-${j}`} className="num">
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => {
              const rowCells = matrix[i];
              return (
                <tr key={`${row}-${i}`}>
                  <th scope="row">{row}</th>
                  {rowCells.map((value, j) => {
                    const bg = cellColor(value);
                    const fg = textOn(bg);
                    return (
                      <td
                        key={j}
                        className="num"
                        style={{ background: bg, color: fg }}
                        title={`${row} × ${cols[j]}: ${fmtNum(value)}`}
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
});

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
  if (!Array.isArray(rawItems) || rawItems.length > MAX_ITEMS) return <MalformedBlock kind="bars" />;
  const title = optionalString(block.title);
  const valueLabel = optionalString(block.value_label);
  if (title === null || valueLabel === null) return <MalformedBlock kind="bars" />;
  if (block.signed !== undefined && block.signed !== null && typeof block.signed !== "boolean") {
    return <MalformedBlock kind="bars" />;
  }

  const items: { label: string; value: number | null; note: string | null }[] = [];
  let peak = 1e-9;
  for (const item of rawItems) {
    if (
      !isRecord(item) ||
      !("label" in item) ||
      !isTextLike(item.label) ||
      !("value" in item) ||
      (item.value !== null && finiteOrNull(item.value) === null) ||
      (item.note !== undefined && item.note !== null && !isTextLike(item.note))
    ) {
      return <MalformedBlock kind="bars" />;
    }
    const v = finiteOrNull(item.value);
    if (v !== null) {
      const a = Math.abs(v);
      if (a > peak) peak = a;
    }
    const noteText = item.note !== undefined && item.note !== null ? asText(item.note) : "";
    items.push({
      label: asText(item.label),
      value: v,
      note: noteText || null,
    });
  }

  if (block.max !== undefined) {
    if (typeof block.max !== "number" || !Number.isFinite(block.max) || block.max <= 0) {
      return <MalformedBlock kind="bars" />;
    }
    peak = block.max;
  }
  const signed = Boolean(block.signed);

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
          const numVal = item.value ?? 0;
          const widthPct = Math.min(100, (Math.abs(numVal) / peak) * 100);
          const bg = signed ? diverging(Math.max(0, Math.min(1, 0.5 + 0.5 * (numVal / peak)))) : seriesColor(0);
          return (
            <div key={`${item.label}-${index}`} className="bar-row">
              <div className="bar-label" title={item.note ? `${item.label} (${item.note})` : item.label}>
                {item.label}
                {item.note && <span className="muted small"> · {item.note}</span>}
              </div>
              <div className="bar-track">
                <div className="bar" style={{ width: `${widthPct}%`, background: bg }} />
              </div>
              <div className="bar-value num">{fmtNum(item.value)}</div>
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
  if (!Array.isArray(rawGroups) || rawGroups.length > MAX_ITEMS) return <MalformedBlock kind="gallery" />;
  const title = optionalString(block.title);
  if (title === null) return <MalformedBlock kind="gallery" />;

  const parsedGroups: {
    title: string;
    note: string;
    items: { key: string; url: string; caption: string }[];
  }[] = [];
  let totalImages = 0;

  for (const group of rawGroups) {
    if (!isRecord(group)) return <MalformedBlock kind="gallery" />;
    const groupTitle = optionalString(group.title);
    const groupNote = optionalString(group.note);
    if (groupTitle === null || groupNote === null) return <MalformedBlock kind="gallery" />;
    const rawItems = group.items ?? [];
    if (!Array.isArray(rawItems)) return <MalformedBlock kind="gallery" />;
    const items: { key: string; url: string; caption: string }[] = [];
    for (const it of rawItems) {
      totalImages += 1;
      if (totalImages > MAX_ITEMS || !isRecord(it) || !isSafeKey(it.image_key)) {
        return <MalformedBlock kind="gallery" />;
      }
      if (it.caption !== undefined && it.caption !== null && !isTextLike(it.caption)) {
        return <MalformedBlock kind="gallery" />;
      }
      const url = imageUrl(it.image_key);
      if (!url) return <MalformedBlock kind="gallery" />;
      items.push({
        key: it.image_key,
        url,
        caption: it.caption !== undefined && it.caption !== null ? asText(it.caption) : "",
      });
    }
    parsedGroups.push({ title: groupTitle, note: groupNote, items });
  }

  return (
    <div className="report-block">
      {title && <h3>{title}</h3>}
      {parsedGroups.map((group, gIndex) => (
        <div key={`${group.title}-${gIndex}`} className="gallery-group">
          {group.title && <h3>{group.title}</h3>}
          {group.note && <p className="muted small">{group.note}</p>}
          <div className="artifacts">
            {group.items.map((item, iIndex) => (
              <figure key={`${item.key}-${iIndex}`} className="artifact">
                <img src={item.url} alt={item.caption || item.key} loading="lazy" onLoad={(event) => {
                  const img = event.currentTarget;
                  const factor = img.naturalWidth > 0 && img.naturalWidth < 96
                    ? Math.max(2, Math.round(104 / img.naturalWidth)) : 1;
                  img.style.width = factor > 1 ? `${img.naturalWidth * factor}px` : "";
                  img.style.imageRendering = factor > 1 ? "pixelated" : "";
                }} />
                {item.caption && <figcaption className="small">{item.caption}</figcaption>}
              </figure>
            ))}
          </div>
        </div>
      ))}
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
  if (!Array.isArray(rawItems) || rawItems.length > MAX_ITEMS) return <MalformedBlock kind="tokens" />;
  const title = optionalString(block.title);
  if (title === null) return <MalformedBlock kind="tokens" />;
  if (block.signed !== undefined && block.signed !== null && typeof block.signed !== "boolean") {
    return <MalformedBlock kind="tokens" />;
  }

  const items: { label: string | null; tokens: string[]; scores: number[]; peak: number }[] = [];
  for (const item of rawItems) {
    if (
      !isRecord(item) ||
      !Array.isArray(item.tokens) ||
      !Array.isArray(item.scores) ||
      item.tokens.length !== item.scores.length ||
      item.tokens.length > MAX_ITEMS ||
      (item.label !== undefined && item.label !== null && !isTextLike(item.label))
    ) {
      return <MalformedBlock kind="tokens" />;
    }
    const tokens: string[] = [];
    const scores: number[] = [];
    let peak = 1e-9;
    for (let i = 0; i < item.tokens.length; i++) {
      const tok = item.tokens[i];
      const sc = finiteOrNull(item.scores[i]);
      if (!isTextLike(tok) || sc === null) {
        return <MalformedBlock kind="tokens" />;
      }
      tokens.push(asText(tok));
      scores.push(sc);
      const a = Math.abs(sc);
      if (a > peak) peak = a;
    }
    const labelText = item.label !== undefined && item.label !== null ? asText(item.label) : "";
    items.push({ label: labelText || null, tokens, scores, peak });
  }

  const signed = block.signed !== false;

  return (
    <div className="report-block">
      {title && <h3>{title}</h3>}
      {items.map((item, index) => (
        <p key={index} className="tokens">
          {item.label && <span className="label">{item.label}</span>}
          {item.tokens.map((token, tIndex) => {
            const score = item.scores[tIndex] ?? 0;
            const bg = signed
              ? diverging(0.5 + 0.5 * (score / item.peak))
              : sequential(Math.min(1, Math.max(0, score / item.peak)));
            return (
              <span
                key={tIndex}
                style={{ background: bg, color: textOn(bg) }}
                title={fmtNum(score, 3)}
              >
                {token}
              </span>
            );
          })}
        </p>
      ))}
    </div>
  );
}

export function TableBlock({ block }: { block: Record<string, unknown> }) {
  const [expanded, setExpanded] = useState(false);
  const rawColumns = block.columns;
  const rawRows = block.rows;
  if (!Array.isArray(rawColumns) || !Array.isArray(rawRows)) return <MalformedBlock kind="table" />;
  if (rawColumns.length === 0 || rawColumns.length > MAX_MATRIX || rawRows.length > MAX_ITEMS) {
    return <MalformedBlock kind="table" />;
  }
  const title = optionalString(block.title);
  if (title === null) return <MalformedBlock kind="table" />;

  const columns: string[] = [];
  for (const col of rawColumns) {
    if (!isTextLike(col)) return <MalformedBlock kind="table" />;
    columns.push(asText(col));
  }

  const rows: (string | number | boolean | null)[][] = [];
  for (const rawRow of rawRows) {
    if (!Array.isArray(rawRow) || rawRow.length !== columns.length) {
      return <MalformedBlock kind="table" />;
    }
    const parsedRow: (string | number | boolean | null)[] = [];
    for (const cell of rawRow) {
      if (cell !== null && !isTextLike(cell)) {
        return <MalformedBlock kind="table" />;
      }
      parsedRow.push(cell);
    }
    rows.push(parsedRow);
  }

  return (
    <div className="report-block">
      {title && <h3>{title}</h3>}
      <div className="table-wrap">
        <table className="data narrow">
          <thead>
            <tr>
              {columns.map((col, index) => (
                <th key={`${col}-${index}`}>{col}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(expanded ? rows : rows.slice(0, 25)).map((row, rIndex) => (
              <tr key={rIndex}>
                {row.map((cell, cIndex) => (
                  <td key={cIndex} className={typeof cell === "number" ? "num" : undefined}>
                    {cell === null ? "–" : typeof cell === "number" ? fmtNum(cell) : asText(cell, "–")}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length > 25 && (
        <button aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? "Show first 25 rows" : `Show all ${rows.length} rows`}
        </button>
      )}
    </div>
  );
}

export function TextBlock({ block }: { block: Record<string, unknown> }) {
  if (typeof block.text !== "string" || block.text.length > MAX_TEXT) return <MalformedBlock kind="text" />;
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

export const ReportView = memo(function ReportView({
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
    return <div className="notice small muted">Cannot show this block.</div>;
  }
  const summary = optionalString(data.summary);
  if (summary === null) {
    return <div className="notice small muted">Cannot show this block.</div>;
  }
  const blocks = data.blocks;
  if (!Array.isArray(blocks) || blocks.length > MAX_BLOCKS) {
    return <div className="notice small muted">Cannot show this block.</div>;
  }

  return (
    <div className="report-view">
      {summary && <p className="report-summary">{summary}</p>}
      {blocks.map((entry, index) => {
        if (!isRecord(entry)) {
          return <MalformedBlock key={index} />;
        }
        return (
          <ErrorBoundary key={index} fallback={<MalformedBlock />}>
            <ReportBlock
              block={entry}
              imageUrl={imageUrl}
              sequential={sequential}
              diverging={diverging}
              seriesColor={seriesColor}
              theme={theme}
            />
          </ErrorBoundary>
        );
      })}
    </div>
  );
});
