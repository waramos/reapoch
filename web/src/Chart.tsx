import { useEffect, useMemo, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { ema, fmtNum } from "./format";
import { useSettings } from "./settings";

export interface Line {
  label: string;
  color: string;
  x: number[];
  y: (number | null)[];
  dash?: boolean;
}

interface Props {
  lines: Line[];
  height?: number;
  xLabel?: string;
  logY?: boolean;
  /** 0 turns smoothing off; otherwise the EMA weight, with the raw line drawn faintly. */
  smooth?: number;
  xFormat?: (value: number) => string;
  /** Changes when the colour theme changes, so the chart is rebuilt with new colours. */
  theme?: string;
}

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Sort by x and drop duplicate x values (keeping the last), as uPlot expects. */
function clean(x: number[], ys: (number | null)[][]): [number[], (number | null)[][]] {
  const order = x.map((_, index) => index).sort((a, b) => x[a] - x[b] || a - b);
  const outX: number[] = [];
  const outY: (number | null)[][] = ys.map(() => []);
  for (const index of order) {
    if (outX.length > 0 && outX[outX.length - 1] === x[index]) {
      ys.forEach((values, s) => (outY[s][outX.length - 1] = values[index]));
    } else {
      outX.push(x[index]);
      ys.forEach((values, s) => outY[s].push(values[index]));
    }
  }
  return [outX, outY];
}

/** What a chart is built from. The chart is rebuilt when this changes, and only then. */
export function chartShape(
  lines: Line[],
  options: { xLabel?: string; xFormat?: (value: number) => string; logY: boolean; smooth: number;
    theme?: string; themeKey: string; height: number },
): string {
  // The x axis's label and formatter are set when the chart is built, so they belong here:
  // left out, a change from steps to elapsed time kept the old axis over the new values.
  return JSON.stringify([lines.map((l) => [l.label, l.color, l.dash]), options.logY, options.smooth > 0,
    options.theme, options.themeKey, options.height, options.xLabel ?? "", options.xFormat?.name ?? ""]);
}

export function Chart({ lines, height: propHeight, xLabel, logY = false, smooth = 0, xFormat, theme }: Props) {
  const { charts, themeKey } = useSettings();
  const height = propHeight ?? charts.height;
  const container = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);

  const data = useMemo<uPlot.AlignedData>(() => {
    const tables = lines.map((line) => {
      const raw = logY ? line.y.map((v) => (v !== null && v > 0 ? v : null)) : line.y;
      const [x, ys] = clean(line.x, smooth > 0 ? [raw, ema(raw, smooth)] : [raw]);
      return [x, ...ys] as uPlot.AlignedData;
    });
    if (tables.length === 0) return [[]];
    return tables.length === 1 ? tables[0] : uPlot.join(tables);
  }, [lines, logY, smooth]);

  // Rebuild when the set of series, options, palette or theme changes; new points just update data.
  const shape = chartShape(lines, { xLabel, xFormat, logY, smooth, theme, themeKey, height });

  useEffect(() => {
    const element = container.current;
    if (!element) return;
    const text = cssVar("--muted");
    const grid = cssVar("--grid");
    const several = lines.length > 1;
    const series: uPlot.Series[] = [{ label: xLabel ?? "x", value: (_u, v) => (v == null ? "–" : (xFormat ?? fmtNum)(v)) }];
    for (const line of lines) {
      const base: uPlot.Series = {
        label: line.label,
        stroke: line.color,
        width: 1.6,
        spanGaps: several,
        points: { show: false },
        dash: line.dash ? [6, 4] : undefined,
        value: (_u, v) => (v == null ? "–" : fmtNum(v)),
      };
      if (smooth > 0) {
        series.push({ ...base, label: `${line.label} (raw)`, stroke: `${line.color}55`, width: 1 });
        series.push(base);
      } else {
        series.push(base);
      }
    }
    const axis = { stroke: text, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1 }, font: "11px system-ui" };
    const options: uPlot.Options = {
      width: Math.max(200, element.clientWidth),
      height,
      series,
      scales: { x: { time: false }, y: logY ? { distr: 3 } : {} },
      axes: [
        { ...axis, values: (_u, values) => values.map((v) => (xFormat ?? fmtNum)(v)) },
        { ...axis, size: 64, values: (_u, values) => values.map((v) => fmtNum(v, 3)) },
      ],
      cursor: { points: { size: 6 } },
      legend: { show: true },
    };
    const instance = new uPlot(options, data, element);
    plot.current = instance;
    const observer = new ResizeObserver(() => {
      instance.setSize({ width: Math.max(200, element.clientWidth), height });
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
      instance.destroy();
      plot.current = null;
    };
    // `data` is applied by the effect below; rebuilding on every point would flicker.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shape]);

  useEffect(() => {
    plot.current?.setData(data);
  }, [data]);

  return <div className="chart" ref={container} />;
}
