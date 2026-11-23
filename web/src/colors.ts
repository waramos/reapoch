// Colour maps, palettes, WCAG contrast helpers and theme application.
// Every colour written into a style matches ^#[0-9a-fA-F]{6}$.

export type ThemeMode = "system" | "light" | "dark" | "custom";
export type Density = "comfortable" | "compact";

export const SEQUENTIAL_MAPS = ["viridis", "magma", "inferno", "plasma", "cividis", "greys"] as const;
export type SequentialMap = (typeof SEQUENTIAL_MAPS)[number];

export const DIVERGING_MAPS = ["blue-orange", "blue-red", "purple-green"] as const;
export type DivergingMap = (typeof DIVERGING_MAPS)[number];

export const PALETTES = ["okabe-ito", "tableau", "tol-bright", "tol-muted", "mono"] as const;
export type PaletteName = (typeof PALETTES)[number];
export type SeriesSetting = PaletteName | string[];

export const VIEWS = [
  "metrics",
  "system",
  "step_time",
  "analysis",
  "logs",
  "config",
  "provenance",
  "lineage",
  "files",
  "events",
  "queue",
  "models",
  "hardware",
  "environments",
] as const;
export type ViewKey = (typeof VIEWS)[number];

export interface CustomTheme {
  background: string;
  panel: string;
  text: string;
  muted: string;
  border: string;
  accent: string;
}

export interface UiColors {
  series: SeriesSetting;
  sequential: SequentialMap;
  diverging: DivergingMap;
}

export type UiViews = Record<ViewKey, boolean>;

export interface UiCharts {
  max_points: number;
  live: boolean;
  smoothing: number;
  height: number;
}

export interface UiSettings {
  theme: ThemeMode;
  accent: string;
  density: Density;
  custom_theme: CustomTheme;
  colors: UiColors;
  views: UiViews;
  charts: UiCharts;
}

export type RGB = readonly [number, number, number];

export const HEX_COLOR = /^#[0-9a-fA-F]{6}$/;

export function isHexColor(value: unknown): value is string {
  return typeof value === "string" && HEX_COLOR.test(value);
}

export function safeHex(value: unknown, fallback: string): string {
  return isHexColor(value) ? value.toLowerCase() : fallback.toLowerCase();
}

export function hexToRgb(hex: string): [number, number, number] {
  if (!isHexColor(hex)) return [0, 0, 0];
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function byteHex(value: number): string {
  const clamped = Math.min(255, Math.max(0, Math.round(value)));
  return clamped.toString(16).padStart(2, "0");
}

export function rgbToHex([r, g, b]: RGB): string {
  return `#${byteHex(r)}${byteHex(g)}${byteHex(b)}`;
}

/** Mix `mixWithHex` into `baseHex` in sRGB (`weight` 0 returns `baseHex`, 1 returns `mixWithHex`). */
export function mixHex(baseHex: string, mixWithHex: string, weight: number): string {
  const w = Math.min(1, Math.max(0, weight));
  const a = hexToRgb(baseHex);
  const b = hexToRgb(mixWithHex);
  return rgbToHex([
    a[0] * (1 - w) + b[0] * w,
    a[1] * (1 - w) + b[1] * w,
    a[2] * (1 - w) + b[2] * w,
  ]);
}

/** WCAG 2.1 relative luminance in [0, 1]. */
export function luminance(hex: string): number {
  const [r, g, b] = hexToRgb(hex).map((c) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG contrast ratio between two hex colours, from 1 to 21. */
export function contrastRatio(hexA: string, hexB: string): number {
  const l1 = luminance(hexA);
  const l2 = luminance(hexB);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

/** Black or white text according to the background cell's luminance. */
export function textOn(bgHex: string): "#000000" | "#ffffff" {
  return luminance(bgHex) > 0.179 ? "#000000" : "#ffffff";
}

/** Adjust a colour towards white or black if needed so text using it meets `minRatio` against `bgHex`. */
export function ensureTextContrast(
  colorHex: string,
  bgHex: string | readonly string[],
  minRatio = 4.5,
): string {
  const clean = safeHex(colorHex, "#0b62a8");
  const rawBgs = Array.isArray(bgHex) ? bgHex : [bgHex as string];
  const bgs = rawBgs.length > 0 ? rawBgs.map((b) => safeHex(b, "#1a1e24")) : ["#1a1e24"];
  const meetsAll = (hex: string, surfaces: readonly string[]) =>
    surfaces.every((b) => contrastRatio(hex, b) >= minRatio);

  if (meetsAll(clean, bgs)) return clean;

  const primaryTarget = textOn(bgs[0]);
  const altTarget = primaryTarget === "#000000" ? "#ffffff" : "#000000";
  const target = meetsAll(primaryTarget, bgs)
    ? primaryTarget
    : meetsAll(altTarget, bgs)
      ? altTarget
      : primaryTarget;
  const activeBgs = bgs.filter((b) => contrastRatio(target, b) >= minRatio);
  const checkBgs = activeBgs.length > 0 ? activeBgs : [bgs[0]];

  for (let step = 1; step <= 40; step++) {
    const candidate = mixHex(clean, target, step / 40);
    if (meetsAll(candidate, checkBgs)) return candidate;
  }
  return target;
}

// --- colour maps (interpolated in sRGB between 6-7 anchors) ------------------

const SEQUENTIAL_ANCHORS: Record<SequentialMap, readonly RGB[]> = {
  // Viridis-family anchors are public domain (CC0).
  viridis: [
    [68, 1, 84],
    [70, 50, 126],
    [54, 92, 141],
    [39, 127, 142],
    [31, 161, 135],
    [74, 193, 109],
    [253, 231, 37],
  ],
  magma: [
    [0, 0, 4],
    [44, 17, 95],
    [114, 31, 129],
    [183, 55, 121],
    [241, 96, 93],
    [254, 176, 120],
    [252, 253, 191],
  ],
  inferno: [
    [0, 0, 4],
    [50, 10, 94],
    [120, 28, 109],
    [187, 55, 84],
    [237, 105, 37],
    [249, 182, 65],
    [252, 255, 164],
  ],
  plasma: [
    [13, 8, 135],
    [84, 2, 163],
    [139, 10, 165],
    [185, 50, 137],
    [219, 92, 104],
    [244, 136, 73],
    [240, 249, 33],
  ],
  // Sampled from cividis, by Jamie R. Nunez, Christopher R. Anderton and
  // Ryan S. Renslow (2018), a variant of viridis for colour-vision deficiency.
  cividis: [
    [0, 32, 77],
    [28, 58, 110],
    [66, 78, 108],
    [104, 102, 112],
    [144, 130, 112],
    [189, 163, 92],
    [253, 234, 69],
  ],
  greys: [
    [18, 20, 24],
    [64, 68, 74],
    [112, 116, 122],
    [160, 164, 170],
    [206, 210, 215],
    [245, 247, 250],
  ],
};

const DIVERGING_ANCHORS: Record<DivergingMap, readonly RGB[]> = {
  "blue-orange": [
    [0, 74, 120],
    [0, 114, 178],
    [116, 178, 214],
    [244, 245, 247],
    [235, 166, 112],
    [213, 94, 0],
    [145, 58, 0],
  ],
  "blue-red": [
    [18, 62, 133],
    [46, 107, 186],
    [132, 176, 224],
    [245, 245, 247],
    [230, 142, 134],
    [194, 59, 48],
    [128, 22, 18],
  ],
  "purple-green": [
    [78, 26, 110],
    [124, 62, 158],
    [184, 144, 207],
    [244, 246, 244],
    [136, 196, 156],
    [42, 138, 78],
    [18, 84, 42],
  ],
};

function interpolate(anchors: readonly RGB[], t: number): string {
  const clamped = Number.isFinite(t) ? Math.min(1, Math.max(0, t)) : 0;
  const scaled = clamped * (anchors.length - 1);
  const low = Math.min(anchors.length - 2, Math.floor(scaled));
  const weight = scaled - low;
  const a = anchors[low];
  const b = anchors[low + 1];
  return rgbToHex([
    a[0] * (1 - weight) + b[0] * weight,
    a[1] * (1 - weight) + b[1] * weight,
    a[2] * (1 - weight) + b[2] * weight,
  ]);
}

export function sequentialColor(map: SequentialMap, t: number): string {
  const anchors = SEQUENTIAL_ANCHORS[map] ?? SEQUENTIAL_ANCHORS.viridis;
  return interpolate(anchors, t);
}

export function divergingColor(map: DivergingMap, t: number): string {
  const anchors = DIVERGING_ANCHORS[map] ?? DIVERGING_ANCHORS["blue-orange"];
  return interpolate(anchors, t);
}

export function gradientCss(colorFn: (t: number) => string, direction = "to right"): string {
  const stops = [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1].map((t) => colorFn(t)).join(", ");
  return `linear-gradient(${direction}, ${stops})`;
}

// --- series palettes ---------------------------------------------------------

// Offline fallback copy of okabe-ito; named palettes normally come from GET /api/settings.
export const DEFAULT_OKABE_ITO: readonly string[] = [
  "#0072b2",
  "#e69f00",
  "#009e73",
  "#cc79a7",
  "#56b4e9",
  "#d55e00",
  "#f0e442",
  "#999999",
];

export function resolvePalette(series: SeriesSetting, serverPalettes: Record<string, string[]>): string[] {
  if (Array.isArray(series)) {
    const valid = series.filter(isHexColor).map((c) => c.toLowerCase()).slice(0, 12);
    if (valid.length >= 2) return valid;
  } else if (typeof series === "string") {
    const named = serverPalettes[series];
    if (Array.isArray(named)) {
      const valid = named.filter(isHexColor).map((c) => c.toLowerCase());
      if (valid.length > 0) return valid;
    }
  }
  return [...DEFAULT_OKABE_ITO];
}

export function phaseColorFromPalette(
  name: string,
  index: number,
  seriesColor: (index: number) => string,
): string {
  if (name === "compute") return seriesColor(0);
  if (name === "data") return seriesColor(1);
  if (name === "transfer") return seriesColor(2);
  if (name === "other") return "#888888";
  return seriesColor(index + 3);
}

// --- themes and presets ------------------------------------------------------

export const DEFAULT_CUSTOM_THEME: CustomTheme = {
  background: "#101418",
  panel: "#1a1e24",
  text: "#e4e8ee",
  muted: "#9aa5b3",
  border: "#303742",
  accent: "#6cb6ff",
};

export const THEME_PRESETS: Record<string, CustomTheme> = {
  Midnight: {
    background: "#0c111b",
    panel: "#141c2b",
    text: "#e6edf7",
    muted: "#93a3b8",
    border: "#26344d",
    accent: "#5ca8ff",
  },
  Graphite: {
    background: "#16171a",
    panel: "#202227",
    text: "#eceef2",
    muted: "#a0a6b2",
    border: "#343842",
    accent: "#7ab8ff",
  },
  Paper: {
    background: "#f7f5f0",
    panel: "#ffffff",
    text: "#1c1e21",
    muted: "#555b66",
    border: "#dcd8ce",
    accent: "#125ca1",
  },
  Sand: {
    background: "#f2ece1",
    panel: "#faf6ee",
    text: "#26211b",
    muted: "#5e5347",
    border: "#d6cbb8",
    accent: "#8f4714",
  },
  Forest: {
    background: "#0f1914",
    panel: "#17261f",
    text: "#e4f0ea",
    muted: "#96b0a3",
    border: "#294035",
    accent: "#5cd69a",
  },
  "High contrast": {
    background: "#050507",
    panel: "#0e1014",
    text: "#ffffff",
    muted: "#c8d0dc",
    border: "#525c6e",
    accent: "#66c2ff",
  },
};

const CUSTOM_CSS_VARS = [
  "--bg",
  "--panel",
  "--text",
  "--muted",
  "--border",
  "--grid",
  "--hover",
  "--accent",
  "--accent-fg",
  "--ok",
  "--ok-bg",
  "--err",
  "--err-bg",
  "--warn",
  "--warn-bg",
  "--info-bg",
  "--run",
] as const;

/** Apply theme, custom colours, project accent and density to `document.documentElement`. */
export function applyThemeToDocument(
  ui: UiSettings,
  scope: string | null,
  systemDark: boolean,
): { resolvedTheme: "light" | "dark"; projectAccent: string | null } {
  const root = document.documentElement;
  root.dataset.density = ui.density === "compact" ? "compact" : "comfortable";

  const hasProjectAccent = scope !== null && isHexColor(ui.accent);
  const rawProjectAccent = hasProjectAccent ? ui.accent.toLowerCase() : null;

  if (ui.theme === "custom") {
    const bg = safeHex(ui.custom_theme?.background, DEFAULT_CUSTOM_THEME.background);
    const panel = safeHex(ui.custom_theme?.panel, DEFAULT_CUSTOM_THEME.panel);
    const text = safeHex(ui.custom_theme?.text, DEFAULT_CUSTOM_THEME.text);
    const muted = safeHex(ui.custom_theme?.muted, DEFAULT_CUSTOM_THEME.muted);
    const border = safeHex(ui.custom_theme?.border, DEFAULT_CUSTOM_THEME.border);
    const baseAccent = safeHex(ui.custom_theme?.accent, DEFAULT_CUSTOM_THEME.accent);
    const chosenAccent = rawProjectAccent ?? baseAccent;
    const panelDark = luminance(panel) <= 0.179;
    const darkBg = panelDark && luminance(bg) <= 0.179;
    let hover = mixHex(panel, text, 0.07);
    if ((luminance(hover) <= 0.179) !== panelDark) {
      hover = mixHex(panel, panelDark ? "#000000" : "#ffffff", 0.07);
    }
    const grid = mixHex(panel, text, 0.11);
    const infoBg = darkBg ? "#16304a" : "#e2eefb";
    const errBg = darkBg ? "#40201d" : "#fbe4e2";
    const accent = ensureTextContrast(chosenAccent, [panel, bg, hover, infoBg, errBg], 4.5);
    const accentFg = textOn(accent);

    root.dataset.theme = "custom";
    root.style.colorScheme = darkBg ? "dark" : "light";
    root.style.setProperty("--bg", bg);
    root.style.setProperty("--panel", panel);
    root.style.setProperty("--text", text);
    root.style.setProperty("--muted", muted);
    root.style.setProperty("--border", border);
    root.style.setProperty("--hover", hover);
    root.style.setProperty("--grid", grid);
    root.style.setProperty("--accent", accent);
    root.style.setProperty("--accent-fg", accentFg);

    if (darkBg) {
      root.style.setProperty("--ok", "#6fd3a0");
      root.style.setProperty("--ok-bg", "#173526");
      root.style.setProperty("--err", "#ff9a91");
      root.style.setProperty("--err-bg", errBg);
      root.style.setProperty("--warn", "#f2c06b");
      root.style.setProperty("--warn-bg", "#3d2f12");
      root.style.setProperty("--info-bg", infoBg);
      root.style.setProperty("--run", "#6cb6ff");
    } else {
      root.style.setProperty("--ok", "#17764a");
      root.style.setProperty("--ok-bg", "#dff3e7");
      root.style.setProperty("--err", "#b3261e");
      root.style.setProperty("--err-bg", errBg);
      root.style.setProperty("--warn", "#8a5300");
      root.style.setProperty("--warn-bg", "#fdeccc");
      root.style.setProperty("--info-bg", infoBg);
      root.style.setProperty("--run", "#0b62a8");
    }

    return { resolvedTheme: darkBg ? "dark" : "light", projectAccent: rawProjectAccent };
  }

  for (const name of CUSTOM_CSS_VARS) {
    root.style.removeProperty(name);
  }
  root.style.removeProperty("color-scheme");

  const resolvedTheme: "light" | "dark" =
    ui.theme === "dark" ? "dark" : ui.theme === "light" ? "light" : systemDark ? "dark" : "light";
  root.dataset.theme = resolvedTheme;

  if (rawProjectAccent) {
    const linkSurfaces =
      resolvedTheme === "dark"
        ? ["#18191c", "#0f1012", "#212327", "#2b2023", "#3b1d14"] // the dark theme's surfaces in style.css
        : ["#ffffff", "#f6f7f9", "#eef2f6", "#e2eefb", "#fbe4e2"];
    const accent = ensureTextContrast(rawProjectAccent, linkSurfaces, 4.5);
    root.style.setProperty("--accent", accent);
    root.style.setProperty("--accent-fg", textOn(accent));
  }

  return { resolvedTheme, projectAccent: rawProjectAccent };
}

// Tableau 20 provides a larger categorical palette when the selected palette wraps.
const CATEGORICAL_20 = [
  "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
  "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
  "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d",
  "#17becf", "#9edae5",
];

export function categoricalPalette(palette: string[], count: number): string[] {
  return count > palette.length ? CATEGORICAL_20 : palette;
}

// Existing accessible palette hues with neutral and lighter variants; labels also identify every source.
export const ELECTRICITY_COLORS: Record<string, string> = {
  // Coal is a mid grey and not near-black: on the dark theme a black band cannot be seen.
  Coal: "#5f5f5f", Gas: "#e69f00", "Other fossil": "#8c564b",
  Nuclear: "#9467bd", Hydro: "#0072b2", Wind: "#56b4e9",
  Solar: "#f0e442", Bioenergy: "#009e73", "Other renewables": "#98df8a",
  Imports: "#a6a6a6", Other: "#d4d4d4",
};
