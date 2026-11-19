import { Region } from "./Region";
import {
  CheckCircle,
  FloppyDisk,
  Plus,
  Undo,
  WarningCircle,
  WarningTriangle,
  Xmark,
} from "iconoir-react";
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  api,
  type CaptureSettings,
  type CheckpointSettings,
  type ConfigLayer,
  type GcSettings,
  type PartialUiSettings,
  type SettingsResponse,
  setStreamEnabled,
  useFetch,
} from "./api";
import {
  applyThemeToDocument,
  contrastRatio,
  type CustomTheme,
  DEFAULT_CUSTOM_THEME,
  DEFAULT_OKABE_ITO,
  type Density,
  DIVERGING_MAPS,
  divergingColor,
  type DivergingMap,
  gradientCss,
  isHexColor,
  PALETTES,
  type PaletteName,
  phaseColorFromPalette,
  resolvePalette,
  SEQUENTIAL_MAPS,
  sequentialColor,
  type SequentialMap,
  THEME_PRESETS,
  type ThemeMode,
  type UiCharts,
  type UiSettings,
  type UiViews,
  type ViewKey,
} from "./colors";
import { fmtBytes, fmtNum, loadSetting, saveSetting, show } from "./format";
import { KeyValues, ProjectMarker, Section } from "./ui";

// --- built-in defaults (used before GET /api/settings resolves or if offline) -

export const DEFAULT_UI_SETTINGS: UiSettings = {
  theme: "system",
  accent: "",
  density: "comfortable",
  custom_theme: { ...DEFAULT_CUSTOM_THEME },
  colors: {
    series: "okabe-ito",
    sequential: "viridis",
    diverging: "blue-orange",
  },
  views: {
    metrics: true,
    system: true,
    step_time: true,
    analysis: true,
    logs: true,
    config: true,
    provenance: true,
    lineage: true,
    files: true,
    events: true,
    queue: true,
    models: true,
    hardware: true,
    environments: true,
  },
  charts: {
    max_points: 2000,
    live: true,
    smoothing: 0,
    height: 210,
  },
};

const DEFAULT_CAPTURE: CaptureSettings = {
  telemetry: true,
  telemetry_interval: 2,
  step_timing: true,
  timing_every: 50,
  stdout: true,
  git_patch: true,
  packages: true,
  env_vars: true,
  host_details: true,
};

const DEFAULT_CHECKPOINTS: CheckpointSettings = {
  keep_last: 3,
  best_metric: "",
  mode: "min",
};

const DEFAULT_GC: GcSettings = {
  older_than_days: 14,
  keep_last: 1,
  keep_best: true,
  trash_days: 30,
};

const DEFAULT_SETTINGS_RESPONSE: SettingsResponse = {
  ui: DEFAULT_UI_SETTINGS,
  ui_defaults: DEFAULT_UI_SETTINGS,
  overrides: { global: {}, project: {} },
  project_ui: {},
  palettes: { "okabe-ito": [...DEFAULT_OKABE_ITO] },
  capture: DEFAULT_CAPTURE,
  checkpoints: DEFAULT_CHECKPOINTS,
  gc: DEFAULT_GC,
  layers: [],
  warnings: [],
  store_free_bytes: null,
};

export function mergeUiSettings(base: UiSettings, partial?: PartialUiSettings | null): UiSettings {
  if (!partial) return base;
  return {
    theme: partial.theme ?? base.theme,
    accent: partial.accent ?? base.accent,
    density: partial.density ?? base.density,
    custom_theme: { ...base.custom_theme, ...(partial.custom_theme ?? {}) },
    colors: { ...base.colors, ...(partial.colors ?? {}) },
    views: { ...base.views, ...(partial.views ?? {}) },
    charts: { ...base.charts, ...(partial.charts ?? {}) },
  };
}

function mergePartialUi(a?: PartialUiSettings | null, b?: PartialUiSettings | null): PartialUiSettings {
  const out: PartialUiSettings = { ...(a ?? {}) };
  if (!b) return out;
  if (b.theme !== undefined) out.theme = b.theme;
  if (b.accent !== undefined) out.accent = b.accent;
  if (b.density !== undefined) out.density = b.density;
  if (a?.custom_theme || b.custom_theme) {
    out.custom_theme = { ...(a?.custom_theme ?? {}), ...(b.custom_theme ?? {}) };
  }
  if (a?.colors || b.colors) {
    out.colors = { ...(a?.colors ?? {}), ...(b.colors ?? {}) };
  }
  if (a?.views || b.views) {
    out.views = { ...(a?.views ?? {}), ...(b.views ?? {}) };
  }
  if (a?.charts || b.charts) {
    out.charts = { ...(a?.charts ?? {}), ...(b.charts ?? {}) };
  }
  return out;
}

/**
 * Copy leaf values from `effectiveUi` into `base` wherever `overridden` does not define that leaf.
 * This recovers the `defaults + config.toml` layer from `effectiveUi` even when `ui_defaults` has only schema defaults.
 */
function overlayUnoverriddenFromUi(
  base: UiSettings,
  effectiveUi: UiSettings,
  overridden?: PartialUiSettings | null,
): UiSettings {
  const ov = overridden ?? {};
  const custom_theme: CustomTheme = { ...base.custom_theme };
  for (const k of ["background", "panel", "text", "muted", "border", "accent"] as const) {
    if (ov.custom_theme?.[k] === undefined) {
      custom_theme[k] = effectiveUi.custom_theme[k];
    }
  }
  const colors = { ...base.colors };
  if (ov.colors?.series === undefined) colors.series = effectiveUi.colors.series;
  if (ov.colors?.sequential === undefined) colors.sequential = effectiveUi.colors.sequential;
  if (ov.colors?.diverging === undefined) colors.diverging = effectiveUi.colors.diverging;

  const views: UiViews = { ...base.views };
  for (const k of Object.keys(views) as ViewKey[]) {
    if (ov.views?.[k] === undefined && effectiveUi.views?.[k] !== undefined) {
      views[k] = effectiveUi.views[k];
    }
  }
  const charts: UiCharts = { ...base.charts };
  if (ov.charts?.max_points === undefined) charts.max_points = effectiveUi.charts.max_points;
  if (ov.charts?.live === undefined) charts.live = effectiveUi.charts.live;
  if (ov.charts?.smoothing === undefined) charts.smoothing = effectiveUi.charts.smoothing;
  if (ov.charts?.height === undefined) charts.height = effectiveUi.charts.height;

  return {
    theme: ov.theme === undefined ? effectiveUi.theme : base.theme,
    accent: ov.accent === undefined ? effectiveUi.accent : base.accent,
    density: ov.density === undefined ? effectiveUi.density : base.density,
    custom_theme,
    colors,
    views,
    charts,
  };
}

export interface SettingsContextValue {
  ui: UiSettings;
  ui_defaults: UiSettings;
  configBaseUi: UiSettings;
  overrides: {
    global: PartialUiSettings;
    project: PartialUiSettings;
  };
  project_ui: PartialUiSettings;
  palettes: Record<string, string[]>;
  capture: CaptureSettings;
  checkpoints: CheckpointSettings;
  gc: GcSettings;
  layers: ConfigLayer[];
  warnings: string[];
  store_free_bytes: number | null;
  scope: string | null;
  scopeLoaded: boolean;
  setScope: (project: string | null) => void;
  save: (scope: string | null, values: PartialUiSettings) => Promise<SettingsResponse>;
  reset: (scope: string | null) => Promise<SettingsResponse>;
  reload: () => Promise<void>;
  palette: string[];
  seriesColor: (index: number) => string;
  phaseColor: (name: string, index?: number) => string;
  sequential: (t: number) => string;
  diverging: (t: number) => string;
  views: UiViews;
  charts: UiCharts;
  resolvedTheme: "light" | "dark";
  themeKey: string;
  projectAccent: string | null;
  projectAccents: Record<string, string>;
  offlineError: string | null;
  cycleTheme: () => void;
}

const SettingsContext = createContext<SettingsContextValue | null>(null);

function normalizeScope(project: string | null | undefined): string | null {
  if (!project) return null;
  const trimmed = project.trim();
  return trimmed.length > 0 ? trimmed : null;
}

export function SettingsProvider({ children }: { children: ReactNode }) {
  const [scope, setScopeState] = useState<string | null>(() => {
    const saved = loadSetting<string>("project", "");
    return normalizeScope(saved);
  });
  const [routeScopeKnown, setRouteScopeKnown] = useState<boolean>(
    () => !window.location.hash.replace(/^#/, "").startsWith("/runs/"),
  );
  const [loadedScope, setLoadedScope] = useState<string | null | undefined>(undefined);
  const [response, setResponse] = useState<SettingsResponse>(() => {
    const cachedTheme = loadSetting<ThemeMode | null>("theme", null);
    if (cachedTheme && ["system", "light", "dark", "custom"].includes(cachedTheme)) {
      return {
        ...DEFAULT_SETTINGS_RESPONSE,
        ui: { ...DEFAULT_UI_SETTINGS, theme: cachedTheme },
      };
    }
    return DEFAULT_SETTINGS_RESPONSE;
  });
  const [configBaseUi, setConfigBaseUi] = useState<UiSettings>(DEFAULT_UI_SETTINGS);
  const [offlineError, setOfflineError] = useState<string | null>(null);
  const [settled, setSettled] = useState(false);
  const [projectAccents, setProjectAccents] = useState<Record<string, string>>({});
  const [systemDark, setSystemDark] = useState<boolean>(
    () => window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false,
  );

  const scopeRef = useRef<string | null>(scope);
  scopeRef.current = scope;
  const loadedScopeRef = useRef<string | null | undefined>(loadedScope);
  loadedScopeRef.current = loadedScope;
  const retryTimerRef = useRef<number | null>(null);
  const fetchedGlobalBaseRef = useRef(false);

  useEffect(() => {
    const media = window.matchMedia?.("(prefers-color-scheme: dark)");
    if (!media) return;
    const listener = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    media.addEventListener("change", listener);
    return () => media.removeEventListener("change", listener);
  }, []);

  useEffect(() => {
    const onHash = () => {
      if (!window.location.hash.replace(/^#/, "").startsWith("/runs/")) {
        setRouteScopeKnown(true);
      }
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    return () => {
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
      }
    };
  }, []);

  const applyResponse = useCallback((data: SettingsResponse, activeProject: string | null) => {
    if (retryTimerRef.current !== null) {
      window.clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
    loadedScopeRef.current = activeProject;
    setLoadedScope(activeProject);
    setResponse(data);
    setOfflineError(null);
    setSettled(true);
    saveSetting("theme", data.ui.theme);

    const higherLayers =
      activeProject === null
        ? data.overrides.global
        : mergePartialUi(mergePartialUi(data.overrides.global, data.project_ui), data.overrides.project);
    setConfigBaseUi((prev) =>
      overlayUnoverriddenFromUi(
        mergeUiSettings(data.ui_defaults ?? DEFAULT_UI_SETTINGS, prev === DEFAULT_UI_SETTINGS ? undefined : prev),
        data.ui,
        higherLayers,
      ),
    );
    if (activeProject === null) {
      fetchedGlobalBaseRef.current = true;
    } else if (
      !fetchedGlobalBaseRef.current &&
      (Object.keys(data.project_ui ?? {}).length > 0 || Object.keys(data.overrides.project ?? {}).length > 0)
    ) {
      fetchedGlobalBaseRef.current = true;
      void api
        .settings(null)
        .then((globalData) => {
          setConfigBaseUi((prev) =>
            overlayUnoverriddenFromUi(globalData.ui_defaults ?? prev, globalData.ui, globalData.overrides.global),
          );
        })
        .catch(() => {
          fetchedGlobalBaseRef.current = false;
        });
    }

    if (activeProject) {
      const candidate = data.overrides.project?.accent ?? data.project_ui?.accent ?? data.ui?.accent ?? "";
      if (isHexColor(candidate)) {
        const lower = candidate.toLowerCase();
        setProjectAccents((prev) => (prev[activeProject] === lower ? prev : { ...prev, [activeProject]: lower }));
      } else {
        setProjectAccents((prev) => {
          if (!(activeProject in prev)) return prev;
          const next = { ...prev };
          delete next[activeProject];
          return next;
        });
      }
    }
  }, []);

  const fetchForScope = useCallback(
    async (targetScope: string | null) => {
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
      try {
        const data = await api.settings(targetScope);
        if (scopeRef.current === targetScope) {
          applyResponse(data, targetScope);
        }
      } catch (reason: unknown) {
        if (scopeRef.current === targetScope) {
          loadedScopeRef.current = undefined;
          setLoadedScope(undefined);
          setOfflineError(reason instanceof Error ? reason.message : String(reason));
          retryTimerRef.current = window.setTimeout(() => {
            if (scopeRef.current === targetScope) {
              void fetchForScope(targetScope);
            }
          }, 250);
        }
      }
    },
    [applyResponse],
  );

  useEffect(() => {
    if (!routeScopeKnown) return;
    void fetchForScope(scope);
  }, [scope, routeScopeKnown, fetchForScope]);

  const setScope = useCallback((project: string | null) => {
    const next = normalizeScope(project);
    setRouteScopeKnown(true);
    if (scopeRef.current !== next) {
      scopeRef.current = next;
      loadedScopeRef.current = undefined;
      setLoadedScope(undefined);
    }
    setScopeState((prev) => (prev === next ? prev : next));
  }, []);

  const save = useCallback(
    async (targetScope: string | null, values: PartialUiSettings): Promise<SettingsResponse> => {
      const normalized = normalizeScope(targetScope);
      if (
        loadedScopeRef.current === undefined ||
        loadedScopeRef.current !== scopeRef.current ||
        (normalized !== null && loadedScopeRef.current !== normalized)
      ) {
        throw new Error("Settings for this scope have not finished loading.");
      }

      const body =
        normalized === null
          ? { scope: "global" as const, values }
          : { scope: "project" as const, project: normalized, values };
      const updated = await api.saveUiSettings(body);
      if (scopeRef.current === normalized) {
        applyResponse(updated, normalized);
      } else {
        setResponse((prev) => ({
          ...prev,
          overrides: {
            ...prev.overrides,
            global: normalized === null ? updated.overrides.global : prev.overrides.global,
          },
          ui:
            normalized === null && prev.overrides.project.theme === undefined && prev.project_ui.theme === undefined
              ? { ...prev.ui, theme: updated.ui.theme }
              : prev.ui,
        }));
        await fetchForScope(scopeRef.current);
      }
      return updated;
    },
    [applyResponse, fetchForScope],
  );

  const reset = useCallback(
    async (targetScope: string | null): Promise<SettingsResponse> => {
      const normalized = normalizeScope(targetScope);
      if (
        loadedScopeRef.current === undefined ||
        loadedScopeRef.current !== scopeRef.current ||
        (normalized !== null && loadedScopeRef.current !== normalized)
      ) {
        throw new Error("Settings for this scope have not finished loading.");
      }

      const body =
        normalized === null
          ? { scope: "global" as const, values: null }
          : { scope: "project" as const, project: normalized, values: null };
      const updated = await api.saveUiSettings(body);
      if (scopeRef.current === normalized) {
        applyResponse(updated, normalized);
      } else {
        await fetchForScope(scopeRef.current);
      }
      return updated;
    },
    [applyResponse, fetchForScope],
  );

  const reload = useCallback(async () => {
    await fetchForScope(scopeRef.current);
  }, [fetchForScope]);

  const scopeLoaded = loadedScope !== undefined && loadedScope === scope && offlineError === null;

  const { resolvedTheme, projectAccent } = useMemo(
    () => applyThemeToDocument(response.ui, scope, systemDark),
    [response.ui, scope, systemDark],
  );

  // The event stream stays closed until the saved settings for the current scope
  // have been read. While another scope's settings are loading, leave the stream as it is.
  useEffect(() => {
    if (!settled || !scopeLoaded) return;
    setStreamEnabled(response.ui.charts.live);
  }, [settled, scopeLoaded, response.ui.charts.live]);

  const palette = useMemo(
    () => resolvePalette(response.ui.colors.series, response.palettes),
    [response.ui.colors.series, response.palettes],
  );

  const seriesColor = useCallback(
    (index: number): string => palette[((index % palette.length) + palette.length) % palette.length] ?? "#0072b2",
    [palette],
  );

  const phaseColor = useCallback(
    (name: string, index = 0): string => phaseColorFromPalette(name, index, seriesColor),
    [seriesColor],
  );

  const sequential = useCallback(
    (t: number): string => sequentialColor(response.ui.colors.sequential, t),
    [response.ui.colors.sequential],
  );

  const diverging = useCallback(
    (t: number): string => divergingColor(response.ui.colors.diverging, t),
    [response.ui.colors.diverging],
  );

  const cycleTheme = useCallback(() => {
    if (loadedScopeRef.current === undefined || loadedScopeRef.current !== scopeRef.current) {
      return;
    }
    const hasCustom =
      response.ui.theme === "custom" ||
      Object.keys(response.overrides.global.custom_theme ?? {}).length > 0 ||
      Object.keys(response.overrides.project.custom_theme ?? {}).length > 0;
    const order: ThemeMode[] = hasCustom ? ["system", "light", "dark", "custom"] : ["system", "light", "dark"];
    const idx = order.indexOf(response.ui.theme);
    const nextTheme = order[(idx + 1) % order.length] ?? "system";
    const projectOverridesTheme = scope !== null && response.overrides.project.theme !== undefined;
    const targetScope = projectOverridesTheme ? scope : null;
    const baseOverrides = projectOverridesTheme ? response.overrides.project : response.overrides.global;
    void save(targetScope, { ...baseOverrides, theme: nextTheme }).catch(() => undefined);
  }, [response.ui.theme, response.overrides, scope, save]);

  const themeKey = useMemo(
    () =>
      JSON.stringify([
        response.ui.theme,
        resolvedTheme,
        response.ui.density,
        projectAccent,
        response.ui.theme === "custom" ? response.ui.custom_theme : null,
        palette,
        response.ui.colors.sequential,
        response.ui.colors.diverging,
      ]),
    [
      response.ui.theme,
      resolvedTheme,
      response.ui.density,
      projectAccent,
      response.ui.custom_theme,
      palette,
      response.ui.colors.sequential,
      response.ui.colors.diverging,
    ],
  );

  const value = useMemo<SettingsContextValue>(
    () => ({
      ui: response.ui,
      ui_defaults: response.ui_defaults,
      configBaseUi,
      overrides: response.overrides,
      project_ui: response.project_ui,
      palettes: response.palettes,
      capture: response.capture,
      checkpoints: response.checkpoints,
      gc: response.gc,
      layers: response.layers,
      warnings: response.warnings,
      store_free_bytes: response.store_free_bytes,
      scope,
      scopeLoaded,
      setScope,
      save,
      reset,
      reload,
      palette,
      seriesColor,
      phaseColor,
      sequential,
      diverging,
      views: { ...DEFAULT_UI_SETTINGS.views, ...(response.ui?.views ?? {}) },
      charts: response.ui.charts,
      resolvedTheme,
      themeKey,
      projectAccent,
      projectAccents,
      offlineError,
      cycleTheme,
    }),
    [
      response,
      configBaseUi,
      scope,
      scopeLoaded,
      setScope,
      save,
      reset,
      reload,
      palette,
      seriesColor,
      phaseColor,
      sequential,
      diverging,
      resolvedTheme,
      themeKey,
      projectAccent,
      projectAccents,
      offlineError,
      cycleTheme,
    ],
  );

  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings(): SettingsContextValue {
  const ctx = useContext(SettingsContext);
  if (!ctx) {
    throw new Error("useSettings must be used inside SettingsProvider");
  }
  return ctx;
}

// =============================================================================
// Settings Page (#/settings)
// =============================================================================

const RUN_TAB_VIEWS: { key: ViewKey; label: string }[] = [
  { key: "metrics", label: "Metrics" },
  { key: "system", label: "System telemetry" },
  { key: "step_time", label: "Step time" },
  { key: "analysis", label: "Analysis" },
  { key: "logs", label: "Logs" },
  { key: "config", label: "Config" },
  { key: "provenance", label: "Provenance" },
  { key: "lineage", label: "Lineage" },
  { key: "files", label: "Files & artifacts" },
  { key: "events", label: "Events" },
];

const PAGE_VIEWS: { key: ViewKey; label: string }[] = [
  { key: "queue", label: "Queue page" },
  { key: "models", label: "Models page" },
  { key: "hardware", label: "Hardware page" },
  { key: "environments", label: "Environments" },
];

const CUSTOM_THEME_FIELDS: { key: keyof CustomTheme; label: string }[] = [
  { key: "background", label: "Background" },
  { key: "panel", label: "Panel" },
  { key: "text", label: "Text" },
  { key: "muted", label: "Muted text" },
  { key: "border", label: "Border" },
  { key: "accent", label: "Accent" },
];

// Fallback swatches when offline and only okabe-ito is in `palettes`.
const FALLBACK_PALETTE_SWATCHES: Record<PaletteName, readonly string[]> = {
  "okabe-ito": DEFAULT_OKABE_ITO,
  tableau: ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948"],
  "tol-bright": ["#4477aa", "#ee6677", "#228833", "#ccbb44", "#66ccee", "#aa3377"],
  "tol-muted": ["#cc6677", "#332288", "#ddcc77", "#117733", "#88ccee", "#882255"],
  mono: ["#3d86bd", "#1f4f75", "#8dbde3", "#2a6592", "#62a3d6", "#b3d3ee"],
};

function cleanPartial(partial: PartialUiSettings): PartialUiSettings {
  const out: PartialUiSettings = {};
  if (partial.theme !== undefined) out.theme = partial.theme;
  if (partial.accent !== undefined) out.accent = partial.accent;
  if (partial.density !== undefined) out.density = partial.density;
  if (partial.custom_theme && Object.keys(partial.custom_theme).length > 0) {
    out.custom_theme = { ...partial.custom_theme };
  }
  if (partial.colors && Object.keys(partial.colors).length > 0) {
    out.colors = { ...partial.colors };
  }
  if (partial.views && Object.keys(partial.views).length > 0) {
    out.views = { ...partial.views };
  }
  if (partial.charts && Object.keys(partial.charts).length > 0) {
    out.charts = { ...partial.charts };
  }
  return out;
}

function ScopeState({
  inProjectScope,
  overridden,
  onReset,
}: {
  inProjectScope: boolean;
  overridden: boolean;
  onReset: () => void;
}) {
  if (!inProjectScope) return null;
  return (
    <span className="scope-indicator">
      <span className={`chip ${overridden ? "warn" : "off"}`}>{overridden ? "overridden" : "inherited"}</span>
      {overridden && (
        <button type="button" className="link-button small" onClick={onReset} title="Reset this setting to its inherited value">
          Reset to inherited
        </button>
      )}
    </span>
  );
}

function ContrastBadge({ label, ratio, strict }: { label: string; ratio: number; strict: boolean }) {
  const status = strict ? (ratio < 3 ? "err" : ratio < 4.5 ? "warn" : "ok") : ratio < 3 ? "warn" : "ok";
  const chipClass = status === "err" ? "error-chip" : status === "warn" ? "warn" : "ok";
  return (
    <div className="contrast-item">
      <span className="muted small">{label}</span>{" "}
      <span className={`chip ${chipClass} num`}>{ratio.toFixed(2)}:1</span>
    </div>
  );
}

export function Settings() {
  const {
    ui,
    configBaseUi,
    overrides,
    project_ui,
    palettes,
    capture,
    checkpoints,
    gc,
    layers,
    warnings,
    store_free_bytes,
    scope,
    scopeLoaded,
    setScope,
    save,
    reset,
  } = useSettings();

  const projects = useFetch(() => api.projects(), []);
  const inProjectScope = scope !== null;

  // Inherited values below the active scope's overrides (includes config.toml [ui] layer).
  const inheritedUi = useMemo(() => {
    const allOverridden = mergePartialUi(overrides.global, mergePartialUi(project_ui, overrides.project));
    const globalBase = overlayUnoverriddenFromUi(configBaseUi, ui, allOverridden);
    if (!inProjectScope) {
      return overlayUnoverriddenFromUi(globalBase, ui, overrides.global);
    }
    const withGlobal = mergeUiSettings(globalBase, overrides.global);
    const withProjectFile = mergeUiSettings(withGlobal, project_ui);
    return overlayUnoverriddenFromUi(withProjectFile, ui, overrides.project);
  }, [configBaseUi, ui, overrides.global, project_ui, overrides.project, inProjectScope]);

  const activeScopeOverrides = useMemo(
    () => (inProjectScope ? overrides.project : overrides.global),
    [inProjectScope, overrides.project, overrides.global],
  );

  // Draft overrides for the active scope, synced on initial load of each scope.
  const [draft, setDraft] = useState<PartialUiSettings>(() => (scopeLoaded ? activeScopeOverrides : {}));
  const syncedScopeRef = useRef<string | null | undefined>(scopeLoaded ? scope : undefined);
  const prevServerThemeRef = useRef<ThemeMode | undefined>(activeScopeOverrides.theme);

  // Per-section status messages and errors.
  const [statusMsg, setStatusMsg] = useState<Record<string, string | null>>({});
  const [errorMsg, setErrorMsg] = useState<Record<string, string | null>>({});
  const [savingSection, setSavingSection] = useState<string | null>(null);

  useEffect(() => {
    if (!scopeLoaded) {
      syncedScopeRef.current = undefined;
      return;
    }
    if (syncedScopeRef.current !== scope) {
      syncedScopeRef.current = scope;
      prevServerThemeRef.current = activeScopeOverrides.theme;
      setDraft(activeScopeOverrides);
      setStatusMsg({});
      setErrorMsg({});
    }
  }, [scope, scopeLoaded, activeScopeOverrides]);

  // If the top-bar theme toggle changes activeScopeOverrides.theme externally, sync theme alone if clean.
  useEffect(() => {
    if (!scopeLoaded || syncedScopeRef.current !== scope) return;
    if (activeScopeOverrides.theme !== prevServerThemeRef.current) {
      const prevTheme = prevServerThemeRef.current;
      prevServerThemeRef.current = activeScopeOverrides.theme;
      setDraft((prev) => {
        if (prev.theme !== prevTheme) return prev;
        const next = { ...prev };
        if (activeScopeOverrides.theme === undefined) delete next.theme;
        else next.theme = activeScopeOverrides.theme;
        return next;
      });
    }
  }, [activeScopeOverrides.theme, scope, scopeLoaded]);

  // Effective settings computed from inheritedUi + current draft overrides.
  const effectiveDraft = useMemo(
    () => mergeUiSettings(inheritedUi, draft),
    [inheritedUi, draft],
  );

  // Custom series colours editor state.
  const [customSeriesMode, setCustomSeriesMode] = useState<boolean>(() => Array.isArray(ui.colors.series));
  const [customSeriesList, setCustomSeriesList] = useState<string[]>(() =>
    Array.isArray(ui.colors.series) ? [...ui.colors.series] : [...DEFAULT_OKABE_ITO.slice(0, 6)],
  );

  useEffect(() => {
    const seriesVal = effectiveDraft.colors.series;
    if (Array.isArray(seriesVal)) {
      setCustomSeriesMode(true);
      setCustomSeriesList([...seriesVal]);
    } else {
      setCustomSeriesMode(false);
    }
  }, [effectiveDraft.colors.series, scope]);

  const clearFeedback = (section: string) => {
    setStatusMsg((prev) => ({ ...prev, [section]: null }));
    setErrorMsg((prev) => ({ ...prev, [section]: null }));
  };

  // --- helpers to update or reset individual keys in draft -------------------

  const setTopKey = <K extends "theme" | "accent" | "density">(key: K, value: PartialUiSettings[K] | undefined) => {
    clearFeedback("appearance");
    setDraft((prev) => {
      const next = { ...prev };
      if (value === undefined) delete next[key];
      else next[key] = value;
      return next;
    });
  };

  const setCustomThemeKey = (key: keyof CustomTheme, value: string | undefined) => {
    clearFeedback("appearance");
    setDraft((prev) => {
      const nextCustom = { ...(prev.custom_theme ?? {}) };
      if (value === undefined) delete nextCustom[key];
      else nextCustom[key] = value;
      const next: PartialUiSettings = { ...prev, custom_theme: nextCustom };
      if (Object.keys(nextCustom).length === 0) delete next.custom_theme;
      return next;
    });
  };

  const applyThemePreset = (preset: CustomTheme) => {
    clearFeedback("appearance");
    setDraft((prev) => ({
      ...prev,
      theme: "custom",
      custom_theme: { ...preset },
    }));
  };

  const setColorKey = <K extends keyof NonNullable<PartialUiSettings["colors"]>>(
    key: K,
    value: NonNullable<PartialUiSettings["colors"]>[K] | undefined,
  ) => {
    clearFeedback("plots");
    setDraft((prev) => {
      const nextColors = { ...(prev.colors ?? {}) };
      if (value === undefined) delete nextColors[key];
      else nextColors[key] = value;
      const next: PartialUiSettings = { ...prev, colors: nextColors };
      if (Object.keys(nextColors).length === 0) delete next.colors;
      return next;
    });
  };

  const setChartKey = <K extends keyof UiCharts>(key: K, value: UiCharts[K] | undefined) => {
    clearFeedback("plots");
    setDraft((prev) => {
      const nextCharts = { ...(prev.charts ?? {}) };
      if (value === undefined) delete nextCharts[key];
      else nextCharts[key] = value;
      const next: PartialUiSettings = { ...prev, charts: nextCharts };
      if (Object.keys(nextCharts).length === 0) delete next.charts;
      return next;
    });
  };

  const setViewKey = (key: ViewKey, value: boolean | undefined) => {
    clearFeedback("views");
    setDraft((prev) => {
      const nextViews = { ...(prev.views ?? {}) };
      if (value === undefined) delete nextViews[key];
      else nextViews[key] = value;
      const next: PartialUiSettings = { ...prev, views: nextViews };
      if (Object.keys(nextViews).length === 0) delete next.views;
      return next;
    });
  };

  // --- WCAG contrast calculation for custom theme ----------------------------

  const customTheme = effectiveDraft.custom_theme;
  const bgHex = isHexColor(customTheme.background) ? customTheme.background : DEFAULT_CUSTOM_THEME.background;
  const panelHex = isHexColor(customTheme.panel) ? customTheme.panel : DEFAULT_CUSTOM_THEME.panel;
  const textHex = isHexColor(customTheme.text) ? customTheme.text : DEFAULT_CUSTOM_THEME.text;
  const mutedHex = isHexColor(customTheme.muted) ? customTheme.muted : DEFAULT_CUSTOM_THEME.muted;

  const textBgContrast = contrastRatio(textHex, bgHex);
  const textPanelContrast = contrastRatio(textHex, panelHex);
  const mutedBgContrast = contrastRatio(mutedHex, bgHex);
  const mutedPanelContrast = contrastRatio(mutedHex, panelHex);

  const contrastBlocked = textBgContrast < 3 || textPanelContrast < 3;
  const contrastWarning = !contrastBlocked && (textBgContrast < 4.5 || textPanelContrast < 4.5);

  // --- Per-section Save and Reset handlers -----------------------------------

  const saveSection = async (
    section: "appearance" | "plots" | "views",
    nextOverrides: PartialUiSettings,
    presetChartKeysOnly = false,
  ) => {
    if (!scopeLoaded) return;
    clearFeedback(section);
    setSavingSection(section);
    try {
      const cleaned = cleanPartial(nextOverrides);
      const updated = Object.keys(cleaned).length === 0 ? await reset(scope) : await save(scope, cleaned);
      const serverOverrides = inProjectScope ? updated.overrides.project : updated.overrides.global;
      prevServerThemeRef.current = serverOverrides.theme;
      setDraft((prev) => {
        const next: PartialUiSettings = { ...prev };
        if (section === "appearance") {
          if (serverOverrides.theme !== undefined) next.theme = serverOverrides.theme;
          else delete next.theme;
          if (serverOverrides.accent !== undefined) next.accent = serverOverrides.accent;
          else delete next.accent;
          if (serverOverrides.density !== undefined) next.density = serverOverrides.density;
          else delete next.density;
          if (serverOverrides.custom_theme !== undefined) next.custom_theme = serverOverrides.custom_theme;
          else delete next.custom_theme;
        } else if (section === "plots") {
          if (serverOverrides.colors !== undefined) next.colors = serverOverrides.colors;
          else delete next.colors;
          if (serverOverrides.charts !== undefined) next.charts = serverOverrides.charts;
          else delete next.charts;
        } else if (section === "views") {
          if (serverOverrides.views !== undefined) next.views = serverOverrides.views;
          else delete next.views;
          if (presetChartKeysOnly) {
            const nextCharts: Partial<UiCharts> = { ...(prev.charts ?? {}) };
            if (serverOverrides.charts?.live !== undefined) nextCharts.live = serverOverrides.charts.live;
            else delete nextCharts.live;
            if (serverOverrides.charts?.max_points !== undefined) {
              nextCharts.max_points = serverOverrides.charts.max_points;
            } else {
              delete nextCharts.max_points;
            }
            if (Object.keys(nextCharts).length > 0) next.charts = nextCharts;
            else delete next.charts;
          }
        }
        return next;
      });
      setStatusMsg((prev) => ({ ...prev, [section]: "Saved." }));
    } catch (reason: unknown) {
      setErrorMsg((prev) => ({
        ...prev,
        [section]: reason instanceof Error ? reason.message : String(reason),
      }));
    } finally {
      setSavingSection(null);
    }
  };

  const handleSaveAppearance = () => {
    const checkContrast = effectiveDraft.theme === "custom" || draft.custom_theme !== undefined;
    if (checkContrast && contrastBlocked) {
      setErrorMsg((prev) => ({
        ...prev,
        appearance: "Cannot save: text contrast against background and panel must be at least 3:1.",
      }));
      return;
    }
    if (draft.accent !== undefined && draft.accent !== "" && !isHexColor(draft.accent)) {
      setErrorMsg((prev) => ({
        ...prev,
        appearance: "Project accent must be a 6-digit hex colour such as #0b62a8, or empty.",
      }));
      return;
    }
    if (draft.custom_theme) {
      for (const { key, label } of CUSTOM_THEME_FIELDS) {
        const val = draft.custom_theme[key];
        if (val !== undefined && !isHexColor(val)) {
          setErrorMsg((prev) => ({
            ...prev,
            appearance: `${label} colour must be a 6-digit hex colour such as #101418.`,
          }));
          return;
        }
      }
    }
    const merged: PartialUiSettings = {
      ...activeScopeOverrides,
      theme: draft.theme,
      accent: draft.accent,
      density: draft.density,
      custom_theme: draft.custom_theme,
    };
    if (draft.theme === undefined) delete merged.theme;
    if (draft.accent === undefined) delete merged.accent;
    if (draft.density === undefined) delete merged.density;
    if (draft.custom_theme === undefined) delete merged.custom_theme;
    void saveSection("appearance", merged);
  };

  const handleResetAppearance = () => {
    if (!scopeLoaded) return;
    const next: PartialUiSettings = { ...activeScopeOverrides };
    delete next.theme;
    delete next.accent;
    delete next.density;
    delete next.custom_theme;
    setDraft((prev) => {
      const d = { ...prev };
      delete d.theme;
      delete d.accent;
      delete d.density;
      delete d.custom_theme;
      return d;
    });
    void saveSection("appearance", next);
  };

  const handleSavePlots = () => {
    const nextColors = { ...(draft.colors ?? {}) };
    if (draft.colors?.series !== undefined && customSeriesMode) {
      if (customSeriesList.length < 2 || customSeriesList.length > 12 || customSeriesList.some((c) => !isHexColor(c))) {
        setErrorMsg((prev) => ({
          ...prev,
          plots: "Custom series palette needs 2 to 12 valid 6-digit hex colours (#rrggbb).",
        }));
        return;
      }
      nextColors.series = customSeriesList.map((c) => c.toLowerCase());
    }

    const merged: PartialUiSettings = {
      ...activeScopeOverrides,
      colors: Object.keys(nextColors).length > 0 ? nextColors : undefined,
      charts: draft.charts,
    };
    if (!merged.colors) delete merged.colors;
    if (!merged.charts) delete merged.charts;
    void saveSection("plots", merged);
  };

  const handleResetPlots = () => {
    if (!scopeLoaded) return;
    const next: PartialUiSettings = { ...activeScopeOverrides };
    delete next.colors;
    delete next.charts;
    setDraft((prev) => {
      const d = { ...prev };
      delete d.colors;
      delete d.charts;
      return d;
    });
    void saveSection("plots", next);
  };

  const handleSaveViews = () => {
    const merged: PartialUiSettings = {
      ...activeScopeOverrides,
      views: draft.views,
    };
    if (!merged.views) delete merged.views;
    void saveSection("views", merged);
  };

  const handleResetViews = () => {
    if (!scopeLoaded) return;
    const next: PartialUiSettings = { ...activeScopeOverrides };
    delete next.views;
    setDraft((prev) => {
      const d = { ...prev };
      delete d.views;
      return d;
    });
    void saveSection("views", next);
  };

  // --- Presets for Views & Lightweight mode ----------------------------------

  const applyViewPreset = (kind: "lightweight" | "all") => {
    if (!scopeLoaded) return;
    clearFeedback("views");
    clearFeedback("plots");
    const nextViews: UiViews =
      kind === "lightweight"
        ? {
            metrics: true,
            system: false,
            step_time: false,
            analysis: false,
            logs: true,
            config: true,
            provenance: true,
            lineage: false,
            files: true,
            events: false,
            queue: true,
            models: true,
            hardware: false,
            environments: true,
          }
        : {
            metrics: true,
            system: true,
            step_time: true,
            analysis: true,
            logs: true,
            config: true,
            provenance: true,
            lineage: true,
            files: true,
            events: true,
            queue: true,
            models: true,
            hardware: true,
            environments: true,
          };
    const presetCharts: Pick<UiCharts, "live" | "max_points"> =
      kind === "lightweight" ? { live: false, max_points: 500 } : { live: true, max_points: 2000 };

    setDraft((prev) => ({
      ...prev,
      views: nextViews,
      charts: { ...(prev.charts ?? {}), ...presetCharts },
    }));

    const merged: PartialUiSettings = {
      ...activeScopeOverrides,
      views: nextViews,
      charts: { ...(activeScopeOverrides.charts ?? {}), ...presetCharts },
    };
    void saveSection("views", merged, true);
  };

  const projectNames = useMemo(() => {
    const names = new Set((projects.data ?? []).map((p) => p.project));
    if (scope) names.add(scope);
    return [...names].sort();
  }, [projects.data, scope]);

  const sectionFooter = (
    section: "appearance" | "plots" | "views",
    onSave: () => void,
    onResetSection: () => void,
    disableSave = false,
  ): ReactNode => (
    <div className="settings-actions">
      <button
        type="button"
        className="primary"
        disabled={!scopeLoaded || savingSection !== null || disableSave}
        onClick={onSave}
      >
        <FloppyDisk className="icon" aria-hidden="true" />
        {savingSection === section ? "Saving…" : "Save"}
      </button>
      <button type="button" disabled={!scopeLoaded || savingSection !== null} onClick={onResetSection}>
        <Undo className="icon" aria-hidden="true" />
        Reset
      </button>
      {statusMsg[section] && (
        <span className="settings-confirm ok">
          <CheckCircle className="icon" aria-hidden="true" /> {statusMsg[section]}
        </span>
      )}
      {errorMsg[section] && (
        <span className="settings-confirm err">
          <WarningCircle className="icon" aria-hidden="true" /> {errorMsg[section]}
        </span>
      )}
    </div>
  );

  return (
    <main className="settings-page">
      <div className="run-head">
        <div className="run-title">
          <h1>Settings</h1>
          {scope && (
            <span className="badge">
              <ProjectMarker project={scope} />
              {scope}
            </span>
          )}
        </div>
        <div className="toolbar settings-scope-bar">
          <label>
            Scope{" "}
            <select value={scope ?? ""} onChange={(e) => setScope(e.target.value || null)}>
              <option value="">Global (all projects)</option>
              {projectNames.map((name) => (
                <option key={name} value={name}>
                  Project: {name}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            disabled={!scopeLoaded || savingSection !== null}
            onClick={() => {
              if (!scopeLoaded) return;
              setSavingSection("scope");
              reset(scope)
                .then(() => {
                  prevServerThemeRef.current = undefined;
                  setDraft({});
                  setStatusMsg({ appearance: "Scope reset.", plots: null, views: null });
                  setErrorMsg({});
                })
                .catch((err: unknown) =>
                  setErrorMsg((prev) => ({
                    ...prev,
                    appearance: err instanceof Error ? err.message : String(err),
                  })),
                )
                .finally(() => setSavingSection(null));
            }}
          >
            <Undo className="icon" aria-hidden="true" />
            Reset entire scope
          </button>
        </div>
      </div>

      {inProjectScope && (
        <p className="muted small">
          Editing overrides for project <strong>{scope}</strong>. Controls left untouched inherit from the project's{" "}
          <code>tt.toml</code> or global settings.
        </p>
      )}

      <Region />

      {/* 1. Appearance */}
      <Section title="1. Appearance">
        <div className="settings-grid">
          <div className="setting-row">
            <div className="setting-label">
              <div>Theme mode</div>
              <div className="muted small">Follow system preference, light, dark, or a custom six-colour theme.</div>
            </div>
            <div className="setting-control">
              <select
                value={effectiveDraft.theme}
                aria-label="Theme mode"
                onChange={(e) => setTopKey("theme", e.target.value as ThemeMode)}
              >
                <option value="system">system</option>
                <option value="light">light</option>
                <option value="dark">dark</option>
                <option value="custom">custom</option>
              </select>
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.theme !== undefined}
                onReset={() => setTopKey("theme", undefined)}
              />
            </div>
          </div>

          <div className="setting-row">
            <div className="setting-label">
              <div>Density</div>
              <div className="muted small">Compact reduces table row height and control padding.</div>
            </div>
            <div className="setting-control">
              <select
                value={effectiveDraft.density}
                aria-label="Density"
                onChange={(e) => setTopKey("density", e.target.value as Density)}
              >
                <option value="comfortable">comfortable</option>
                <option value="compact">compact</option>
              </select>
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.density !== undefined}
                onReset={() => setTopKey("density", undefined)}
              />
            </div>
          </div>

          <div className="setting-row">
            <div className="setting-label">
              <div>Project accent</div>
              <div className="muted small">
                Shown beside the project name and used as the page accent when a project scope is active.
              </div>
            </div>
            <div className="setting-control">
              <input
                type="color"
                aria-label="Project accent colour picker"
                value={isHexColor(effectiveDraft.accent) ? effectiveDraft.accent : "#0b62a8"}
                onChange={(e) => setTopKey("accent", e.target.value.toLowerCase())}
              />
              <input
                type="text"
                aria-label="Project accent hex"
                className="mono hex-input"
                placeholder="#0b62a8"
                value={effectiveDraft.accent}
                onChange={(e) => setTopKey("accent", e.target.value)}
              />
              {effectiveDraft.accent && (
                <button type="button" onClick={() => setTopKey("accent", "")}>
                  Clear
                </button>
              )}
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.accent !== undefined}
                onReset={() => setTopKey("accent", undefined)}
              />
            </div>
          </div>
        </div>

        <h3>Custom theme presets & colours</h3>
        <div className="preset-bar">
          <span className="muted small">Presets:</span>
          {Object.entries(THEME_PRESETS).map(([name, preset]) => (
            <button
              key={name}
              type="button"
              className="preset-button"
              onClick={() => applyThemePreset(preset)}
              title={`Fill custom theme with ${name}`}
            >
              <span className="swatch-dot" style={{ background: preset.background }} />
              <span className="swatch-dot" style={{ background: preset.accent }} />
              {name}
            </button>
          ))}
        </div>

        <div className="custom-theme-grid">
          {CUSTOM_THEME_FIELDS.map(({ key, label }) => {
            const val = effectiveDraft.custom_theme[key] ?? DEFAULT_CUSTOM_THEME[key];
            const validHex = isHexColor(val) ? val : DEFAULT_CUSTOM_THEME[key];
            const overridden = draft.custom_theme?.[key] !== undefined;
            return (
              <div key={key} className="custom-color-field">
                <label className="small">
                  <strong>{label}</strong>
                </label>
                <div className="custom-color-inputs">
                  <input
                    type="color"
                    aria-label={`${label} colour picker`}
                    value={validHex}
                    onChange={(e) => setCustomThemeKey(key, e.target.value.toLowerCase())}
                  />
                  <input
                    type="text"
                    aria-label={`${label} hex`}
                    className="mono hex-input"
                    value={val}
                    onChange={(e) => setCustomThemeKey(key, e.target.value)}
                  />
                  <ScopeState
                    inProjectScope={inProjectScope}
                    overridden={overridden}
                    onReset={() => setCustomThemeKey(key, undefined)}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div className="contrast-readout">
          <span className="small">
            <strong>WCAG contrast ratios</strong>
          </span>
          <ContrastBadge label="Text vs background" ratio={textBgContrast} strict />
          <ContrastBadge label="Text vs panel" ratio={textPanelContrast} strict />
          <ContrastBadge label="Muted vs background" ratio={mutedBgContrast} strict={false} />
          <ContrastBadge label="Muted vs panel" ratio={mutedPanelContrast} strict={false} />
        </div>
        {contrastBlocked && (
          <div className="notice error small">
            <WarningCircle className="icon" aria-hidden="true" /> Text contrast against both background and panel must
            be at least 3.0:1. Saving is disabled until fixed.
          </div>
        )}
        {contrastWarning && (
          <div className="notice warn small">
            <WarningTriangle className="icon" aria-hidden="true" /> Text contrast against background or panel is below
            4.5:1 (WCAG AA recommendation).
          </div>
        )}

        {sectionFooter(
          "appearance",
          handleSaveAppearance,
          handleResetAppearance,
          (effectiveDraft.theme === "custom" || draft.custom_theme !== undefined) && contrastBlocked,
        )}
      </Section>

      {/* 2. Plots */}
      <Section title="2. Plots">
        <div className="settings-grid">
          <div className="setting-row">
            <div className="setting-label">
              <div>Series palette</div>
              <div className="muted small">Colours used for chart lines, bars, and scatter classes.</div>
            </div>
            <div className="setting-control">
              <div className="palette-options">
                {PALETTES.map((name) => {
                  const swatches = palettes[name] ?? FALLBACK_PALETTE_SWATCHES[name];
                  const selected = !customSeriesMode && effectiveDraft.colors.series === name;
                  return (
                    <button
                      key={name}
                      type="button"
                      className={`palette-choice${selected ? " active" : ""}`}
                      onClick={() => {
                        setCustomSeriesMode(false);
                        setColorKey("series", name);
                      }}
                    >
                      <span className="palette-name">{name}</span>
                      <span className="swatch-row" aria-hidden="true">
                        {swatches.slice(0, 6).map((hex, idx) => (
                          <i key={idx} style={{ background: isHexColor(hex) ? hex : "#0072b2" }} />
                        ))}
                      </span>
                    </button>
                  );
                })}
                <button
                  type="button"
                  className={`palette-choice${customSeriesMode ? " active" : ""}`}
                  onClick={() => {
                    setCustomSeriesMode(true);
                    setColorKey("series", customSeriesList);
                  }}
                >
                  <span className="palette-name">Custom ({customSeriesList.length})</span>
                </button>
              </div>
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.colors?.series !== undefined}
                onReset={() => {
                  setCustomSeriesMode(Array.isArray(inheritedUi.colors.series));
                  setColorKey("series", undefined);
                }}
              />
            </div>
          </div>

          {customSeriesMode && (
            <div className="custom-palette-editor">
              <span className="muted small">Custom series colours (2 to 12 hex colours):</span>
              <div className="custom-palette-list">
                {customSeriesList.map((hex, index) => (
                  <div key={index} className="custom-palette-item">
                    <input
                      type="color"
                      aria-label={`Series colour ${index + 1} picker`}
                      value={isHexColor(hex) ? hex : "#0072b2"}
                      onChange={(e) => {
                        const next = [...customSeriesList];
                        next[index] = e.target.value.toLowerCase();
                        setCustomSeriesList(next);
                        setColorKey("series", next);
                      }}
                    />
                    <input
                      type="text"
                      aria-label={`Series colour ${index + 1} hex`}
                      className="mono hex-input"
                      value={hex}
                      onChange={(e) => {
                        const next = [...customSeriesList];
                        next[index] = e.target.value;
                        setCustomSeriesList(next);
                        setColorKey("series", next);
                      }}
                    />
                    {customSeriesList.length > 2 && (
                      <button
                        type="button"
                        aria-label={`Remove colour ${index + 1}`}
                        title={`Remove colour ${index + 1}`}
                        onClick={() => {
                          const next = customSeriesList.filter((_, i) => i !== index);
                          setCustomSeriesList(next);
                          setColorKey("series", next);
                        }}
                      >
                        <Xmark className="icon" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                ))}
                {customSeriesList.length < 12 && (
                  <button
                    type="button"
                    onClick={() => {
                      const fallback = DEFAULT_OKABE_ITO[customSeriesList.length % DEFAULT_OKABE_ITO.length];
                      const next = [...customSeriesList, fallback];
                      setCustomSeriesList(next);
                      setColorKey("series", next);
                    }}
                  >
                    <Plus className="icon" aria-hidden="true" />
                    Add colour
                  </button>
                )}
              </div>
            </div>
          )}

          <div className="setting-row">
            <div className="setting-label">
              <div>Sequential colour map</div>
              <div className="muted small">Used for loss surfaces, CKA matrices, and unsigned heat maps.</div>
            </div>
            <div className="setting-control">
              <select
                value={effectiveDraft.colors.sequential}
                aria-label="Sequential colour map"
                onChange={(e) => setColorKey("sequential", e.target.value as SequentialMap)}
              >
                {SEQUENTIAL_MAPS.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
              <span
                className="gradient-preview"
                style={{ background: gradientCss((t) => sequentialColor(effectiveDraft.colors.sequential, t)) }}
                title={`Preview of ${effectiveDraft.colors.sequential}`}
              />
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.colors?.sequential !== undefined}
                onReset={() => setColorKey("sequential", undefined)}
              />
            </div>
          </div>

          <div className="setting-row">
            <div className="setting-label">
              <div>Diverging colour map</div>
              <div className="muted small">Centred on zero; used for token attributions and signed quantities.</div>
            </div>
            <div className="setting-control">
              <select
                value={effectiveDraft.colors.diverging}
                aria-label="Diverging colour map"
                onChange={(e) => setColorKey("diverging", e.target.value as DivergingMap)}
              >
                {DIVERGING_MAPS.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
              <span
                className="gradient-preview"
                style={{ background: gradientCss((t) => divergingColor(effectiveDraft.colors.diverging, t)) }}
                title={`Preview of ${effectiveDraft.colors.diverging}`}
              />
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.colors?.diverging !== undefined}
                onReset={() => setColorKey("diverging", undefined)}
              />
            </div>
          </div>

          <div className="setting-row">
            <div className="setting-label">
              <div>Chart height (px)</div>
              <div className="muted small">Default height of metric and telemetry plots (120 to 600 px).</div>
            </div>
            <div className="setting-control">
              <input
                type="number"
                min={120}
                max={600}
                step={10}
                aria-label="Chart height"
                value={effectiveDraft.charts.height}
                onChange={(e) => setChartKey("height", Number(e.target.value))}
              />
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.charts?.height !== undefined}
                onReset={() => setChartKey("height", undefined)}
              />
            </div>
          </div>

          <div className="setting-row">
            <div className="setting-label">
              <div>Default smoothing</div>
              <div className="muted small">Exponential moving average weight (0 to 0.98).</div>
            </div>
            <div className="setting-control">
              <input
                type="range"
                min={0}
                max={0.98}
                step={0.02}
                aria-label="Default smoothing"
                value={effectiveDraft.charts.smoothing}
                onChange={(e) => setChartKey("smoothing", Number(e.target.value))}
              />
              <span className="num mono">{effectiveDraft.charts.smoothing.toFixed(2)}</span>
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.charts?.smoothing !== undefined}
                onReset={() => setChartKey("smoothing", undefined)}
              />
            </div>
          </div>

          <div className="setting-row">
            <div className="setting-label">
              <div>Max points per series</div>
              <div className="muted small">Points requested per metric or system series (100 to 20,000).</div>
            </div>
            <div className="setting-control">
              <input
                type="number"
                min={100}
                max={20000}
                step={100}
                aria-label="Max points per series"
                value={effectiveDraft.charts.max_points}
                onChange={(e) => setChartKey("max_points", Number(e.target.value))}
              />
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.charts?.max_points !== undefined}
                onReset={() => setChartKey("max_points", undefined)}
              />
            </div>
          </div>

          <div className="setting-row">
            <div className="setting-label">
              <div>Live updates</div>
              <div className="muted small">
                Stream live updates over SSE. Turning this off closes the stream and shows manual Refresh buttons.
              </div>
            </div>
            <div className="setting-control">
              <label>
                <input
                  type="checkbox"
                  checked={effectiveDraft.charts.live}
                  onChange={(e) => setChartKey("live", e.target.checked)}
                />{" "}
                Enable live stream
              </label>
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.charts?.live !== undefined}
                onReset={() => setChartKey("live", undefined)}
              />
            </div>
          </div>
        </div>

        {sectionFooter("plots", handleSavePlots, handleResetPlots)}
      </Section>

      {/* 3. Views */}
      <Section
        title="3. Views"
        aside={
          <div className="controls">
            <button
              type="button"
              disabled={!scopeLoaded || savingSection !== null}
              onClick={() => applyViewPreset("lightweight")}
            >
              Lightweight preset
            </button>
            <button
              type="button"
              disabled={!scopeLoaded || savingSection !== null}
              onClick={() => applyViewPreset("all")}
            >
              Everything on
            </button>
          </div>
        }
      >
        <p className="muted small">
          Disabled views are hidden and make no network requests. <strong>Lightweight</strong> turns off system, step
          time, analysis, lineage, events, hardware, and live updates, and lowers max points to 500.
        </p>

        <h3>Run-page tabs</h3>
        <div className="views-grid">
          {RUN_TAB_VIEWS.map(({ key, label }) => (
            <div key={key} className="view-toggle-item">
              <label>
                <input
                  type="checkbox"
                  checked={effectiveDraft.views[key]}
                  onChange={(e) => setViewKey(key, e.target.checked)}
                />{" "}
                {label}
              </label>
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.views?.[key] !== undefined}
                onReset={() => setViewKey(key, undefined)}
              />
            </div>
          ))}
        </div>

        <h3>Top-level pages</h3>
        <div className="views-grid">
          {PAGE_VIEWS.map(({ key, label }) => (
            <div key={key} className="view-toggle-item">
              <label>
                <input
                  type="checkbox"
                  checked={effectiveDraft.views[key]}
                  onChange={(e) => setViewKey(key, e.target.checked)}
                />{" "}
                {label}
              </label>
              <ScopeState
                inProjectScope={inProjectScope}
                overridden={draft.views?.[key] !== undefined}
                onReset={() => setViewKey(key, undefined)}
              />
            </div>
          ))}
        </div>

        {sectionFooter("views", handleSaveViews, handleResetViews)}
      </Section>

      {/* 4. Recording and storage (read-only) */}
      <Section title="4. Recording and storage (read-only)">
        <p className="muted">
          These settings are changed with <code>tt config set</code> or by editing <code>tt.toml</code> /{" "}
          <code>tt.local.toml</code>, because they decide what is written to disk and which programs run, so the browser
          cannot change them.
        </p>

        {warnings.length > 0 && (
          <div className="notice warn">
            <WarningTriangle className="icon" aria-hidden="true" /> <strong>Configuration warnings:</strong>
            <ul>
              {warnings.map((w, idx) => (
                <li key={idx}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        <div className="columns">
          <Section title="Capture">
            <KeyValues
              rows={[
                ["telemetry", show(capture.telemetry)],
                ["telemetry interval", `${fmtNum(capture.telemetry_interval)} s`],
                ["step timing", show(capture.step_timing)],
                ["profile every Nth step", fmtNum(capture.timing_every)],
                ["stdout / stderr logs", show(capture.stdout)],
                ["uncommitted git patch", show(capture.git_patch)],
                ["installed package list", show(capture.packages)],
                ["environment variables", show(capture.env_vars)],
                ["host details", show(capture.host_details)],
              ]}
            />
          </Section>

          <Section title="Checkpoints & cleanup">
            <KeyValues
              rows={[
                ["checkpoints: keep last", fmtNum(checkpoints.keep_last)],
                ["checkpoints: best metric", checkpoints.best_metric || "(none)"],
                ["checkpoints: mode", checkpoints.mode],
                ["gc: older than days", `${fmtNum(gc.older_than_days)} d`],
                ["gc: keep last checkpoints", fmtNum(gc.keep_last)],
                ["gc: keep best checkpoint", show(gc.keep_best)],
                ["gc: trash retention", `${fmtNum(gc.trash_days)} d`],
                ["store free space", store_free_bytes !== null ? fmtBytes(store_free_bytes) : "–"],
              ]}
            />
          </Section>
        </div>

        <h3>Configuration layers</h3>
        {layers.length === 0 ? (
          <p className="muted small">Built-in defaults only.</p>
        ) : (
          <div className="table-wrap">
            <table className="data narrow">
              <thead>
                <tr>
                  <th>Layer</th>
                  <th>Status</th>
                  <th>Git tracked</th>
                  <th>Trusted</th>
                </tr>
              </thead>
              <tbody>
                {layers.map((layer) => (
                  <tr key={layer.name}>
                    <td className="mono">{layer.name}</td>
                    <td>
                      <span className={`chip ${layer.exists ? "ok" : "off"}`}>
                        {layer.exists ? "active" : "not present"}
                      </span>
                    </td>
                    <td>{layer.tracked ? <span className="chip warn">tracked</span> : "no"}</td>
                    <td>
                      <span className={`chip ${layer.trusted ? "ok" : "off"}`}>
                        {layer.trusted ? "yes" : "no"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>
    </main>
  );
}
