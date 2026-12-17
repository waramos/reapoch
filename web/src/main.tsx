import {
  Activity,
  AntennaOff,
  AntennaSignal,
  Computer,
  Cpu,
  Cube,
  HalfMoon,
  Packages,
  Palette,
  Pause,
  Settings as SettingsIcon,
  SunLight,
  TaskList,
  WarningTriangle,
} from "iconoir-react";
import { lazy, StrictMode, Suspense, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { useStreamStatus } from "./api";
import { Brand } from "./Brand";
import { Runs } from "./Runs";
import { Settings, SettingsProvider, useSettings } from "./settings";
import "./style.css";
import { DisabledViewNotice, ErrorBoundary, Status } from "./ui";

const Compare = lazy(() => import("./Compare").then((module) => ({ default: module.Compare })));
const Environments = lazy(() => import("./Environments").then((module) => ({ default: module.Environments })));
const Hardware = lazy(() => import("./Hardware").then((module) => ({ default: module.Hardware })));
const Queue = lazy(() => import("./Queue").then((module) => ({ default: module.Queue })));
const Models = lazy(() => import("./Queue").then((module) => ({ default: module.Models })));
const RunDetail = lazy(() => import("./RunDetail").then((module) => ({ default: module.RunDetail })));

function useHash(): string {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const update = () => setHash(window.location.hash);
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return hash;
}

const THEME_LABELS: Record<string, string> = {
  system: "System",
  light: "Light",
  dark: "Dark",
  custom: "Custom",
};

function App() {
  const { ui, views, charts, themeKey, cycleTheme, offlineError, scopeLoaded } = useSettings();
  const hash = useHash();
  const live = useStreamStatus(charts.live);
  const [path, query = ""] = hash.replace(/^#/, "").split("?");
  const parts = path.split("/").filter(Boolean);
  const params = new URLSearchParams(query);
  const viewReady = scopeLoaded || offlineError !== null;

  let view = <Runs />;
  let current = "runs";
  if (parts[0] === "runs" && parts[1]) {
    // Keyed by the run: going from one run to another starts a new page. Kept, the page
    // would show the first run's name and results while its buttons acted on the second.
    view = <RunDetail key={parts[1]} id={decodeURIComponent(parts[1])} theme={themeKey} />;
  } else if (parts[0] === "compare") {
    const ids = (params.get("runs") ?? "").split(",").filter(Boolean);
    view = <Compare ids={ids} theme={themeKey} />;
  } else if (parts[0] === "hardware") {
    current = "hardware";
    view = !viewReady ? (
      <main>
        <Status loading error={null} />
      </main>
    ) : views.hardware ? (
      <Hardware />
    ) : (
      <DisabledViewNotice name="Hardware" />
    );
  } else if (parts[0] === "queue") {
    current = "queue";
    view = !viewReady ? (
      <main>
        <Status loading error={null} />
      </main>
    ) : views.queue ? (
      <Queue />
    ) : (
      <DisabledViewNotice name="Queue" />
    );
  } else if (parts[0] === "models") {
    current = "models";
    view = !viewReady ? (
      <main>
        <Status loading error={null} />
      </main>
    ) : views.models ? (
      <Models />
    ) : (
      <DisabledViewNotice name="Models" />
    );
  } else if (parts[0] === "environments") {
    current = "environments";
    view = !viewReady ? (
      <main>
        <Status loading error={null} />
      </main>
    ) : views.environments ? (
      <Environments />
    ) : (
      <DisabledViewNotice name="Environments" />
    );
  } else if (parts[0] === "settings") {
    current = "settings";
    view = <Settings />;
  }

  const themeLabel = THEME_LABELS[ui.theme] ?? ui.theme;
  const themeIcon =
    ui.theme === "light" ? (
      <SunLight className="icon" aria-hidden="true" />
    ) : ui.theme === "dark" ? (
      <HalfMoon className="icon" aria-hidden="true" />
    ) : ui.theme === "custom" ? (
      <Palette className="icon" aria-hidden="true" />
    ) : (
      <Computer className="icon" aria-hidden="true" />
    );

  return (
    <>
      <header className="topbar">
        <a href="#/" className="brand">
          <Brand />
        </a>
        <nav aria-label="Main">
          <a href="#/" aria-current={current === "runs" ? "page" : undefined}>
            <Activity className="icon" aria-hidden="true" />
            Runs
          </a>
          {views.queue && (
            <a href="#/queue" aria-current={current === "queue" ? "page" : undefined}>
              <TaskList className="icon" aria-hidden="true" />
              Queue
            </a>
          )}
          {views.models && (
            <a href="#/models" aria-current={current === "models" ? "page" : undefined}>
              <Cube className="icon" aria-hidden="true" />
              Models
            </a>
          )}
          {views.hardware && (
            <a href="#/hardware" aria-current={current === "hardware" ? "page" : undefined}>
              <Cpu className="icon" aria-hidden="true" />
              Hardware
            </a>
          )}
          {views.environments && (
            <a href="#/environments" aria-current={current === "environments" ? "page" : undefined}>
              <Packages className="icon" aria-hidden="true" />
              Environments
            </a>
          )}
          <a href="#/settings" aria-current={current === "settings" ? "page" : undefined}>
            <SettingsIcon className="icon" aria-hidden="true" />
            Settings
          </a>
        </nav>
        <span className="spacer" />
        <span
          className={`live ${charts.live && live ? "on" : "off"}`}
          title={
            !charts.live
              ? "Live updates are turned off in Settings"
              : live
                ? "Receiving live updates"
                : "Reconnecting…"
          }
        >
          <i aria-hidden="true" />
          {!charts.live ? (
            <Pause className="icon" aria-hidden="true" />
          ) : live ? (
            <AntennaSignal className="icon" aria-hidden="true" />
          ) : (
            <AntennaOff className="icon" aria-hidden="true" />
          )}
          {!charts.live ? "paused" : live ? "live" : "offline"}
        </span>
        <button
          onClick={cycleTheme}
          disabled={!scopeLoaded}
          aria-label={`Theme: ${themeLabel}. Click to cycle theme`}
          title={`Current theme: ${themeLabel} (click to cycle)`}
        >
          {themeIcon}
          {themeLabel}
        </button>
      </header>
      {offlineError && (
        <div className="settings-fallback-banner" role="status">
          <WarningTriangle className="icon" aria-hidden="true" /> Settings could not be loaded ({offlineError}); using
          built-in defaults.
        </div>
      )}
      <ErrorBoundary resetKey={hash}>
        <Suspense fallback={<main><Status loading error={null} /></main>}>{view}</Suspense>
      </ErrorBoundary>
    </>
  );
}

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <SettingsProvider>
      <App />
    </SettingsProvider>
  </StrictMode>,
);
