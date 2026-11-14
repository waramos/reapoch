import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { useStreamStatus } from "./api";
import { Compare } from "./Compare";
import { loadSetting, saveSetting } from "./format";
import { Hardware } from "./Hardware";
import { Models, Queue } from "./Queue";
import { RunDetail } from "./RunDetail";
import { Runs } from "./Runs";
import "./style.css";

type Theme = "light" | "dark";

function systemTheme(): Theme {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function useTheme(): [Theme, () => void] {
  const [stored, setStored] = useState<Theme | null>(() => loadSetting<Theme | null>("theme", null));
  const [system, setSystem] = useState<Theme>(systemTheme);
  useEffect(() => {
    const query = window.matchMedia("(prefers-color-scheme: dark)");
    const update = () => setSystem(systemTheme());
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  const theme = stored ?? system;
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const toggle = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    setStored(next);
    saveSetting("theme", next);
  };
  return [theme, toggle];
}

function useHash(): string {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const update = () => setHash(window.location.hash);
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return hash;
}

function App() {
  const [theme, toggleTheme] = useTheme();
  const hash = useHash();
  const live = useStreamStatus();
  const [path, query = ""] = hash.replace(/^#/, "").split("?");
  const parts = path.split("/").filter(Boolean);
  const params = new URLSearchParams(query);

  let view = <Runs />;
  let current = "runs";
  if (parts[0] === "runs" && parts[1]) {
    view = <RunDetail id={decodeURIComponent(parts[1])} theme={theme} />;
  } else if (parts[0] === "compare") {
    const ids = (params.get("runs") ?? "").split(",").filter(Boolean);
    view = <Compare ids={ids} theme={theme} />;
  } else if (parts[0] === "hardware") {
    view = <Hardware />;
    current = "hardware";
  } else if (parts[0] === "queue") {
    view = <Queue />;
    current = "queue";
  } else if (parts[0] === "models") {
    view = <Models />;
    current = "models";
  }

  return (
    <>
      <header className="topbar">
        <a href="#/" className="brand">
          training-tracker
        </a>
        <nav aria-label="Main">
          <a href="#/" aria-current={current === "runs" ? "page" : undefined}>
            Runs
          </a>
          <a href="#/queue" aria-current={current === "queue" ? "page" : undefined}>
            Queue
          </a>
          <a href="#/models" aria-current={current === "models" ? "page" : undefined}>
            Models
          </a>
          <a href="#/hardware" aria-current={current === "hardware" ? "page" : undefined}>
            Hardware
          </a>
        </nav>
        <span className="spacer" />
        <span className={`live ${live ? "on" : "off"}`} title={live ? "Receiving live updates" : "Reconnecting…"}>
          <i />
          {live ? "live" : "offline"}
        </span>
        <button onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
          {theme === "dark" ? "Light" : "Dark"}
        </button>
      </header>
      {view}
    </>
  );
}

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
