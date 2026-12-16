// Run with: .pixi/envs/web/bin/node web/src/dashboard.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const result = await build({
  stdin: {
    contents: `export { BarsBlock, GalleryBlock, TableBlock } from "./Blocks";
      export { ReportSection, ScatterLegend, Result, Scatter } from "./Analysis";
      export { EnergyView, EnergyCharts, MixBar, plain, energyText, carbonText } from "./Energy";
      export { RegionMap, RegionPanel } from "./Region";
      export { SettingsProvider } from "./settings";
      export { RunResult, defaultColumns, rowUpdate, rowRemoved, runsFooter, streamUpdate } from "./Runs";
      export { Chart, chartShape } from "./Chart";
      export { LoggedOnce, MetricsTab, ProvenanceTab, appendScalars, appendSystem } from "./RunDetail";
      export { keysWithCurves, DiffTable } from "./Compare";
      export { default as worldmap } from "./worldmap.json";
      export { categoricalPalette, DEFAULT_OKABE_ITO, ELECTRICITY_COLORS } from "./colors";
      export { fmtWhen } from "./format";
      export { createElement, __SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED as reactInternals } from "react";
      export { renderToStaticMarkup } from "react-dom/server";`,
    // As a file path: on Windows the URL's own path begins with a slash before the drive.
    resolveDir: fileURLToPath(new URL(".", import.meta.url)),
  },
  loader: { ".css": "empty" },
  banner: { js: 'import { createRequire } from "node:module"; const require = createRequire(process.cwd() + "/web/package.json");' },
  bundle: true,
  platform: "node",
  format: "esm",
  write: false,
});
const { Chart, reactInternals, SettingsProvider, chartShape, RunResult, defaultColumns, rowUpdate, rowRemoved, runsFooter, streamUpdate, Result, Scatter, MetricsTab, ProvenanceTab, EnergyView, EnergyCharts, MixBar, RegionMap, RegionPanel, LoggedOnce, appendScalars, appendSystem, fmtWhen, keysWithCurves, DiffTable, worldmap, ELECTRICITY_COLORS, BarsBlock, GalleryBlock, TableBlock, ReportSection, ScatterLegend, categoricalPalette, DEFAULT_OKABE_ITO, createElement, renderToStaticMarkup, plain, energyText, carbonText } = await import(
  `data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString("base64")}`
);
const render = (component, props) => renderToStaticMarkup(createElement(component, props));
const bars = (block) => render(BarsBlock, {
  block, seriesColor: () => "#0072b2", diverging: () => "#d55e00",
});

test("bars preserve peak scaling and honour fixed symmetric bounds", () => {
  const items = [{ label: "rare", value: 0.035 }];
  assert.match(bars({ items }), /width:100%/);
  assert.match(bars({ items, max: 1 }), /width:3.5/);
  assert.match(bars({ items: [{ label: "negative", value: -0.5 }], max: 1, signed: true }), /width:50%/);
  assert.match(bars({ items: [{ label: "clamped", value: -2 }], max: 1, signed: true }), /width:100%/);
  assert.match(bars({ items: [{ label: "large", value: 5e307 }], max: 1e308 }), /width:50%/);
  for (const max of [0, -1, Infinity, NaN, null, "1"]) {
    assert.doesNotMatch(bars({ items, max }), /bar-track/);
  }
});

test("gallery enlarges MNIST by an integer factor and leaves larger images unchanged", () => {
  const tree = GalleryBlock({ block: { groups: [{ items: [{ image_key: "digit" }] }] }, imageUrl: () => "/digit.png" });
  const findImage = (node) => {
    if (!node || typeof node !== "object") return null;
    if (node.type === "img") return node;
    return [node.props?.children].flat(Infinity).map(findImage).find(Boolean);
  };
  const img = { naturalWidth: 28, style: {} };
  const element = findImage(tree);
  element.props.onLoad({ currentTarget: img });
  assert.equal(img.style.width, "112px");
  assert.equal(img.style.imageRendering, "pixelated");
  img.naturalWidth = 128;
  element.props.onLoad({ currentTarget: img });
  assert.equal(img.style.width, "");
  assert.equal(img.style.imageRendering, "");
});

test("tables initially show 25 rows and offer all rows only when needed", () => {
  const rows = Array.from({ length: 30 }, (_, i) => [`row-${i}`]);
  const html = render(TableBlock, { block: { columns: ["Name"], rows } });
  assert.equal((html.match(/<td/g) || []).length, 25);
  assert.match(html, /Show all 30 rows/);
  assert.doesNotMatch(html, /row-25/);
  assert.doesNotMatch(render(TableBlock, { block: { columns: ["Name"], rows: rows.slice(0, 25) } }), /<button/);
});

test("scatter retains the selected palette when it fits and has 20 distinct colours otherwise", () => {
  assert.deepEqual(categoricalPalette(DEFAULT_OKABE_ITO, 8), DEFAULT_OKABE_ITO);
  for (const count of [10, 20, 21]) {
    assert.equal(new Set(categoricalPalette(DEFAULT_OKABE_ITO, count)).size, 20);
  }
});

test("an analysis section starts closed and does not build its contents until opened", () => {
  const html = renderToStaticMarkup(
    createElement(ReportSection, { id: "analysis-report-0", heading: "Ablation: enc1", meta: "step 272" }, "BODY"),
  );
  assert.match(html, /<details id="analysis-report-0" class="section analysis-report">/);
  assert.doesNotMatch(html, /<details[^>]* open/);
  assert.match(html, /<h2>Ablation: enc1<\/h2>/);
  assert.match(html, /step 272/);
  assert.doesNotMatch(html, /BODY/);
});

const sources = [
  { source: "Wind", share: 0.4, kwh: 0.04, g_co2e: 0.4 },
  { source: "Gas", share: 0.6, kwh: 0.06, g_co2e: 30 },
];
const account = {
  measured: true, status: "measured", reason: null, sensor: "example sensor", coverage_ratio: 0.92,
  gpu_energy_kwh: 0.1, total_energy_kwh: null, other_power_w: null, other_energy_kwh: null,
  cost: 0.025, currency: "EUR", price_per_kwh: 0.25,
  emissions_g_co2e: 30.4, carbon_intensity_g_co2e_per_kwh: 304,
  carbon_table: { area: "Example country", year: 2025 },
  labels: { carbon_intensity: "table", price_per_kwh: "entered" },
  statements: { measured: "Only the GPU was measured.", other_watts: null }, hints: [],
  price_description: "Entered tariff.", mix_description: "Yearly mix for Example country; the zone has no yearly figures of its own.",
  live_price: null,
  grid: {
    region: { code: "GBR/13", name: "London", level: "zone", path: [] },
    mix: { status: "yearly", period: "year 2025", provider: "Example provider", level: "country" },
    by_source: sources, shares: { fossil: 0.6, renewable: 0.4, nuclear: 0 },
    emissions: { method: "yearly source intensities", scope: "life-cycle", g_co2e: 30.4 },
    provenance: [{ what: "generation mix", provider: "Example provider", level: "country", year: 2025, retrieved: "bundled with the tool", licence: "Example licence" }],
    yearly: { by_source: sources },
  },
};
const energyData = (changes = {}) => ({
  account: { ...account, ...changes },
  settings: { region: "GBR/13", country: null, price_source: "", price_per_kwh: 0.25 }, curve: null,
});

test("yearly Energy sections show measured, entered and attributed figures", () => {
  const html = render(EnergyView, { data: energyData({ other_power_w: 50, other_energy_kwh: 0.05, total_energy_kwh: 0.15 }) });
  for (const text of ["Energy", "Cost", "Carbon", "Where the electricity came from", "Where these figures come from", "example sensor", "92.0 %", "50 watts, entered", "0.025 EUR", "304 g CO₂e/kWh", "Yearly average for Example country", "life-cycle", "Example licence", "bundled with the tool", "Only the GPU was measured."]) assert.ok(html.includes(text), text);
  assert.equal((html.match(/<section/g) || []).length, 3);
  assert.doesNotMatch(html, /Through the run/);
});

test("all source colours are fixed and widths sum to 100 with largest first", () => {
  const rows = Object.keys(ELECTRICITY_COLORS).map((source, i) => ({ source, share: i + 1 }));
  const html = render(MixBar, { sources: rows, label: "Example mix" });
  const widths = [...html.matchAll(/width:([\d.]+)%/g)].map((m) => Number(m[1]));
  assert.equal(widths.length, rows.length);
  assert.ok(Math.abs(widths.reduce((a, b) => a + b, 0) - 100) < 1e-10);
  assert.deepEqual(widths, [...widths].sort((a, b) => b - a));
  for (const [source, colour] of Object.entries(ELECTRICITY_COLORS)) {
    const segment = render(MixBar, { sources: [{ source, share: 1 }], label: source });
    assert.ok(segment.includes(`background:${colour}`));
    assert.ok(segment.includes(`data-source="${source}"`));
    assert.ok(segment.includes("width:100%"));
  }
});

test("live Energy explains fallback, forecast, operational intensity and yearly comparison", () => {
  const data = energyData({
    carbon_table: null, labels: { carbon_intensity: "live" },
    mix_description: "Half-hourly, as consumed; 92 % of energy in published intervals, the rest uses yearly figures.",
    grid: { ...account.grid, mix: { ...account.grid.mix, status: "live and yearly", live_fraction: 0.92 },
      emissions: { method: "reported by the provider; yearly factors for uncovered energy", scope: "operational + life-cycle", basis: "consumption, forecast" } },
    live_price: { source: "example:zone", days: { "2026-01-02": { provider: "Example price provider", fetched_at: 1767355200, licence: "Example price licence" } } },
  });
  const html = render(EnergyView, { data });
  for (const text of ["92 %", "the rest uses yearly", "forecast", "operational", "Yearly mix for comparison", "Example price provider", "Example price licence"]) assert.ok(html.includes(text), text);
  assert.match(html, /electricity-bar thin/);
});

test("no price, unmeasured energy and entered intensity retain reasons without fake zeros", () => {
  const noPrice = render(EnergyView, { data: energyData({ cost: null, price_per_kwh: null, price_description: "" }) });
  assert.match(noPrice, /<strong>not computed<\/strong>/);
  assert.match(noPrice, /No price is set\. With your own tariff: <code>tt config set energy\.price_per_kwh 0\.25<\/code>/);
  const noRegion = render(EnergyView, { data: energyData({ emissions_g_co2e: null, carbon_intensity_g_co2e_per_kwh: null, grid: null }) });
  assert.match(noRegion, /No region is set\. Choose one in Settings, or: <code>tt region set CODE<\/code>/);
  assert.doesNotMatch(noPrice, /0 EUR/);
  const unmeasured = render(EnergyView, { data: energyData({ measured: false, status: "not measured", reason: "no gpu\/power_w samples were recorded", gpu_energy_kwh: null, cost: null, emissions_g_co2e: null }) });
  assert.equal((unmeasured.match(/not measured: no gpu\/power_w samples were recorded/g) || []).length, 3);
  assert.doesNotMatch(unmeasured, /<strong>0/);
  const entered = render(EnergyView, { data: energyData({ labels: { carbon_intensity: "entered" }, carbon_table: null, carbon_intensity_g_co2e_per_kwh: 180 }) });
  assert.match(entered, /180 g CO₂e\/kWh · Intensity entered by the user/);
  assert.doesNotMatch(entered, /Yearly average for/);
  const unknown = render(EnergyView, { data: energyData({ emissions_g_co2e: null, grid: { ...account.grid, emissions: { reason: "Missing source intensity: Other" } } }) });
  assert.match(unknown, /Missing source intensity: Other/);
});

test("unset region notice links to the picker and imported text is escaped", () => {
  const data = energyData({ grid: undefined, mix_description: null, sensor: "<script>unsafe</script>" });
  data.settings = { region: "", country: null, price_source: "", price_per_kwh: null };
  const html = render(EnergyView, { data });
  assert.match(html, /#\/settings\?section=region/);
  assert.match(html, /&lt;script&gt;unsafe&lt;\/script&gt;/);
  assert.doesNotMatch(html, /<script/);
});

const curve = {
  run: [1767355200, 1767358800], window: [1767351600, 1767362400],
  price: { source: "example:zone", currency: "EUR", kind: "wholesale day-ahead", intervals: [[1767351600, 1767355200, -0.2], [1767355200, 1767362400, 0.4]] },
  mix: { source: "example:mix", intervals: [[1767355200, 1767357000, { Gas: 0.6, Wind: 0.4 }, 100], [1767357000, 1767358800, { Wind: 1 }, null]] },
};
test("through-run charts render only cached quantities with shading and separate intensity", () => {
  const html = render(EnergyView, { data: { ...energyData(), curve } });
  for (const text of ["Through the run", "Published price", "wholesale day-ahead", "Carbon intensity: line", "shaded area", "-0.2"]) assert.ok(html.includes(text), text);
  assert.equal((html.match(/<svg/g) || []).length, 2);
  const price = render(EnergyCharts, { curve: { ...curve, mix: null } });
  assert.equal((price.match(/<svg/g) || []).length, 1);
  assert.doesNotMatch(price, /Live mix ·/);
  assert.equal(render(EnergyCharts, { curve: { ...curve, price: null, mix: null } }), "");
});

const country = { code: "GBR", name: "United Kingdom", zones: [{ code: "GBR/13", name: "London", price: false, live: true }], live: true };
const detail = {
  region: { code: "GBR", name: "United Kingdom", level: "country", path: [{ name: "World" }, { name: "United Kingdom" }] },
  price: null,
  mix: { yearly: { level: "country", year: 2025 }, live: { kind: "half-hourly", level: "region", name: "Example provider", scope: "operational" } },
  carbon: { yearly: { level: "country", g_co2e_per_kwh: 180 } },
  yearly: { area: "United Kingdom", year: 2025, sources }, today: null,
  description: "", provenance: {},
  // The server words what exists at which level; the panel only lays the sentences out.
  levels: {
    price: "None for this region. Enter your own tariff.",
    mix: "Yearly, for United Kingdom (2025).",
    carbon: "Yearly average for United Kingdom (2025): 180 g CO2e/kWh, life-cycle.",
    live: "With live data on, the mix comes from Example provider: half-hourly; operational emissions.",
  },
  note: "Northern Ireland is not in the live figures.",
};
const panel = (changes = {}, actions = true) => render(RegionPanel, {
  detail: { ...detail, ...changes }, country, actions, live: false, saving: false,
  choose() {}, setLive() {}, select() {},
});

test("region panels expose zones, price levels, yearly-only data and action gates", () => {
  const html = panel();
  for (const text of ["World &gt; United Kingdom", "London", "<dt>Price</dt><dd>None for this region. Enter your own tariff.</dd>", "<dt>Generation mix</dt><dd>Yearly, for United Kingdom (2025).</dd>", "<dt>Carbon</dt>", "<dt>Live data</dt><dd>With live data on, the mix comes from Example provider", "<dt>Note</dt><dd>Northern Ireland is not in the live figures.</dd>", "Use this region", "Use live data where it exists", "CC BY 4.0"]) assert.ok(html.includes(text), text);
  const zone = panel({ region: { ...detail.region, code: "DNK/DK1", name: "Western Denmark", level: "zone" }, levels: { ...detail.levels, price: "A daily price for this zone from Example exchange: wholesale.", mix: "Yearly, for Denmark (2025): Western Denmark has no yearly figures of its own." } });
  assert.match(zone, /A daily price for this zone from Example exchange/);
  assert.match(zone, /has no yearly figures of its own/);
  const yearly = panel({ mix: { ...detail.mix, live: null }, levels: { ...detail.levels, live: null }, note: null }, false);
  assert.doesNotMatch(yearly, /<dt>Live data<\/dt>|<dt>Note<\/dt>/);
  assert.match(yearly, /tt region set GBR/);
  assert.match(yearly, /tt config set energy.live true/);
  assert.match(yearly, /tt serve --allow-actions/);
  assert.match(yearly, />Copy<\/button>/);
  assert.doesNotMatch(yearly, /Use this region|type="checkbox"/);
});

test("map has every bundled shape, marks selected country and offers keyboard buttons", () => {
  const html = render(RegionMap, { countries: [country], selected: "GBR/13", current: "GBR/13", select() {} });
  assert.equal((html.match(/<path/g) || []).length, worldmap.countries.length);
  assert.match(html, /data-code="GBR" data-selected="true" class="available selected current"/);
  assert.match(html, /aria-label="United Kingdom, in force" aria-pressed="true" tabindex="0"/);
  assert.equal((html.match(/data-selected="true"/g) || []).length, 1);
});

test("Logged once contains only single-point series and moves growing series out on refresh", () => {
  const metrics = { size: { step: [0], t: [10], value: [42] }, loss: { step: [0, 1], t: [10, 12], value: [2, 1] } };
  const html = render(LoggedOnce, { metrics });
  assert.match(html, /Logged once/);
  assert.match(html, /<td>size<\/td><td>42<\/td><td>0<\/td>/);
  assert.doesNotMatch(html, /<td>loss/);
  metrics.size = { step: [0, 1], t: [10, 12], value: [42, 43] };
  assert.equal(render(LoggedOnce, { metrics }), "");
});

test("an embedding picture's legend uses the groups' names when the result has them", () => {
  const legend = (names) => render(ScatterLegend, { classes: [0, 2], names, color: () => "#0072b2" });
  const named = legend(["american", "asian", "british"]);
  assert.match(named, /american/);
  assert.match(named, /british/);
  assert.doesNotMatch(named, /class 0|asian/);
  assert.match(legend(null), /class 2/);
  assert.equal(render(ScatterLegend, { classes: [], names: null, color: () => "" }), "");
});

test("a comparison draws a chart only for a metric some run logged more than once", () => {
  const one = { step: [3], t: [0], value: [0.46] };
  const many = { step: [1, 2, 3], t: [0, 1, 2], value: [0.4, 0.44, 0.46] };
  const series = {
    a: { "test/score": one, "val/score": many, "data/examples": one },
    b: { "test/score": one, "val/score": one, "data/examples": one },
  };
  const keys = ["data/examples", "test/score", "val/score", "only/elsewhere"];
  assert.deepEqual(keysWithCurves(keys, series), ["val/score"]);
  assert.deepEqual(keysWithCurves(keys, {}), []);
});

test("a comparison says when a section was recorded for no run, not that nothing differs", () => {
  const empty = [{ key: "commit", values: [null, null], differs: false }];
  const same = [{ key: "commit", values: ["abc", "abc"], differs: false }];
  const props = (rows) => ({ rows, labels: ["a", "b"], onlyDiffs: true });
  assert.match(render(DiffTable, props(empty)), /Not recorded for any of these runs/);
  assert.match(render(DiffTable, props(same)), /No differences/);
  assert.match(render(DiffTable, props([])), /No differences/);
});

test("small energy and carbon figures are written out, never as an exponent", () => {
  // A ten-second run: 0.24 Wh, and thousandths of a gram.
  assert.equal(energyText(2.4046526e-4), "0.2405 Wh");
  assert.equal(energyText(4.172e-8), "0.00004172 Wh");
  assert.equal(energyText(0.5), "500 Wh");
  assert.equal(energyText(12.3456), "12.35 kWh");
  assert.equal(energyText(0), "0 Wh");
  assert.equal(energyText(null), "—");
  assert.equal(carbonText(9.024e-5), "0.0000902 g CO₂e");
  assert.equal(carbonText(0.04868), "0.0487 g CO₂e");
  assert.equal(carbonText(1234.6), "1.235 kg CO₂e");
  assert.equal(plain(-0.00012345, 2), "-0.00012");
  for (const text of [energyText(1.613e-4), carbonText(1.9e-4), plain(3e-9)]) assert.doesNotMatch(text, /e-/);
});


globalThis.document = { documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } } };
globalThis.window = { location: { hash: "" } };
const withSettings = (component, props) => renderToStaticMarkup(createElement(SettingsProvider, null, createElement(component, props)));

test("Result defaults before metric columns and renders the declared best", () => {
  assert.deepEqual(defaultColumns(["train/loss"]), ["result", "m:train/loss"]);
  assert.equal(render(RunResult, { row: { result: { metric: "val/chrf", value: 44.014 } } }), "val/chrf 44.01");
  assert.equal(render(RunResult, { row: {} }), "");
  assert.equal(render(RunResult, { row: { result: { metric: "val/loss", value: 0.0004 } } }), "val/loss 4.000e-4");
  assert.equal(render(RunResult, { row: { result: { metric: "val/loss", value: 0.004 } } }), "val/loss 0.004");
});

test("a chart is rebuilt when its x axis changes", () => {
  const lines = [{ label: "loss", color: "#000", x: [0, 1], y: [1, 0.5] }];
  const options = { logY: false, smooth: 0, themeKey: "light", height: 200 };
  function elapsed(value) { return `${value}s`; }
  const steps = chartShape(lines, { ...options, xLabel: "step" });
  assert.equal(steps, chartShape(lines, { ...options, xLabel: "step" }));
  assert.notEqual(steps, chartShape(lines, { ...options, xLabel: "elapsed", xFormat: elapsed }));
  assert.notEqual(steps, chartShape(lines, { ...options, xLabel: "step", xFormat: elapsed }));
});

test("token attribution omits only trailing padding and reports each row's count", () => {
  const html = withSettings(Result, { id: "example", theme: "light", record: { kind: "token_attribution", name: "tokens", data: {
    pad_token: "<custom-pad>", items: [{ index: 0, label: "text", target: null, tokens: ["word", "[PAD]", "middle", "[PAD]", "<pad>", "<custom-pad>"], scores: [1, 0, 2, 0, 0, 0] }],
  } } });
  assert.equal((html.match(/\[PAD\]/g) || []).length, 1);
  assert.doesNotMatch(html, /&lt;pad&gt;|&lt;custom-pad&gt;/);
  assert.match(html, /3 trailing padding tokens omitted/);
  assert.match(html, /middle/);
});

test("scatter fills its card up to 720 pixels with proportional height and a wrapping legend", () => {
  const html = withSettings(Scatter, { points: [[0, 0]], labels: [0], names: ["Example group"] });
  assert.match(html, /width:100%;max-width:720px;height:auto/);
  assert.match(html, /width="720" height="622"/);
  assert.match(html, /Example group/);
  assert.match(html, /scatter-surface/);
});

test("Metrics puts every chart before closed logged-once tables with counts", () => {
  const one = { step: [0], t: [1], value: [42] };
  const html = withSettings(MetricsTab, { metrics: { "a/count": one, "z/loss": { step: [0, 1], t: [1, 2], value: [2, 1] } }, startedAt: 1, xMode: "step", smooth: 0, logY: false, theme: "light", running: false });
  assert.ok(html.indexOf('class="chart-card"') < html.indexOf("<details>"));
  assert.match(html, /<details><summary>Logged once · 1 number<\/summary>/);
  assert.doesNotMatch(html, /<details open/);
});


test("representation explains a sample-limited collapse verdict", () => {
  const html = withSettings(Result, { id: "example", theme: "light", record: {
    kind: "representation", name: "rank", data: { layers: [{ layer: "wide", dim: 1472,
      samples: 32, attainable_rank: 31, effective_rank: 30, participation_ratio: 29,
      collapsed: null, collapse_reason: "insufficient_samples" }], spectrum: {} },
  } });
  assert.match(html, /Insufficient examples for a collapse verdict/);
  assert.match(html, /31 attainable \(32 examples\)/);
  assert.doesNotMatch(html, /chip warn/);
});

test("a live update under a search never adds a run the server did not return", () => {
  const row = (id, more = {}) => ({ id, project: "p", state: "running", archived: false, metrics: {}, params: {}, ...more });
  const data = { runs: [row("a")], total: 1, metric_keys: [], param_keys: [] };
  const filter = { project: "p", state: "", archived: false, query: "alpha" };
  // Not in the list: left out, and the server is asked what the search matches now.
  const unknown = rowUpdate(data, row("b"), filter);
  assert.equal(unknown.data, data);
  assert.equal(unknown.refetch, true);
  // One the other filters exclude anyway needs no question.
  assert.equal(rowUpdate(data, row("b", { project: "q" }), filter).refetch, false);
  // One the search did return is kept up to date.
  const known = rowUpdate(data, row("a", { state: "finished", metrics: { loss: { last: 1 } } }), filter);
  // And the server is asked whether it still matches: the update may have removed the word.
  assert.deepEqual([known.data.runs[0].state, known.data.total, known.data.metric_keys, known.refetch], ["finished", 1, ["loss"], true]);
  // A search for spaces is a search: the server applies it as it is given.
  assert.deepEqual(rowUpdate(data, row("b"), { ...filter, query: "   " }), { data, refetch: true });
  // Without a search a new run is added and counted, and one that left the filter is dropped.
  const open = { ...filter, query: "" };
  const added = rowUpdate(data, row("b"), open);
  assert.deepEqual([added.data.runs.map((r) => r.id), added.data.total, added.refetch], [["a", "b"], 2, false]);
  const gone = rowUpdate(data, row("a", { archived: true }), open);
  assert.deepEqual([gone.data.runs, gone.data.total, gone.refetch], [[], 0, false]);
  assert.deepEqual(rowRemoved(data, "a"), { data: { ...data, runs: [], total: 0 }, refetch: false });
  assert.deepEqual(rowRemoved(data, "zz"), { data, refetch: false });
});

test("live messages in one burst each build on the one before", () => {
  const row = (id) => ({ id, project: "p", state: "running", archived: false, metrics: {}, params: {} });
  const held = { current: { runs: [row("a")], total: 1, metric_keys: [], param_keys: [] } };
  const open = { project: "p", state: "", archived: false, query: "" };
  // Three messages before the page is drawn again: nothing outside the holder moves on.
  assert.equal(streamUpdate(held, { type: "run", row: row("b") }, open), false);
  assert.equal(streamUpdate(held, { type: "run", row: row("c") }, open), false);
  assert.equal(streamUpdate(held, { type: "removed", run: "a" }, open), false);
  assert.deepEqual([held.current.runs.map((r) => r.id), held.current.total], [["b", "c"], 2]);
  // Other messages, and a list not yet fetched, change nothing.
  assert.equal(streamUpdate(held, { type: "hello" }, open), false);
  assert.equal(streamUpdate({ current: null }, { type: "run", row: row("d") }, open), false);
});

test("a full list takes no further run and asks the server", () => {
  const row = (id) => ({ id, project: "p", state: "running", archived: false, metrics: {}, params: {} });
  const data = { runs: [row("a"), row("b")], total: 2, metric_keys: [], param_keys: [] };
  const open = { project: "p", state: "", archived: false, query: "" };
  const more = rowUpdate(data, row("c"), open, 2);
  assert.deepEqual([more.data.runs.map((r) => r.id), more.data.total, more.refetch], [["a", "b"], 3, true]);
  assert.match(runsFooter(more.data.total, more.data.runs.length), /2 newest of 3 runs/);
  // One the list holds is still kept up to date, and nothing is fetched for it.
  const known = rowUpdate(data, { ...row("a"), state: "finished" }, open, 2);
  assert.deepEqual([known.data.runs.length, known.data.total, known.refetch], [2, 2, false]);
});

test("a list that is cut leaves its count to the server", () => {
  const row = (id, more = {}) => ({ id, project: "p", state: "running", archived: false, metrics: {}, params: {}, ...more });
  const data = { runs: [row("a")], total: 2, metric_keys: [], param_keys: [] };
  const open = { project: "p", state: "", archived: false, query: "" };
  // The run that was left out may be the one counted already: shown, not counted twice.
  const omitted = rowUpdate(data, row("b"), open);
  assert.deepEqual([omitted.data.runs.length, omitted.data.total, omitted.refetch], [2, 2, true]);
  // One that leaves the filter, or the store, may have been counted or not.
  assert.deepEqual(rowUpdate(data, row("c", { project: "q" }), open), { data, refetch: true });
  assert.deepEqual(rowRemoved(data, "zz"), { data, refetch: true });
  // Under a search too: a run not shown that leaves the filter may have been counted.
  const searched = { ...open, query: "alpha" };
  assert.deepEqual(rowUpdate(data, row("c", { archived: true }), searched), { data, refetch: true });
  const removed = rowRemoved(data, "a");
  assert.deepEqual([removed.data.runs, removed.data.total, removed.refetch], [[], 2, true]);
});

test("a list that holds only part of the runs says so under the table", () => {
  assert.equal(runsFooter(3, 3), "3 run(s)");
  assert.match(runsFooter(501, 500), /500 newest of 501 runs.*sorting orders only these/);
});


test("secondary routes stay outside the initial JavaScript bundle", async () => {
  const built = await build({
    entryPoints: [fileURLToPath(new URL("main.tsx", import.meta.url))],
    outdir: "dashboard-test-build", bundle: true, splitting: true, format: "esm",
    loader: { ".css": "empty" }, write: false, metafile: true,
  });
  const entry = Object.values(built.metafile.outputs).find((output) => output.entryPoint?.endsWith("main.tsx"));
  assert.ok(entry);
  for (const name of ["RunDetail", "Compare", "Environments", "Hardware", "Queue"]) {
    assert.ok(!Object.keys(entry.inputs).some((path) => path.endsWith(`/${name}.tsx`)), name);
  }
  assert.ok(entry.imports.filter((item) => item.kind === "dynamic-import").length >= 5);
});

test("metric chart inputs survive unrelated updates and refresh for data, axes and colours", () => {
  // A small hook driver checks reference reuse; static markup alone cannot observe it.
  const dispatcher = reactInternals.ReactCurrentDispatcher;
  const previous = dispatcher.current;
  const slots = [];
  let cursor = 0;
  let colour = () => "#0072b2";
  dispatcher.current = {
    useContext: () => ({ seriesColor: colour }),
    useMemo: (make, deps) => {
      const index = cursor++;
      const old = slots[index];
      if (!old || deps.some((value, i) => !Object.is(value, old.deps[i]))) {
        slots[index] = { deps, value: make() };
      }
      return slots[index].value;
    },
  };
  const findChart = (node) => {
    if (!node || typeof node !== "object") return null;
    if (node.type === Chart) return node;
    return [node.props?.children].flat(Infinity).map(findChart).find(Boolean);
  };
  const props = {
    metrics: { loss: { step: [1, 2, 3], t: [10, 20, 30], value: [0.5, 0.2, null] } },
    startedAt: 5, xMode: "step", smooth: 0, logY: false, theme: "light", running: true,
  };
  const draw = (changes = {}) => {
    cursor = 0;
    return findChart(MetricsTab({ ...props, ...changes })).props;
  };
  try {
    const first = draw();
    assert.strictEqual(draw({ running: false }).lines, first.lines);
    assert.strictEqual(draw({ smooth: 0.5, logY: true, theme: "dark" }).lines, first.lines);
    assert.deepEqual(first.lines[0].x, [1, 2, 3]);
    assert.strictEqual(first.lines[0].y, props.metrics.loss.value);
    assert.deepEqual(draw({ xMode: "time" }).lines[0].x, [5, 15, 25]);
    assert.deepEqual(draw({ xMode: "time", startedAt: 10 }).lines[0].x, [0, 10, 20]);
    assert.deepEqual(draw({ xMode: "time", startedAt: null }).lines[0].x, [0, 10, 20]);
    const metrics = { loss: { step: [1, 2], t: [10, 20], value: [0.8, 0.4] } };
    assert.strictEqual(draw({ metrics }).lines[0].y, metrics.loss.value);
    colour = () => "#d55e00";
    assert.equal(draw().lines[0].color, "#d55e00");
  } finally {
    dispatcher.current = previous;
  }
});

test("a live burst appends to each series once and gives what record-by-record appending gave", () => {
  // The way records were appended before: a fresh copy of the series for every record.
  const oneByOne = (current, records, fields) => {
    const next = { ...current };
    for (const record of records) {
      for (const [key, value] of Object.entries(record.m)) {
        const old = next[key] ?? Object.fromEntries(fields.map((f) => [f, []]));
        next[key] = Object.fromEntries(fields.map((f) => [f, [...old[f], f === "value" ? value : record[f]]]));
      }
    }
    return next;
  };
  const scalars = {
    "train/loss": { step: [0, 1], t: [10, 11], value: [0.9, null] },
    "val/score": { step: [1], t: [11], value: [0.2] },
  };
  const frozen = JSON.stringify(scalars);
  const burst = [
    { step: 2, t: 12, m: { "train/loss": 0.7, "lr": 0.001 } },
    { step: 3, t: 13, m: { "train/loss": null } },
    { step: 4, t: 14, m: { "train/loss": 0.5, "lr": 0.0005 } },
  ];
  const next = appendScalars(scalars, burst);
  assert.deepEqual(next, oneByOne(scalars, burst, ["step", "t", "value"]));
  assert.equal(JSON.stringify(scalars), frozen, "the state it was given is not changed");
  assert.equal(next["val/score"], scalars["val/score"], "a series the burst did not touch is kept as it was");
  assert.notEqual(next["train/loss"], scalars["train/loss"]);
  const system = { "gpu/util": { t: [1], value: [50] } };
  const sysBurst = [{ t: 2, m: { "gpu/util": 60, "cpu/util": 5 } }, { t: 3, m: { "gpu/util": 70 } }];
  assert.deepEqual(appendSystem(system, sysBurst), oneByOne(system, sysBurst, ["t", "value"]));
  assert.deepEqual(system, { "gpu/util": { t: [1], value: [50] } });
  assert.deepEqual(appendScalars(scalars, []), scalars);
});

test("a run's start is shown as the time today, the day this year, and the date before", () => {
  const at = (...parts) => new Date(...parts).getTime() / 1000;
  const now = at(2026, 11, 15, 18, 30);
  assert.equal(fmtWhen(at(2026, 11, 15, 9, 5, 59), now), "09:05");
  assert.equal(fmtWhen(at(2026, 0, 2, 23, 0), now), "01-02 23:00");
  assert.equal(fmtWhen(at(2025, 11, 31, 23, 59), now), "2025-12-31");
  assert.equal(fmtWhen(null, now), "–");
});

test("a run's Code section names artifacts/dirty.patch only where the server found it", () => {
  const changes = (code, patch_saved) => {
    const html = render(ProvenanceTab, { detail: { run: null, provenance: { code }, patch_saved } });
    return html.match(/uncommitted changes<\/th><td>([^<]*)</)[1];
  };
  assert.equal(changes({ dirty: true }, true), "yes (saved as artifacts/dirty.patch)");
  // Untracked files only, a patch over 5 MB, capture.git_patch off, or imported without it.
  assert.equal(changes({ dirty: true }, false), "yes (no patch saved)");
  assert.equal(changes({ dirty: true, source: "launcher" }, false), "yes, as the launching machine reported (no patch saved)");
  assert.equal(changes({ dirty: false }, false), "no");
});
