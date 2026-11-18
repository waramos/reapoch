// Run with: .pixi/envs/web/bin/node web/src/dashboard.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { build } from "esbuild";

const result = await build({
  stdin: {
    contents: `export { BarsBlock, GalleryBlock, TableBlock } from "./Blocks";
      export { ReportSection } from "./Analysis";
      export { categoricalPalette, DEFAULT_OKABE_ITO } from "./colors";
      export { createElement } from "react";
      export { renderToStaticMarkup } from "react-dom/server";`,
    resolveDir: new URL(".", import.meta.url).pathname,
  },
  loader: { ".css": "empty" },
  banner: { js: 'import { createRequire } from "node:module"; const require = createRequire(process.cwd() + "/web/package.json");' },
  bundle: true,
  platform: "node",
  format: "esm",
  write: false,
});
const { BarsBlock, GalleryBlock, TableBlock, ReportSection, categoricalPalette, DEFAULT_OKABE_ITO,
  createElement, renderToStaticMarkup } = await import(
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
