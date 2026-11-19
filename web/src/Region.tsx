import { Check, Copy } from "iconoir-react";
import { useEffect, useRef, useState } from "react";
import { api, type RegionCatalogue, type RegionCountry, type RegionDetail } from "./api";
import { MixBar } from "./Energy";
import { fmtNum, fmtTime } from "./format";
import { Status } from "./ui";
import worldmap from "./worldmap.json";

export function RegionMap({ countries, selected, current, select }: {
  countries: RegionCountry[]; selected: string; current?: string; select: (code: string) => void;
}) {
  const available = new Map(countries.map((c) => [c.code, c]));
  return <svg className="region-map" viewBox={`0 0 ${worldmap.width} ${worldmap.height}`} role="group" aria-label="Electricity regions; all choices also appear in the list">
    {worldmap.countries.map((shape) => {
      const data = available.get(shape.iso3);
      const chosen = selected.split("/")[0] === shape.iso3;
      const inForce = current?.split("/")[0] === shape.iso3;
      return <path key={shape.iso3} d={shape.d} data-code={shape.iso3} data-selected={chosen || undefined}
        className={`${data ? data.live || data.zones.length ? "available" : "yearly" : ""}${chosen ? " selected" : ""}${inForce ? " current" : ""}`}
        role={data ? "button" : undefined} aria-label={data ? `${data.name}${inForce ? ", in force" : ""}` : undefined}
        aria-pressed={data ? chosen : undefined} tabIndex={data ? 0 : undefined}
        onClick={() => data && select(data.code)} onKeyDown={(e) => { if (data && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); select(data.code); } }}>
        <title>{`${shape.name}${inForce ? " (in force)" : ""}`}</title>
      </path>;
    })}
  </svg>;
}

export function RegionPanel({ detail, country, actions, live, saving, choose, setLive, select }: {
  detail: RegionDetail; country?: RegionCountry; actions: boolean; live: boolean; saving: boolean;
  choose: () => void; setLive: (value: boolean) => void; select: (code: string) => void;
}) {
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState<string | null>(null);
  const command = `tt region set ${detail.region.code}\ntt config set energy.live true`;
  const commandRef = useRef<HTMLPreElement>(null);
  const copy = async () => {
    try { await navigator.clipboard.writeText(command); setCopied(true); setCopyError(null); }
    catch { setCopyError("Select and copy the commands below."); const range = document.createRange(); range.selectNodeContents(commandRef.current!); const selection = window.getSelection(); selection?.removeAllRanges(); selection?.addRange(range); }
  };
  return <div className="region-panel">
    <h3>{detail.region.path.map((n) => n.name).join(" > ")}</h3>
    <div className="toolbar">{country?.zones.map((z) => <button type="button" key={z.code} aria-pressed={z.code === detail.region.code} onClick={() => select(z.code)}>{z.name}</button>)}</div>
    <dl className="region-levels">
      <dt>Price</dt><dd>{detail.levels.price}</dd>
      <dt>Generation mix</dt><dd>{detail.levels.mix}</dd>
      <dt>Carbon</dt><dd>{detail.levels.carbon}</dd>
      {detail.levels.live && <><dt>Live data</dt><dd>{detail.levels.live}</dd></>}
      {detail.note && <><dt>Note</dt><dd>{detail.note}</dd></>}
    </dl>
    <MixBar sources={detail.yearly.sources} label={`Yearly mix of ${detail.yearly.area}`} />
    <p className="small">{detail.yearly.sources.filter((s) => s.share > 0).map((s) => `${s.source}: ${(s.share * 100).toFixed(1)} %`).join(" · ")}</p>
    <p>Ember, Yearly Electricity Data, {detail.yearly.year}, CC BY 4.0.</p>
    {detail.today && <p>Cached {detail.today.date}: {Object.entries(detail.today.mean).map(([s, v]) => `${s} ${(v * 100).toFixed(1)} %`).join(" · ")}; {detail.today.g_co2e_per_kwh == null ? "carbon unknown" : `${fmtNum(detail.today.g_co2e_per_kwh)} g CO₂e/kWh`}; {detail.today.kind.join(", ")}; {detail.today.complete ? "complete day" : "partial day"}; fetched {fmtTime(detail.today.fetched_at)}.</p>}
    {actions ? <><label><input type="checkbox" checked={live} disabled={saving} onChange={(e) => setLive(e.target.checked)} /> Use live data where it exists (fetches once a day from the providers named above)</label>
      <p><button type="button" disabled={saving} onClick={choose}>{saving ? "Saving…" : "Use this region"}</button></p></> : <>
      <div className="env-command-copy"><div className="env-command-header"><span>Run in a terminal:</span><button type="button" onClick={() => void copy()}>{copied ? <Check className="icon" /> : <Copy className="icon" />}{copied ? "Copied" : "Copy"}</button></div><pre className="log small" ref={commandRef}>{command}</pre></div>
      {copyError && <p role="status">{copyError}</p>}
      <p>The dashboard changes machine settings only when started with <code>tt serve --allow-actions</code>.</p>
    </>}
  </div>;
}

export function Region() {
  const [catalogue, setCatalogue] = useState<RegionCatalogue | null>(null);
  const [selected, setSelected] = useState("");
  const [detail, setDetail] = useState<RegionDetail | null>(null);
  const [query, setQuery] = useState("");
  const [live, setLive] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    api.regions().then((data) => { if (!cancelled) { setCatalogue(data); setSelected(data.current?.code ?? "WLD"); setLive(data.live); } }).catch((e: unknown) => { if (!cancelled) setError(String(e)); });
    return () => { cancelled = true; };
  }, []);
  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    setDetail(null); setError(null);
    api.region(selected).then((data) => { if (!cancelled) setDetail(data); }).catch((e: unknown) => { if (!cancelled) setError(String(e)); });
    return () => { cancelled = true; };
  }, [selected]);
  useEffect(() => {
    if (window.location.hash.includes("section=region")) document.getElementById("electricity-region")?.scrollIntoView();
  }, []);
  const choose = async () => {
    setSaving(true); setError(null);
    try { const data = await api.setEnergy({ region: selected, live }); setCatalogue(data); setLive(data.live); }
    catch (e) { setError(String(e)); }
    finally { setSaving(false); }
  };
  const choices = catalogue?.countries.flatMap((c) => [{ code: c.code, name: c.name }, ...c.zones.map((z) => ({ ...z, name: `${c.name} > ${z.name}` }))]) ?? [];
  const filtered = choices.filter((c) => `${c.code} ${c.name}`.toLocaleLowerCase().includes(query.toLocaleLowerCase()));
  return <section className="section" id="electricity-region"><h2>Electricity region</h2>
    <p>Pick where this machine is. The tool never works it out. Yearly figures for every country are bundled; some regions also have a daily price or a live mix.</p>
    {catalogue && <><p role="status">In force: <strong>{catalogue.current ? `${catalogue.current.name} (${catalogue.current.code})` : "no region set"}</strong> · live data {catalogue.live ? "on" : "off"}</p>
      <RegionMap countries={catalogue.countries} selected={selected} current={catalogue.current?.code} select={setSelected} />
      <p className="muted small">Accent: zones or live data available. Neutral: yearly figures. Outline: selected. Dashed outline: in force.</p>
      <div className="region-picker"><div><label>Search regions by name or code<input type="search" value={query} onChange={(e) => setQuery(e.target.value)} /></label>
        <div className="region-list" aria-label="All electricity regions">{filtered.map((c) => <button key={c.code} type="button" aria-pressed={selected === c.code} onClick={() => setSelected(c.code)}>{c.name} <code>{c.code}</code>{catalogue.current?.code === c.code ? " (in force)" : ""}</button>)}{filtered.length === 0 && <p>No matching region.</p>}</div></div>
        <div>{detail ? <RegionPanel key={detail.region.code} detail={detail} country={catalogue.countries.find((c) => c.code === selected.split("/")[0])} actions={catalogue.actions} live={live} saving={saving} choose={() => void choose()} setLive={setLive} select={setSelected} /> : <Status loading={!error} error={null} />}</div>
      </div></>}
    <Status loading={!catalogue && !error} error={error} />
  </section>;
}
