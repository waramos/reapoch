import { useEffect, useState } from "react";
import { api, type ElectricitySource, type EnergyCurve, type EnergyResponse } from "./api";
import { ELECTRICITY_COLORS } from "./colors";
import { fmtNum, fmtTime } from "./format";
import { Section, Status } from "./ui";

// A short run uses fractions of a watt-hour and emits thousandths of a gram. Such numbers
// are written out with the digits that mean something, never as 2.4e-4.
export const plain = (value: number, digits = 4): string => {
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  const magnitude = Math.floor(Math.log10(Math.abs(value)));
  const decimals = Math.min(Math.max(0, digits - 1 - magnitude), 12);
  const text = value.toFixed(decimals);
  return text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text;
};
export const energyText = (kwh: number | null | undefined): string =>
  kwh == null ? "—" : Math.abs(kwh) < 1 ? `${plain(kwh * 1000)} Wh` : `${plain(kwh)} kWh`;
export const carbonText = (grams: number | null | undefined) => grams == null ? "—" :
  Math.abs(grams) >= 1000 ? `${plain(grams / 1000)} kg CO₂e` : `${plain(grams, 3)} g CO₂e`;
const percent = (share: number) => `${(share * 100).toFixed(1)} %`;

export function MixBar({ sources, label, thin = false }: { sources: ElectricitySource[]; label: string; thin?: boolean }) {
  const rows = sources.filter((r) => r.share > 0).sort((a, b) => b.share - a.share);
  const total = rows.reduce((sum, row) => sum + row.share, 0);
  return <div className={`electricity-bar${thin ? " thin" : ""}`} role="img" aria-label={label}>
    {rows.map((row) => <span key={row.source} data-source={row.source} title={`${row.source}: ${percent(row.share)}`}
      style={{ width: `${row.share / total * 100}%`, background: ELECTRICITY_COLORS[row.source] ?? ELECTRICITY_COLORS.Other }} />)}
  </div>;
}

export function EnergyCharts({ curve }: { curve: EnergyCurve }) {
  const [start, end] = curve.window;
  const x = (stamp: number) => 40 + (stamp - start) / (end - start) * 720;
  const shade = <rect x={x(Math.max(start, curve.run[0]))} width={Math.max(0, x(Math.min(end, curve.run[1])) - x(Math.max(start, curve.run[0])))} y={10} height={130} fill="var(--accent)" opacity={0.12} />;
  const times = <><text x={40} y={165}>{fmtTime(start)}</text><text x={760} y={165} textAnchor="end">{fmtTime(end)}</text></>;
  const prices = curve.price?.intervals ?? [];
  const low = Math.min(...prices.map((r) => r[2]));
  const high = Math.max(...prices.map((r) => r[2]));
  const yPrice = (value: number) => 130 - (value - low) / (high - low || 1) * 110;
  const mixes = curve.mix?.intervals ?? [];
  const peak = Math.max(1, ...mixes.map((r) => r[3] ?? 0));
  return <>
    {prices.length > 0 && <figure className="chart-card"><figcaption>Published price · {curve.price!.currency}/kWh · {curve.price!.source} · {curve.price!.kind}</figcaption>
      <svg viewBox="0 0 800 175" role="img" aria-label="Published price through the run; shaded area is the run's span">
        {shade}{prices.map(([a, b, value], i) => <path key={a} d={`M ${x(a)} ${yPrice(value)} H ${x(b)}${i + 1 < prices.length && prices[i + 1][0] === b ? ` V ${yPrice(prices[i + 1][2])}` : ""}`} fill="none" stroke="var(--accent)" strokeWidth={2}><title>{`${fmtTime(a)}: ${value} ${curve.price!.currency}/kWh`}</title></path>)}
        <text x={2} y={20}>{fmtNum(high)}</text><text x={2} y={135}>{fmtNum(low)}</text>{times}
      </svg><p className="muted small">Shading marks the run. Published prices exclude any entered adder; the account above includes it.</p></figure>}
    {mixes.length > 0 && <figure className="chart-card"><figcaption>Live mix · {curve.mix!.source} · shares and carbon intensity</figcaption>
      <svg viewBox="0 0 800 175" role="img" aria-label="Electricity sources through the run, carbon intensity line in g CO2e/kWh">
        {shade}{mixes.map(([a, b, shares, intensity]) => {
          let offset = 0;
          return <g key={a}>{Object.entries(shares).map(([source, share]) => {
            const y = 140 - (offset + share) * 120; offset += share;
            return <rect key={source} x={x(a)} y={y} width={x(b) - x(a)} height={share * 120} fill={ELECTRICITY_COLORS[source] ?? ELECTRICITY_COLORS.Other}><title>{`${source}: ${percent(share)} · ${fmtTime(a)}`}</title></rect>;
          })}{intensity != null && <path d={`M ${x(a)} ${140 - intensity / peak * 120} H ${x(b)}`} stroke="var(--text)" strokeWidth={2}><title>{`${fmtNum(intensity)} g CO₂e/kWh`}</title></path>}</g>;
        })}<text x={2} y={20}>100%</text><text x={760} y={12} textAnchor="end">{fmtNum(peak)} g CO₂e/kWh</text>{times}
      </svg><p className="small muted">Carbon intensity: line, right scale. Gaps mean no cached intervals. Source colours match the table above.</p></figure>}
  </>;
}

export function EnergyView({ data }: { data: EnergyResponse }) {
  const { account: a, settings, curve } = data;
  const g = a.grid;
  const reason = `${a.status}: ${a.reason ?? "energy was not measured"}`;
  // A figure that could not be worked out reads "not computed"; how to get it goes underneath, not in the headline.
  const noPrice = a.live_price ? (a.live_price.problem ?? a.price_description) : "not computed";
  const noCarbon = g?.emissions.reason ?? "not computed";
  const intervalKinds = Object.entries(g?.emissions.intervals ?? {}).filter(([, count]) => count > 0).map(([kind, count]) => `${count} ${kind} intervals`).join(", ");
  const carbonKind = a.labels.carbon_intensity === "entered" ? "Intensity entered by the user" :
    a.labels.carbon_intensity === "live" ? `${g?.emissions.method}; ${g?.emissions.scope}; ${g?.emissions.basis ?? ""}; ${intervalKinds}` :
    a.carbon_table ? `Yearly average for ${a.carbon_table.area} (${a.carbon_table.year}), life-cycle` : g?.emissions.method;
  const provenance = [...(g?.provenance ?? []), ...Object.entries(a.live_price?.days ?? {}).map(([day, entry]) => ({ ...entry, day, what: "electricity price", level: "zone" }))];
  return <>
    <Section title="Energy"><div className="energy-figures">
      <div><h3>Energy</h3><strong>{a.measured ? energyText(a.total_energy_kwh ?? a.gpu_energy_kwh) : reason}</strong>
        {a.measured && <p>GPU measured: {energyText(a.gpu_energy_kwh)} ({a.sensor}), {a.coverage_ratio == null ? "coverage unknown" : `${percent(a.coverage_ratio)} of the run covered`}</p>}
        {a.other_power_w != null && <p>Rest of the machine: {energyText(a.other_energy_kwh)} at {fmtNum(a.other_power_w)} watts, entered</p>}</div>
      <div><h3>Cost</h3><strong>{a.cost == null ? (!a.measured ? reason : noPrice) : `${Number(a.cost.toPrecision(4))} ${a.currency ?? "(currency not set)"}`}</strong>
        {a.price_per_kwh != null && <p>Mean price applied: {Number(a.price_per_kwh.toPrecision(4))} {a.currency}/kWh ({a.labels.price_per_kwh})</p>}
        {a.cost == null && a.measured && !a.live_price && <p>No price is set. With your own tariff: <code>tt config set energy.price_per_kwh 0.25</code></p>}
        {a.price_description && <p>{a.price_description}</p>}</div>
      <div><h3>Carbon</h3><strong>{a.emissions_g_co2e == null ? (!a.measured ? reason : noCarbon) : carbonText(a.emissions_g_co2e)}</strong>
        {a.emissions_g_co2e == null && a.measured && !g?.emissions.reason && <p>No region is set. Choose one in Settings, or: <code>tt region set CODE</code></p>}
        {a.carbon_intensity_g_co2e_per_kwh != null && <p>{fmtNum(a.carbon_intensity_g_co2e_per_kwh)} g CO₂e/kWh · {carbonKind}</p>}</div>
    </div></Section>
    <Section title="Where the electricity came from">
      {g ? <><p className="energy-description">{a.mix_description}</p>
        <MixBar sources={g.by_source} label="Run electricity sources" />
        {g.mix.status !== "yearly" && g.yearly && <><p>Yearly mix for comparison (life-cycle)</p><MixBar sources={g.yearly.by_source} label="Yearly electricity sources for comparison" thin /></>}
        <table><thead><tr><th>Source</th><th>Share</th><th>Energy</th><th>Emissions</th></tr></thead><tbody>
          {[...g.by_source].sort((a, b) => b.share - a.share).map((r) => <tr key={r.source}><td><span className="source-swatch" style={{ background: ELECTRICITY_COLORS[r.source] ?? ELECTRICITY_COLORS.Other }} />{r.source}</td><td>{percent(r.share)}</td><td>{energyText(r.kwh)}</td><td>{carbonText(r.g_co2e)}</td></tr>)}
        </tbody></table><p>{Object.entries(g.shares).map(([kind, share]) => `${kind}: ${percent(share)}`).join(" · ")}</p>
      </> : <p>No region set; choose a region to see the electricity sources.</p>}
    </Section>
    {curve && (curve.price || curve.mix) && <Section title="Through the run"><EnergyCharts curve={curve} /></Section>}
    <Section title="Where these figures come from">
      <table><thead><tr><th>What</th><th>Provider</th><th>Level</th><th>Period</th><th>Fetched when</th><th>Licence or attribution</th></tr></thead><tbody>
        {provenance.map((p, i) => <tr key={i}><td>{p.what ?? "live mix"}</td><td>{p.provider}</td><td>{p.level ?? g?.mix.level}</td><td>{p.day ?? p.year ?? "—"}</td><td>{p.fetched_at ? fmtTime(p.fetched_at) : p.retrieved ?? "bundled with the tool"}</td><td>{p.attribution ?? p.licence ?? "—"}</td></tr>)}
      </tbody></table>
      {Object.entries(a.statements).filter(([, text]) => text).map(([key, text]) => <p key={key}>{text}</p>)}
      {a.hints.map((text) => <p key={text}>{text}</p>)}
    </Section>
    {!g && !settings.region && !settings.country && !settings.price_source && settings.price_per_kwh == null && <div className="notice">Setting a region shows the yearly electricity mix and carbon, and cached prices or live mixes where available. <code>tt region set CODE</code> · <a href="#/settings?section=region">Electricity region in Settings</a></div>}
  </>;
}

export function EnergyTab({ id, running }: { id: string; running: boolean }) {
  const [data, setData] = useState<EnergyResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setData(null); setError(null);
    const fetch = () => api.energy(id).then((value) => { if (!cancelled) { setData(value); setError(null); } })
      .catch((e: unknown) => { if (!cancelled) setError(String(e)); });
    void fetch();
    const timer = running ? window.setInterval(fetch, 30000) : null;
    return () => { cancelled = true; if (timer != null) window.clearInterval(timer); };
  }, [id, running]);
  return <>{error && <Status loading={false} error={error} />}{data ? <EnergyView data={data} /> : !error && <Status loading error={null} />}</>;
}
