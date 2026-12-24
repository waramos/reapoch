# Energy, electricity cost and carbon

`tt energy RUN [RUN ...]` estimates GPU energy, electricity cost and grid carbon emissions from what a run already records, with no location lookup. Network access is off unless you name a live price source, pick a region with a price zone, or turn on `energy.live` for generation data.

What has been run: the automated tests, and on 2026-11-17 the command against five runs recorded earlier on a Radeon RX 5700 XT and a Colab Tesla T4, where it gave the same GPU energy as integrating the samples by hand (0.0103 and 0.0088 kWh for two 10-epoch runs on the Radeon; 0.0040 to 0.0041 kWh for three 20-epoch runs on the T4). Not run: a machine with an Intel GPU, an Apple machine, Windows.

## What is measured and what is not

When a machine has a supported GPU power sensor (ADL on Windows AMD, hwmon on Linux AMD, or NVML on NVIDIA), the telemetry sampler records `gpu/power_w` in `metrics/system.jsonl` about every 2 seconds while the run is alive.

`tt energy` integrates `gpu/power_w` over time with the trapezoid rule. Two consecutive samples further apart than 10 seconds, or five times the run's median sample interval (whichever is larger), are treated as a gap: they are not integrated across, and their length is counted as time not covered. If a run has zero or one `gpu/power_w` sample, GPU energy is reported as not measured rather than zero.

Only the GPU is measured. The CPU, memory, disks, fans and cooling, the power supply's conversion losses, and anything outside the run's lifetime or across telemetry gaps are not measured.

Because `gpu/power_w` is sampled from the machine's GPU sensor whatever the run used, a CPU run records the GPU's idle draw. When a run's recorded backend is `cpu` (including a fallback to CPU), or when the backend was not verified (never recorded, or failed its device check), `tt energy`, `tt show` and `tt compare` label the figure as the GPU's draw while the run was alive and state in one line that the run itself did not use the GPU or that the tool cannot tell. In `--json`, `used_gpu` is `true`, `false` or `null`.

In `tt energy`, general statements about measurement, the carbon factor and rental fees are printed only when they apply to at least one run in the table.

## Rest of the machine

If you set `energy.other_watts` (or pass `--other-watts`), `tt energy` adds `other_watts * seconds_covered` to give a total energy figure. That rest-of-machine figure is your own constant estimate, not a measurement, and the output labels it as entered by the user.

## Electricity cost

If you set `energy.price_per_kwh` (or pass `--price`), `tt energy` multiplies the accounted kWh (GPU energy, plus entered rest-of-machine energy when set) by that tariff, labelled with `energy.currency` (`--currency`). A cloud or hardware rental fee is not an electricity cost.

## A region

Pick the machine's region once, without a location lookup:

```sh
tt region list London
tt region show GBR/13
tt region set GBR/13
tt energy latest --region DEU
```

Codes form a tree: `WLD` (world), `GBR` (country), `GBR/13` (London).
Country and exact zone names also work; codes ignore letter case. `tt region`
shows the setting in force, falling back to `energy.country`. `tt region set ""`
clears `energy.region`. Listing, showing and setting a region never fetch data.

| Where | Yearly mix and carbon | Live source, used when enabled | Price |
|---|---|---|---|
| World and every bundled country or territory | Ember, latest bundled year for that area | None by default | None by default |
| Great Britain's fourteen distribution regions | United Kingdom yearly figures | NESO, modelled for the distribution region; the country source covers Great Britain | Enter your own tariff |
| 28 European countries in the catalogue | Country yearly figures | Energy-Charts country data, Ireland included. Denmark has a price zone and no live mix: the service has no generation data for it | Energy-Charts' bidding zones |
| California's three CAISO hubs and New York's eleven NYISO zones | United States yearly figures | Whole operator area, not the chosen hub or zone | Operator day-ahead price |

Each quantity resolves independently up the tree and labels its actual level.
A country's zones do not make its yearly figures finer. A missing country mix
falls back to the world and says so. `tt region show CODE` prints the path, source
plan, yearly sources and attribution. Live-source names are bundled metadata,
not a claim that the service was contacted or is currently available. Duplicate
exact zone names select the first country in catalogue order; use a full code to
choose explicitly. Italian bidding codes retain provider capitalisation;
validation checks their upper-case form.

`energy.region` supplies carbon from its country and wins over `energy.country`,
which the account reports as ignored. An entered `energy.g_co2e_per_kwh` still
wins. With no explicit `energy.price_source`, a region's price zone uses the
existing price fetch and cache. An explicit source wins; `tt energy --price`
uses the entered price for that call. Regions without a price zone never
initiate a price fetch. `--region`, `--country` and `--intensity` override for
one energy account; an explicit country also overrides the configured region.
`energy.live` defaults to false. Turn it on to use the region’s live generation
source; `tt energy --live` and `--no-live` override it for one call.

## A live price

Instead of a price you type in, `tt` can use a published price that changes through the day. Nothing is fetched unless you name a source or pick a region with a price zone, and you name your own zone or tariff: the tool never works out where the machine is.

```sh
tt config set energy.price_source energy-charts:DK1
tt price
```

```text
Fraunhofer ISE Energy-Charts, DK1, 2026-11-18 (UTC): wholesale day-ahead price (not what a household pays: delivery, fees and taxes are not in it)
  mean      0.1592 EUR/kWh  (lowest 0.0953, highest 0.2170, 96 intervals)
  now       0.1765 EUR/kWh
  for cost  0.1592 EUR/kWh on average; a run is priced interval by interval
Fetched 2026-11-18 22:01 UTC. The day is complete and is not fetched again.
CC BY 4.0 (creativecommons.org/licenses/by/4.0) from Bundesnetzagentur | SMARD.de
```

### The five sources

None needs a key or an account.

| `energy.price_source` | Covers | What kind of price | Intervals | Licence or attribution |
|---|---|---|---|---|
| `energy-charts:ZONE`, such as `DE-LU`, `FR`, `AT`, `NL`, `SE3`, `NO1` | European bidding zones (Fraunhofer ISE's Energy-Charts) | wholesale day-ahead, EUR | 15 minutes or an hour | The service states it for each zone in its answer; `tt` keeps and prints it. For Germany it is CC BY 4.0, Bundesnetzagentur, SMARD.de. Some zones are for private use only. |
| `energinet:AREA`, such as `DK1`, `DK2`, `SE3`, `SE4`, `NO2`, `DE` | Denmark and its neighbours (Energinet, the Danish grid operator) | wholesale day-ahead, EUR | 15 minutes | CC BY 4.0; Source: Energinet (www.energidataservice.dk). Its own guide asks that an application installed on many machines does not use the service as its direct source, so the catalogue of regions points Denmark's zones at Energy-Charts instead; use a mirror for distributed installations. |
| `octopus-agile:PRODUCT:REGION`, such as `AGILE-24-10-01:A` | Great Britain: one supplier's Agile tariff, by region letter (A to P without I and O) | a retail tariff's unit rate, GBP | 30 minutes | Octopus Energy's public product API. No licence for passing the data on was found, so `tt` fetches it for you and does not redistribute it. |
| `nyiso:ZONE`, such as `N.Y.C.`, `HUD VL`, `WEST` | New York (NYISO) | wholesale day-ahead, USD | an hour | Source: NYISO |
| `caiso:NODE`, such as `TH_NP15_GEN-APND`, `TH_SP15_GEN-APND` | California (the grid operator's OASIS service): a trading hub or any pricing node | wholesale day-ahead, USD | an hour | Source: CAISO OASIS. The same caution about passing the data on applies. |

### Sources' terms

The data licence and permission for commercial reuse, a personal-only service,
a requirement for your own key, and a request against direct calls by distributed
applications are separate facts. The catalogue records them separately, checked
on 2026-11-18. `not confirmed` means no permission or restriction was established;
it must not be read as permission. They are what a reading of each provider's
pages found on that date, not legal advice. `tt price` shows them in short lines and in `--json`, including
when listing sources before one is chosen. A run's source plan and price account
keep the terms with their provenance.

| Provider | Licence | Commercial reuse | Personal-only service | Own key | Direct calls |
|---|---|---|---|---|---|
| Energy-Charts | CC BY 4.0 by default; prices CC BY only for its listed zones (including DE-LU, DK1, DK2); others private and internal use only | some | not confirmed | no | welcome (no objection found); cache replies, maximum two requests a minute per address |
| Energinet | CC BY 4.0 | yes | not confirmed | no | asks not to, for distributed applications |
| CAISO | own public-service terms, not an open licence | not confirmed | not confirmed | not confirmed | not confirmed; automation documented, excessive use restricted |
| NYISO | not confirmed | not confirmed | not confirmed | not confirmed | not confirmed |
| Octopus Agile | not confirmed | not confirmed | not confirmed | not confirmed | not confirmed; API made public for home automation |

`energy.use` remains a machine setting: `personal` by default, or `enterprise`.
Enterprise refuses a service recorded as personal-only; none is confirmed as
such today. Energinet is not a personal-only service restriction. Without a
mirror, personal installations may call it directly and see a mirror reminder;
enterprise installations require an effective mirror. The default supplies one
for DK1 and DK2.

### An optional static mirror

A mirror is a folder of public daily JSON files filled by a scheduled job.
The default `energy.mirror` is
`https://raw.githubusercontent.com/waramos/reapoch-energy-data/main`, used only
for `energinet:DK1` and `energinet:DK2`, the sources it carries. Other sources
contact their provider without trying the default mirror. The builder lives in
[reapoch-energy-data](https://github.com/waramos/reapoch-energy-data); this
repository contains only the reader.

Set a machine-wide base URL to try your own mirror for every source:

```sh
tt config set energy.mirror https://example.org/prices
```

Setting `energy.mirror` to an empty string disables the default. An explicitly
set URL applies to every source, including an explicit copy of the default URL.
Each lookup tries `<base>/v1/prices/<provider>/<encoded-zone>/<date>.json` first.
Only a missing file (HTTP 404) permits falling back to the provider, and never
for Energinet, which asks not to be called directly. Its missing-file error says
that the mirror has no file for the source and day and that Energinet asks not
to be called directly. Unreachable mirrors, invalid files, oversized replies
and redirects to another host fail without a direct provider request.
`tt price` reports the error and exits 1 if no cached intervals are available;
energy accounts retain cached intervals or report unavailable prices, using a
configured flat price where available. Existing retry rules still apply.

The reader checks date, zone, source, currency/kWh units, interval coverage,
metadata and terms before caching. Provenance records `origin: mirror`, the base
URL and original fetch time. The default is contacted only when an existing
price lookup for DK1 or DK2 needs a fetch: `tt price` with a selected source
(including one supplied by a configured region), or an energy account with a
selected price source or price-zone region and measured energy. Complete cached
days are reused; incomplete days follow the ordinary retry rules, and
`tt price --refresh` requests a new fetch. Offline and cache-only modes prevent
requests. SDK initialisation reads only the cache. Merely setting a mirror or
tracking a run causes no request. `energy.live` and `--live` continue to control
generation-mix requests separately; neither is needed for a selected price source.

The mirror host sees the public file path and requesting IP address, with no
training data, run identifiers, telemetry or account credentials. The reader was
checked once by hand against the live mirror on 2026-11-19: one day of DK2,
without a direct provider call. All other mirror checks use fakes only.

**A wholesale price is not a bill.** Four of the five are what electricity traded for the day before, without delivery, network fees, levies or taxes: a household usually pays two to four times as much. It can be negative, and a negative price is kept, so a cost can be negative. It is still useful: it moves with the hour, so it shows when a training is cheap to run. The Octopus price is a real tariff's unit rate, without the daily standing charge. On 2026-11-18 the service's figures with and without VAT were equal in all 48 half-hours fetched, so check it against a bill before relying on the tax.

To get closer to what you pay, enter what is added to each kWh:

```sh
tt config set energy.price_adder_per_kwh 0.12
```

It is added to every fetched price, in that price's currency, and each account says "plus the 0.12 per kWh you entered". It is your figure, not a measurement.

### How a run is priced

Cost is the energy of each stretch between two power samples times the price of the interval it falls in, summed, and not the run's energy times a daily mean. A training that runs through a cheap hour and an expensive one is priced for each. The rest-of-machine figure, when set, is priced the same way. Where a sample falls in no published interval, the day's mean is used, and the account says how much of the energy was priced by interval. The account also gives the mean price applied, the days and when each was fetched, and the attribution.

`energy.price_per_kwh` is still used when no source is set. With a source set it is the fallback for a day with no published price, and the account says the entered price was used. If the fallback is in another currency than the fetched price, or there is none, the cost is not computed and the account says why. `energy.currency` is ignored for a fetched price, which brings its own. `tt energy --price` uses the entered price for that call and leaves the source alone. A source that is mistyped in the settings is reported in the account and does not stop a command.

### When a price is fetched

- **Never**, unless `energy.price_source` is set, the region supplies a price zone, or `tt price --source` is given for one call.
- **Once for a day**, when a command first needs that day: `tt price`, or a cost in `tt energy`, `tt show`, `tt compare` or `tt sweep report` for a run with power samples on that day. A day whose every interval is on record is never fetched again. Days are UTC days.
- **Again after six hours** for a day the provider had only partly published. A UTC day's last hours belong to the next market day in Europe, which is published around 13:00 local time, so a morning fetch of today is followed by one more in the afternoon. A day and a half after a day has ended, what the provider has is taken as final.
- **Again after an hour** when the attempt failed, so that being offline does not make every command wait. A provider that answers, long after a day, that it has nothing for it is asked once a day at most.
- **Not at all** with `TT_OFFLINE=1` (also `true`, `yes`, `on`): the cache is used, and `tt price --refresh` does not fetch.

A fetch prints one line on stderr, such as `fetched the price of 2026-11-18 from Energinet`. A failed one prints why, and the command goes on with the fallback: a command that reads a run never fails because a price could not be had. A request waits 20 seconds at most, an answer over 2 MB is refused, and a provider that asks for a pause of more than five seconds is not waited for.

Prices are kept in the store under `cache/prices/`, one JSON file for each source (named by a hash of the source), written atomically, with a lock so that two commands do not fetch the same day twice. Each day holds its intervals (UTC start and end in Unix seconds, price per kWh, currency), when it was fetched, the provider, the kind of price, the licence text and whether it is complete; a failed attempt holds the time and the reason. Deleting the folder loses nothing but the prices.

`tt price` shows a day: `--date YYYY-MM-DD` for another day, `--source PROVIDER:ZONE` to look without changing settings, `--refresh` to fetch now, `--json` for the document in [json.md](json.md#price). An unknown provider or a malformed zone is a usage error that lists the providers. When no price can be had it says why, for example `tt price: CAISO OASIS answered: 1000 No data returned for the specified selection.`

What a fetch sends is in [privacy.md](privacy.md). [limits.md](limits.md) says which of this has run against the real services.

## Energy in `tt show` and `tt compare`

- `tt show RUN`: prints an `energy` block with the GPU energy (Wh alone below 0.0001 kWh, both kWh and Wh below 0.1 kWh, otherwise kWh), the share of the run covered by power samples, and (when `[energy]` settings allow) the entered rest-of-machine energy, total energy, cost and grams of CO2e, each labelled `measured`, `entered` or `table`. Runs with no `gpu/power_w` samples print `energy: not measured (no gpu/power_w samples)`. `--json` includes the same unrounded account under `energy`.
- `tt compare`: adds rows for GPU energy and (when `[energy]` settings allow) total energy and cost, plus a caution when some runs were measured and others were not. When every compared run declares the same primary metric with the same direction, `tt compare` also adds a row for GPU energy divided by improvement (the distance from the metric's first value to its best value). To keep numbers readable, it uses `kWh` when the median energy per unit of metric is at least `1000 Wh` and `Wh` otherwise, then scales the metric unit by a power of 10 (`delta = 10^-floor(log10(base))`, capped at `max(1, 10^floor(log10(median_improvement)))`) so the median figure sits near `[1, 10)` (for example, `Wh per 0.01 val/dice`). When the condition does not hold, no row is shown and one line says why. `--json` includes `energy` per run and `energy_per_improvement`.

## Carbon emissions and the bundled table

Carbon emissions are computed in grams of CO2e from the accounted kWh and a grid intensity factor in g CO2e/kWh:

- **Country lookup** (`energy.country` or `--country`): looks up an ISO 3166 alpha-3 code (in any letter case) or the exact English area name in `src/training_tracker/store/data/carbon_intensity.csv`, or `WLD` for the world.
- **Hand-entered factor** (`energy.g_co2e_per_kwh` or `--intensity`): wins over `energy.country` when both are configured.

The bundled CSV table was compiled on 2026-11-17 from Ember's "Yearly Electricity Data" (`release_generation_yearly_global.csv` published at `ember-energy.org`, licence CC BY 4.0). Each row holds the emissions intensity of total electricity generation in the latest year with a value (2022–2025 across countries). When the table is used, `tt energy` prints the attribution line:

```text
Carbon intensity: Ember, Yearly Electricity Data, <year>, CC BY 4.0
```

**Yearly average vs marginal emissions.** A factor from this table is a yearly average over all electricity generation in that country. It is not the same as the marginal emissions a training run causes, which depend on which power plants increase or reduce output at that hour and can be much higher or lower than the annual average.

## Where the electricity came from

Bundled `generation_mix.csv` holds the same areas and years as the carbon table:
coal, gas, other fossil, nuclear, hydro, wind, solar, bioenergy and other renewables.
Shares are normalised to sum to one and sorted by generation share. The account
allocates GPU energy (plus entered other-machine energy, if any) by these shares
and multiplies each source's energy by its own life-cycle intensity. Here
life-cycle means emissions attributed across the source's life rather than just
at the power station. Fossil, renewable and nuclear shares are reported separately.
A missing intensity on a positive share makes the total unknown with a reason.
A zero share contributes zero even if its intensity is missing; its source
emissions remain null.

A yearly national generation mix says nothing about the hour of a run, a place
inside the country, or imported electricity. Live data can describe the hours of a run
when you explicitly turn it on, as below.

The existing `emissions_g_co2e` is energy times the country's total-generation
intensity in `carbon_intensity.csv`, or an entered factor. `grid.emissions.g_co2e`
is the sum using individual source intensities and normalised shares. The tables
round separately, so the totals can differ slightly (tested within one per cent
for Germany and the world). With an entered intensity, `grid.emissions` instead
reports that entered total and says it is not the sum of the sources;
`grid.by_source` keeps the separate yearly allocation and attribution.

At first `init`, a configured region or country creates optional `grid.json`:
schema version 2 (version 1 is still read), Unix creation time, region path, independent source plans and
provenance, and the five relevant energy settings. Nothing is fetched. A failure
prints one warning without preventing training. Resume and continuation keep the
first record. Accounts use its region and country after settings change; explicit
energy options still win. Old runs without the file use current configuration.
A run that was recorded on another machine and brought here by `tt pull` or
`tt import` is in the same position when that machine had no region set: it is
given this machine's region, and the account says so in a line, because a rented
machine is seldom where your desk is. Name where it ran with
`tt energy RUN --region CODE`, or set the region on the machine that trains. A
region that came with such a run gives its carbon figure; its price is fetched only
if this machine has a region with a price zone set or `--region` names one.
The file travels with export and import and is covered by the trash seal like
other optional JSON documents. `tt verify` treats it like declarations and
provenance, which also have no individual creation-time hashes.


### A live generation mix

Choose your own region, then enable its live source:

```sh
tt region set GBR/13
tt config set energy.live true
tt grid
tt grid --region DEU --live --date 2026-11-18
tt energy latest --live
```

`tt grid` shows the mix now and the time-weighted mean of published intervals for
a UTC day, with yearly figures beside them. `--live` allows fetching for that call
and leaves the setting alone; the output says whether it fetched or used the cache.
With live off it shows yearly figures and setup guidance. `--refresh` refreshes an
incomplete day; a complete grid day is never fetched again, even with this flag.
`--json` returns the unrounded account. Region commands themselves never fetch.

| Source | Covers | Gives and time step | Intensity, basis and scope | Attribution |
|---|---|---|---|---|
| `neso:1` to `neso:18` | Great Britain; distribution regions 1–14, England 15, Scotland 16, Wales 17, Great Britain 18 | Generation shares, including imports; half-hours | Reported operational intensity of consumption, modelled by the provider. Regional figures are forecasts; national actual is preferred to forecast. | Source: NESO Carbon Intensity API, CC BY 4.0 |
| `energy-charts:cc` | The selected European country | Measured public production; 15 or 60 minutes | Estimated life-cycle intensity from yearly source factors; production, imports excluded | Source: Energy-Charts.info; CC BY 4.0 unless the response states another licence |
| `caiso:` | The California ISO operator’s whole area | Generation and CO2 rates; five minutes | Reported operational intensity of electricity serving load, imports included | Source: California ISO, Today's Outlook |
| `nyiso:` | The whole of New York state | Measured generation; five minutes | Estimated life-cycle intensity from yearly source factors; production, imports excluded | Source: NYISO |

Operational figures count emissions from running plants, rather than their
construction and the rest of their lives. Yearly figures and estimates from source
factors are life-cycle figures. They are different quantities, so comparisons
name their scope; a weighted total containing operational intervals and yearly
fallback explicitly says it includes both.

Production describes electricity generated inside the provider’s area.
Consumption describes electricity serving its users, accounting for flows in the
provider’s model. Neither is marginal emissions caused by the run. The origin of
imports and Other is unknown; estimates use the country’s overall yearly
intensity for both. A missing country source factor uses that source’s world
factor. The mix inside a smaller selected zone is not known. NYISO Dual Fuel is
counted as Gas, but those plants can burn gas or oil and the operator does not say
which. Charging, storage discharge, exports, load and derived series are omitted;
negative generation is zero. Retained shares are normalised to one.

Fetch timing, request limits, locking, failed-attempt backoff and `TT_OFFLINE`
follow [When a price is fetched](#when-a-price-is-fetched). The opt-in trigger is
`energy.live` or the call’s `--live`, rather than a price source. Requests use fixed
provider addresses and validated zones. American files cover two local days for
each UTC day. CAISO uses `current/` for the Pacific day in progress. Missing files
and unavailable old days fall back to yearly data in a run account; `tt grid`
reports an error when live was requested but no data is available.

The store keeps `cache/grid/`, one atomic JSON file per hashed source, containing
UTC intervals, shares, reported intensity and actual/forecast kind, optional
source intensities from CAISO’s emissions, fetch time, provider, basis, scope,
attribution, completeness and retry state. Unknown Energy-Charts series names
remain under Other and are listed as `other_names`. Deleting this cache only
loses fetched data.

For each stretch of power samples the account integrates the linearly varying
power across interval boundaries, including entered rest-of-machine power. It
uses live shares and intensity where available and yearly figures for uncovered
energy. `live_fraction` is the fraction of energy with live coverage. The top-level
carbon total uses an entered intensity first, otherwise the weighted live account
when at least half the energy has coverage, otherwise the yearly total intensity.
The grid block always keeps the yearly account for comparison. Source emissions
are unknown when a provider reports only a total intensity; they are calculated
when source factors or source emissions are available.

A run started with `tt run` records `mix.at_start` in optional `grid.json` only if
live is enabled and the current interval is already cached. `init` never opens a
connection. The account does not depend on this snapshot: it reads the hours of
the run from the cache, or fetches them when asked. These are optional additions;
older documents remain readable.

## Settings

The `[energy]` settings describe your machine and where it sits, so they are machine settings: set them in your global `config.toml` or an approved `tt.local.toml`, never a committed `tt.toml`.

```sh
tt config set energy.other_watts 120
tt config set energy.price_per_kwh 0.25
tt config set energy.currency GBP
tt config set energy.country GBR
tt config set energy.g_co2e_per_kwh 180
```

Any of these can be overridden for a single call with `--other-watts`, `--price`, `--currency`, `--country` and `--intensity`. `--json` writes strict JSON with unrounded numbers (with units in the key names), provenance labels (`measured`, `entered`, `table`), `used_gpu` (`true`, `false` or `null`), the settings sources (`option` or `configuration`) and a `model_card` block. On errors, `tt energy --json` follows the read-command JSON error contract ([json.md](json.md#errors)).

## Sensors and continued runs

Energy output names the recorded sensor: NVML (NVIDIA), the amdgpu hwmon power file on Linux, or ADL on Windows. `metrics/system.jsonl` now has an optional `sensor` probe name on power samples. Older samples say `not recorded`; the backend is never used to guess it. No samples means `none`. All figures remain **GPU only, not wall power**.

`tt energy` also lists stages from complete `run_start`, `resume` and `run_end` event histories. Energy is counted inside those stretches only, so stages sum to the run total. A pair of samples that reaches past the start or the end of a stretch counts for the part inside it, with the power between the two samples taken as a straight line; nothing is extrapolated beyond the first or the last sample, so the second or so before the first reading is time not covered. (Until 2026-11-18 such a pair was left out whole, which lost up to one sampling interval at each end of a stretch and measured a run of a few seconds as nothing.) Incomplete histories retain the whole-sample integration and return an empty stages list. Sampling stops with the process, so normally there are no samples during a stopped run's wait. Power alone cannot distinguish training from other GPU work.

## In the dashboard

A run's Energy tab shows its measured GPU energy, any entered rest-of-machine
estimate, electricity cost and carbon, with coverage, source shares, source
emissions and attribution. Live mixes retain the yearly comparison and explain
uncovered energy; entered carbon factors remain separate from source emissions.
Cached price and live-mix intervals appear through the run, with its span marked.
The tab refreshes every 30 seconds while an opened run is running.

Settings has an Electricity region map and a searchable list, including zones
and countries too small to appear on the map. Each choice shows the level of its
yearly mix, carbon and price, its providers and the live fetch plan. With
`tt serve --allow-actions` the picker writes the global region and live setting;
otherwise it gives commands to copy. Local settings can still take precedence.
The tool never works out the machine's location.

The dashboard reads cached prices and mixes only, even when live data is enabled.
A terminal command such as `tt price` or `tt grid` is what fetches them. An open
browser tab never fetches from an electricity provider.
