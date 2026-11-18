# Energy, electricity cost and carbon

`tt energy RUN [RUN ...]` estimates GPU energy, electricity cost and grid carbon emissions from what a run already records, with no location lookup. Network access is off unless you explicitly name a live price source.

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

## A live price

Instead of a price you type in, `tt` can use a published price that changes through the day. Nothing is fetched unless you name a source, and you name your own zone or tariff: the tool never works out where the machine is.

```sh
tt config set energy.price_source energinet:DK1
tt price
```

```text
Energinet, DK1, 2026-11-18 (UTC): wholesale day-ahead price (not what a household pays: delivery, fees and taxes are not in it)
  mean      0.1592 EUR/kWh  (lowest 0.0953, highest 0.2170, 96 intervals)
  now       0.2096 EUR/kWh
  for cost  0.1592 EUR/kWh on average; a run is priced interval by interval
Fetched 2026-11-18 16:32 UTC. The day is complete and is not fetched again.
CC BY 4.0; Source: Energinet (www.energidataservice.dk)
```

### The four sources

None needs a key or an account.

| `energy.price_source` | Covers | What kind of price | Intervals | Licence or attribution |
|---|---|---|---|---|
| `energy-charts:ZONE`, such as `DE-LU`, `FR`, `AT`, `NL`, `SE3`, `NO1` | European bidding zones (Fraunhofer ISE's Energy-Charts) | wholesale day-ahead, EUR | 15 minutes or an hour | The service states it for each zone in its answer; `tt` keeps and prints it. For Germany it is CC BY 4.0, Bundesnetzagentur, SMARD.de. Some zones are for private use only. |
| `energinet:AREA`, such as `DK1`, `DK2`, `SE3`, `SE4`, `NO2`, `DE` | Denmark and its neighbours (Energinet, the Danish grid operator) | wholesale day-ahead, EUR | 15 minutes | CC BY 4.0; Source: Energinet (www.energidataservice.dk) |
| `octopus-agile:PRODUCT:REGION`, such as `AGILE-24-10-01:A` | Great Britain: one supplier's Agile tariff, by region letter (A to P without I and O) | a retail tariff's unit rate, GBP | 30 minutes | Octopus Energy's public product API. No licence for passing the data on was found, so `tt` fetches it for you and does not redistribute it. |
| `caiso:NODE`, such as `TH_NP15_GEN-APND`, `TH_SP15_GEN-APND` | California (the grid operator's OASIS service): a trading hub or any pricing node | wholesale day-ahead, USD | an hour | Source: CAISO OASIS. The same caution about passing the data on applies. |

**A wholesale price is not a bill.** Three of the four are what electricity traded for the day before, without delivery, network fees, levies or taxes: a household usually pays two to four times as much. It can be negative, and a negative price is kept, so a cost can be negative. It is still useful: it moves with the hour, so it shows when a training is cheap to run. The Octopus price is a real tariff's unit rate, without the daily standing charge. On 2026-11-18 the service's figures with and without VAT were equal in all 48 half-hours fetched, so check it against a bill before relying on the tax.

To get closer to what you pay, enter what is added to each kWh:

```sh
tt config set energy.price_adder_per_kwh 0.12
```

It is added to every fetched price, in that price's currency, and each account says "plus the 0.12 per kWh you entered". It is your figure, not a measurement.

### How a run is priced

Cost is the energy of each stretch between two power samples times the price of the interval it falls in, summed, and not the run's energy times a daily mean. A training that runs through a cheap hour and an expensive one is priced for each. The rest-of-machine figure, when set, is priced the same way. Where a sample falls in no published interval, the day's mean is used, and the account says how much of the energy was priced by interval. The account also gives the mean price applied, the days and when each was fetched, and the attribution.

`energy.price_per_kwh` is still used when no source is set. With a source set it is the fallback for a day with no published price, and the account says the entered price was used. If the fallback is in another currency than the fetched price, or there is none, the cost is not computed and the account says why. `energy.currency` is ignored for a fetched price, which brings its own. `tt energy --price` uses the entered price for that call and leaves the source alone. A source that is mistyped in the settings is reported in the account and does not stop a command.

### When a price is fetched

- **Never**, unless `energy.price_source` is set (or `tt price --source` is given for one call).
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
