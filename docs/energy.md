# Energy, electricity cost and carbon

`tt energy RUN [RUN ...]` estimates GPU energy, electricity cost and grid carbon emissions from what a run already records, with no network calls and no location lookup.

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

`tt energy` also lists stages from complete `run_start`, `resume` and `run_end` event histories. Only pairs of samples inside the same stretch are integrated, so stages sum to the run total. Incomplete histories retain the previous whole-sample integration and return an empty stages list. Sampling stops with the process, so normally there are no samples during a stopped run's wait. Event boundaries can exclude waiting samples; power alone cannot distinguish training from other GPU work. Intervals crossing stage boundaries are excluded, without extrapolating to the boundaries.
