# Third-party notices

Reapoch redistributes a small amount of third-party material. This
file lists each item, its version, who holds the copyright and the terms it is
used under.

The Python package has no runtime dependencies, so nothing is bundled into the
Python code itself. Three things are redistributed:

1. the JavaScript and CSS libraries compiled into the built dashboard,
2. colour maps and palettes whose colour values appear in the source, and
3. tables and interface definitions re-typed from what hardware vendors publish.

## 1. Software bundled in the dashboard

The built dashboard is committed under `src/training_tracker/server/static/`
and ships inside the Python package, so that users never need Node. Vite
compiles it from `web/`, and the files in `assets/` contain the packages below
at the versions pinned in `web/package-lock.json`.

| Package | Version | Licence | Copyright holder |
| --- | --- | --- | --- |
| React (`react`) | 18.3.1 | MIT | Facebook, Inc. and its affiliates |
| React DOM (`react-dom`) | 18.3.1 | MIT | Facebook, Inc. and its affiliates |
| Scheduler (`scheduler`) | 0.23.2 | MIT | Facebook, Inc. and its affiliates |
| uPlot (`uplot`) | 1.6.32 | MIT | Leon Sorokin |
| Iconoir (`iconoir-react`), the icons the dashboard uses | 7.12.2 | MIT | Luca Burgio (icon set); Daniel Martin (React package) |
| Vite (`vite`), module-preload helper only | 5.4.21 | MIT | VoidZero Inc. and Vite contributors |

Facebook, Inc. has since been renamed Meta Platforms, Inc.; the name above is
the one in the licence files of these releases. The React banners inside the
bundle refer to "the LICENSE file in the root directory of this source tree".
That licence is reproduced here.

The development tools listed in `web/package.json` (TypeScript, the Vite React
plugin and the type packages) are used to build the dashboard and are not
redistributed. The exception is a few lines of helper code that the build
writes into the bundle: from esbuild 0.21.5 (MIT, Copyright (c) 2020 Evan
Wallace) and from @rollup/plugin-commonjs as bundled in Vite (MIT, Copyright
(c) 2019 RollupJS Plugin Contributors).

### React 18.3.1

Source: <https://github.com/facebook/react>

```text
MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### React DOM 18.3.1

Source: <https://github.com/facebook/react>

```text
MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Scheduler 0.23.2

Source: <https://github.com/facebook/react>. Installed as a dependency of
React DOM.

```text
MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### uPlot 1.6.32

Source: <https://github.com/leeoniya/uPlot>. Both the script and the style
sheet of uPlot are part of the bundle.

```text
The MIT License (MIT)

Copyright (c) 2022 Leon Sorokin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

### Iconoir 7.12.2

Source: <https://github.com/iconoir-icons/iconoir>. Only the icons the
dashboard imports are in the bundle. The icon set and its React package carry
the same licence text under two copyright lines; both are given.

```text
MIT License

Copyright (c) 2021 Luca Burgio
Copyright (c) 2021 Daniel Martin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Vite 5.4.21

Source: <https://github.com/vitejs/vite>. Vite is the build tool. The only
Vite code in the bundle is the short module-preload helper that it adds to the
entry script.

```text
MIT License

Copyright (c) 2019-present, VoidZero Inc. and Vite contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Colour maps and palettes

No code was copied for these. What the project uses is a handful of colour
values, written out in `src/training_tracker/analysis/__init__.py`,
`src/training_tracker/settings.py`, `src/training_tracker/report/page.py` and
`web/src/`. Their designers are
acknowledged here, and the terms are given where there are any.

### viridis, magma, inferno and plasma

These perceptually uniform colour maps were created for Matplotlib by Stéfan
van der Walt and Nathaniel J. Smith, with Eric Firing for viridis. The authors
released them under the CC0 1.0 public-domain dedication
(<https://creativecommons.org/publicdomain/zero/1.0/>). The Python code
interpolates between five colours sampled from `viridis` and `magma` and seven
from `inferno` and `plasma`; the dashboard interpolates between seven sampled
from each of the four.

Source: <https://bids.github.io/colormap/>

### cividis

The `cividis` map, in the dashboard and in the Python code, interpolates
between seven colours sampled from cividis, a variant of viridis adjusted for colour-vision deficiency by Jamie R.
Nuñez, Christopher R. Anderton and Ryan S. Renslow, "Optimizing colormaps with
consideration for color vision deficiency to enable accurate interpretation of
scientific data", PLoS ONE 13(7), 2018.

Source: <https://doi.org/10.1371/journal.pone.0199239>

### Maps and themes made for this project

The dashboard's `greys` map, its three diverging maps (`blue-orange`,
`blue-red`, `purple-green`) and its preset themes are colour values chosen for
this project. `blue-orange` is built around the blue and orange of the
Okabe-Ito palette below.

### Okabe-Ito palette

The colours used to tell series, runs and classes apart come from the
colour-blind-safe palette by Masataka Okabe and Kei Ito, "Color Universal
Design (CUD): How to make figures and presentations that are friendly to
colorblind people" (2002, revised 2008).

Source: <https://jfly.uni-koeln.de/color/>

### Paul Tol's colour schemes

The `tol-bright` and `tol-muted` series palettes are the "bright" and "muted"
qualitative schemes by Paul Tol, and two colours of the "muted" scheme
(`#882255` and `#44AA99`) are also used on their own.

Source: <https://personal.sron.nl/~pault/>

### Tableau 10 palette

The `tableau` series palette is the set of ten categorical colours designed by
Maureen Stone and colleagues at Tableau Software and introduced with Tableau
10. The values are those published as `schemeTableau10` in d3-scale-chromatic.

Source: <https://github.com/d3/d3-scale-chromatic>

### ColorBrewer

The `diverging` colour map uses five colours of the ColorBrewer `RdBu` scheme,
ordered from blue (low) to red (high).

This product includes color specifications and designs developed by Cynthia
Brewer (<http://colorbrewer.org/>).

```text
Apache-Style Software License for ColorBrewer software and ColorBrewer Color Schemes

Copyright (c) 2002 Cynthia Brewer, Mark Harrower, and The Pennsylvania State University.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
```

## 3. Tables and interface definitions from hardware vendors

No vendor library is bundled: NVML, ADL and the Windows performance counters
are loaded from the user's own driver. What the source holds is a small amount
of published reference material, typed out again.

### AMD TheRock GPU target table

`src/training_tracker/envs/gpu_targets.py` holds the Windows GPU targets and
product names from the tables in TheRock's `RELEASES.md` and
`SUPPORTED_GPUS.md`, as they stood on the date given in that file.

Source: <https://github.com/ROCm/TheRock>

```text
MIT License

Copyright (c) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### AMD Display Library (ADL) definitions

`src/training_tracker/probes/gpu_adl.py` holds the sensor numbers of
`ADL_PMLOG_SENSORS` and the layout of the adapter structure, from
`adl_defines.h` and `adl_structures.h` of the ADL SDK.

Source: <https://github.com/GPUOpen-LibrariesAndSDKs/display-library>

```text
Copyright (c) 2016 - 2022 Advanced Micro Devices, Inc. All rights reserved.

MIT LICENSE:
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### NVIDIA Management Library (NVML) interface

`src/training_tracker/probes/gpu_nvml.py` calls NVML by the function names,
structure layouts and constants that NVIDIA publishes in `nvml.h`. No text of
that header is in the source.

## 4. Data tables

### Ember Yearly Electricity Data

Two tables come from `release_generation_yearly_global.csv` in Ember's "Yearly
Electricity Data", compiled on 2026-11-17 by `scripts/build_grid_tables.py`:

- `src/training_tracker/store/data/carbon_intensity.csv` holds each country's
  latest available annual electricity generation emissions intensity
  (`g_co2e_per_kwh`), plus `WLD` for the world.
- `src/training_tracker/store/data/generation_mix.csv` holds, for the same
  country and year, each kind of generation with its share of generation and
  its own emissions intensity.

Source: <https://ember-energy.org>

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
<https://creativecommons.org/licenses/by/4.0/>.

### Region index

`src/training_tracker/store/data/regions.json` is this project's own index of
country and zone codes, zone names and the name of the live source each one
uses. It holds no figures from those sources: live figures are fetched only
when the user turns them on, and are never redistributed with the package.

## Keeping this file current

- When a dependency in `web/package.json` is added, removed or upgraded,
  rebuild the dashboard and update section 1 from the licence files under
  `web/node_modules/`.
- When a colour map or palette is added, record its source and its terms in
  section 2, and name the source in a comment beside the colour values.
- When a table or an interface definition is taken from a vendor's published
  source, record the source and its terms in section 3.
- When a data file is added or updated, record its source and licence in
  section 4.
