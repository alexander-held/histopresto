<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo.svg" alt="histopresto" width="420">
</picture>

**This is an R&D project: implementations and interfaces may change frequently.**

Fast fits of HistFactory models (pyhf workspaces), in JavaScript and in Python with a C kernel.
Both implementations use the same algorithm: sparse per-sample evaluation of the model, an analytic
gradient, a quasi-Newton minimizer with box bounds, and the covariance from finite differences of
the gradient. They agree with each other to rounding and are tested against pyhf.

**[Try it in the browser](https://alexander-held.github.io/histopresto/)**: load one or several pyhf
workspaces and fit them. Everything runs in the browser; nothing is uploaded.

| Layer | Where | What |
|---|---|---|
| Core | `js/core` (`@histopresto/core`), `python` (`histopresto`) | workspace parsing and combination, model, likelihood and gradient, minimization, fits, scans, ranking, CLs limits, significance, yields |
| Visualization | `js/viz` (`@histopresto/viz`) | SVG figures: pulls, correlations, ranking, data/MC, likelihood scans of one and two parameters, CLs scan |
| Website | `js/app` | static page that fits workspaces in the browser and shows these figures |
| Tests | `tests` | both cores against reference numbers from pyhf, and against each other |

The Python core needs only numpy; the JavaScript core has no dependencies. The visualization takes
plain numbers and names, not objects of the core.

## Python

```
pip install ./python   # needs a C compiler at install time, nothing at run time
```

```python
import pathlib
import histopresto
from histopresto import infer

model = histopresto.Model(histopresto.parse_workspace(pathlib.Path("workspace.json").read_text()))
lik = model.likelihood(model.observed)
fit = infer.fit(model, lik)                  # fit.pars, fit.unc, fit.cov, fit.twice_nll, fit.status
limit = infer.limit(model, lik, fit)         # limit.observed, limit.expected
z = infer.significance(model, lik, fit)      # z.z, z.z_expected, z.p0
scan = infer.scan(model, lik, fit, model.poi_index, infer.linspace(0, 3, 25))   # scan.intervals: 68.3% and 95%
grid = infer.scan2d(model, lik, fit, [0, 1], infer.linspace(0, 3, 15), infer.linspace(-2, 2, 15))  # grid.twice_delta_nll[i][j]
top = [r.index for r in infer.approximate_impacts(model, fit)[:10]]   # leading nuisance parameters, from the covariance
ranking = infer.ranking(model, lik, fit, top)                         # their impact on the POI from fits
yields = infer.yields(model, fit.pars, fit)                           # per channel, sample and bin, with uncertainties
asimov = model.likelihood(model.expected_data(model.init))            # fit Asimov instead of observed data
```

`Model(workspace, measurement_index=0, poi=None, poi_bounds=None)` selects the measurement and can
replace its parameter of interest and the range of that parameter. `combine_workspaces` joins parsed
workspaces into one:

```python
parts = [{"name": f, "workspace": histopresto.parse_workspace(pathlib.Path(f).read_text())} for f in ("a.json", "b.json")]
combined = histopresto.combine_workspaces(parts)   # combined["notes"] lists settings that differed
model = histopresto.Model(combined)
```

A channel may be in one workspace only. Measurements with the same name are merged; where the
workspaces configure a parameter differently, the first one counts.

The kernel (`python/src/histopresto/kernel.c`) is built by scikit-build-core as a shared library and
loaded with ctypes. Linux and macOS only so far.

## JavaScript

```js
import fs from "node:fs";
import { Model, infer, num, parseWorkspace } from "@histopresto/core";

const model = new Model(parseWorkspace(fs.readFileSync("workspace.json", "utf8")));
const lik = model.likelihood(model.observed);
const fit = await infer.fit(model, lik);               // fit.pars, fit.unc, fit.cov, fit.twiceNll, fit.status
const limit = await infer.limit(model, lik, fit);      // limit.observed, limit.expected
const z = await infer.significance(model, lik, fit);   // z.z, z.zExpected, z.p0
const scan = await infer.scan(model, lik, fit, model.poiIndex, num.linspace(0, 3, 25));   // scan.intervals
const top = infer.approximateImpacts(model, fit).slice(0, 10).map((r) => r.index);
const ranking = await infer.ranking(model, lik, fit, top);
const yields = infer.yields(model, fit.pars, fit);
```

The functions are those of the Python package with camelCase names. Those that run fits are `async`,
and optional settings are passed as an object: `new Model(ws, 0, { poi, poiBounds })`,
`infer.fit(model, lik, { init, fixed })`, `infer.scan(..., { neighbors: true })`.
`combineWorkspaces` takes the same list as in Python.

The packages are ES modules and are not published to npm yet; inside this repository they resolve
through npm workspaces. `js/viz/README.md` describes the figures.

## Expressions

Workspaces may scale samples by functions of parameters, in the format of
[pyhf PR 2717](https://github.com/scikit-hep/pyhf/pull/2717) (not merged, so the format can still
change): a `purefunc` modifier names a function that a top-level `bindings` list defines.

```json
"modifiers": [{"name": "k_ggF", "type": "purefunc"}],
...
"bindings": [{"names": ["k_ggF", "k_VBF"], "expression": "(kappa_g**2, sqrt(kappa_V) + k_ggF / 10)", "language": "sympy"}]
```

- Symbols that are not bindings become unconstrained parameters (start 1, range 0 to 10), configured
  like any other in the measurement.
- Bindings that no modifier uses are ignored and add no parameters.
- Bindings may refer to each other in any order as long as there is no cycle.
- Expressions are parsed without sympy. Supported are numbers, `pi`, `E`, `+ - * / **`, parentheses
  and `sqrt exp log ln sin cos tan tanh asin acos atan sinh cosh Abs`.
- The gradient is exact: reverse-mode differentiation of the compiled expressions.

## Constraint of staterror modifiers

pyhf constrains `staterror` with a Gaussian, HistFactory typically with a Poisson. A top-level
`staterror_constraints` object, as written by
[statmodel-converters](https://github.com/alexander-held/statmodel-converters), chooses by modifier
name; it is not part of the pyhf schema.

```json
"staterror_constraints": {"staterror_SR": "poisson", "staterror_CR": "gaussian"}
```

- Modifiers that are not listed have a Gaussian constraint, as in pyhf.
- The Poisson constraint is that of `shapesys`, with the uncertainty of the sum of the samples that
  share the modifier: τ = (Σ nominal)² / Σ uncertainty². In the measurement, `factors` sets τ
  for such a parameter instead of `sigmas`; the auxiliary data stays at the original τ unless
  `auxdata` is given too, so set both.
- Workspaces can only be combined if they agree on the constraint of the modifiers they share.

## Development

Everything runs through [pixi](https://pixi.sh), which provides Python, Node.js and a C compiler:

```
pixi run test          # JavaScript and Python tests
pixi run build-app     # website into js/app/dist/ (open index.html, also works from file://)
pixi run serve         # website on http://localhost:8000, rebuilt on change
```

The Python package is installed in editable mode. After changing `kernel.c` or `CMakeLists.txt`,
rebuild the kernel with `pixi reinstall histopresto`.

### Tests

- `tests/reference/reference.json` holds numbers from pyhf for the workspaces in
  `tests/reference/workspaces/`: parameter order and defaults, yields, likelihood, gradient, best
  fit, uncertainties, correlations, CLs, limits and discovery significance.
  `tests/js/compare.test.js` and `tests/python/test_compare.py` run the same checks against it.
- `tests/cross` checks that the two implementations take the same number of iterations and agree to
  rounding.
- The other files in `tests/js` and `tests/python` cover combining workspaces, malformed
  workspaces, the Hessian, and edge cases of the inference functions.

Regenerating the reference (`pixi run reference`) takes about five minutes, nearly all of it pyhf on
the largest workspace. It skips the workspaces with expressions, which need pyhf from PR 2717 with
jax: `pixi run -e purefunc-ref reference-purefunc`.

## Known limitations

- Models with flat directions: when the covariance matrix is not positive definite the fit is
  reported as not converged, and uncertainties, ranking and bands are unreliable.
- `infer.conditional` (used by scans, ranking, limits and significance) has no final Newton step, so
  on models with several hundred parameters it can stop slightly above the minimum.
- A scan point can stop in a local minimum when the likelihood has several. With
  `neighbors=True` in Python, `{ neighbors: true }` in JavaScript or "refit from neighbors" on the
  website, `infer.scan` fits each point again from the solutions of its neighbors and keeps the
  lower result: three fits per point instead of one. This only finds a minimum that some point of
  the scan reached, so the result can depend on the scan range. `scan2d` has no such option.
- The dense BFGS update dominates the fit time above a few hundred parameters.
- Bins have no physical edges.
- Out of scope: patchsets, toy-based limits, XML/ROOT input.

## License

MIT, see `LICENSE`.
