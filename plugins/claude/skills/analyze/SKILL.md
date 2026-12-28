---
name: analyze
description: Analyze and plot simsio simulation results - building grids of simulations with SimsQuery/uids_grid, defining Measure and Function quantities with @Measure.register/@Function.register, composing them with @ and arithmetic, evaluating over xarray grids, and assembling figures with report_1d/report_2d. Use when reading results back, writing an analysis/*.py cell script, comparing runs, doing convergence studies, or plotting anything stored by simsio. For creating configs or launching runs, use simsio:run instead.
---

# Analyzing simsio results

Model: post-processing functions → **quantities** (carry plot metadata); simulations → **xarray grid**; `report_*` builds the figure from the two. No raw numbers to matplotlib.

Source: `lib/simsio/src/simsio/analysis/`.
Maturity: `quantities`, `filters` maturing; `organize` alpha; `plotting`, `axes_grid`, `grids` experimental. Details (kwargs, layout rules) live in docstrings.
Breaking changes when the library stands in the way of achieving some goal are generally allowed.

Placeholders below: `sim` Simulation object, `ug` Simulation (uuid) grid; `a`, `b`, `y` quantities; `p`, `q` Measures of scan parameters (hence grid dims); `ref_val` a scalar.

## Entry point

`analysis/*.py`, cell scripts: `# %%` cells, `# region`/`# endregion` per topic, whole-script defs on top; `from analysis import *`, which includes

```python
from simsio import *  # SimsQuery, get_sim, rc_context, ...
from simsio.analysis import *  # uids_grid, report_1d/2d, Measure, Function, ...
from simsio.analysis.filters import *  # abs_, re_, mean_, a/rdev, fourier, ...

from analysis.observables import *  # repo-wide defs (project-specific, not part of simsio)
```

- `sim["par"]`, `sim["res"]`, `sim[asset_key]` (`sim.assets` lists them).
- Missing asset → `FileNotFoundError`: give Measures over assets `default=`.
- Assets added after `get_sim` cached the sim → `purge_registry()`.

## Quantities

- `Measure`: sim → value, **cached per sim**. `Function`: value → value.
- Define with `@Measure.register(**attrs)` / `@Function.register(**attrs)`; name = function name.
- Attrs (free-form, read by plotting): `label` (TeX; plain str → `\text{}`; or a format callable on `x=`, e.g. `r"$|${x}$|$".format`), `scale` (`"log"`), `cmap`, `norm`, `digitize`, `default`, `cycler` (prop cycle over the columns of a 2-D y), `style` (see slots), `val_labels`, `exact`, and kwarg bundles `plot_kwds`, `im_kwds`, `axis_kwds`, `cbar_kwds`, `legend`.
- Categorical (string-valued): `val_labels` (mapping/callable, value → display text), `cmap` as dict `{value: color}` (order = category order).
- `exact`: a Measure of the reference value on the same sims; `dev_exact(y, dev=rdev)`. Derived measures inherit `exact` unchanged — override when the derivation changes it.
- `Measure.get("par/some/key")` / `Measure.from_path(path, **attrs)`: dpath getter. Strings passed to `report_*` go through `.get` (registered names or paths).

### Algebra

- `a @ b` = **`b(a(x))`** (pipeline order). `Measure @ Function` is a `Measure`.
- Arithmetic incl. reflected, plain values mixed in; indexing `a[-1]`.
- Comparisons `<` … `>=`, `.equal(v)`, `.isin(vs)`; boolean `&`, `|`, `~`.
- Function called with **only kwargs** binds them: `mean_(axis=-1)`.
- Re-attribute: `Measure(a, **attrs)`; `Measure(expr, a)` = `expr` with `a`'s attrs (2nd positional is the attrs source). Same for `@Measure.register(a)` (1st positional = attrs source); `Measure.register(name=..., label=...)(expr)` names an expression.

### Evaluating

- `a(sim_or_uid)` → value; `a(array_of_sims)` → masked array (missing sims masked unless `default=`); `a.xarray(ug)` → DataArray, extra dims `"a[0]"`, `"a[1]"`, ….

## Simulation grids

```python
ug = uids_grid(SimsQuery("batch/glob"), [p, q])  # dims named after p, q; coords sorted
```

- `SimsQuery` excludes running (`~R`) sims.
- "dropped, sharing coords" warning → the key list under-determines the scan.
- Plain xarray afterwards: `.sel`, boolean masks, `ug[a.xarray(ug).argmin(dim)]`.
- `stack_grids`, `nest_grids`, accessor `ug.simsio.add_dim(...)`, `.transpose(...)`.
- Scan values of `p` depending on `q` (skewed, NaN-padded grid) → `ug.simsio.align(p, new_dim, present)`: entries compacted per row along `new_dim` (default `{p}_ind`, positions; `ascending=False` to reverse), `p` kept as a coordinate; pass the same `present` (e.g. `ug.notnull()`) to align related grids/arrays on it. Also `align(da, dim, ...)`. Equal spacing is not checked.

### Derived data (extrapolations, fits)

`sims_from_xarray(ds, sources, recipe, dims=None, name=None)` (docstring): xarray results → grid of in-memory, readonly sims. Measures, titles and `report_*` work on them.

- `res` = data vars at the point; `par` = what the sources share (`common_par`) + `derived: {recipe, sources}`. Measures of kept coords work, of reduced ones raise.
- Data var named like a real res key → the Measures reading that key work on it.
- `uncertainties` values → error bars in `plot_1d_data`.
- Chainable (sources may be derived grids). One derived grid per source grid.
- Want it on disk → real simulation, not this.

## Plot grids

```python
fig, grid = report_1d(ug, x, y, cbar_obs=None, y_titles=..., x_titles=..., *, style_obs=None, **kw)
fig, grid = report_2d(ug, obs, y_titles=..., x_titles=..., *, x_obs=None, y_obs=None, **kw)
```

- Prefer over hand-rolled `plt.subplots` etc. loops for tile grids; post-process `grid` (legends, reference lines). Plain matplotlib is fine when simsio is in the way.
- Slots (`report_1d`: row, col, style, cmap): a Measure naming a dim claims it, `...` takes the next free dim, `None` skips. Leftover dims → lines inside a tile.
- `style_obs`: one line per entry, labelled by its value; `style_obs.style` = dict `{value: plot props}` or a Cycler (k-th entry → k-th line along the slot, rc cycle by default). Precedence: `y_obs.cycler` < `y_obs.plot_kwds` < style < cbar color < `plot_kwds`. A `y_obs` array nested over slot 2 + `style_obs` raises.
- Legend: `grid.legend(where, loc, **kw)` after post-processing (re-calling replaces it), one entry per label over all tiles; `where` = axes, `(row, col)`, `"empty"` (first tile without data) or None: outside the grid, `loc` as mpl's "outside" (`"lower center"` default, `"right upper"`, ...), past labels/titles/colorbars, beyond the canvas (fine inline / tight bbox). `report_1d(legend=True | kw)` adds it when no lines are added afterwards.
- `x`/`y` naming a grid dim **reserves** it (varies along the axis; claiming it in a slot too raises). So `report_1d(ug, p, y, q)` on a `(p, q)` grid = one tile, a line per `q`.
- Gotcha: when `x` names a dim, leftover dims are drawn transposed (backlog) — claim them with `style_obs` or `cbar_obs`.
- Keyword extras: `plotting_func`, `axes_func` (`axes_1d`, `axes_2d`), `tile_size`, `plot_kwds`, `label_side`, `title_side`, `fig`; the rest → `simsio.analysis.AxesGrid` (`share_x/y/all`, `aspect`, `axes_pad`, `label_mode`, `cbar_mode`, `cbar_location`, `cbar_size`, `cbar_pad`).

### Deviations / convergence (`filters`)

- `adev`, `rdev` (+`_log`): stacked axis, **last entry = reference**.
- `dev_obs(x, y, dev)`: reference along x (within a line).
- Between lines: `ref = ref_sims(ug, q=ref_val)` (Measure sim → its reference sim, other coords equal; `ref @ y` = reference value), then `report_1d(ug, p, dev_ref(y, ref, adev_log), q)`. References outside the scan: `ref_sims(ug, ref_ug, q=ref_val)`.
