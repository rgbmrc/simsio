# Backlog

Persistent memory of unfinished business. Append freely; move items to a changelog
once the library is mature enough for one. Absorbs the former `ideas.md`.

Items are grouped **by area** (mirroring the maturity tiers in `CLAUDE.md`) and
prefixed by a marker, so that severity survives the grouping:

| marker | meaning |
|---|---|
| 🐛 | bug: wrong results, data loss, or a crash on a supported path |
| 🩹 | rough edge: works, but wrong or awkward in some cases |
| 🚧 | half-implemented: started and left in the middle |
| 💡 | idea: not started, may never be |
| ✅ | settled, kept only as context for a neighbouring item |

Same classification as the commit gitmoji, so an item and the commit closing it
usually carry the same marker.

## core

`settings`, `configs`, `iocore`, `serializers`, `simulations`, `runsim`.

- 💡 `settings`: read `lib/simsio/.simsiorc` (or a packaged copy) as defaults under the project's `.simsiorc`; today each `rc.get` carries its own `fallback=`.
- 🐛 `configs.cfg_sort` raises `NotImplementedError` on entry; the body references
  `uids_sort`, which cannot be imported without a circular import
  (`configs` ← `analysis.organize`).
- 🐛 `Simulation.__copy__` shares `handles` with the original (`UserDict.__copy__`
  only updates `__dict__`) while assigning a fresh `uid`, so the copy's storages
  still point at the original's paths and linking on the copy mutates the original.
  Should re-link every handle under the new uid.
- 🩹 `IOHandler.dump` renames each storage to `.bak` before writing, so a concurrent
  reader can see the file missing for a moment (opens as `{}`/`FileNotFoundError`).
  Pre-existing for `par`/`res`; the assets registry inherits it.
- ✅ `extensions.ext_tenpy.TeNPySimulation` now owns the `Config`: `par` is cast to one
  after the cfg merge, only when writable (`TeNPyYAMLSerializer.load` no longer wraps,
  so read-only/analysis `par` is a plain dict and `Config.__del__` cannot warn about
  unread keys there). `close` reports unused options deterministically. simsio's own
  `uuid`/`vcs`/`cpu_time` live in the `meta` handler, not in `par`, so neither core nor
  the backend has to special-case them. The class is selected by `[simulation] class`
  in the rc.
- 💡 `meta` keeps only the latest `vcs` (a changed value is logged as a WARNING at
  open). A `runs` list (revision, snapshot, host, timestamps, cpu_time per run) would
  keep the full provenance of a restarted simulation.
- 🚧 `configs._config_path_history` should be backed by `HISTORY_FILE`
  (`.simsio_history`), currently an in-process deque only.
- 🚧 the default `.simsiorc` is not deployed, so `configs.SimsQuery` carries a
  hardcoded `uuid_regex` fallback for old rc files (`DEL` marked). Shipping one
  would let that go and would fix the drift between per-project rc files
  (older ones lack later options: `uuid_regex`, `template`, `unsafe_update`).
- 💡 `sim_to_uid`, `uid_to_sim` (like `batch_to_path` and vice versa).
- 💡 accept the path of a config wherever a batch identifier or glob is accepted (especially in `run_sim -b`). Lookups funnel through `configs.cfg_glob` (`cfg_load`, `cfg_claim`, `cfg_pop`, `cfg_gen`, `SimsQuery`, hence `get_sims_iter(str)`), but `organize.uids_grid` also names the grid after the string it is given, and `batch_to_path` (`with_suffix`) mangles batch names containing a dot.
- 🩹 `configs.cfg_gen` keys the returned uids by the stem of the config, not by its batch: same-named configs in different folders overwrite each other there.
- 💡 `runtime_info(ext_cpu_time=...)` is an ugly hook for `ext_qtea`; find a cleaner
  accounting mechanism.
- 💡 deprecate the `path=` override in `Simulation.link`: it is the only remaining
  way to place a storage outside the rc layout (a template-resolved path cannot
  escape, the key being a single component, and `_register` rejects `path=` — so the
  hole is readonly-only and writes nothing). Dropping it retires the last of the
  "assert path stays under an rc directory" TODO.
- 💡 `cfg_pop` should purge an asset's storages via the registry once it is fixed;
  the project-side `sims.sh` helpers likewise only scan `results/`, so `data/`
  assets leak from `purge`/`quota`.
- 💡 `_repr_html_`'s "dynamic keys" TODO is now answerable: link `self.assets` too.
- ✅ discarded, because `sim["par"].subconfig("dmrg2")` at the use site is enough:
  promoting the whole `par` tree to tenpy `Config`s in
  `ext_tenpy.TeNPyYAMLSerializer.load`, so that every section reaches the algorithm
  that consumes it with logging and unused-option tracking attached. A writable
  `TeNPySimulation` already makes the *root* a `Config` (cast after the merge, so
  obstacle ii below no longer touches the root), which is all `subconfig` needs; a section is
  then promoted once, on demand, and stored back into `par`. Revisit only if a
  backend needs a rich `par` that a plain-dict merge cannot produce — three obstacles
  found while trying. (i) The config merge in `Simulation.__init__` grafts raw `cfg`
  subtrees into `par`, so whatever `load` returns is diluted on a fresh run;
  restoring it needs a serializer hook (`adapt`: plain -> rich, applied after the
  patch) — that part works, ~5 lines. (ii) `dictdiffer` then walks a `Config` as a
  plain `MutableMapping`: it reads every option through `__getitem__` (a wall of INFO
  lines, and every option marked used, which *suppresses* genuine unused warnings)
  and `deepcopy`s subtrees it discards, each corpse warning from `Config.__del__`.
  Fixing that needs the inverse hook too (`raw`: rich -> plain, to diff and patch on
  plain data). (iii) Even then, a restart re-promotes the defaults tenpy wrote back
  into `params.yaml`, including sections it never reads when the feature is off
  (`mixer_params`), which warn as unused.
  If revisited, the merge belongs in
  `ext_tenpy.TeNPySimulation`, not in `Simulation`: override the `cfg`/`par` merge
  there, diffing and patching `Config`-aware (or on `par.as_dict()`, patching back
  into the live tree), and leave the core free of backend hooks.
- ✅ discarded for now: recording the rc storages (`par`/`res`/`log`) in the assets
  registry, so a simulation still reads correctly after its handler's serializer
  changes. The upside is real — loading simulations saved with different
  serializers, without an `rc_context` — and the asymmetry (an asset pins its
  encoding, an rc storage does not) is not loved. Dropped on clutter: unifying
  `__init__` needs a bootstrap exception for `assets` itself, which cannot be
  recorded, plus three conditions on `key in rc["IO-handlers"]` — for `touch`, for
  the missing-file warning, and because a missing `par` must raise where an absent
  asset only warns. Mitigation meanwhile: drift fails loudly whenever the extension
  changes, and `rc_context` accepting a partial mapping (`rc.read_dict`, ~3 lines)
  would reduce the remedy to a one-liner.
- 🩹 `Simulation(uid)` with `readonly=True` and no `par` file does not raise:
  `FileNotFoundError` is swallowed and `par` becomes `{}` (`simulations.py`, ~l.208), so a mistyped or missing uid yields an empty sim that fails later and misleadingly, e.g. `KeyError` on `sim["res"]`. Probably should raise, but unverified: analysis may rely on empty sims for masked/missing grid points (`get_sim`, `masked`). Check callers before changing.
- ✅ `sims_or_group_arg` returns `Simulation`, not uid.
- ✅ `Simulation == Simulation.uid`, use `is` to distinguish.
- ✅ `Simulation.link` rejects keys reserved by `[IO-handlers]` and asserts the
  resolved path stays under an rc-declared directory (done with the asset registry;
  a template-resolved path can no longer escape either, the key being a single path
  component).

## vcs

`python -m simsio.vcs`, the per-launch snapshot recorded as `vcs.git_snapshot`.

- 💡 drift check: at sim start, rebuild the worktree tree in a temp index (no commit or ref) and warn in `info.log` if it differs from the snapshot's tree, flagging sims that `xargs` started after a mid-batch edit. Trees must be compared per repo, because submodule snapshot commits differ by timestamp. Noisy, since harmless edits (e.g. analysis scripts) also trip it.
- 🩹 a nested non-submodule repo (e.g. `resources/manuel-notes/`) goes in as a bare gitlink to its HEAD: its dirty state is lost and the commit may not be fetchable. git's "embedded repository" warning is captured and discarded.
- 💡 identical consecutive snapshots (same tree, same HEAD) each get a new commit and ref; reuse the latest `refs/simsio/*` instead when the tree matches.

## analysis: quantities & filters

- 🩹 `Measure` cache keys hash on `repr` = `"Measure:<name>"`, so two distinct
  measures sharing a name collide. `Measure.__init__` papers over this by purging
  caches on redefinition; the warning about overwriting is currently suppressed
  (`quantities.py`, "output a sensible amount of warnings").
  🐛 and the purge does not fire: `Measure.__init__` looks up the registered measure
  *after* `Function.__init__` has registered `self` under the name, so it finds itself
  and purges nothing. Re-registering `@Measure.register() def f` in a cell returns the
  old cached values (on disk and `sims_from_xarray` sims alike) until
  `purge_caches()`. A naive fix purges on every `Measure.get("res/...")` (fresh
  partial each call), so decide what counts as a redefinition first.
- ✅ a storage key containing "/" is unreachable through dpath (it splits the glob on
  the separator and never considers a literal key holding one), and nested content
  silently wins when both exist — which is why `Simulation.link` requires an asset
  key to be a single path component. Hierarchy belongs in a storage's *content*.
- 🩹 `filters.sqrt_`/`mean_` labels: `nomath` in the label breaks non-math text
  (marked `FIXME` in source).
- 💡 drop the `mplotter` import from `analysis/filters` (marked `DEL`); the analysis
  layer should not hard-depend on a personal plotting fork. Gates a release.
- 🐛 `Measure.exact` (a conventional attr, consumed by `filters.dev_exact`) is copied
  wholesale by every composition path (`lazy_operator`, `__getitem__`, `__matmul__`,
  partial `__call__`), so `vector_gap - 2*m`, `mass_gaps[0]` or `dev_exact(y)` itself
  silently carry a stale reference. Plan (mirror what `filter` already does, make
  `compose_attrs` drop `exact`, propagate only where valid, `exact=True` for
  parameters): `notes/simsio-measure-exact-propagation.md`.
  `val_labels` (value → display text) is copied the same way: harmless as a mapping
  (a value it does not know falls back to the raw one), wrong as a callable after `@`.
- 💡 `Function == Function.name`, `is` to distinguish? Justified if we make them
  singletons, but we still need to allow copies with different attrs. Then
  `F is not F_copy`, which seems fine because `==` should also have returned False
  if attrs differ.
- 💡 (optional) `>>` as the composition operator: `a @ b` means `b(a(x))`, a pipeline
  order that is fine in itself (the left operand is the source and fixes the
  result's type) but reads backwards to anyone used to `@` as matmul / `∘`. `>>`
  shows its direction: `energy >> abs_ >> mean_(axis=-1)`. `__rshift__`/`__rrshift__`
  next to `__matmul__`; then either keep `@` as an alias or drop it (sole user,
  breaking is fine: grep `analysis/` and `simsio` itself for ` @ ` on quantities —
  not numpy matmuls).

## analysis: organize & grids

- 🚧 **numpy → xarray promotion**: grids are `DataArray`s now, but plotting still
  round-trips through masked arrays (`_prepare_uids_grid` → `to_masked_array`).
  Decide whether `Function`/`Measure` objects should become real xarray coords (see
  the commented-out block in `uids_grid`) — that would let `transpose_grid` drop its
  `.name` juggling and the `HACK` branch.
- ✅ warn on duplicate params in `uids_grid`.
- ✅ `organize.uids_grid` now reports the offending coord tuple and the discarded
  uids for each duplicate group, and discards (with a uid-reporting warning) sims
  that raise while computing a grid key — e.g. a crashed run with incomplete `par`.

## analysis: plotting

- 🐛 `report_1d` with an `x_obs` naming a grid dim *and* another unclaimed dim left
  inside the tile draws one line per x value: `transpose_grid` pins the reserved (x)
  dim last, while `ax.plot` draws columns, so the tile block `(other, x)` is read the
  wrong way round. Without a dim-named x (e.g. `trunc_cut` over a `tc_step` grid) the
  lines come out right. Workaround: claim the other dim with `style_obs` or `cbar_obs`
  (one call per line). Fix: put the reserved dims of report_1d first among the tile dims.
- 💡 (tentative) a tuple of observables overlaid in one tile, a list spread over the
  tiles: e.g. a value and its raw counterpart with `plot_kwds` `mfc="none"`, with no
  custom `plotting_func`. Overlaying exists already, by nesting `y_obs` 3 deep: the
  obs land on the style slot, one call each, labelled by the obs, but unstyled and
  incompatible with `style_obs` (raises). Risky: nested lists/tuples already mean grid
  axes to `_prepare_arrays`, and `_dim_names` walks ragged ones.
- ✅ grid legend outside the grid: `AxesGrid.legend(loc="outside <side> <align>")`
  anchors a figure legend past everything the grid draws on that side (labels,
  titles, colorbars) instead of reserving a divider slot, so no fit pass and no figure
  resize; `report_1d(legend=...)` calls it last. A legend per row/tile goes inside the
  tiles instead (`where`).
- 🩹 that legend lies outside the figure canvas, like the row/column titles, so only a
  tight bbox (inline backend, `savefig.bbox: tight`) shows it whole; a GUI window or a
  plain `savefig` cuts it. Fix if ever needed: widen that subplotpars margin and grow
  the figure by the legend's extent (the divider reads the subplotpars live). Its
  anchor is fixed at the call, so it goes stale if the decorations on that side change
  afterwards (re-call it, or recompute at draw time in a `Legend` subclass).
- 🩹 `report_1d`/`report_2d` name the figure after the grid and the obs, and
  `plt.figure(name)` returns an open figure of that name as is: two reports of the
  same obs in one cell (or a script, outside the inline backend that closes figures
  per cell) draw a second grid over the first.
- 🐛 a title slot given an `align`ed position dim (e.g. `"tc_step"`, as positional
  fallback too) crashes `grid_titles` (`truth value of an array ... ambiguous` at
  `title_func(...) if u`): probably the dim name resolves to a non-Measure, so the uids are
  not flattened per row/column.
- 🐛 `report_1d(..., y_titles=None)` raises `x and y must have same first dimension`
  from `plot_1d_data` when `x_obs` is *stacked*, as `filters.dev_obs` returns it:
  dropping the row dimension leaves `_prepare_arrays` broadcasting `x_obs` against a
  grid axis that `y_obs` does not have. A plain `x_obs` is fine, and the dim
  resolution (`transpose_grid`) is not the culprit — it resolves the same slots with
  or without the crash. `analysis/verify_model.py:194` calls it that way.
- 💡 `transpose_grid`'s `reserve` pins the tile-content dims in the order given, which
  only matters when *both* `x_obs` and `y_obs` name dims: the 2-D block is then read
  `(x, y)` by `report_1d` (call order, `ax.plot` traces the last axis) but `(y, x)` by
  `report_2d` (rows first, as `imshow`/`annotate_image_axis` want). Fine as is, but the
  asymmetry is a trap if the two ever get folded into one entry point.
- 🩹 the figure size ignores whatever the grid draws *outside* its tiles — row and
  column titles, the edge axis labels, the colorbar — so those clip in a plain
  `savefig` (inline backends and `bbox_inches="tight"` hide the problem).
  `AxesGrid.fit_axes_pad` only reports the width it adds to the colorbar pad, which
  `_report_titles` gives back to the figure. Related: `TILE_SIZE` is not the size a
  tile gets, since the `SubplotDivider` lays the grid out inside the fractional
  subplot margins. Both go away by measuring the outer overhangs (as `grid_titles`
  already does per side), sizing the figure as `margins + tiles + pads (+ cbar)` and
  pinning the divider rect to those margins in figure fractions.
- 🩹 `annotate_image_axis` labels *every* coordinate value, so a `report_2d` grid of
  narrow tiles overlaps its own x tick labels (`$1e-08$$1e-07$...`). It should thin
  them out, or leave a real Locator/Formatter in place of the FixedLocator.
- 🩹 `AxesGrid._init_locators` is ported from mpl 3.10's `ImageGrid._init_locators`
  and reads its private `_colorbar_*` state, so a matplotlib upgrade can break it.
  Two deliberate divergences: tiles are `Size.Scaled(1)` unless `aspect` is on, and a
  relative `cbar_size` ("5%") in `cbar_mode="single"` refers to the grid extent along
  the bar rather than across it, as mpl has it.
- 🩹 `title_sides` onto the side a per-tile colorbar sits on (`cbar_mode="each"`)
  grows *every* bar's pad, though only the titled edge row/column has a title to
  clear: `_cbar_pad_size` is one shared `Size.Fixed`, and per-slot pads would make
  the tiles unequal. Harmless but airy; the other cbar modes are exact.
- 💡 grid titles are bare `ax.text` placed by `add_axis_label`, past the decorations
  measured on that side. That is deliberate — it is uniform across the four sides,
  and it keeps the titles of a row/column whose tile was switched off
  (`ax.axis("off")`) — but it is a one-shot measurement, and no layout engine
  accounts for a bare `Text`. Under a constrained-layout backend they would have to
  become real decorators: `ax.set_title` for the column titles, and for the row
  titles the `ylabel` of the last column (`label_position="right"`) or a
  label-only `secondary_yaxis`. Note both then need a *free* side, which the
  colorbar of `report_1d`/`report_2d` may well be occupying.
- 🚧 the `report_nd` refactor was left half-done (commit `3446645`, "bad partial
  refactor"). Its idea — the report args transpose the ugrid onto the report slots —
  is kept and now resolves named dims before positional ones; `report_1d` and
  `report_2d` share the whole skeleton, so what is left is to fold them into one
  entry point taking the slot list (`REPORT_1D_DIMS` / `REPORT_2D_DIMS`) and the
  inner loop. `x_obs`/`y_obs` are still not *slots* — they are the complementary
  `reserve` of `transpose_grid`, withheld from the slots and trailing them — so the
  fold-together has to thread both.
- 🚧 `grid_from_obs` is a sketch raising `NotImplementedError`; would give
  `report_2d` real (non-index) image extents. Note `imshow` cannot handle
  non-linear coords — needs `pcolormesh` for the general case.
  Meanwhile `_set_index_ticks` borrows the obs's scale + `axis_kwds` locator and
  formatter from a hidden axes and interpolates the ticks into index space.
  Fully masked rows/columns (grid union over tiles) are left unticked.
- 💡 `digitize` (one cmap band per value, ticks at the values) only works through
  `sm_from_obs`, i.e. for `report_1d`'s `cbar_obs`; `report_2d` images with the plain
  `obs.cmap`/`norm` and ignores it. Support would resample the cmap and set the bar's
  ticks from the unique values pooled over the tiles each bar serves, e.g. in
  `autoscale_norms`.
- 🩹 `axis_kwds` holding a `Locator`/`Formatter` *instance* shares it across every
  tile `plot_1d_data` applies it to, and mpl rebinds `locator.axis` on each
  `set_major_locator`: tiles with unshared, different limits all tick from the last
  one's view interval. Fix by copying (as is done for `norm`) before `plt.setp`.
- 💡 **layout backend**: `AxesGrid` gives fixed-size tiles but pads them blindly, so
  whatever reaches into the gaps is measured by hand (`fit_axes_pad`: one
  `get_tightbbox` pass, so it goes stale if the caller reformats the axes
  afterwards). The alternative is `fig.subplots(layout="constrained")`, which pads
  from the real drawn extents and also places the colorbar. Costs: tiles are no
  longer a fixed size across figures, and `report_2d` should *not* move —
  constrained layout handles fixed-aspect `imshow` tiles badly (`layout="compressed"`
  only mitigates it). Now that `AxesGrid` *is* the axes container the reports talk
  to, this reduces to a second implementation of its surface
  (`axes_row`/`axes_column`/`__iter__`/`cbar_axes`/`ax.cax`/`set_label_mode`/
  `needs_pad_fit`/`fit_axes_pad`), chosen by a `layout=` kwarg.
- 💡 use the `DataArray` name in plotting to set the figure path.
- 🩹 `sm_from_obs` digitizes in *linear* coordinates only: the norm's bounds come
  from `LinearGrid.from_points(uniq)`, and an unevenly spaced set falls back to
  `BoundaryNorm`. `UniformGrid.from_points(uniq, obs.scale)` already returns the
  right extent in data space for a `scale="log"` obs, but that alone is wrong — the
  norm stays linear, so `1e-7, 1e-6, 1e-5` map to `0.002/0.03/0.32` instead of the
  band centers `1/6, 1/2, 5/6`. The norm *class* has to follow `obs.scale` (`log` →
  `LogNorm`, `symlog` → `SymLogNorm` and its params, a general `ScaleBase` →
  `FuncNorm`), which also raises what to do when an obs declares a norm that
  disagrees with its scale. This is the old `# TODO from scale? see
  mpl.Colorizer.norm (!)`.
- 🩹 `MAX_DIGITIZED = 12` is a silent semantic cliff: 11 distinct values give
  discrete bands with one tick each, 12 a continuous norm, and adding a single
  simulation can flip a figure between them with nothing in it saying which
  happened. `obs.digitize` overrides it, but the default should probably depend on
  the values (are they a small exact set?) rather than on their count.
- 🩹 `sm_from_obs` both resamples the cmap to `uniq.size` *and*, in the uneven
  branch, quantizes through `BoundaryNorm(bin_edges(uniq), uniq.size)` — a double
  discretization that agrees only because both use the same band count. Verified
  that `[1,2,5,9]` gets 4 distinct colors, not that each is the band's intended
  one. The old `# FIXME do not resample then` sat on the even branch.
- ✅ `add_cbar` draws for whichever tile reaches a shared cax first, and
  `_cbar_obs_grid`'s aggregation axes do match which tiles feed each bar
  (`"edge"` + `bottom`/`top` is per column, aggregating over rows). Harmless as
  long as all tiles sharing a bar share a scaling, which is what that aggregation
  is for.
- ✅ `Function.setdefault` (`getattr` or `setattr`) was a mutation trap on the
  module-level observables that outlive every figure: it read like
  `dict.setdefault` but wrote to a shared singleton. It had exactly one caller,
  `sm_from_obs`, whose colorbar-tick bug it caused; removed once that was fixed.
- ✅ the `norm` instances in `filters.dev_attrs` / `re_or_im_attrs` are built once
  at import and shared by every Function using those attrs. `compose_attrs`
  deepcopies, and `sm_from_obs` / `plot_2d_data` / `autoscale_norms` each copy
  before scaling, so nothing writes through today — but the sharing is load-bearing
  and undocumented. (`CenteredNorm.scaled()` is correctly `False` when fresh.)

## packaging, docs & release

Not urgent, but this is the list that eventually gates a PyPI release.

- 💡 a test suite; see `tests/candidates.md` for important candidates.
- 💡 README is three lines; the two agent skills in consuming projects are currently
  the only real usage documentation and should be folded back into proper docs.
- 💡 `simsio.analysis` as a namespace package.
- 💡 support python 3.10.
