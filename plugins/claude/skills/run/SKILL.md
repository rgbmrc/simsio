---
name: run
description: Prepare simsio configs and launch numerical simulations - writing configs/*.yaml entries, templates and <<< refs, generating parameter scans with cfg_gen, writing run scripts around `with run_sim() as sim`, storage handles (par/res/log/dat), saving extra assets (sim.stash, sim.assets, $key families), .simsiorc IO layout, job scripts that fan out over uids. Use whenever setting up, generating, launching, restarting or bookkeeping simulations managed by simsio. For reading results back, use simsio:analyze instead.
---

# Running simulations with simsio

simsio identifies every simulation by a UUID. Input params live in YAML **config** files, the simulations of each forming a **batch** (what goes together is at the user's discretion); output is written to per-UUID paths; user code never touches raw files.

The *core* run-side (`settings`, `configs`, `simulations`, `iocore`, `serializers`,
`runsim`) is stable and reliable. Trust it. If something looks wrong, read the
source before assuming — the library is under-documented, not broken.

## Layout: `.simsiorc`

An INI file read **at import time, relative to the cwd** — so scripts must be
launched from the project root. Sections, with the values of a tenpy-based project as example:

```ini
[IO-handlers]
# key = path_template, write_mode, serializer      ($uid, $key substituted)
aux = results/$uid/$key, w, simsio.serializers.NPZSerializer
cnv = results/$uid/$key, w, simsio.serializers.JSONSerializer
dat = data/$uid/$key, w, simsio.serializers.PickleSerializer
log = results/$uid/info,  , simsio.serializers.LogSerializer
meta = results/$uid/meta, w, simsio.serializers.JSONSerializer
par = results/$uid/params, w, simsio.extensions.ext_tenpy.TeNPyYAMLSerializer
res = results/$uid/measures, w, simsio.serializers.NPZSerializer

[simulation]
class = simsio.extensions.ext_tenpy.TeNPySimulation  # dotted path; default simsio.simulations.Simulation

[configs]
directory = configs
header_tag = ===     # key of the templates block
header_ref = <<<     # key used to reference a template
uuid_regex = [a-z0-9]{32}
template = false     # substitute $uid refs elsewhere in the config on rename
unsafe_update = true # line-based (fast) config rewrite instead of round-trip YAML

[vcs]                        # each entry is run; non-empty output recorded into meta/vcs
git_revision = git rev-parse HEAD
git_snapshot = printenv SIMSIO_SNAPSHOT  # see Launching

[vcs.snapshot]        # flat section, the dot is only a naming convention
max_untracked = 10M          # untracked files above this are left out of snapshots

[logging-format]
[logging-levels]
```

A template containing **`$key` declares an asset family**, not a storage: it is not
linked at construction but serves as the template `link` draws on for extra keys.
`dat` is the default family (`sim.link("foo")` → `data/$uid/foo`); `aux` is the
`results/`-side one, for small assets that should travel when `results/` alone is
zipped and shared, `cnv` holds convergence traces (see *Assets*). Extension comes from the serializer, don't write it — and the key
must be a bare stem, since a suffix would be eaten by it (`chi_0.5` → `chi_0.pkl`).

`meta` is simsio's **own per-simulation record** (see *Storage handles*): `uuid`, `vcs`,
`cpu_time` and the asset registry. Every simulation requires it in the rc; `[vcs]` is optional (nothing is recorded without it).

`rc_context(filenames)` temporarily swaps the rc — use it to read simulations
produced by a different project/storage layout.

An **empty serializer field is legal** and means "the caller must say": right for a
family whose files are heterogeneous, since the registry records what was actually
used. `sim.link(key)` then raises a `ValueError` naming the handler until you pass
`serializer=`.

## Config files

A batch is identified by the path of its config relative to `configs/`, without extension: `statics/gaps` for `configs/statics/gaps.yaml`. Where a batch is expected, a glob selects several (`statics/*`, `**/scan_*`), and the path of the config works too (`-b`, `SimsQuery`, `uids_grid`, `cfg_gen`, ...): a string ending in `.yaml`, relative to the cwd. Say "batch" for the set of simulations and "config" for the file holding their parameters.

```yaml
# top-level keys are either the header tag or simulation uids
===:
  common:                        # a template
    model: {m: 0, bc_MPS: infinite}
    dmrg2: {max_sweeps: 128}
  template: 'n$enum: {<<<: common, model: {d: $d, g: $g}}'   # for cfg_gen
n1: {<<<: common, model: {d: 5, g: 0.02}}                    # not yet run
7b269a28bd7d11f0b93dfa163e6487b2: {<<<: common, model: {d: 5, g: 0.03}}
```

- `<<<` pulls in one template or a list of them; merging is recursive and
  **non-destructive** (existing keys win), so entries override templates.
- Templates may themselves carry `<<<`.
- A uid key can be any string. On first run it is replaced in-place by a generated
  UUID, so human-readable placeholders (`n1`, `n2`, …) are the normal way to seed a
  scan. Keep them short and unique per file.
- With `[configs] template = true`, `$n1` occurrences elsewhere in the file are
  rewritten to the new UUID — this is how one simulation references another
  (e.g. an initial state or a reference run).

### Generating scans

```python
from simsio import cfg_gen

cfg_gen("template", dict(g=np.arange(2, 8) / 100, d=range(5, 14, 2)), "statics/gaps")
```

Takes the *cartesian product* of the dict values (or a list of dicts as-is) and
substitutes into the named header template; `$enum` (1-based) and `$prev` (0-based)
are provided. Convention: leave the generating call as a comment on line 1 of the
config file.

## Run scripts

```python
from simsio import run_sim

with run_sim() as sim:
    sim["par"].setdefault("optimization_method", "dmrg2")  # defaults into params
    options = sim["par"].get("dmrg2", {})
    ...
    sim["res"]["e0"] = e0  # res: dict of arrays -> .npz
    sim["res"]["S"] = psi.entanglement_entropy()
    sim.dump()  # checkpoint; also called on clean exit
```

CLI, parsed by `run_sim`: `python script.py <uid> <ncores> [-b <batch-glob>] [--save-extras] [-- extra args]`.
With `-b`, the config entry is run (`from_config`, below). Without, `uid` must be a UUID
with a stored par, rerun as is with no config read or written (e.g. a par generated on
another machine).
Args after `--` land in `sim.run_args`; the parsed namespace in `sim.ini_args`.
`ncores` goes to `set_num_threads` (OpenMP); `--save-extras` to `sim.save_extras`
(see *Assets*). Both are launch choices, not params: they never go in configs.

`run_sim(sim_class=None, **sim_kwargs)`: the class defaults to
`[simulation] class` of the rc (also used by `get_sim`); an explicit `sim_class` (a class
or dotted string) overrides it.

With `TeNPySimulation` (if set in the rc), `sim["par"]` is a tenpy `Config` for
a writable simulation, which warns about unused options on close. Read-only simulations
(analysis, `get_sim`) keep `par` a plain dict.

### Lifecycle

1. `Simulation.from_config` generates a UUID (or keeps the uid if it already is one),
   then loads the config entry and **renames its key to `<uuid>~R`** — the running
   marker — under one exclusive lock, before anything is written: of concurrent starts
   of the same entry exactly one runs, the others raise `KeyError` (nonzero exit), as
   does a uid not found.
2. Params get the config merged in, and `meta` gets `uuid` + `vcs`; any change w.r.t. a
   previous run is logged as a diff (removals are ignored, both are only ever added to).
3. `sim.dump(wait=0)` writes all writable handles; `wait=N` makes it a no-op if the
   last dump was under N seconds ago — that is the idiom for periodic checkpointing
   inside a sweep loop.
4. On exit `close()` strips `~R`.

A leftover `~R` in a config means the sim is running **or crashed**. It is excluded
from `SimsQuery`, so analysis silently skips it.

### Storage handles

`sim["par"]`, `sim["res"]`, `sim["log"]` are cached, lazily loaded, dict-like. `sim["meta"]`
is simsio's own record (`uuid`, `vcs`, `cpu_time`, `assets`), kept out of `par` so that
`params.yaml` holds only what determines the result; `sim["meta"]["cpu_time"]` is
accumulated automatically across dumps.

### Assets: anything else the simulation owns

An **asset** is an extra key resolved through a `$key` family handler. Linking one on a
writable simulation *registers* it in the `assets` section of `results/$uid/meta.json`, which records the
handler name and the serializer used — never a path, so a moved or shared tree still
resolves through the receiver's rc.

```python
sim.stash("occ_hist", {"n": ns}, via="aux")  # -> results/$uid/occ_hist.npz
sim.stash("gs", uvac)  # -> data/$uid/gs.pkl (via="dat")
sim.stash("convergence", conv, via="cnv")  # -> results/$uid/convergence.json
```

Convergence traces go to `cnv` as one JSON asset shaped `{stage: {table: {column: [...]}}}`
— a stage is named after the `par` section that configured it (`dmrg2`, `excitations`), a
table is a set of equal-length columns (`sweep_stats`, `lanczos`). Keep the dict live in
the script and re-stash it after each stage; JSON nests, so chained optimizers share one
file and stay in run order.

`stash(key, val, **link_kw)` links, writes *that asset alone* plus `meta`, then
drops the value from the cache. Prefer it in a loop: plain `sim.dump()` rewrites every
cached handle, so `link` + `sim[key] = v` + `dump()` per iteration re-pickles everything
stashed so far. Use `link`/`sim[key] =` only when the value must stay live and be
rewritten each dump.

**Extras.** `stash(key, val, extra=True)` marks a bulk, optional artifact (states,
wavefunctions): it is written only when the launch passes `--save-extras`, otherwise
logged and skipped — neither linked nor registered, and nothing is ever deleted. Outside
`run_sim`, `save_extras` defaults to True. Small assets (convergence, `aux`) are never
marked extra.

Reading back needs **no `link` and no serializer** — the registry re-links on open:

```python
sim = get_sim(uid)
sim.assets  # {key: {"via": ..., "serializer": ...}}, linked not loaded
uvac = sim["gs"]
excs = [sim[k] for k in sim.assets if k.startswith("exc_")]
```

- `via=` picks the family (defaults to the key's own handler, else `dat`); `serializer=`
  overrides the family default and is then recorded.
- **Nothing is ever deleted on exit.** `sim.unlink(key)` is the only way to remove an
  asset, and it deregisters it too.
- An asset's location always comes from its family template, so `path=` is rejected for
  one (it would freeze the layout the registry exists to keep relocatable). It still
  works for an rc storage key.
- A re-run *adds* to the registry, never prunes it. Assets whose file has gone are
  reported in one warning at open and raise `FileNotFoundError` on access — which is what
  a `results/`-only bundle looks like from the reader's side.
- Assets are for artifacts that don't tabulate (states, convergence traces): simsio
  favours uniform output, so anything you will plot across a scan belongs in `res`.

## Launching

If the project has its own launch scripts & conventions, use those (see project instructions). Otherwise, fan the run script out over the config's uid placeholders, in the project's env:

```bash
printf 'n%s\n' {1..72} | shuf | xargs -P8 -I{} python scripts/run.py {} ncores -b statics/gaps
```

`-P` = concurrent sims; keep `P * ncores` at least **2 below** the core count
(`nproc`): the user keeps a couple of cores free for interactive work.
`shuf` spreads long/short jobs across workers; if you can tell which sims are slowest, start those first instead.
Sims that load others (`$n1` refs) go in a later launch, once those have finished.
Config writes are `fcntl` locked, so concurrent starts are safe.

**Per-launch git snapshot.** Launch scripts take one before starting the sims (check that the project's do); in a new one, put this before the `xargs` line:

```bash
SIMSIO_SNAPSHOT=$(python -m simsio.vcs "$(basename "$0" .sh)") || exit
export SIMSIO_SNAPSHOT
```

`simsio.vcs` freezes the worktree into a commit: tracked edits plus untracked non-ignored files, with submodules handled first. It works in a temporary index, so HEAD, branches and the staging area stay untouched. The commit is kept alive by `refs/simsio/<script>-<timestamp>` in each repo that was dirty; a clean tree gives HEAD and no ref. Every sim of the launch inherits the variable and records it as `vcs.git_snapshot`, through the `printenv` entry in `[vcs]`, so the whole launch shares one sha. Sims launched without the variable record nothing extra.
- Untracked files above `[vcs.snapshot] max_untracked` (default `10M`) are left out with a warning.
- A nested non-submodule repo is stored as a bare pointer to its HEAD.
- The snapshot is taken at launch: edits made to code before the queued `xargs` sims start are not in it.
- To inspect a snapshot, use `git for-each-ref refs/simsio` and `git worktree add /tmp/x <sha>`.
- To drop one, run `git update-ref -d <ref>`.

**Register the launch.** Use the `simsio:register` skill to record the batches launched in the project's simulation register, including batches the user submits with your help.

## Housekeeping

To rename or delete a whole batch, use the `batch.py` script of `simsio:register` (it also handles logs, registers and sims loaded by other batches). Only when the user asks.

If the project has a `sims.sh`, sourcing it provides `orphans` (output dirs with no config
entry), `assets`, `purge`, `quota`. `cfg_pop(*uids, batch=...)` deletes entries and
their storage from Python.

Mind the gap: the shell `assets` function is unrelated to `sim.assets`. It predates the
assets feature and uses `find` to locate a uid's files, including strays that no `meta.json` records. `jq -r '.assets | keys[]' results/*/meta.json` is the quick inventory of what simulations claim to own.
