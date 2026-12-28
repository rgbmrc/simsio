# simsio — developer notes

Read this before modifying anything under `src/simsio/`. For *using* simsio from a
project, see the `simsio:run` and `simsio:analyze` skills instead (the Claude Code
plugin in `plugins/claude/`); this file is about changing the library. Update the
skills in the same commit as the behavior they describe.

## Context

The author is a physics postdoc, not a software maintainer. simsio is improved **on demand**,
from inside whatever project currently needs it — this repo is normally checked out
as a git submodule (`lib/simsio`) of that project and edited in place. Do not
propose workflows that require a second clone, a release cycle, or a test
suite that does not exist yet.

The long-term goal is a polished library on PyPI. The short-term constraint is the
author's time. When those conflict, the constraint wins — but record the debt in
`notes/backlog.md`.

## Terminology

- **config**: a YAML file under `[configs] directory` holding the input parameters of simulations. Each of its top-level keys, the header tag aside, is the **config entry** of one simulation.
- **batch**: a set of simulations, here those of a config. It is identified by the path of the config relative to the configs directory, without `.yaml` (`statics/gaps`); a glob selects several.

Say "batch" for the set of simulations and "config" for the file holding their parameters.

Wherever a batch (glob) is accepted, so is the path of the config: a string ending in `.yaml`, resolved from the cwd and rejected outside the configs directory. Pass such arguments through `configs.as_batch` before using them as identifiers.

## Maturity tiers

Treat these differently:

| module | status | rule |
|---|---|---|
| `settings`, `configs`, `iocore`, `serializers`, `simulations`, `runsim` | **stable core** | in daily use across projects; change conservatively |
| `analysis/quantities`, `analysis/filters` | maturing | API mostly settled; refactor freely but keep `Measure`/`Function` semantics |
| `analysis/organize` | alpha | the numpy→xarray promotion is half-done; expect rough edges |
| `analysis/plotting`, `analysis/axes_grid`, `analysis/grids` | experimental | actively reshaped; breaking changes are fine |
| `extensions/*` | per-backend glue | only `ext_tenpy` is currently exercised |

## Conventions

- Terse code. No comments for self-evident lines; a short comment justifying a
  non-obvious approach is welcome.
- Existing markers are meaningful and worth grepping: `TODO`, `FIXME`, `OPT`
  (optimization opportunity), `DEL` (dead once X lands), `NOTE`, `HACK`.
- `ruff` via pre-commit; per-file `# ruff: noqa:` headers where the style is
  deliberate (e.g. lambdas in `quantities`).
- Commit messages are "gitmoji + scope: short description", e.g. `🐛 configs: fix
  locking`, `✨ analysis.filters: logscale devs`.
- Standard emojis: ✨ feature, 🐛 bug, 🚑 critical hotfix, 🩹 non-critical fix,
  ♻️ refactor, 💥 breaking change, 🚧 WIP, 💩 bad code needing rework, 🔧 config,
  ⬆️/⬇️ deps, ✏️ typo, 🎨 format/structure, ⚡️ performance, 🚨 linter, 📝 docs,
  💬 text/literals, 💡 comments/ideas, 🦺 validation, 🙂 UX,
  🍻 hacky code, 🤖 agents files (CLAUDE.md, skills).
- Classify more severely in the stable core (wrong results or data loss are
  🚑, a crash on a supported path is 🐛), less so for analysis and plotting
  (mostly patches 🩹 of experimental code).

## Asset registry invariants

`Simulation` links the `[IO-handlers]` entries whose template has no `$key`; a `$key`
template (`dat`, `aux`) declares an *asset family*, resolved on demand by
`link(key, via=...)`. Extra keys linked on a writable simulation are recorded in the
`assets` section of the `meta` handle (simsio's own record: `uuid`, `vcs`, `cpu_time`,
`assets`; never in `par`, which holds only what determines the result) and re-linked
(never loaded) when the simulation is reopened. Four invariants, each load-bearing — do
not "simplify" them away:

- **`.simsiorc` owns location, the registry owns encoding.** The record stores the
  *handler name* plus the serializer actually used, never a resolved path, so a shared
  or relocated tree resolves through the receiver's rc. `_register` rejects `path=`
  for this reason.
- **It is written only through `dump`** (or `stash`, which dumps one asset plus the
  registry, i.e. `meta`). No write-on-link, so a crash leaves no registration without a file.
- **No locking**, because `from_config` already renames the config key to `<uuid>~R`
  under an `fcntl` lock — one writer per uid — and readonly opens never write.
  A config-less run (`run_sim` with no `-b`, i.e. writable `Simulation(uuid)` from
  its stored par) skips that rename: there one writer per uid is the launcher's job
  (e.g. one slurm array task per uid). A writable `Simulation` takes `uid=None` (new)
  or a UUID with a stored par or a `cfg`, and raises before writing anything otherwise.
- **Union, never prune.** A re-run adds to the record; missing files are warned about
  once at open (at INFO on readonly opens, where only access fails). Nothing is
  deleted implicitly (`unlink` is the explicit way).

Every simulation, readonly included, needs a `meta` handler in the rc (`settings.check_rc`). There is no migration for simulations written before `meta` existed: rerun them.

## Branches

`develop` is the base branch. A one-commit bugfix or patch can go straight onto
it. Anything else starts a new feature branch (small changes can always be
fast-forwarded into `develop` if needed).

`main` is an occasional integration snapshot, behind `develop`: it holds a
stable version of simsio's core library and a preliminary, pre-xarray draft of
the analysis subpackage.

## Working in-place from a parent project

The submodule is edited directly and its commits are the only copy of the work.
Therefore:

- **Commit inside the submodule before ending any session that changed it**, even
  as WIP: an uncommitted change here is one `git submodule update` away from being
  lost. Bumping the gitlink in the parent repo is a separate, optional step — the
  parent's history does not need to track every simsio commit, so do it when it is
  convenient rather than by reflex.
- Never run `git submodule update` in the parent without checking
  `git -C lib/simsio status` first.
- Test against the parent project's real data — that is the point of this setup.
  There is no test suite; a scratch script that exercises the changed path on actual
  simulations is the substitute. When such a check guards against an important
  failure, describe it in `tests/candidates.md`, the list of tests to write first.

## Persistent backlog

`notes/backlog.md` is the memory of unfinished business: known bugs, half-implemented
features, and ideas raised but not built. Append to it whenever something is found
and not fixed. It is committed on purpose — it must survive across sessions and
across projects.

It is grouped by area, not by severity: put an item in the section it belongs to and
mark it with the same gitmoji the commit closing it would carry (🐛 / 🩹 / 🚧 / 💡,
legend at the top of the file). Add a section rather than letting a catch-all grow.
