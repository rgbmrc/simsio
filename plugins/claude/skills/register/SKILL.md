---
name: register
description: Keep the project's simulation registers - short records of launched simulation batches (from simsio configs, or config-less numerical experiments), which outlive their configs and results. Use when launching a batch or helping the user launch one, when checking the outcome of a batch, or when rerunning one after a fix. Not for quick, inconsequential local tests.
---

# Simulation registers

A register is a bare-bones record of what was launched: what, why, with which code, where and, when someone checked, how it went.
Configs and output of failed attempts and outdated experiments get deleted, and config-less runs have no record in the first place: the register is what remains, and knowing what failed has value too.
No physics explanations or result discussion.
Readers are agents (has this been run? with what? did it work?) and the user; content matters, polish does not.

## Location

Set by the project rules (CLAUDE.md, README), together with how registers are split (e.g. one per topic); without one, a single `notes/sim-register.md`.
If registers are split by topic and a batch belongs to none of the existing ones, start a new one and tell the user.
A new register starts as a copy of `${CLAUDE_SKILL_DIR}/header.md`, with its `<...>` filled in and the conventions left as they are (for readers without this skill).

`python ${CLAUDE_SKILL_DIR}/list_registers.py [register dir]` lists the registers, one line each (topic, which runs belong, number of entries, last launch date), e.g. to find the right register or check whether a batch type was run before.

## When to add an entry

Roughly one entry per launch rather than per study; use judgment.

- **Record** batches you launch (using project machinery or from the scratchpad) or help the user prepare or submit (e.g. cluster runs); if you did not launch yourself, offer the entry, or write it once the user confirms the launch.
- **Skip** quick, *inconsequential* local tests (single runs or very small batches), do not reconstruct runs the user did without involving you.

*On a rerun,* handle the first attempt's entry by why it failed. The register records what we chose to run and which results not to trust; code fixes are in the git history. Whether configs and results get deleted is a related but separate decision.

- **drop it**, write the rerun as a first launch: it crashed or produced unusable output because of a launch slip (typo in a config, wrong command argument, insufficient resources requested).
- **rewrite it** for the rerun, with a `Fix:` line: a code bug (of any severity but carrying no science lesson) made it crash, or made its output obviously broken.
- **new entry** otherwise: a bug made plausible results (may have been used) unreliable, or a choice turned out bad (grid, parameters, model, algorithm), whether it crashed or completed. The old entry gets a `fail` outcome with the explanation, and the tag `superseded`.

*When only some sims are rerun,* keep the entry and its date. If a code bug caused it, add a `Fix:` line saying how many were rerun. Sims that failed and were never rerun go in the outcome (how many, uids if few).

## Outcomes

Recording the outcome is optional. Record it if you launched the batch and waited for it, or when asked to check the results of a batch (given its identifier); otherwise skip it.

To find the correct registry entry, run `python ${CLAUDE_SKILL_DIR}/track_batch.py <batch glob> [...]` from the project root and match its output (batch, dates, commit) against the register, starting from the bottom. If no entry matches, tell the user rather than guessing.
It also counts the sims that were not launched, failed, did not finish or have no results: a first check of completion, which says nothing about the quality of the results.
If the runs started from a different commit than the entry says (e.g. HEAD moved while a cluster job was queued), correct the entry.

- `success`: the results are usable for what the batch was launched for. This includes a pilot that changed what we run next: that is its purpose; say what it settled.
- `fail`: they are not; say whether because of a bug or of a choice that turned out bad, and what we learned.

## Superseded batches

The tag `superseded (<why>)` marks results that are no longer the ones to look at: a better batch covers them, or they are out of date (code or model changes, parameters found inadequate). The outcome stays as it is: a `success` can be superseded.

Besides reruns (above), when you record the `success` of a batch that seems to replace earlier production ones, propose the tag for those; the user decides, usually after comparing old and new results.

## Renaming and deleting batches

Done by the user, or when they ask, with `python ${CLAUDE_SKILL_DIR}/batch.py mv|rm` (see `--help`; the project may define a task for it), which also updates the registers. It asks for confirmation; without a terminal it only shows what it would do.
Entries read as if the batch always had its current name: do not record renames. Slurm keeps the old job names, so job ids are what links an entry to them.
`list_registers.py` reports the entries whose linked config does not exist (renamed or deleted by other means).

## Entry format

`<...>` is a placeholder, `[...]` optional, `A|B` a choice.

```
## <launch date>: <batch(es), linked to their configs|short title>, <number of sims>
[*<tags, comma-separated: pilot, config-less, deleted, superseded (<why>)>*]
- **Info:** <facts of the launch, no findings; whatever is known, comma-separated: commit, machine (on a cluster: resources, job ids), script (full path)>
- **What:** <1-5 lines, target, grid & important params>
- **Why:** <1 line, e.g. pitfall in previous grid choice, substantial code change>
[- **Fix:** <one line: the code bug(s) fixed before this rerun (commit(s), with the repo if not this one)>]
[- **Outcome:** <check date>, success|fail|...: <telegraphic finding or explanation>[, <link to the note discussing the results>]]

```

- Append new entries at the end; dates are absolute.
- Omit what is not known; do not guess or reconstruct it.
- *Tags*: in the order above, no line if there are none; nothing of this in the title.
  - `pilot`: made to decide what to run next (convergence check, parameter ladder, sizing, smoke test, preflight), as opposed to production. Decided at launch, whatever the outcome.
  - `config-less`: not a simsio batch; say in *Info* where scripts and data are.
  - `deleted`: the results of this launch are gone (deleted, or overwritten by a rerun with its own entry); the batch name stays, without link.
  - `superseded (<why>)`: see above; a few words, e.g. `superseded (by <batch>: no d cutoff)`, with the full batch identifier, or `superseded (old momentum grid)`. Always last.
- *Launch date*: when the batch was started or submitted, not when its params were generated or a queued job started.
- *Commit*: HEAD(s) when the runs started (at launch, write the current HEAD). Add `dirty` if the worktree had uncommitted changes at launch. Do not record the sha of the simsio snapshot.
- Commits are short sha. *Why* and *Fix* may point to a commit in a dependency: name the repo (``tenpy `1234abc` ``). Look there too when tracing the reason of a rerun.
- No tables/numbers beyond what identifies the run (e.g. params grids).
