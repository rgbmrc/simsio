"""Summarize the runs of simsio batches, to match them with simulation register entries.

CLI: see --help.
Run from the repo root, in the project's environment (where simsio is installed). For each
batch, prints the number of sims and how many are incomplete, judging from their last run:
- not launched: the config entry has no uuid yet
- failed: ended with an exception
- unfinished: log stops before the final dump (killed, or still running)
- no results: neither of the above, but nothing stored (e.g. only params generated)
Then one line per kind of run found in the logs (script, HEAD when it started, state of the
worktree at launch): dates of the first and last start, how many sims ran it, how many failed.
Restarts and reruns follow the launch; for cluster runs, the earliest line is usually the
local `params` dump, which precedes the submission.
The worktree state comes from the simsio snapshot taken at launch: `dirty`, or `launched at
<sha>` if HEAD moved before the run started (e.g. a queued cluster job). A snapshot which is
not in this repo (e.g. left on the cluster) was most likely dirty.
`(no snapshot)` means state unknown; a rerun launched without one shows that of the previous
run, which simsio keeps in the metadata.
"""

import argparse
import re
import subprocess
from collections import defaultdict
from functools import cache

from simsio import SimsQuery, get_sim

STAMP = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d) (\w+)\s+\| (.*)")
RUN = re.compile(r"Running (\S+\.py) ")  # not 'Running from the stored par'
SHA = r"'([0-9a-f]{7,40})'"
UUID = re.compile(r"[0-9a-z]{32}")
VCS = [  # dict/tuple reprs of `add` lines, and `change vcs.<key> (old, new)` lines
    re.compile(rf"'git_(revision|snapshot)',?:? {SHA}"),
    re.compile(rf"vcs\.git_(revision|snapshot) \({SHA}, {SHA}\)"),
]


def runs(log):
    """[(date, script, revision, snapshot, state)] for each 'Running' entry of a log."""
    out, vcs = [], {}
    for line in log.splitlines():
        if m := STAMP.match(line):
            date, level, msg = m.groups()
            if r := RUN.match(msg):
                vcs = {**vcs}  # recorded values persist across runs unless changed
                out.append([date, r[1], vcs, "unfinished"])
            elif out and msg.startswith("Uncaught exception"):
                out[-1][3] = "failed"
            elif out and level != "WARNING" and out[-1][3] != "failed":
                # run_sim dumps last; only warnings (e.g. unused options) may follow
                out[-1][3] = "done" if msg.startswith("Dumped") else "unfinished"
        for pat in VCS:
            for key, *shas in pat.findall(line):
                vcs[key] = shas[-1]
    return [
        (d, s, v.get("revision", "?"), v.get("snapshot", ""), state)
        for d, s, v, state in out
    ]


@cache
def worktree(rev, snap):
    """State of the worktree at launch, from the snapshot (a clean tree gives its HEAD)."""
    if not snap or snap == rev:
        return "" if snap else " (no snapshot)"
    cmd = ["git", "show", "-s", "--format=%P%x09%s", snap]
    git = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if git.returncode:
        return f" dirty? (snapshot {snap[:7]} not in this repo)"
    parent, subject = git.stdout.strip().split("\t", 1)
    dirty = subject.startswith("simsio snapshot")
    head = parent if dirty else snap
    moved = f" launched at {head[:7]}" if head != rev else ""
    return moved + " dirty" * dirty


def summary(batch, keys):
    # an entry stays `<uid>~R` while its sim runs, or if it was killed
    ids = [k.removesuffix("~R") for k in map(str, keys)]
    uids = [u for u in ids if UUID.fullmatch(u)]
    pending = len(ids) - len(uids)
    kinds, bad = defaultdict(list), defaultdict(list)
    for uid in uids:
        sim = get_sim(uid)
        try:
            log = sim["log"] or ""
        except FileNotFoundError:
            log = ""
        state = "done"
        for date, *kind, state in runs(log):
            kinds[tuple(kind)].append((date, state))
        res = sim.handles["res"].storage
        if state == "done" and not (res.is_file() and res.stat().st_size):
            state = "no results"
        if state != "done":
            bad[state].append(uid)
    done = ", all done" if uids and not (bad or pending) else ""
    print(f"{batch}: {len(ids)} sims{done}")
    if pending:
        print(f"  {pending} not launched")
    for state, ids in sorted(bad.items()):
        some = " ".join(u[:8] for u in ids[:5]) + " ..." * (len(ids) > 5)
        print(f"  {len(ids)} {state}: {some}")
    for (script, rev, snap), starts in sorted(kinds.items(), key=lambda kv: min(kv[1])):
        dates = [d for d, _ in starts]
        span = min(dates) + (f" .. {max(dates)}" if max(dates) != min(dates) else "")
        n = f"{len(starts)} run" + "s" * (len(starts) > 1)
        if failed := sum(state == "failed" for _, state in starts):
            n += f", {failed} failed"
        print(f"  {span}  {script}  HEAD {rev[:7]}{worktree(rev, snap)}  ({n})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("batches", nargs="+", metavar="BATCH", help="batch name or glob")
    query = SimsQuery(*ap.parse_args().batches, valid_uuid=False)
    for batch, keys in query.batches.items():
        summary(batch, keys)
