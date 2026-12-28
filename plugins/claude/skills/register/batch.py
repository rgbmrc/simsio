"""Rename or delete simsio batches, keeping simulation registers and mentions consistent.

CLI: see --help.
Run from the repo root, in the project's environment (where simsio is installed).
Identifiers are matched whole: `a/b` does not match in `a/b-c`, `old_a/b`, or globs like `a/b*`.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from string import Template

from simsio import SimsQuery
from simsio.configs import (
    as_batch,
    batch_to_path,
    cfg_glob,
    get_cfg_dir,
    path_to_batch,
)
from simsio.settings import rc

# of register entries, written in this order but read in any
TAGS = ["pilot", "config-less", "deleted", "superseded"]
TAG = r"(?:superseded \(.*\)|[a-z-]+)"  # the reason in parentheses is free text
TAG_LINE = re.compile(rf"^\*({TAG}(?:, {TAG})*)\*$")
TEXT = {".md", ".py", ".sh", ".sbatch", ".yaml", ".yml", ".toml", ".txt", ".ipynb"}
UUID = re.compile(r"(?<![0-9a-z])[0-9a-z]{32}(?![0-9a-z])")

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
BATCH, MATCH, WARN = "1;36", "1;31", "1;33"  # bold cyan, red (as grep), yellow


def color(text, code=BATCH):
    return f"\033[{code}m{text}\033[0m" if COLOR else str(text)


def color_name(text, batch):
    """Highlights the identifier of `batch` in `text`, e.g. a config path."""
    return full_name(batch).sub(lambda m: color(m[0]), str(text))


def read(path):
    return path.read_bytes().decode(errors="surrogateescape")


def write(path, text):
    """Atomic; keeps permissions and modification time (of the logs, i.e. of the run)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode(errors="surrogateescape"))
    shutil.copystat(path, tmp)
    os.replace(tmp, path)


def output_dirs(uid):
    """Existing per-sim directories, from the IO handlers of the rc."""
    dirs = set()
    for handler in rc["IO-handlers"].values():
        parts = Path(handler.split(",")[0].strip()).parts
        if "$uid" not in parts[:-1]:
            sys.exit(f"IO handler without a $uid directory, not supported: {handler}")
        root = Path(*parts[: parts.index("$uid") + 1])
        dirs.add(Path(Template(str(root)).substitute(uid=uid)))
    return {d for d in dirs if d.is_dir()}


def logs(uid):
    path = rc["IO-handlers"]["log"].split(",")[0].strip()  # without extension
    return Path().glob(Template(path).substitute(uid=uid) + ".*")


def text_files(extra):
    cmd = ["git", "ls-files", "-coz", "--exclude-standard"]
    git = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    paths = {Path(p) for p in git.split("\0") if p}
    for root in [get_cfg_dir(), *extra]:
        paths |= {Path(os.path.relpath(p)) for p in Path(root).rglob("*")}
    ok = (p for p in paths if p.suffix in TEXT and p.is_file() and not p.is_symlink())
    return sorted(ok)


def full_name(batch):
    """Regex of a batch identifier, bare or in a config path (whose prefix it leaves out)."""
    root = re.escape(get_cfg_dir().name)
    end = r"(?=\.yaml\b|(?!\.?\w|[-/~{\[]|\*(?!\*)))"  # `**`: closes markdown bold
    return re.compile(rf"(?:(?<![\w./-])|(?<=\b{root}/)){re.escape(batch)}{end}")


def excerpt(line, matches, width=110):
    """Part of `line` around the first of the `matches`, with those in it highlighted."""
    start = max(0, min(matches[0].start() - width // 3, len(line) - width))
    end = max(start + width, matches[0].end())
    out, pos = "..." * (start > 0), start
    for m in matches:
        if m.end() <= end:
            out += line[pos : m.start()] + color(m[0], MATCH)
            pos = m.end()
    return out + line[pos:end] + "..." * (end < len(line))


def mentions(files, batch, skip=None):
    """Lines mentioning the last component of `batch`, besides matches of `skip`."""
    name = re.escape(batch.rsplit("/", 1)[-1])
    # a plain word (gs, continuum) only counts if quoted or in a path, not in prose
    left = r"(?<![\w-])" if re.search(r"[\W\d_]", name) else r"(?<=[`\"'\[/])"
    short = re.compile(rf"{left}{name}(?![\w-])")
    out = []
    for path in files:
        if re.match(rf"{name}(-\d\w*)?\.", path.name) and path != batch_to_path(batch):
            out.append(f"{path} (file name)")
        for i, line in enumerate(read(path).split("\n"), 1):
            line = line.strip()
            # blanked, not removed: keeps the positions
            text = skip.sub(lambda m: " " * len(m[0]), line) if skip else line
            if matches := [*short.finditer(text)]:
                out.append(f"{path}:{i}: {excerpt(line, matches)}")
    return out


def show(title, lines, most=30):
    if lines:
        print(f"{title}:", *lines[:most], sep="\n  ")
        if len(lines) > most:
            print(f"  ... and {len(lines) - most} more")


def confirm(question):
    try:
        ok = input(f"{question} [y/N] ").strip().lower() == "y"
    except EOFError:
        ok = False
    if not ok:
        sys.exit("\nnothing done")


def sims(batch):
    """uids of the sims of a batch; exits if it does not exist or has sims running."""
    if not batch_to_path(batch).is_file():
        sys.exit(f"no config {batch_to_path(batch)}")
    keys = SimsQuery(batch, valid_uuid=False).batches[batch]
    if running := [k for k in keys if str(k).endswith("~R")]:
        sys.exit(f"{batch}: marked as running (or killed): {' '.join(running)}")
    return [k for k in map(str, keys) if UUID.fullmatch(k)]


def rename(old, new, extra, names_only=False):
    src, dst = batch_to_path(old), batch_to_path(new)
    if names_only and src.exists():
        sys.exit(f"{src} exists: --names-only is for configs already moved")
    if not names_only and dst.exists():
        sys.exit(f"{dst} exists: merge the configs by hand, then use --names-only")
    uids = sims(new if names_only else old)
    pattern, files = full_name(old), text_files(extra)
    sim_logs = {p for u in uids for p in logs(u)}
    edits, count = {}, {}
    for path in [*sorted(sim_logs), *files]:
        text, n = pattern.subn(lambda _: new, read(path))
        if n:
            edits[path], count[path] = text, n
    n_logs = len(edits.keys() & sim_logs)
    print(f"{color(old)} -> {color(new)}: {len(uids)} sims, {n_logs} logs to edit")
    if not names_only:
        print(f"move {color_name(src, old)} -> {color_name(dst, new)}")
    show("substitute in", [f"{p} ({n})" for p, n in count.items() if p not in sim_logs])
    show("NOT substituted, check by hand", mentions(files, old, pattern))
    if names_only and not edits:
        sys.exit("nothing to substitute")
    confirm("Proceed?")
    for path, text in edits.items():
        write(path, text)
    if not names_only:
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)


def add_tag(lines, i, tag):
    """Adds `tag` to the register entry titled at `lines[i]`."""
    m = TAG_LINE.match(lines[i + 1]) if i + 1 < len(lines) else None
    tags = {tag, *(re.findall(TAG, m[1]) if m else [])}
    order = [t for name in TAGS for t in tags if t.split(" (")[0] == name]
    order += sorted(tags - {*order})
    lines[i + 1 : i + 1 + bool(m)] = [f"*{', '.join(order)}*"]


def mark_deleted(text, batch):
    """Register `text` with the links to the config of `batch` removed, the entries titled
    with it tagged as deleted (unless another linked config remains), and whether any was found.
    """
    path = re.escape(f"{get_cfg_dir().name}/{batch}.yaml")
    link = re.compile(rf"\[([^\]]*)\]\((?:[^)\s]*/)?{path}\)")
    lines, found = text.split("\n"), False
    for i in reversed(range(len(lines))):  # tagging inserts lines
        title = lines[i].startswith("## ")
        name = batch if title else r"\1"
        lines[i], n = link.subn(name, lines[i])
        if title and (n or full_name(batch).search(lines[i])):
            if ".yaml)" not in lines[i]:
                add_tag(lines, i, "deleted")
            found = True
    return "\n".join(lines), found


def remove(batches, extra, registers):
    uids = {b: sims(b) for b in batches}
    gone = {u for us in uids.values() for u in us}
    refused = False
    for path in set(cfg_glob()) - {batch_to_path(b) for b in batches}:
        if used := gone & set(UUID.findall(read(path))):
            name = color_name(path, path_to_batch(path))
            print(f"{name} mentions {len(used)} of these sims, e.g. {min(used)}")
            refused = True
    if refused:
        sys.exit("refused: delete the batches above before, or together")
    dirs = sorted(d for u in gone for d in output_dirs(u))
    du = ["du", "-ch", "--files0-from=-"]
    size = subprocess.run(
        du, input="\0".join(map(str, dirs)), capture_output=True, text=True, check=False
    ).stdout.split("\n")[-2:-1]
    for b, us in uids.items():
        print(f"delete {color_name(batch_to_path(b), b)}: {len(us)} sims")
    print(f"delete {len(dirs)} output directories, {size[0].split()[0] if dirs else 0}")
    edits, unregistered = {}, set(batches)
    for path in sorted(registers.glob("*.md")):
        old = text = read(path)
        for b in batches:
            text, found = mark_deleted(text, b)
            if found:
                unregistered.discard(b)
        if text != old:
            edits[path] = text
            print(f"mark in {path}")
    gone_cfgs = {batch_to_path(b) for b in batches}
    files = [p for p in text_files(extra) if p not in edits.keys() | gone_cfgs]
    for b in batches:
        show(f"other mentions of {color(b)}, left as they are", mentions(files, b))
    for b in sorted(unregistered):
        print(color("WARNING: no register entry for", WARN), color(b))
    confirm("Delete for good?")
    for d in dirs:
        shutil.rmtree(d)
    for path, text in edits.items():
        write(path, text)
    for b in batches:  # last: if interrupted, it can be repeated
        batch_to_path(b).unlink()


MV_HELP = """Move the config of a batch, and substitute the batch identifier (alone or in the
config path) as if it had always been the new one: in the logs of its sims and in the project's text
files (registers, notes, scripts, configs), i.e. those not ignored by git, in the configs directory
or in an --extra one. Other mentions (short names, globs, file names) are only listed."""
RM_HELP = """Delete all outputs of the sims of some batches, then their configs. Refused if another
config mentions any of these sims (e.g. loads them): delete the dependent batch before, or together.
Register entries are tagged `deleted` and their config links removed; other mentions are only
listed."""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Shows what it would do and asks before doing it (without a terminal: a dry run). "
        "Does not reach git history, slurm records, copies on other machines.",
    )
    ap.add_argument(
        "--registers",
        type=Path,
        default="jobs/register",
        metavar="DIR",
        help="register dir (default: %(default)s)",
    )
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="DIR",
        help="git-ignored directory whose text files may mention batches (repeatable)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    mv = sub.add_parser("mv", help="rename a batch", description=MV_HELP)
    mv.add_argument("old", type=as_batch, help="batch or config path")
    mv.add_argument("new", type=as_batch, help="batch or config path")
    mv.add_argument(
        "--names-only",
        action="store_true",
        help="the config was already moved to (or merged into) `new`: only substitute the name",
    )
    rm = sub.add_parser(
        "rm", help="delete batches with their results", description=RM_HELP
    )
    rm.add_argument("batches", nargs="+", type=as_batch, help="batches or config paths")
    args = ap.parse_args()
    if args.cmd == "mv":
        rename(args.old, args.new, args.extra, args.names_only)
    else:
        remove(list(dict.fromkeys(args.batches)), args.extra, args.registers)
