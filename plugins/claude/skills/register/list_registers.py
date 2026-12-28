"""List of the simulation registers: one line each, from the register file alone.

CLI: see --help.
Prints `<file>  <topic>: <which runs belong here> (<n> entries, last <launch date>[, <k> with outcome])`,
read from the header (`# Simulation register: <topic>`, first `>` line) and the `## <date>: ...` entry titles,
then the entries whose title links a config that does not exist.
Standard library only.
"""

import argparse
import re
from pathlib import Path


def summarize(path):
    text = path.read_text(errors="replace")
    topic = re.search(r"^# Simulation register:\s*(.*)", text, re.MULTILINE)
    scope = re.search(r"^>\s*(.*)", text, re.MULTILINE)
    entries = re.findall(r"^## (\d{4}-\d\d-\d\d)", text, re.MULTILINE)
    outcomes = len(re.findall(r"^- \*\*Outcome:\*\*", text, re.MULTILINE))
    info = f"{len(entries)} entries"
    if entries:
        info += f", last {entries[-1]}"
    if outcomes:
        info += f", {outcomes} with outcome"
    return f"{path.name}  {topic[1] if topic else path.stem}: {scope[1] if scope else '-'} ({info})"


def broken(path):
    """Titles linking a missing config (batch renamed or deleted without updating them)."""
    for title in re.findall(r"^## .*", path.read_text(errors="replace"), re.MULTILINE):
        links = re.findall(r"\]\(([^)\s]+\.yaml)\)", title)
        if not all((path.parent / link).is_file() for link in links):
            yield title


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "root",
        nargs="?",
        type=Path,
        default="jobs/register",
        metavar="DIR",
        help="register dir (default: %(default)s)",
    )
    for path in sorted(ap.parse_args().root.glob("*.md")):
        print(summarize(path))
        for title in broken(path):
            print(f"  missing config: {title}")
