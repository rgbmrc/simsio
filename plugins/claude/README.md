# simsio plugin

Claude Code plugin for [simsio](https://github.com/rgbmrc/simsio):

- **skills:** `run`, `analyze`, `register`
- **scripts:** `skills/register/batch.py` renames and deletes batches, together with their results and register entries

Install, one of:

- from the marketplace of the simsio repository: `/plugin install simsio --marketplace rgbmrc/simsio`;
- in a project with simsio as a submodule: symlink this folder as `.claude/skills/simsio`. No installation, and edits are made in place.

Not both in the same project.

Needs from the project:

- simsio installed, with a `.simsiorc` at the root
- the location of the simulation registers, set in the project rules (default `notes/sim-register.md`)
