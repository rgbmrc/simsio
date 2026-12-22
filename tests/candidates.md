# Candidate tests

There is no test suite yet. This file lists the tests worth writing first once there is one: add an entry when a bug or a check shows that a behaviour needs guarding, and delete it when the test exists. Only the important ones: silent failures (wrong results, lost data, duplicated runs) and the main workflow.

An entry says what to set up, what to assert, and what would make the test pass despite the bug.

- **Smoke test of the main workflow.** A fixture project with two tiny configs, exercising `cfg_gen` → `run_sim` → `uids_grid` → `Measure`. Its fixture (temporary project with its own `.simsiorc`) can serve the other tests.
- **Config claim race** (`configs.cfg_claim`, `Simulation.from_config`; bug and past check in `notes/config-locking.md`). A few processes call `from_config` on the same ~30 entries of a temporary project, for both values of `unsafe_update`. Assert: one run per entry, every run's UUID listed in the config, `KeyError` for all the losers. Put a barrier before each `from_config` call: without it the processes drift apart, and the test can pass with the bug present.
