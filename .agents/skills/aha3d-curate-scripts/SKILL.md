---
name: aha3d-curate-scripts
description: Select one implementation per capability in the AHA-3D shared reconstruction script library. Use for a library cleanup, a category review, or a review of newly published helpers. Ordinary scene work uses helper discovery directly.
---

# Curate reconstruction helpers

Use the requested checkout or the repository containing this skill's resolved
path. Work from that repository root, even when invoked from another checkout.
Respect the run's `reconstruction_script_library` override, then
`AHA3D_SCRIPT_LIBRARY`, then `runs/_tools/reconstruction-scripts/library`
under that checkout. Confirm which library you found in the report.

## Inventory and delegate

Set `PYTHON` to the project interpreter and `LIBRARY` to the resolved path.

```sh
PYTHONPATH=src "$PYTHON" -m aha3d.video_input.reconstruction_scripts list --library "$LIBRARY" --all
```

This lists active helpers and built-ins. For review, enumerate
`$LIBRARY/*/v*/manifest.json` separately. Compare each `name/version` with the
values of `$LIBRARY/families.json`. Unselected versions are review candidates,
including new shares. Check the checkout and overrides if the library is empty.

On the first or a full pass, cover all helpers. Otherwise focus on new candidates
and their closest existing selections. For an audit-only request, report proposed
changes without editing files.

Group by the job a caller wants done. Delegate independent categories to parallel
read-only subagents when available. Give each reviewer the relevant manifests,
source paths and nearest project functions or built-ins. Review locally if
delegation is unavailable. Reconcile overlaps between categories centrally.

## Pick one implementation

- Ask for one winner per capability, the evidence for that choice, and any
  unique behavior that would be lost. Prefer correct results on representative
  inputs, then generality, reliability, and lower cost. Keep the incumbent on
  a tie. A newer version has no automatic priority.
- Inspect source before running anything. Compare units, coordinates, required
  inputs, outputs, sampling and side effects. Observed keys come from one run.
  Distinct outputs such as signed support gaps and bearing area are different
  capabilities. Do not create extra categories just to keep variants.
- Prefer parameter changes to separate scripts. When implementing a merge,
  use a task-owned `NAME.py`, compare the relevant behaviors in an isolated
  workspace, and register the successful revision via `run` with `--share`.
  Only the executed file is shared. Reuse built-ins when they cover the task.

## Update the library

One editor writes the selection atomically with `aha3d.io.write`. Each value is
a single exact version. Keep unrelated selections intact during a scoped pass.

```json
{"source_photo_sheets": "source_photo_sheets/v1"}
```

Check for live writers or running jobs using paths about to be retired.
Historical references do not require retaining scripts, aliases or old APIs.
Coordinate with publishers using an exclusive `fcntl.flock` on the library's
`.register.lock` during the update. Recheck the reviewed paths, publish the
selection, then retire the superseded versions from the library. Leave run
outputs, in-use paths and concurrent new arrivals untouched.

Check the active list, a broad query, and a retired name. Neither exact search
nor `--all` should expose a rejected version. Report selected and retired
counts, material trade-offs, pending items, and what was actually tested.
