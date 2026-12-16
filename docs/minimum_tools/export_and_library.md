# Export and shared helpers

Export the verified final `minimum/work/scene.blend`. In two-session runs, keep
`minimum/work_round0/` read-only. For `--out page`, the runner owns sibling `page.runner.log`
and `page.run.json`. Redirect stdout to a separate name.

Run from `<out>/minimum/work/`. Replace `<ROOT>`, `<PYTHON>` and `<BLENDER>` with absolute paths.
The agent inherits `AHA3D_SCRIPT_LIBRARY`. For cross-worktree reuse set it to the same absolute shared
directory before starting each run. The default library lives under the current project's `runs/_tools`.

```bash
export PYTHONPATH="<ROOT>/src"
"<PYTHON>" -m aha3d.video_input.reconstruction_scripts list --library "$AHA3D_SCRIPT_LIBRARY" --query "texture crop" --all
"<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --python "<PYTHON>" --script "<ROOT>/tools/reconstruction_scripts/json_query.py" --spec query.json --out page
"<PYTHON>" -m aha3d --root "<ROOT>" export-browser --scene scene.blend --out viewer
```

For the query example use `{"source":"../context.json","paths":["/runtime"]}`.
Export uses the project's local machine profile. If it lives elsewhere, pass its absolute path
with `--runtime`. A run can also request `--export-browser`.

Search before writing code. Inspect a matching helper's manifest and source, then use its absolute script path.
Published versions are read-only. A custom helper defines `run(spec, out)` and returns JSON-serializable data.
After a successful run, `--share` registers the executed version and observed spec keys.

```bash
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --python "<PYTHON>" --script "$PWD/my_crop.py" --spec crop.json --out crop_trial --share "Rectify panel crops and preserve the grain direction"
```

Read `shared.manifest` in the run receipt. Resolve its `script` relative to that manifest. Without `families.json`, discovery shows the latest version
of each name. A curated library exposes only selected versions. New shares remain callable by path until
reviewed with `$aha3d-curate-scripts`. Use that skill separately to select one helper per capability.

## Custom GPU Blender jobs

Built-ins acquire their own leases. For an agent-written GPU Cycles worker use the flat runtime and
the shared lock from the context. Use `<BLENDER>` directly for ordinary CPU editing.

```bash
export PYTHONPATH="<ROOT>/src"
lock=$("<PYTHON>" -c 'import json; print(json.load(open("../context.json"))["gpu_lock"])')
"<PYTHON>" "<ROOT>/tools/gpu_blender.py" --runtime "$PWD/../runtime.json" --gpu-lock "$lock" --out gpu_job -- -b "$PWD/scene.blend" --python-exit-code 1 -P "$PWD/render.py"
```
