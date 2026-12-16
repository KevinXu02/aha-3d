# Minimum Mode tools

```python
from aha3d.video_input.survey import Survey
s = Survey.open("../context.json")
views = s.representatives()
```

Use the host Python for photos and Blender for evaluated geometry. Both session work directories
resolve `../context.json`. The runner reserves sibling `NAME.runner.log` and `NAME.run.json` for `--out NAME`.
Redirect shell output elsewhere.

Open only the category needed for the current step. Run from the session's work directory.
Pass an absolute file to `--script`, a JSON file to `--spec` and a fresh nonexistent directory to `--out`.
Use `--python` or `--blender`. Only Blender accepts `--scene`. Python tools take scene paths in JSON.
Built-ins manage GPU leases. Launch custom GPU Blender workers through `tools/gpu_blender.py`.

| Category and guide | Tool | Use |
| --- | --- | --- |
| [Reference](./reference_and_measurement.md) | reference_views | Survey, render_sections, rectify, mirror_quadrant and landmarks |
| | sam3_measure | Text masks and visible 3D bounds |
| | json_query | Page through large reports |
| [Modeling](./modeling_and_shell.md) | shell_build | Walls, openings and slabs |
| | pillow_craft | Supported pillows and cushions |
| | cloth_drape | Curtains and fitted cloth |
| | Blender modules | grounding (place_on_support, flush_to_wall), roomkit, semantics, furniture_symmetry, cabinets, camera |
| [Inspection](./inspection_and_verification.md) | quick_review | Contours, sections, signed depth and read-only suggest_fit |
| | preview_compare | Photo and Workbench pairs |
| | depth_compare | Paired depth residuals |
| | contact_report | Targeted contacts and room_audit.audit_room |
| | scene_query | Bounds and surfaces |
| [Appearance](./appearance_and_scoring.md) | delight | Remove illumination from crops |
| | window_screens | Glazing and shades |
| | selective_fit | Test lighting and material edits |
| | score_views | Cycles comparisons and metrics |
| | Host and Blender | floor_measure, procedural.materials_blender |
| [Export and reuse](./export_and_library.md) | aha3d export-browser | Interactive viewer |
| | reconstruction_scripts list/run | Discover, run and share helpers |

For cross-worktree reuse set `AHA3D_SCRIPT_LIBRARY` to an absolute shared directory.
Discovery uses `families.json` selections or the latest versions without that file.
`--share` registers a version usable by path. Use `$aha3d-curate-scripts` to review and select it.
