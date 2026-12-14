# Inspection and verification

Run from `<out>/minimum/work/` with absolute replacements for `<ROOT>`, `<PYTHON>` and `<BLENDER>`.
These examples use the shell guide's output. Choose slots that exist in the manifest.

```bash
echo '{"config":"../context.json","scene":"shell/room.blend","slots":[0]}' > compare.json
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --python "<PYTHON>" --script "<ROOT>/tools/reconstruction_scripts/preview_compare.py" --spec compare.json --out preview
echo '{"root_ids":["north"],"fields":["bounds","transform"]}' > query.json
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --blender "<BLENDER>" --scene shell/room.blend --script "<ROOT>/tools/reconstruction_scripts/scene_query.py" --spec query.json --out query
```

- **preview_compare** writes `comparison.png`. Slots alone give full-frame rows. Add `roots` for object crops
  and optionally `xray: true`, or supply `crops` entries with `slot`, `bbox_xyxy` and optional `id`.
  Boxes are half-open diagnostic pixels from the upper left. For another crop reuse `preview` and `config`.
- **depth_compare** takes the same scene spec. With no slots it spreads up to `max_views` (default six).
  Optional `roi_xyxy` uses native pixels. Check joint coverage in `depth_report.json` alongside residual panels.
  Missing paired Pi3X files produce `unavailable`.
- **scene_query** accepts `root_ids`, `names`, `contains`, world `bounds` and `fields` such as surfaces or boundary.
- **contact_report** uses the Blender runner and `{"blend":"shell/room.blend","roots":["north"]}`.
  Supply a nonempty list, optional Blender timeline `frame` and optional `partners` to filter reported contacts.

Before delivery reopen the saved file and examine several views. Pack FILE textures and every UDIM tile.
The host checks calibration, resolution, timeline, packing and linked libraries. Mesh, light and root counts
are informative. Passing these checks does not establish source fidelity.
