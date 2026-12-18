# Build a local WebGL2 walkthrough

## Run setup

From the repository root set `RUN` to a fresh absolute directory. Keep the
sibling layout so ES imports resolve against the same local dependencies.

```sh
mkdir -p "$RUN/skills"
cp -R .agents/skills/aha3d-realtime-showcase .agents/skills/aha3d-showcase-* "$RUN/skills/"
cd "$RUN"
runtime=skills/aha3d-realtime-showcase/scripts/runtime
bake=skills/aha3d-showcase-visual/scripts/bake
cp "$runtime/../manifest.example.json" showcase_manifest.json
```

Use Blender 5.2 with Cycles and the glTF exporter, Python 3.10+, Node 24.
Set `BLENDER` to the executable and `OIDN_LIB` to the
full path of the OIDN 2 shared library (on Linux, usually
`lib/libOpenImageDenoise.so` beside Blender). Use a virtual environment.
`PYTHON` can override the builder's default `python3`.


In that environment install the build dependencies. Keep the Three.js pin
for the shader chunks. The example contains identifiers only. Supply measured
values, local geometry and recordings according to the [contract](../SKILL.md#parallel-contract).

```sh
python3 -m pip install numpy scipy opencv-python-headless Pillow
npm install --no-save three@0.180.0 esbuild@0.28.2
```

## Visual build

Run during parallel work with a localized assembly (realized instances and
local objects and materials). The [builder](runtime/build.mjs) uses the
[Visual scripts](../../aha3d-showcase-visual/scripts/bake/) for this stage.

```sh
node "$runtime/build.mjs" bake source.blend run
```

### Checkpoints and individual stages

Use a new output directory whenever source geometry, UVs, lights or bake
settings change. Rerunning the builder reuses `packed.blend` and completed
float32 RGBA `<room>-<pass>.npy` files. To resume just the selected passes:

```sh
"$BLENDER" -b run/packed.blend --python-exit-code 1 -P "$bake/bake_lightmaps.py" -- --manifest showcase_manifest.json --out run --passes base,day,ao,fixtures,spill
```

Use the same Blender flags without `--passes` for [audit](../../aha3d-showcase-visual/scripts/bake/audit_bulbs.py)
and [extraction](../../aha3d-showcase-visual/scripts/bake/extract_and_pack_uv2.py) on the source, then
[probe capture](../../aha3d-showcase-visual/scripts/bake/capture_hdr_probe.py) on the packed copy.
[Encoding](../../aha3d-showcase-visual/scripts/bake/denoise_and_encode.py) takes `--manifest` and `--out` under
regular Python. Inspect coverage and clipped fractions per room. Increase
`range` and re-encode if bright areas clip. Omitting `OIDN_LIB` selects a
reported bilateral fallback for previews. Use OIDN for final output.

## Assembly

From the same shell, bundle [main](runtime/main.js) with all three specialists.
This stage copies `media/` to `assets/audio/`, optional `ui/` to `assets/ui/`
and combines the credit files. Reuse visual outputs for code and mix changes.
When dropping assets, remove the corresponding obsolete copies from the
staging site before release.

```sh
node "$runtime/build.mjs" assemble run
```

Follow the [routine checks](../references/integration_and_qa.md#verification)
and package the site with the [packager](../../aha3d-showcase-visual/scripts/bake/package_zip.py).

```sh
python3 "$bake/package_zip.py" run/site run/showcase.zip
```

Only for explicitly requested automated regression testing, optionally install
`playwright-core@1.66.0` alongside the pinned dependencies, set `CHROME` to
Chromium and run `node "$runtime/qa_template.mjs" run/site run`.

## Manifest field guide

Use metres in the [locked world frame](../SKILL.md#2-lock-the-manifest). Angles are radians. Floor polygons are arrays of
[X,Z] pairs. Use unique URL-safe IDs without path separators and reserve
`base`, `day` and `ao` for passes. The manifest is published with the site.
Keep private paths and credentials out of it. Underscore notes are ignored.

| Field | Meaning |
| --- | --- |
| `size`, `gutter`, `range`, `aoDistance` | Square atlas pixels, 3–5 px padding, shared linear GI maximum (default 4), contact distance in metres. |
| `device`, `samples`, `probeWidth` | Omit device for OPTIX then CUDA, or request one backend explicitly. CPU is an explicit diagnostic option. Set samples per pass type and panorama width (default 1536). |
| `day` | Source non-sun light object names and emissive material names for daylight only. Set `azimuth` from −Z toward +X, total `sweep` and optional sunlight `intensity`. Use a diffuse sky without a solar disk in the world. |
| `start`, `yaw`, `eye`, `time` | Standing camera XYZ, initial yaw (default 0 facing −Z), eye height above floor and time from 0 to 1. Optional `speed`, `radius`, `reach`, `pixelBudget` and `shadowRadius` tune navigation and rendering. |
| `rooms[]` | Each `id` selects a source `collection`. Local geometry rotates by `yaw` around the origin before world `offset`. Apply these transforms to your measurements before writing them. An optional `probe` overrides the measured box center. |
| Room surfaces | `plaster` lists source materials for variance smoothing. `windows` entries specify center, horizontal outward unit normal and [width,height]. Use empty openings or list non-emitting glass material names in top-level `transmissive`. |
| Room movement | `walk` is a union of player-center polygons inset from walls and furniture. Optional `floor` is world Y. `surface` selects the default step clip. The first matching `zones[].polygon` overrides it with its `surface`. |
| `rooms[].irSends` | Required reverb send gains for the listener’s room, in order `[footsteps, other contacts]`. |
| `fixtures[]` | Supply `id`, owner `room`, exact source `lights`, unique emissive material names in `emitters`, and runtime highlight `position`, `color`, `intensity` and optional `glow`. A group shares one switch power. Keep the animated sun out of these lists. |
| Fixture `bulbs[]` | One record per bulb/shade pair, with evaluated mesh names and measured world `socket` and `rim` centers. The audit checks a conservative bounding sphere, axial recess and four radial rays. Use an empty list for bare sources. |
| `props[]` | Supply owner `room`, `id`, `kind`, source mesh `objects`, world `pivot`, optional `label`, and either `angle` about a unit `axis` (default +Y) or world vector `displacement`. Optional spring `frequency` defaults to 9. Use these fields for cabinets, drawers and chairs. Switches reference a `fixture`. Motors use `kind: motor`, angular `speed` and a `loop` clip. |
| Door connections | Start closed. Give the door two `rooms`, signed `angle`, closed hinge-to-tip XZ vector `leaf` and a player-center `corridor` overlapping both walk polygons. In the receiving room, `spill` maps each incoming fixture ID to its door ID. The spill pass hides that leaf. |
| `seats[]` | Supply owner `room`, mesh `objects`, seated `eye`, `yaw` and standing eye `exitPos`. Choose an exit inside the walk union beyond every door sweep disk plus player radius, with a clear transfer path. |
| `audio` | Set `playlist` entries with title and local URL (`url`), `musicVolume` in [0,1], `player` with room, world position and motor clip, relative [IR URLs](../../aha3d-showcase-sound/references/sound_and_acoustics.md#music-and-reverb) (`ir`, `musicIr`), stride length and `clips` mapping keys to arrays of local URLs. Include room_tone, exterior_day and exterior_night. Bind a clickable deck with prop kind `player`. Provide multiple takes for each surface. Props can use `clip`, `closeClip`, `stopClip`, `loop` and a local `anchor` offset from the pivot. Seats accept `clip`, `standClip` and an offset from their eye. |
| `qa` | Provide a straight route across each closed leaf, an illuminated view per fixture with optional minimum mean 8-bit luminance delta, and a test clip, source position and listener across a door. Omit the audio door for a single room. |

Use empty arrays for absent fixtures, props, seats, routes and windows. Assign
each mesh to one collection and at most one articulated group. The exporter
keeps the active render UV as TEXCOORD_0, creates LightUV as TEXCOORD_1 and
writes standard GLB batches, per-room triangle UV metadata and a packed blend.
The [baker](../../aha3d-showcase-visual/scripts/bake/bake_lightmaps.py) follows a top-level Principled or Diffuse
color input on temporary copies. Complex shader mixes, generated coordinates,
nested shader groups and materials using multiple source UV sets need specific
review before baking. Check shader sampler limits on mobile when combining many
fixture maps, adjacent probes and texture-heavy materials. Group fixtures that
always switch together.
