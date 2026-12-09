"""Geometry authoring schema, script compiler, alignment helpers, and bounded review loop."""
import json
from aha3d.furniture_priors import RULES as FURNITURE_RULES, BLENDER_API
import math
import os
from pathlib import Path
import re
import signal
import subprocess

from aha3d.core.image_grid import _grid, crop_regions
from aha3d.engine import measure
from aha3d.engine.decision import (BOOLEAN, INTEGER, NO_TOOLS, STRING, Thread, apply_edits, array, strict_object)
from aha3d.io import file_record, now, read, write

MODEL = 'gpt-6-astra'
MAX_PROBE_ROUNDS = 2
MAX_PROBES = 40
MAX_FIXES = 3
BLENDER_TIMEOUT = 2400
RUNNER = Path(__file__).with_name('author_runner.py')
IDENTIFIER = re.compile(r'^[a-z][a-z0-9_]{0,63}$')


class GeometryError(RuntimeError):
    pass


class FocusError(GeometryError):
    """The inspection found a root without source-view or plan/side focus evidence."""


class InspectionTimeout(GeometryError):
    """The inspection of a version exceeded BLENDER_TIMEOUT."""


RULES = '''FIXED GEOMETRY AUTHOR (gpt-6-astra). You author ONE editable static indoor Blender scene from
ONE source photograph. A program runs the stage: it measured the source references for you, runs
your script in background Blender, renders the source view, builds layout and object inspection
evidence, and exports the final scene. You decide; the program executes.

SOURCE AND SCOPE
- Only source observations exist for you: the attached photo and the program's measurements of its
  source-only Pi3X geometry/camera and SAM3 class masks. No ground truth, other scenes or scores.
- World basis: aligned, Z up, approximate predicted metres, uniform scale 1, the exact shared source
  camera. Pi3X geometry is a reference, not the authored room.
- Build the room structure (floor, walls, ceiling, openings, windows, doors), every main furniture item,
  fixtures and decorations as complete editable semantic objects. Preserve facing, proportions,
  support (objects rest on the floor or on their support), occlusion and spatial relations. Keep
  hidden completions simple and record their uncertainty.
- Custom 3D components are expected wherever boxes miss an important silhouette (lathes, tubes,
  curves, extrusions, bevelled panels, slats). A registered asset may be used only when its shape
  fits the source (catalog at the end).
- projected_texture (source-photo projection) is allowed ONLY on planar art and on exterior scenery
  seen through windows. Never project onto furniture or room surfaces; no camera-facing billboards.
- Give every material an ordinary plausible colour/roughness and light the room with an ordinary
  initial setup (area lights at windows and fixtures plus fill). A later stage refines appearance.
- Budget: one initial version plus AT MOST ONE consolidated geometry repair, made after the program
  shows you the review evidence. Fixing a script error does not consume the repair.

SCRIPT CONTRACT
The script defines `def build(ctx):` (plus any helper functions). It runs in Blender 5 with these
names already defined; no imports are needed (`import bmesh` is allowed):
  bpy, np (numpy), math, random, Vector, Matrix, Euler
  ctx.scene; ctx.K (3x3 intrinsics in photo pixels); ctx.c2w (4x4 camera-to-world, OpenCV axes
    right/down/forward); ctx.size (W, H); ctx.photo
  root(id, semantic_class) -> new Empty at the world origin, tagged with the stable lower_snake_case ID
  attach(obj, root) -> parent a part to its root, keeping the part's world placement
  box(name, location, dimensions, material, edge=0.015) -> bevelled box mesh centred at a WORLD location
  make_material(name, {"color": [r, g, b], "roughness": r, "metallic": m, "noise": optional scale})
  area_light(name, position, target, energy, size)
  projected_texture(obj) -> planar art / window scenery only
  place_asset(asset_id, location=(x, y, z), rotation=degrees_about_z, scale=1.0, instance_id=id)
    -> the asset's own tagged root (do not root() it again)
  tag_root(obj, semantic_class, id) -> tag an existing complete object as a root
Every mesh or curve belongs under exactly one root: root() then attach() each part, or place_asset.
One stable ID per object; the root IDs are exactly the object IDs you declare; at least three roots.
Every root must be at least partly visible in the source view: the inspection needs a source-view and a
plan/side focus image of each root. Attach invisible completions (walls behind the camera, hidden
ceiling or floor parts) to a visible structural root such as room_envelope, not to roots of their own.
Link new objects to ctx.scene.collection (bpy.ops primitives do this). Set the world and the lights
yourself (the default world is dark grey). random and numpy are seeded with 0.
The program sets the exact camera, raster, packing, saving and rendering. Geometry preview images use
neutral Workbench; the saved scene retains its renderer settings for later material and final stages.
Do not change the camera or renderer, save, render, or read files other than ctx.photo.

ANSWERS
- Pixel coordinates are top-left photo pixels [x0, y0, x1, y1], x right, y down (gridded photo).
- edits are exact search/replace operations on the CURRENT script, applied in order; each `old`
  must occur exactly once. Prefer edits; send a complete `script` only when most of it changes.
- Fields a request does not use stay empty ([] or "").
''' + '\n' + FURNITURE_RULES + BLENDER_API

D1 = '''REQUEST d1_author. Attached images: 1 the source photo; 2 the same photo with a labelled 100-pixel
grid; 3 the plan view of the reference points (metre grid, colour = height, camera marked){overlay}.
MEASUREMENTS below: camera, floor height, room extents, per-class SAM3 masks (photo boxes and 3D
percentiles) and a probe grid of 3D points under photo pixels.
Answer EITHER
(a) a probe request: up to {probes} `probes` (name, x, y) where you need the 3D point under a photo
    pixel (object corners, wall junctions, tops and feet of furniture); script empty. The program
    answers in the next turn. Probe rounds left: {rounds}.
OR
(b) the scene: `objects` = every object root you will build (id; semantic_class; furniture = true for
    furniture, lamps and wall art/decor, false for walls, floor, ceiling, windows, doors and other
    structure; observation = what the photo shows; bbox_xyxy = its photo box, [0,0,0,0] if not
    visible), `relationships` (id, text) and `uncertainties` for the review scope, and `script`.
MEASUREMENTS: {measurements}
'''

PROBES = '''PROBE RESULTS: nearest measured 3D point under each requested pixel (xyz in metres, pixel_distance in
photo pixels, layer of the reference point), or null:
{results}
{more}'''

FIX = '''REQUEST {name}. The program ran your {version} script and it failed {stage}:
{error}
Return `edits` (preferred) or a complete `script` that fixes this failure without otherwise changing
the authored geometry, and `notes` saying what you changed. This is a runtime fix; it does not consume
the repair.'''

EVIDENCE = '''Attached for {version}: 1 photo | render side by side at the source camera; 2 the overview sheet
(source view, top, front and side X-ray overlays of the authored scene on the reference); then the
object sheets (per object: plan focus | source-view focus); last the identical-grid photo/render
crops of your declared object boxes.
DECLARED vs RENDERED (your photo box vs the rendered root's projected box; frustum only, occlusion
ignored; iou, centre offset dx/dy and size ratio w/h): {table}
SCENE SUMMARY (per root: class, world size and bounds in metres, projected box, in-view fraction): {roots}
LIGHTS: {lights}{notes}'''

D2 = '''REQUEST d2_review_{version}. The program built {version} and its evidence.
{evidence}
Review every object concretely (position, size, facing, silhouette, support, occlusion) in
`findings` (id, views, finding). Then decide `repair`: true makes your ONE consolidated geometry and
source-alignment repair now (edits or script; give `objects` again only if IDs, classes or boxes
change, else leave it empty); false keeps {version} as the final version. `limitations` lists what
will remain wrong or uncertain in the final version.'''

D3 = '''REQUEST d3_review_{version}. The program built the repaired version {version}.
{evidence}
Review the final version concretely in `findings` (id, views, finding) and list the remaining
`limitations`. No further geometry change is possible.'''

OBJECT = strict_object(dict(id=STRING, semantic_class=STRING, furniture=BOOLEAN, observation=STRING,
                            bbox_xyxy=array(INTEGER)))
EDIT = strict_object(dict(old=STRING, new=STRING))
FINDING = strict_object(dict(id=STRING, views=STRING, finding=STRING))
AUTHOR_SCHEMA = strict_object(dict(probes=array(strict_object(dict(name=STRING, x=INTEGER, y=INTEGER))),
                                   objects=array(OBJECT), relationships=array(strict_object(dict(id=STRING, text=STRING))),
                                   uncertainties=array(STRING), script=STRING, notes=STRING))
FIX_SCHEMA = strict_object(dict(edits=array(EDIT), script=STRING, notes=STRING))
REVIEW_SCHEMA = strict_object(dict(findings=array(FINDING), repair=BOOLEAN, edits=array(EDIT), script=STRING,
                                   objects=array(OBJECT), limitations=array(STRING), notes=STRING))
FINAL_SCHEMA = strict_object(dict(findings=array(FINDING), limitations=array(STRING), notes=STRING))


def asset_catalog(root):
    """Registered assets as one compact line each (the authors' asset search, done once by the program)."""
    index = Path(root) / 'assets/index.json'
    if not index.exists():
        return ''
    lines = []
    for entry in read(index)['entries']:
        if entry.get('status') != 'registered':
            continue
        size = entry.get('dimensions_m')
        size = 'x'.join('%.2f' % v for v in size) if size else '?'
        lines.append('%s | %s | %s m | origin %s | front %s' % (entry['id'], entry.get('category', ''), size,
                                                                entry.get('origin', '?'), entry.get('forward', '?')))
    return 'REGISTERED ASSETS (id | category | W x D x H | origin | front axis):\n' + '\n'.join(lines) + '\n'


def compile_script(script):
    if not isinstance(script, str) or 'def build(' not in script:
        raise ValueError('script must be complete Python source defining build(ctx)')
    try:
        compile(script, 'author_scene.py', 'exec')
    except SyntaxError as exc:
        raise ValueError('script does not compile: %s (line %s)' % (exc.msg, exc.lineno)) from exc
    return script


def check_objects(objects, size, relationships=()):
    w, h = size
    if not objects:
        raise ValueError('Declare every object root in objects')
    ids = [o['id'] for o in objects]
    if len(set(ids)) != len(ids):
        raise ValueError('Object IDs must be unique')
    for o in objects:
        if not IDENTIFIER.match(o['id']):
            raise ValueError('Object ID must be lower_snake_case: %r' % o['id'])
        if not o['semantic_class'].strip():
            raise ValueError('Object %s needs a semantic_class' % o['id'])
        box = o['bbox_xyxy']
        if len(box) != 4:
            raise ValueError('bbox_xyxy of %s needs four integers' % o['id'])
        if any(box) and not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
            raise ValueError('bbox_xyxy of %s must lie in the %dx%d photo with x0<x1, y0<y1 (or be all zero)' % (o['id'], w, h))
    names = [r['id'] for r in relationships]
    if len(set(names)) != len(names) or set(names) & set(ids):
        raise ValueError('Relationship IDs must be unique and differ from object IDs')


def author_validator(size, allow_probes):
    def validate(value):
        if value['probes'] and not value['script'].strip():
            if not allow_probes:
                raise ValueError('No probe rounds remain; author the scene now (objects and script)')
            if len(value['probes']) > MAX_PROBES:
                raise ValueError('At most %d probes per round' % MAX_PROBES)
            return value
        check_objects(value['objects'], size, value['relationships'])
        compile_script(value['script'])
        return value
    return validate


def resolve(value, current):
    """The script an answer produces: its edits applied to CURRENT, or its complete script."""
    if value['edits'] and value['script'].strip():
        raise ValueError('Send edits or a complete script, not both')
    if value['edits']:
        return compile_script(apply_edits(current, value['edits']))
    if value['script'].strip():
        return compile_script(value['script'])
    raise ValueError('The answer changes nothing: send edits or a complete script')


def fix_validator(current):
    def validate(value):
        return dict(value, resolved_script=resolve(value, current))
    return validate


def review_validator(current, size):
    def validate(value):
        if not value['findings']:
            raise ValueError('Review every object in findings')
        if value['repair']:
            value = dict(value, resolved_script=resolve(value, current))
            if value['objects']:
                check_objects(value['objects'], size)
        return value
    return validate


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def alignment(objects, summary):
    """Declared photo box vs rendered projected box, per declared object."""
    roots = {r['id']: r for r in summary['roots']}
    rows = []
    for o in objects:
        box, root = o['bbox_xyxy'], roots.get(o['id'])
        if root is None:
            rows.append(dict(id=o['id'], status='no root with this ID in the saved scene'))
            continue
        rendered = root['projected_bbox_xyxy']
        if not any(box) or not rendered:
            rows.append(dict(id=o['id'], declared=box if any(box) else None, rendered=rendered,
                             status='not comparable (hidden or outside the view)'))
            continue
        rows.append(dict(id=o['id'], declared=box, rendered=rendered, iou=round(iou(box, rendered), 2),
                         dx=round((rendered[0] + rendered[2] - box[0] - box[2]) / 2), dy=round((rendered[1] + rendered[3] - box[1] - box[3]) / 2),
                         w_ratio=round((rendered[2] - rendered[0]) / max(1, box[2] - box[0]), 2),
                         h_ratio=round((rendered[3] - rendered[1]) / max(1, box[3] - box[1]), 2)))
    extra = sorted(set(roots) - {o['id'] for o in objects})
    if extra:
        rows.append(dict(undeclared_roots=extra))
    return rows


def inspection_config(bounds, pad=.15):
    lo = [v - pad for v in bounds['min']]
    hi = [v + pad for v in bounds['max']]
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    span = [b - a for a, b in zip(lo, hi)]
    crop = [[round(lo[k], 3), round(hi[k], 3)] for k in range(3)]
    view = lambda location, target, rotation, scale: dict(location=[round(v, 3) for v in location],
        target=[round(v, 3) for v in target], rotation_euler=rotation, ortho_scale=round(scale * 1.05, 3), crop_xyz_m=crop)
    return dict(model_to_world=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                model_transform_reason='Authored directly in the exact cached aligned world basis, native predicted units; '
                                       'no scaling or camera refit (fixed-pipeline runner).',
                resolution=700, edge_width_m=.004, edge_angle_degrees=38, source_frames=[0], retain_view_geometry=False,
                views=dict(top=view([c[0], c[1], hi[2] + 5], [c[0], c[1], lo[2]], [0, 0, 0], max(span[0], span[1])),
                           front=view([c[0], lo[1] - 10, c[2]], c, [math.pi / 2, 0, 0], max(span[0], span[2])),
                           side=view([hi[0] + 10, c[1], c[2]], c, [math.pi / 2, 0, math.pi / 2], max(span[1], span[2]))))


def tail(log, lines=40):
    text = Path(log).read_text(errors='replace').splitlines() if Path(log).exists() else []
    marked = [l for l in text if 'FIXED_AUTHOR_ERROR' in l]
    start = next((i for i, l in enumerate(text) if l.startswith('Traceback')), None)
    picked = text[start:] if start is not None else text
    return '\n'.join((marked or [])[-3:] + picked[-lines:])


class Author:
    """One bounded geometry case; every program step is idempotent and every decision cached by name."""

    def __init__(self, ctx, thread=None):
        self.ctx = ctx
        self.root = Path(ctx['root']).resolve()
        self.scene, self.task = ctx['scene'], ctx['task']
        self.reference, self.runtime, self.item = ctx['reference'], ctx['runtime'], ctx['item']
        self.size = (self.item['width'], self.item['height'])
        self.sdir, self.rdir = self.root / 'scenes' / self.scene, self.root / 'runs' / self.scene
        self.case = Path(ctx['case'])
        for directory in (self.sdir, self.rdir, self.case):
            directory.mkdir(parents=True, exist_ok=True)
        self.thread = thread or Thread(self.case / 'decisions', model=MODEL,
                                       effort=ctx['protocol'].get('reasoning_effort', 'high'))
        self.record_path = self.case / 'fixed_geometry.json'
        self.record = read(self.record_path) if self.record_path.exists() else dict(
            scene=self.scene, task=self.task, control='fixed pipeline', model=MODEL, started_at=now(),
            plumbing_fixes=[], versions={})

    def save(self):
        write(self.record_path, self.record)

    def env(self):
        return dict(os.environ, PYTHONPATH=str(self.root / 'src'), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                    CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', MKL_NUM_THREADS='8')

    def process(self, command, log, timeout=BLENDER_TIMEOUT):
        """Run once; an existing log with its exit file is the recorded result (never rerun)."""
        log = Path(log)
        exit_file = Path(str(log) + '.exit')
        if exit_file.exists():
            return int(exit_file.read_text())
        with log.open('w') as stream:
            process = subprocess.Popen(list(map(str, command)), cwd=self.root, env=self.env(), stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # Stop its Blender children too, or they keep writing into the version's outputs.
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = 124
        exit_file.write_text(str(code) + '\n')
        return code

    # ---------- decisions ----------
    def images_d1(self, measured):
        images = [self.reference['input'], measured['images']['photo_grid'], measured['images']['plan']]
        overlay = Path(self.reference['source_views']).parent / 'source_000000_overlay.png'
        return images + ([str(overlay)] if overlay.exists() else [])

    def author(self):
        measured = measure.report(self.reference, self.rdir / 'measure')
        images = self.images_d1(measured)
        overlay = '; 4 the reference mesh projected over the photo (cyan = retained reference)' if len(images) > 3 else ''
        prompt = (NO_TOOLS + '\n\n' + RULES + '\n' + asset_catalog(self.root) + '\n' +
                  D1.format(overlay=overlay, probes=MAX_PROBES, rounds=MAX_PROBE_ROUNDS,
                            measurements=measure.compact(measured)))
        answer = self.thread.ask('d1_author', prompt, AUTHOR_SCHEMA, images=images,
                                 validate=author_validator(self.size, True))
        rounds = 0
        while answer['probes'] and not answer['script'].strip():
            rounds += 1
            results = measure.probe(self.reference, answer['probes'])
            write(self.rdir / 'measure' / ('probes_%02d.json' % rounds), results)
            more = ('You may request one more probe round, or author the scene now.' if rounds < MAX_PROBE_ROUNDS
                    else 'No probe rounds remain: author the scene now (objects and script).')
            answer = self.thread.ask('d1_author_probes_%02d' % rounds,
                                     PROBES.format(results=json.dumps(results, separators=(',', ':')), more=more),
                                     AUTHOR_SCHEMA, validate=author_validator(self.size, rounds < MAX_PROBE_ROUNDS))
        self.record['probe_rounds'] = rounds
        self.save()
        return answer

    def scope(self, answer):
        path = self.sdir / 'scope.json'
        if (self.root / 'deliveries' / self.scene / 'acceptance' / self.task / 'scope.json').is_file():
            return path
        scope = dict(scene=self.scene, task=self.task, kind='reconstruction', reference_reconstruction=True,
                     source_image=self.reference['input'], render='stills',
                     required_artifacts=['scene', 'render', 'mesh', 'furniture_mesh', 'camera'], repair_budget=1,
                     subjects=[o['id'] for o in answer['objects']] + [r['id'] for r in answer['relationships']],
                     source_inventory={o['id']: o['observation'] for o in answer['objects']},
                     relationships={r['id']: r['text'] for r in answer['relationships']},
                     uncertainties=list(answer['uncertainties']))
        write(path, scope)
        command = [self.runtime['python'], '-m', 'aha3d', 'acceptance', 'init', str(path), '--session', self.thread.thread_id]
        result = subprocess.run(command, cwd=self.root, env=self.env(), capture_output=True, text=True)
        if result.returncode:
            raise GeometryError('acceptance init failed: ' + (result.stderr or result.stdout)[-2000:])
        return path

    # ---------- program steps ----------
    def build(self, number, script):
        """Run version NUMBER's script, with model fixes for failures; returns the version directory."""
        version = 'v%02d' % number
        final = self.rdir / version
        if (final / 'room.blend').is_file() and (final / 'authoring.json').is_file():
            return final, read(final / 'authoring.json').get('script_text') or script
        for attempt in range(MAX_FIXES + 1):
            path = self.sdir / ('author_scene_%s%s.py' % (version, '' if attempt == 0 else '_fix%d' % attempt))
            if path.exists() and path.read_text() != script:
                raise GeometryError('Script file changed outside the program: ' + str(path))
            path.write_text(script)
            out = self.rdir / ('%s_try%d' % (version, attempt))
            context = self.sdir / ('author_context_%s.json' % version)
            write(context, dict(size=list(self.size), photo=self.reference['input'], cameras=self.reference['cameras'],
                                version=version, project_root=str(self.root), model=MODEL))
            code = self.process([self.runtime['blender'], '-b', '-t', '8', '--python-exit-code', '1', '--python', RUNNER,
                                 '--', '--script', path, '--context', context, '--out', out],
                                self.rdir / ('author_%s_try%d.log' % (version, attempt)))
            if code == 0:
                out.rename(final)
                (self.sdir / 'author_scene.py').write_text(script)
                authoring = read(final / 'authoring.json')
                write(final / 'authoring.json', dict(authoring, script_text=script, attempts=attempt + 1))
                self.record['versions'][version] = dict(script=str(path), script_file=file_record(path), attempts=attempt + 1,
                                                        blend=str(final / 'room.blend'), render=str(final / 'input_view.png'))
                self.save()
                return final, script
            if attempt == MAX_FIXES:
                raise GeometryError('%s still fails after %d fixes; see %s' % (version, MAX_FIXES, out))
            error = tail(self.rdir / ('author_%s_try%d.log' % (version, attempt)))
            name = 'fix_%s_%d' % (version, attempt + 1)
            answer = self.thread.ask(name, FIX.format(name=name, version=version, stage='in Blender', error=error),
                                     FIX_SCHEMA, validate=fix_validator(script))
            self.record['plumbing_fixes'].append(dict(version=version, kind='runtime', error=error.splitlines()[-1] if error else '',
                                                      fix=answer['notes'], decision=name, authored_parameters_changed=False))
            self.save()
            script = answer['resolved_script']

    def supersede(self, version, number):
        """Move every file of a failed VERSION aside (never deleted) so it can be rebuilt."""
        for base in (self.rdir, self.sdir):
            target = base / 'superseded' / ('%s_%d' % (version, number))
            for path in sorted(base.iterdir()):
                if path.name != 'superseded' and re.search(r'(^|_)%s($|[_.])' % version, path.name):
                    target.mkdir(parents=True, exist_ok=True)
                    path.rename(target / path.name)
        self.record['versions'].pop(version, None)
        self.save()

    def version(self, number, script, objects):
        """Build and inspect version NUMBER; focus failures go back to the model as fix turns."""
        version = 'v%02d' % number
        for attempt in range(MAX_FIXES + 1):
            vdir, script = self.build(number, script)
            try:
                evidence, summary = self.inspect(number, objects)
                return vdir, script, evidence, summary
            except FocusError as exc:
                if attempt == MAX_FIXES:
                    raise
                name = 'fix_%s_inspect_%d' % (version, attempt + 1)
                answer = self.thread.ask(name, FIX.format(name=name, version=version, stage='in the layout inspection',
                                                          error=str(exc) + ' (every root must be at least partly visible in '
                                                          'the source view; attach hidden parts to a visible root)'),
                                         FIX_SCHEMA, validate=fix_validator(script))
                self.record['plumbing_fixes'].append(dict(version=version, kind='inspection', error=str(exc)[:300],
                                                          fix=answer['notes'], decision=name, authored_parameters_changed=False))
                self.supersede(version, attempt + 1)
                script = answer['resolved_script']

    def inspect(self, number, objects):
        version = 'v%02d' % number
        vdir = self.rdir / version
        summary = read(vdir / 'scene_summary.json')
        config_path = self.sdir / ('inspection_config_%s.json' % version)
        write(config_path, inspection_config(summary['bounds']))
        visible = [r['id'] for r in summary['roots'] if r['projected_bbox_xyxy']]
        pi3x = Path(self.reference['pi3x'])
        spec_path = self.sdir / ('layout_spec_%s.json' % version)
        write(spec_path, dict(source_scene=str(vdir / 'room.blend'), reference=self.reference['reference'],
                              cameras=self.reference['cameras'], inputs=str(pi3x / 'inputs.npz'),
                              inputs_metadata=str(pi3x / 'inputs.json'), reference_manifest=self.reference['reference_manifest'],
                              source_image=self.reference['input'], config=str(config_path), required_object_ids=visible,
                              pipeline_context=dict(scene=self.scene, task=self.task, model=MODEL, uniform_scale=1,
                                                    appearance_refinement=False)))
        layout = self.rdir / ('%s_layout' % version)
        log = self.rdir / ('inspect_%s.log' % version)
        raise NotImplementedError('Single-image benchmark layout inspection is not included in minimal OSS')

    def crops(self, version, objects, per_sheet=12):
        out = self.rdir / ('%s_regions' % version)
        regions = [dict(id=o['id'], bbox_xyxy=list(map(int, o['bbox_xyxy']))) for o in objects if any(o['bbox_xyxy'])]
        if not regions:
            return []
        if not (out / 'regions.json').exists():
            crop_regions(self.reference['input'], self.rdir / version / 'input_view.png', regions, out)
        sheets = []
        for start in range(0, len(regions), per_sheet):
            target = self.rdir / ('%s_regions_%02d.jpg' % (version, start // per_sheet + 1))
            if not target.exists():
                _grid([(r['id'] + ' | photo | render', out / (r['id'] + '_comparison.png'))
                       for r in regions[start:start + per_sheet]], 3, (520, 300), target)
            sheets.append(str(target))
        return sheets

    def evidence_text(self, version, objects, summary, evidence):
        roots = [dict(id=r['id'], cls=r['semantic_class'], size=r['size'], min=r['bbox_min'], max=r['bbox_max'],
                      px=r['projected_bbox_xyxy'], view=r['in_view_fraction']) for r in summary['roots']]
        notes = ''
        if evidence['not_visible'] or evidence['excluded_from_focus']:
            notes = ('\nNOT IN THE SOURCE-VIEW FOCUS EVIDENCE (outside the view or occluded): ' +
                     ', '.join(evidence['not_visible'] + evidence['excluded_from_focus']))
        return EVIDENCE.format(version=version, table=json.dumps(alignment(objects, summary), separators=(',', ':')),
                               roots=json.dumps(roots, separators=(',', ':')),
                               lights=json.dumps(summary['lights'], separators=(',', ':')), notes=notes)

    def review_file(self, version, answer, evidence, decision):
        path = self.rdir / ('review_%s.json' % version)
        write(path, dict(version=version, source_fidelity='not_accepted', control='fixed pipeline',
                         reviewed=[Path(p).name for p in evidence['images']], decision=decision,
                         per_object_findings={f['id']: f['finding'] for f in answer['findings']},
                         findings=answer['findings'], limitations=answer['limitations'], notes=answer['notes'],
                         reviewed_in=dict(thread=self.thread.thread_id, decision=decision)))
        return path

    # ---------- the stage ----------
    def run(self):
        result_path = self.rdir / 'final_author_result.json'
        if result_path.exists():
            return read(result_path)
        answer = self.author()
        self.scope(answer)
        objects, script = answer['objects'], answer['script']
        vdir, script, evidence, summary = self.version(1, script, objects)
        review = self.thread.ask('d2_review_v01', D2.format(version='v01', evidence=self.evidence_text('v01', objects, summary, evidence)),
                                 REVIEW_SCHEMA, images=evidence['images'], validate=review_validator(script, self.size))
        visual = self.review_file('v01', review, evidence, 'd2_review_v01')
        final, limitations, repair_count = 1, review['limitations'], 0
        if review['repair']:
            try:
                repaired = review['objects'] or objects
                vdir2, script, evidence2, summary2 = self.version(2, review['resolved_script'], repaired)
            except InspectionTimeout as exc:
                # Geometry stops at the time limit: the inspected and reviewed v01 stays final.
                limitations = [*limitations, 'The v02 repair was not used: ' + str(exc)]
                self.record['inspection_timeout'] = dict(version='v02', kept='v01', error=str(exc))
                self.save()
            else:
                objects, vdir, evidence, summary = repaired, vdir2, evidence2, summary2
                last = self.thread.ask('d3_review_v02', D3.format(version='v02', evidence=self.evidence_text('v02', objects, summary, evidence)),
                                       FINAL_SCHEMA, images=evidence['images'])
                visual = self.review_file('v02', last, evidence, 'd3_review_v02')
                final, limitations, repair_count = 2, last['limitations'], 1
        roots = {r['id'] for r in summary['roots']}
        furniture = [o['id'] for o in objects if o['furniture'] and o['id'] in roots]
        write(self.sdir / 'furniture_ids.json', furniture)
        version = 'v%02d' % final
        inspection = self.record['versions'][version]['inspection']
        manifest = self.rdir / 'run_manifest.json'
        write(manifest, dict(read(manifest) if manifest.exists() else {}, control='fixed pipeline',
            source_observation_boxes=[dict(id=o['id'], bbox_xyxy=o['bbox_xyxy']) for o in objects if any(o['bbox_xyxy'])],
            declared_objects=objects, decisions=str(self.thread.path), plumbing_fixes=self.record['plumbing_fixes'],
            version_history=self.record['versions'], probe_rounds=self.record.get('probe_rounds', 0),
            materials_and_renderer='Initial materials and lights authored in build(); saved scene uses Cycles CPU '
                                   '(16 samples). Geometry development preview uses neutral Workbench.'))
        result = dict(scene=str(vdir / 'room.blend'), furniture_ids=str(self.sdir / 'furniture_ids.json'),
                      visual_review=str(visual), repair_count=repair_count, limitations=limitations)
        self.record.update(final_version=version, repair_count=repair_count, finished_at=now(), result=result)
        self.save()
        return result


def run(ctx, thread=None):
    """Run one bounded geometry case."""
    author = Author(ctx, thread)
    try:
        result = author.run()
    finally:
        author.thread.close()
    write(ctx['result'], result)
    return result
