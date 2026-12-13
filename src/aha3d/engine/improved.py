"""Geometry authoring, structured decision validation and source-image review."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

from aha3d.engine import geometry, measure, review_images
from aha3d.engine.decision import (BOOLEAN, INTEGER, NO_TOOLS, STRING, DecisionError, Thread, array, strict_object)
from aha3d.engine.geometry import D2, D3, EDIT, FINAL_SCHEMA, FINDING, MODEL, GeometryError
from aha3d.io import now, read, write

IMPROVEMENTS = ('p0', 'p1', 'p3')
HERE = Path(__file__).resolve().parent
TRUNCATED = re.compile(r'…(\d+) tokens truncated…')


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Baseline prompt passage not found exactly once: ' + old[:70])
    return text.replace(old, new)


# ---------- P0: truncation check ----------
def truncation(thread, since):
    """Codex truncation markers in tool outputs of THREAD after SINCE (the delivered request texts)."""
    from datetime import datetime
    from aha3d.core.token_usage import rollout
    path = rollout(thread)
    start = datetime.fromisoformat(since.replace('Z', '+00:00'))
    found = []
    with path.open(errors='replace') as stream:
        for line in stream:
            # JSON may encode letters in the marker as Unicode escape sequences.
            if 'tokens truncated' not in line and r'\u' not in line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            stamp = event.get('timestamp')
            if not stamp or datetime.fromisoformat(stamp.replace('Z', '+00:00')) < start:
                continue
            payload = event.get('payload') or {}
            if payload.get('type') in ('custom_tool_call_output', 'function_call_output'):
                found += [int(n) for n in TRUNCATED.findall(json.dumps(payload.get('output'), ensure_ascii=False))]
    return dict(rollout=str(path), since=since, truncated_tokens=found, truncated=bool(found))


class CheckedThread(Thread):
    """A decision thread that fails a turn whose request reached the model truncated."""

    def _tool_turn(self, call, record, text, images):
        sent = now()
        answer = super()._tool_turn(call, record, text, images)
        check = truncation(self.thread_id, sent)
        record['attempts'][-1]['truncation_check'] = check
        self._save()
        if check['truncated']:
            raise DecisionError('Request %s reached the model truncated (%s tokens cut); shorten it' % (
                record['name'], '+'.join(map(str, check['truncated_tokens']))))
        return answer


# ---------- prompts ----------
FACE_HELPER = '''  face(root, target, front='-y') -> turn a complete root (parts attached) about the vertical axis through
    its centre so that its FRONT side faces target, a world point (x, y, z) or another root; front = the side
    of the root AS BUILT that faces its user ('-y', '+y', '-x' or '+x'). face(root, direction=(dx, dy, 0),
    front='-y') faces a horizontal world direction instead.
'''

FACING_RULE = '''- Facing: build every directional object (seats, sofas, beds, desks, cabinets, shelves, TVs, appliances,
  sinks, toilets) UNROTATED with a known front side, attach its parts, then set its heading with
  face(root, target or direction, front=...). Do not compute yaw angles or rotation signs by hand. Call face()
  once the root and its target are in place; the program rejects a build in which a faced root was rotated
  or moved afterwards.
'''

TOP_IMAGE = ('grid; 3 the TOP VIEW of the reference: the source-only reference mesh seen from straight above in the '
             "photo's own colours, with everything above the cut height (the ceiling) removed so floors, rugs, beds and "
             'furniture tops are visible; greyed small squares are low-confidence reference points; white lines are a '
             '1 m world grid (x labels at the bottom, y labels at the left; +x right, +y up); the yellow dot and wedge '
             'are the photo camera and its horizontal field of view{overlay}.')

NAME_FIELD = ('semantic_class; name = 1-4 plain words for what the object looks like in the photo (e.g. "grey fabric '
              'sofa", "terracotta pot"), used as a text prompt to segment it in the photo for the review; furniture')

EVIDENCE_P1 = '''Attached for {version}:
1 COMPARISON: the photo (left) | {version} rendered as an UNLIT grey mesh from the exact source camera (right). The
  unlit mesh uses a fixed neutral studio light with cavity shading, NOT your scene lights or materials, so shape,
  edges and silhouettes stay visible however the scene is lit. Judge geometry here, not lighting.
2 OVERVIEW sheet: source view, top, front and side X-ray overlays of the authored scene on the reference.
{sheets} OBJECT SHEETS: one row per visible object, four rows per sheet. The row header gives the object id, its
  class, visible pixels and in-view share, and why the object has no green outline when it has none. Panels:
  (a) PHOTO in its original colours with outlines. MAGENTA outline (white halo, faint magenta tint) = YOUR object
      projected into the photo from the source camera (its visible part). MAGENTA HATCHING = the part of your
      object hidden behind other objects. GREEN outline = the REAL object in the photo, found automatically by
      SAM3 segmentation from your class and name and chosen by the photo box you declared. Green is automatic
      evidence and can be wrong or missing: when it disagrees with the photo, trust the photo. A magenta circle
      marks a small object.
  (b) ZOOM: identical crops of the photo, full-scene clay, and isolated-object clay, from the same source camera.
      Full-scene clay preserves occlusion; isolated clay hides other roots to show shape and does not prove visibility.
      The crop covers your object, the box you declared and the green object.
  (c) TOP: the source-only reference seen from straight above in photo colours with the ceiling (everything above
      the cut height) removed, so floors and furniture tops show; greyed small squares = low-confidence reference
      points; light grey lines = outlines of your other objects; MAGENTA = this object's footprint from above;
      yellow dot and wedge = the photo camera and its field of view; white lines = 1 m world grid (x labels at the
      bottom, y at the left; +x right, +y up).
  Compare magenta with green and with the photo for position, size, facing, silhouette and occlusion; compare the
  unlit mesh with the photo crop for shape.
DECLARED vs RENDERED (your photo box vs the rendered root's projected box; frustum only, occlusion
ignored; iou, centre offset dx/dy and size ratio w/h): {table}
SCENE SUMMARY (per root: class, world size and bounds in metres, projected box, in-view fraction): {roots}
LIGHTS: {lights}{notes}'''

PLACEMENT = '''
PLACEMENT CHECK of {version} (program diagnostic, not a verdict; metres): penetration = sampled depth of one object
inside the other; support_gap = the object floats above its nearest support; unstable = it moved and turned in a short
gravity test. Some are intended (a cabinet recessed into a wall, a cushion pressed into a sofa, a thin rug overlap):
judge each against the photo. {rows}'''


def singular(word):
    if word.endswith('ies') and len(word) > 4:
        return word[:-3] + 'y'
    if word.endswith(('ches', 'shes', 'sses', 'xes')):
        return word[:-2]
    if word.endswith('s') and not word.endswith('ss') and len(word) > 3:
        return word[:-1]
    return word


def phrases(obj):
    """SAM3 text prompts of a declared object: the leaf of its class (singular) and its short visual name."""
    leaf = singular(re.sub(r'[_\-]+', ' ', obj['semantic_class'].strip().split('/')[-1]).strip().lower())
    found = []
    for text in (leaf, (obj.get('name') or '').strip().lower()):
        if text and text not in found:
            found.append(text)
    return found


def named_objects(validate):
    """Apply the existing validator and enforce the short SAM3 name promised by P1."""
    def checked(value):
        value = validate(value)
        for obj in value.get('objects', []):
            if not 1 <= len(obj.get('name', '').split()) <= 4:
                raise ValueError('Object %s needs a 1-4 word name for SAM3' % obj['id'])
        return value
    return checked


class Author(geometry.Author):
    """geometry.Author with the plan's P0, P1 and P3 switched on per run."""

    def __init__(self, ctx, thread=None, improvements=()):
        improve = frozenset(improvements)
        if improve - set(IMPROVEMENTS):
            raise ValueError('Unknown improvements: %s' % sorted(improve - set(IMPROVEMENTS)))
        if thread is None and 'p0' in improve:
            thread = CheckedThread(Path(ctx['case']) / 'decisions', model=MODEL,
                                   effort=ctx['protocol'].get('reasoning_effort', 'high'))
        super().__init__(ctx, thread)
        self.improve = improve
        self.record.setdefault('improvements', sorted(improve))
        obj = dict(id=STRING, semantic_class=STRING, furniture=BOOLEAN, observation=STRING, bbox_xyxy=array(INTEGER))
        if 'p1' in improve:
            obj = dict(id=STRING, semantic_class=STRING, name=STRING, furniture=BOOLEAN, observation=STRING,
                       bbox_xyxy=array(INTEGER))
        self.object_schema = strict_object(obj)
        self.author_schema = strict_object(dict(
            probes=array(strict_object(dict(name=STRING, x=INTEGER, y=INTEGER))), objects=array(self.object_schema),
            relationships=array(strict_object(dict(id=STRING, text=STRING))), uncertainties=array(STRING),
            script=STRING, notes=STRING))
        self.review_schema = strict_object(dict(findings=array(FINDING), repair=BOOLEAN, edits=array(EDIT), script=STRING,
                                                objects=array(self.object_schema), limitations=array(STRING), notes=STRING))
        self.review_dir = self.rdir / 'review'

    # ---------- prompts ----------
    def rules(self):
        text = geometry.RULES
        if 'p0' in self.improve:
            text = replace_once(text, '  curves, extrusions, bevelled panels, slats). A registered asset may be used only when its shape\n'
                                      '  fits the source (catalog at the end).\n', '  curves, extrusions, bevelled panels, slats).\n')
            text = replace_once(text, '  place_asset(asset_id, location=(x, y, z), rotation=degrees_about_z, scale=1.0, instance_id=id)\n'
                                      "    -> the asset's own tagged root (do not root() it again)\n", '')
            text = replace_once(text, 'root() then attach() each part, or place_asset.', 'root() then attach() each part.')
        if 'p3' in self.improve:
            text = replace_once(text, '  tag_root(obj, semantic_class, id) -> tag an existing complete object as a root\n',
                                '  tag_root(obj, semantic_class, id) -> tag an existing complete object as a root\n' + FACE_HELPER)
            text = replace_once(text, '  hidden completions simple and record their uncertainty.\n',
                                '  hidden completions simple and record their uncertainty.\n' + FACING_RULE)
        return text

    def d1_text(self):
        text = geometry.D1
        if 'p1' in self.improve:
            text = replace_once(text, 'grid; 3 the plan view of the reference points (metre grid, colour = height, camera marked){overlay}.',
                                TOP_IMAGE)
            text = replace_once(text, 'semantic_class; furniture', NAME_FIELD)
        return text

    def env(self):
        env = super().env()
        if 'p3' in self.improve:
            env['AHA3D_AUTHOR_HELPERS'] = 'face'
        return env

    def validator(self, validate):
        return named_objects(validate) if 'p1' in self.improve else validate

    # ---------- P1: reference top view ----------
    def reference_top(self):
        """The reference rendered from above without the ceiling (reference_bev.py), once per run."""
        png = self.review_dir / 'reference_top.png'
        if not Path(str(png) + '.json').exists():
            self.review_dir.mkdir(parents=True, exist_ok=True)
            code = self.process([self.runtime['blender'], '-b', '--factory-startup', '--python-exit-code', '1', '--python',
                                 HERE / 'reference_bev.py', '--', self.reference['reference'], png, '--include',
                                 *['%.4f' % v for v in self.camera()['location'][:2]]],
                                self.review_dir / 'reference_top.log', timeout=1200)
            if code or not Path(str(png) + '.json').exists():
                raise GeometryError('Reference top view failed; see %s' % (self.review_dir / 'reference_top.log'))
        return png

    def camera(self):
        return review_images.camera_from_reference(self.reference['cameras'])

    def images_d1(self, measured):
        images = super().images_d1(measured)
        if 'p1' in self.improve:
            try:
                images[2] = review_images.top_view(self.reference_top(), self.camera(), self.review_dir / 'd1_top_view.png')
            except Exception as exc:
                self.record.setdefault('p1_errors', []).append(dict(step='d1 top view', error=str(exc)[:500]))
                self.save()
                raise GeometryError('P1 reference top-view evidence failed: ' + str(exc)) from exc
        return images

    def author(self):
        measured = measure.report(self.reference, self.rdir / 'measure')
        images = self.images_d1(measured)
        overlay = '; 4 the reference mesh projected over the photo (cyan = retained reference)' if len(images) > 3 else ''
        catalog = '' if 'p0' in self.improve else geometry.asset_catalog(self.root)
        prompt = (NO_TOOLS + '\n\n' + self.rules() + '\n' + catalog + '\n' +
                  self.d1_text().format(overlay=overlay, probes=geometry.MAX_PROBES, rounds=geometry.MAX_PROBE_ROUNDS,
                                        measurements=measure.compact(measured)))
        answer = self.thread.ask('d1_author', prompt, self.author_schema, images=images,
                                 validate=self.validator(geometry.author_validator(self.size, True)))
        rounds = 0
        while answer['probes'] and not answer['script'].strip():
            rounds += 1
            results = measure.probe(self.reference, answer['probes'])
            write(self.rdir / 'measure' / ('probes_%02d.json' % rounds), results)
            more = ('You may request one more probe round, or author the scene now.' if rounds < geometry.MAX_PROBE_ROUNDS
                    else 'No probe rounds remain: author the scene now (objects and script).')
            answer = self.thread.ask('d1_author_probes_%02d' % rounds,
                                     geometry.PROBES.format(results=json.dumps(results, separators=(',', ':')), more=more),
                                     self.author_schema, validate=self.validator(geometry.author_validator(self.size, rounds < geometry.MAX_PROBE_ROUNDS)))
        self.record['probe_rounds'] = rounds
        self.save()
        return answer

    # ---------- P1: review evidence ----------
    def crops(self, version, objects, per_sheet=12):
        # The zoom panels of the object rows replace the declared-box crops.
        return [] if 'p1' in self.improve else super().crops(version, objects, per_sheet)

    def object_masks(self, objects):
        """Accepted SAM3 photo masks (object_masks.py on one GPU, cached by the declared objects) and notes."""
        import numpy as np
        from aha3d.runtime import gpu_choices, gpu_env, gpu_lease_fds, gpu_slot
        w, h = self.size
        rows, notes = [], {}
        for o in objects:
            box = list(map(int, o['bbox_xyxy']))
            if not any(box):
                notes[o['id']] = 'not segmented (no declared photo box)'
            else:
                rows.append(dict(id=o['id'], phrases=phrases(o), bbox_xyxy=box))
        sam = self.runtime.get('sam3')
        if not rows or not sam:
            notes.update({r['id']: 'SAM3 not configured' for r in rows})
            return {}, notes
        key = hashlib.sha256(json.dumps([self.reference['input'], rows], sort_keys=True).encode()).hexdigest()[:12]
        out = self.review_dir / ('sam3_%s.npz' % key)
        if not out.with_suffix('.json').exists():
            self.review_dir.mkdir(parents=True, exist_ok=True)
            write(self.review_dir / ('sam3_%s_objects.json' % key), rows)
            log = self.review_dir / ('sam3_%s.log' % key)
            with gpu_slot(self.runtime.get('gpu_lock'), gpu_choices(self.runtime)) as gpu, log.open('w') as stream:
                env = dict(self.env(), **gpu_env(gpu))
                code = subprocess.run([sam['python'], '-I', HERE / 'object_masks.py', self.reference['input'],
                                       self.review_dir / ('sam3_%s_objects.json' % key), sam['checkpoint'], out],
                                      cwd=self.root, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                      pass_fds=gpu_lease_fds(), timeout=1800).returncode
            if code or not out.with_suffix('.json').exists():
                raise GeometryError('SAM3 object masks failed; see %s' % log)
        report = read(out.with_suffix('.json'))
        masks = {}
        with np.load(out) as data:
            for name in data.files:
                mask = data[name]
                if mask.shape != (h, w):
                    raise GeometryError('SAM3 mask raster %s differs from the photo %dx%d' % (mask.shape, w, h))
                masks[name] = mask
        notes.update({r['id']: r['decision'] for r in report['objects'] if r['decision'] != 'accepted'})
        return masks, notes

    def p1_images(self, version, objects, summary, overview):
        top_json = Path(str(self.reference_top()) + '.json')
        renders = self.rdir / ('%s_review' % version)
        if not (renders / 'views.json').exists():
            log = self.rdir / ('review_render_%s.log' % version)
            code = self.process([self.runtime['blender'], '-b', self.rdir / version / 'room.blend', '-t', '8',
                                 '--python-exit-code', '1', '--python', HERE / 'review_render.py', '--', renders,
                                 '--top', top_json], log)
            if code or not (renders / 'views.json').exists():
                raise GeometryError('Review renders of %s failed; see %s' % (version, log))
        background = self.review_dir / 'top_background.png'
        if not background.exists():
            review_images.top_view(self.reference_top(), self.camera(), background, title=False)
        try:
            masks, notes = self.object_masks(objects)
        except Exception as exc:
            self.record.setdefault('p1_errors', []).append(dict(step='SAM3 %s' % version, error=str(exc)[:500]))
            self.save()
            raise GeometryError('P1 SAM3 evidence failed: ' + str(exc)) from exc
        comparison = review_images.comparison(self.reference['input'], renders / 'mesh_source.png',
                                              self.rdir / ('%s_comparison_unlit.jpg' % version),
                                              '%s unlit mesh (no scene lights)' % version)
        declared = {o['id']: list(map(int, o['bbox_xyxy'])) for o in objects if any(o['bbox_xyxy'])}
        sheets = review_images.object_sheets(renders, self.reference['input'], summary, str(self.rdir / ('%s_objects' % version)),
                                             masks=masks, declared=declared, notes=notes, background=background)
        write(self.rdir / ('%s_review_images.json' % version), dict(
            comparison=comparison, overview=overview, sheets=sheets, masks=sorted(masks), notes=notes, created_at=now()))
        return [comparison, overview, *sheets]

    def inspect(self, number, objects):
        evidence, summary = super().inspect(number, objects)
        if 'p1' not in self.improve:
            return evidence, summary
        version = 'v%02d' % number
        try:
            images = self.p1_images(version, objects, summary, evidence['images'][1])
        except Exception as exc:
            self.record.setdefault('p1_errors', []).append(dict(step='review images %s' % version, error=str(exc)[:500]))
            self.save()
            raise GeometryError('P1 review evidence failed: ' + str(exc)) from exc
        evidence = dict(evidence, images=images, review_images='p1')
        self.record['versions'][version].update(inspection=evidence)
        self.save()
        return evidence, summary

    def evidence_text(self, version, objects, summary, evidence):
        if 'p1' not in self.improve:
            return super().evidence_text(version, objects, summary, evidence)
        if evidence.get('review_images') == 'p1':
            roots = [dict(id=r['id'], cls=r['semantic_class'], size=r['size'], min=r['bbox_min'], max=r['bbox_max'],
                          px=r['projected_bbox_xyxy'], view=r['in_view_fraction']) for r in summary['roots']]
            notes = ''
            if evidence['not_visible'] or evidence['excluded_from_focus']:
                notes = ('\nNOT IN THE SOURCE-VIEW FOCUS EVIDENCE (outside the view or occluded): ' +
                         ', '.join(evidence['not_visible'] + evidence['excluded_from_focus']))
            count = len(evidence['images'])
            text = EVIDENCE_P1.format(version=version, sheets='3' if count == 3 else '3-%d' % count,
                                      table=json.dumps(geometry.alignment(objects, summary), separators=(',', ':')),
                                      roots=json.dumps(roots, separators=(',', ':')),
                                      lights=json.dumps(summary['lights'], separators=(',', ':')), notes=notes)
        else:
            text = super().evidence_text(version, objects, summary, evidence)
        report = Path(evidence['layout']) / 'inspection' / 'placement' / 'report.json'
        if report.exists():
            rows = review_images.placement_table(read(report))
            text += PLACEMENT.format(version=version, rows='; '.join(rows) if rows else 'no errors or warnings')
        return text

    # ---------- the stage ----------
    def run(self):
        """geometry.Author.run with this run's object schema (P1 adds `name`)."""
        result_path = self.rdir / 'final_author_result.json'
        if result_path.exists():
            return read(result_path)
        answer = self.author()
        self.scope(answer)
        objects, script = answer['objects'], answer['script']
        vdir, script, evidence, summary = self.version(1, script, objects)
        review = self.thread.ask('d2_review_v01', D2.format(version='v01', evidence=self.evidence_text('v01', objects, summary, evidence)),
                                 self.review_schema, images=evidence['images'],
                                 validate=self.validator(geometry.review_validator(script, self.size)))
        visual = self.review_file('v01', review, evidence, 'd2_review_v01')
        final, limitations, repair_count = 1, review['limitations'], 0
        if review['repair']:
            try:
                repaired = review['objects'] or objects
                vdir2, script, evidence2, summary2 = self.version(2, review['resolved_script'], repaired)
            except geometry.InspectionTimeout as exc:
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
            improvements=sorted(self.improve),
            source_observation_boxes=[dict(id=o['id'], bbox_xyxy=o['bbox_xyxy']) for o in objects if any(o['bbox_xyxy'])],
            declared_objects=objects, decisions=str(self.thread.path), plumbing_fixes=self.record['plumbing_fixes'],
            version_history=self.record['versions'], probe_rounds=self.record.get('probe_rounds', 0),
            materials_and_renderer='Initial materials and lights authored in build(); saved scene uses Cycles CPU '
                                   '(16 samples). Geometry development preview uses neutral Workbench.'))
        summary_result = geometry.finalize.finalize(self.scene, self.task, vdir / 'room.blend', self.sdir / 'furniture_ids.json',
                                                    inspection['spec'], inspection['evidence'], visual, repair_count, limitations,
                                                    self.reference['index'], self.runtime['blender'], self.runtime['python'], root=self.root)
        result = summary_result['result']
        self.record.update(final_version=version, repair_count=repair_count, finished_at=now(), finalize=summary_result)
        self.save()
        return result


def run(ctx, improvements, thread=None):
    """One bounded geometry case with IMPROVEMENTS; returns the author result."""
    author = Author(ctx, thread, improvements)
    try:
        result = author.run()
    finally:
        author.thread.close()
    write(ctx['result'], result)
    return result
