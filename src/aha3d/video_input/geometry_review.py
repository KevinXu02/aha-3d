"""P2 video geometry evidence: one object table, visible source views and P1 cards.

All generated evidence belongs to a distinct output directory. Saved source scenes,
camera calibration and source pixels are read-only inputs, never diagnostic outputs.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import signal
import time

from aha3d.engine.budget import BudgetStop

from aha3d.engine import review_images
from aha3d.io import file_record, now, read, signature, write
from aha3d.video_input import depth_review

HERE = Path(__file__).resolve().parent


def compact_summary(summary, focus_slots=None):
    """Static bounds/classes/lights once; only view-dependent boxes in the view rows."""
    views = summary.get('views', [])
    objects = {}
    for view in views:
        for row in view.get('roots', []):
            objects.setdefault(row['id'], {k: row[k] for k in ('id', 'semantic_class', 'size', 'bbox_min', 'bbox_max') if k in row})
    return dict(objects=list(objects.values()), lights=views[0].get('lights', []) if views else [],
                views=[dict(slot=v['slot'], objects=[dict(id=r['id'], box=r['projected_bbox_xyxy'],
                            in_view=r.get('in_view_fraction')) for r in v.get('roots', []) if r.get('projected_bbox_xyxy')
                            and (focus_slots is None or focus_slots.get(r['id']) == v['slot'])]) for v in views],
                outside_review_views=summary.get('outside_review_views', []))


def validate_findings(value, root_ids):
    findings = value.get('findings')
    if not isinstance(findings, list):
        raise ValueError('findings must contain one entry per object: id, views, finding')
    ids = [r.get('id') for r in findings if isinstance(r, dict)]
    if len(ids) != len(findings) or len(ids) != len(set(ids)) or set(ids) != set(root_ids):
        raise ValueError('Review every object exactly once; missing=%s extra=%s' %
                         (sorted(set(root_ids) - set(ids)), sorted(set(ids) - set(root_ids))))
    if any(not isinstance(r.get(k), str) or not r[k].strip() for r in findings for k in ('views', 'finding')):
        raise ValueError('Each object needs nonempty views and finding; explicitly describe unknown/hidden objects')
    return value


def precompute_source_quality(data, source_boxes=None):
    """Measure RGB only in core Python and return bounded numeric producer inputs.

    Blender's bundled Python need not provide Pillow. There is one fixed-field
    global record per source slot and one local record per declared photo box;
    no image bytes, paths, arrays or arbitrary producer metadata enter the table.
    Model-derived boxes do not exist yet and use global quality as a preference.
    """
    from aha3d.video_input.view_quality import image_quality, score_crop

    fields = ('quality_score', 'global_sharpness', 'local_sharpness', 'exposure_score',
              'usable_pixels', 'ranking_score')

    def compact(value):
        result = {key: float(value[key]) for key in fields}
        if any(not math.isfinite(number) or number < 0 for number in result.values()):
            raise ValueError('Source quality measurements must be finite nonnegative numbers')
        return result

    by_slot = {str(slot): compact(image_quality(frame['path'])) for slot, frame in enumerate(data.frames)}
    declared = {}
    for identity, boxes in (source_boxes or {}).items():
        for box in boxes:
            slot = box['slot']
            if type(slot) is not int or not 0 <= slot < len(data.frames):
                raise ValueError('Declared source-box frame is absent from source inputs')
            target = declared.setdefault(identity, {})
            if str(slot) in target:
                raise ValueError('Duplicate declared source-box frame for ' + identity)
            target[str(slot)] = dict(bbox_xyxy=list(box['bbox_xyxy']),
                quality=compact(score_crop(data.frames[slot]['path'], box['bbox_xyxy'])))
    return dict(schema_version=1, by_slot=by_slot, declared=declared)


def best_views(coverage, root_ids, source_boxes=None, *, source_quality=None):
    """Rank producer numeric evidence without importing image-reading dependencies.

    Explicit photo observations always outrank model visibility. Their local
    quality was measured in core Python; unboxed objects use precomputed global
    quality times visible ID area/clipping. Legacy callers without a table keep
    area/pixel ranking. This function never opens RGB or imports view_quality/PIL.
    """
    if not coverage:
        raise ValueError('No source-view visibility evidence')
    result = {}
    by_slot = {v['slot']: v for v in coverage}
    if source_quality is not None:
        if source_quality.get('schema_version') != 1:
            raise ValueError('Unsupported source-quality table')
        if any(str(slot) not in source_quality.get('by_slot', {}) for slot in by_slot):
            raise ValueError('Source-quality table must cover every measured source slot')

    def quality(view, identity=None, box=None):
        if source_quality is None:
            return None
        if identity is not None:
            record = source_quality.get('declared', {}).get(identity, {}).get(str(view['slot']))
            if record is None or record.get('bbox_xyxy') != list(box):
                raise ValueError('Source-quality table must match every declared photo box: ' + identity)
            return record['quality']
        return source_quality['by_slot'][str(view['slot'])]

    for identity in root_ids:
        observed = (source_boxes or {}).get(identity, [])
        if observed:
            if any(b['slot'] not in by_slot for b in observed):
                raise ValueError('Declared source-box frame is absent from measured coverage')
            ranked = []
            for box in observed:
                view = by_slot[box['slot']]
                score = quality(view, identity, box['bbox_xyxy'])
                x0, y0, x1, y1 = box['bbox_xyxy']
                readable = score['ranking_score'] if score else (x1-x0)*(y1-y0)
                ranked.append((readable, view['visible_pixels'].get(identity, 0), -box['slot'], box, score))
            _, pixels, _, best, score = max(ranked, key=lambda r: r[:3])
            result[identity] = dict(slot=best['slot'], visible_pixels=pixels,
                status='visible' if pixels else 'source_box_only', selection='declared_source_box')
        else:
            visible = [v for v in coverage if v['visible_pixels'].get(identity, 0) > 0]
            if not visible:
                result[identity] = dict(slot=None, visible_pixels=0, status='not_visible')
                continue
            ranked = []
            for view in visible:
                score = quality(view)
                pixels = view['visible_pixels'][identity]
                # Keep actual visible area and clipping; a large mostly hidden
                # projected box must not replace the ID-render visibility score.
                readable = view.get('scores', {}).get(identity, pixels)
                if score:
                    readable *= score['quality_score']
                ranked.append((readable, pixels, -view['slot'], view, score))
            _, pixels, _, chosen, score = max(ranked, key=lambda r: r[:3])
            result[identity] = dict(slot=chosen['slot'], visible_pixels=pixels, status='visible',
                                    selection='global_source_quality' if score else 'model_visibility')
        if score:
            result[identity]['quality'] = {k: score[k] for k in
                ('quality_score', 'local_sharpness', 'exposure_score', 'usable_pixels') if k in score}
    return result


def render_slots(selected, overview_slots):
    return sorted(set(overview_slots) | {v['slot'] for v in selected.values() if v['slot'] is not None})


def color_preview_pairs(data, scene_path, slots):
    """Source/photo pairs only when authored color previews bind this exact scene."""
    folder = Path(scene_path).parent
    receipt = folder / 'authoring.json'
    if not receipt.is_file():
        return []
    record = read(receipt)
    if record.get('color_preview_scene_file') != file_record(scene_path):
        return []
    hashes = record.get('color_render_file', {})
    pairs = []
    for slot in slots:
        frame = data.frames[slot]
        relative = 'frames_color/render_%06d.png' % (frame['timeline_frame'] - 1)
        target = folder / relative
        if not target.is_file() or not hashes.get(relative) or file_record(target) != hashes[relative]:
            continue
        pairs.extend([('source slot %d' % slot, frame['path']),
                      ('approximate color mesh slot %d' % slot, str(target))])
    return pairs


def color_diagnostic_paths(scene_path):
    """Return colored plan/side only when both bind the current saved scene."""
    folder = Path(scene_path).parent
    receipt = folder / 'authoring.json'
    if not receipt.is_file():
        return []
    record = read(receipt)
    if record.get('color_preview_scene_file') != file_record(scene_path):
        return []
    hashes = record.get('color_diagnostic_file', {})
    paths = [folder / 'plan_color.png', folder / 'side_color.png']
    if any(not path.is_file() or not hashes.get(path.name) or file_record(path) != hashes[path.name] for path in paths):
        return []
    return paths


def shared_crop(projected, declared, size, real=None):
    boxes = [b for b in (projected, declared, real) if b is not None and b[2] > b[0] and b[3] > b[1]]
    if not boxes:
        return [0, 0, *size]
    box = boxes[0]
    for other in boxes[1:]:
        box = review_images.union(box, other)
    return list(review_images.crop_box(box, size))


def write_crops(photo, mesh, regions, out):
    from aha3d.core.image_grid import crop_regions
    return crop_regions(photo, mesh, regions, out)


def process(command, log, *, timeout=2400, env=None):
    """One completed local producer, with an immutable log and explicit exit status."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        raise ValueError('Producer log already exists; inspect the previous attempt: ' + str(log))
    stage=os.environ.get('AHA3D_DEADLINE_UNIX')
    remaining=float(stage)-time.time() if stage else None
    if remaining is not None and remaining<=0:raise BudgetStop('Authorized stage deadline reached before producer')
    stage_limited = remaining is not None and (timeout is None or remaining <= timeout)
    effective = remaining if stage_limited else timeout
    from aha3d.owned_process import run
    try:
        receipt = run(command, log, env=env, timeout=effective)
        if receipt['returncode']: raise RuntimeError('Geometry review producer failed; see '+str(log))
    except subprocess.TimeoutExpired:
        if stage_limited:
            Path(str(log)+'.exit').write_text('DEADLINE')
            raise BudgetStop('Authorized stage deadline reached during producer') from None
        raise


def final_placement(config, data, evidence, out):
    """Run full placement only on the selected geometry, without rerendering it."""
    physics = config.get('placement_physics', 'auto')
    if physics not in ('auto', 'off'):
        raise ValueError('placement_physics must be auto or off')
    previous = evidence.get('placement')
    if not previous or physics == 'off' or read(previous).get('config', {}).get('physics') == physics:
        return previous

    scene, out = Path(evidence['scene']), Path(out)
    settings = dict(frame=data.frames[0]['timeline_frame'], physics=physics)
    runner = HERE.parent / 'blender/placement_check.py'
    binding = dict(scene=str(scene), scene_file=file_record(scene), config=settings, runner=file_record(runner))
    if binding['scene_file'] != evidence['scene_file']:
        raise ValueError('Selected geometry changed since review')
    request = out / 'binding.json'
    if request.exists() and read(request) != binding:
        raise ValueError('Final placement inputs changed; use a distinct output')
    write(request, binding)
    spec, log = out / 'config.json', out / 'placement.log'
    exit_path = log.with_suffix('.log.exit')
    if not exit_path.is_file() or exit_path.read_text() != '0':
        write(spec, settings)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(HERE.parents[1]))
        process([config['runtime']['blender'], '-b', scene, '-t', '8', '--disable-autoexec',
                 '--python-exit-code', '1', '-P', runner, '--', '--config', spec, '--out', out / 'placement'],
                log, timeout=config.get('blender_timeout', 2400), env=env)
    path = out / 'placement/report.json'
    report = read(path)
    if (report['source'] != str(scene) or file_record(scene) != binding['scene_file']
            or any(report['config'].get(key) != value for key, value in settings.items())):
        raise ValueError('Final placement report differs from the selected scene or settings')
    return str(path)


def repair_view_pairs(config, data, evidence, slots, out, *, include_depth=False):
    """Reuse existing clay or render only the missing ranked/required cameras."""
    from aha3d.core.image_grid import _grid

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / 'pairs.json'
    scene_file = evidence.get('scene_file')
    if receipt.is_file():
        saved = read(receipt)
        had_depth = saved.get('include_depth', any(row.get('depth') for row in saved['pairs']))
        if (saved['scene'] != evidence['scene'] or [r['slot'] for r in saved['pairs']] != slots
                or saved.get('scene_file', scene_file) != scene_file
                or had_depth != include_depth):
            raise ValueError('Saved repair view pairs differ from this review')
        return saved['pairs']
    rendered = Path(evidence['placement']).parent.parent
    clay = {slot: rendered / ('slot_%06d/mesh_source.png' % slot) for slot in slots}
    source = depth_review.source_spec(config) if include_depth else {}
    depth_paths = {slot: rendered / 'depth_samples' / ('slot_%06d.npz' % slot)
                   for slot in slots} if source.get('status') == 'ready' else {}
    missing_clay = [slot for slot, path in clay.items() if not path.is_file()]
    missing_depth = [slot for slot, path in depth_paths.items() if not path.is_file()]
    missing = sorted(set(missing_clay) | set(missing_depth))
    if missing:
        destination = out / 'renders'
        spec = out / 'spec.json'
        roots = read(rendered / 'render_manifest.json')['static_summary']['roots'] if depth_paths else []
        write(spec, dict(frames=[data.frames[slot] for slot in missing], clay_slots=missing_clay,
                         depth_slots=missing_depth, roots=[r['id'] for r in roots]))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(HERE.parents[1]))
        process([config['runtime']['blender'], '-b', evidence['scene'], '-t', '8',
                 '--disable-autoexec', '--python-exit-code', '1', '-P', HERE / 'review_runner.py',
                 '--', '--pairs-only', '--spec', spec, '--out', destination],
                out / 'render.log', timeout=config.get('blender_timeout', 2400), env=env)
        clay.update({slot: destination / ('slot_%06d.png' % slot) for slot in missing_clay})
        depth_paths.update({slot: destination / ('depth_%06d.npz' % slot) for slot in missing_depth})
    depth = {}
    if depth_paths:
        roots = read(rendered / 'render_manifest.json')['static_summary']['roots']
        depth = depth_review.requested_panels(data, source, depth_paths, roots, out)
    pairs = []
    for slot in slots:
        frame = data.frames[slot]
        label = 'slot %d / source frame %d' % (slot, frame['source_frame'])
        path = _grid([(label + ' / photo', frame['path']), (label + ' / clay', clay[slot])],
                     2, (560, 440), out / ('pair_%06d.jpg' % slot))
        pairs.append(dict(slot=slot, source_frame=frame['source_frame'], path=str(path), depth=depth.get(slot)))
    write(receipt, dict(scene=evidence['scene'], scene_file=scene_file, pairs=pairs, include_depth=include_depth))
    return pairs


def pack_object_cards(objects, row_paths, object_rows, selected, out):
    """Pack complete object rows without clipping any evidence panels."""
    from PIL import Image, ImageDraw
    out = Path(out)
    widths = []
    for path in row_paths.values():
        with Image.open(path) as image:
            widths.append(image.width)
    width = max(widths, default=sum(review_images.WIDTHS) + 2 * review_images.GAP)
    height = review_images.HEAD + review_images.HEIGHT
    cards = []
    for start in range(0, len(objects), 4):
        chunk = objects[start:start + 4]
        canvas = Image.new('RGB', (width, len(chunk) * height + (len(chunk) - 1) * 16), (12, 14, 17))
        for index, obj in enumerate(chunk):
            identity = obj['id']
            if identity in row_paths:
                with Image.open(row_paths[identity]) as image:
                    canvas.paste(image, (0, index * (height + 16)))
            else:
                draw = ImageDraw.Draw(canvas)
                draw.text((20, index * (height + 16) + 20), identity + ' — MODEL has no visible pixels; source agreement unknown',
                          font=review_images.font(26, True), fill=(255, 210, 120))
                object_rows[identity] = dict(id=identity, **selected[identity], row=None, mask='no source view')
            object_rows[identity]['card'] = len(cards) + 1
        path = out / ('objects_%02d.jpg' % (len(cards) + 1))
        canvas.save(path, quality=91); cards.append(str(path))
    return cards


def xray_images(config, data, scene_path, slots, out, *, individual=False):
    """Use the existing calibrated feature-edge renderer for video evidence."""
    from aha3d.video_input.mesh_xray import render_xray
    from aha3d.core.image_grid import _grid
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=render_xray(config,data,scene_path,slots,out/'raw')
    if individual:
        images = [view['overlay'] for view in manifest['source_views']]
        roles = {view['overlay']: 'Feature-edge X-ray / slot %d / source frame %s' %
                 (view['slot'], view['source_frame']) for view in manifest['source_views']}
        return images, roles, manifest
    images=[manifest['overview']]
    roles={manifest['overview']:'Whole-scene X-ray: source / top / front / side'}
    views=manifest['source_views']
    for start in range(0,len(views),4):
        page=out/('source_xray_%02d.png'%(start//4+1))
        _grid([('Source slot %d / frame %d | orange generated-mesh X-ray'%(v['slot'],v['source_frame']),v['overlay'])
               for v in views[start:start+4]],2,(650,900),page)
        images.append(str(page));roles[str(page)]='Full source-photo mesh X-ray %d'%(start//4+1)
    return images,roles,manifest


PLACEMENT_REPAIR_CODES = ('penetration', 'surface_overlap', 'support_gap')


def placement_issues(report):
    """Index cross-root collisions and support gaps by stable semantic IDs."""
    supports = {o['id']: o.get('support') or {} for o in report.get('objects', [])}
    rows = {}
    for issue in report.get('issues', []):
        code, roots = issue['code'], tuple(issue['objects'])
        if code not in PLACEMENT_REPAIR_CODES or not roots:
            continue
        if code == 'support_gap':
            distance = supports.get(roots[0], {}).get('gap_m')
        else:
            roots = tuple(sorted(roots))
            distance = (issue.get('evidence') or {}).get('sampled_interior_depth_m')
        row = dict(code=code, roots=list(roots))
        if isinstance(distance, (int, float)):
            row['mm'] = round(1000 * distance, 1)
        key = code, roots
        if key not in rows or row.get('mm', 0) > rows[key].get('mm', 0):
            rows[key] = row
    return rows


def placement_recheck(current, previous=None):
    """Compare diagnostic observations between two reviewed scene versions."""
    previous = previous if previous is not None else {}
    active = []
    for key, row in current.items():
        old = previous.get(key)
        status = 'new' if old is None else 'still flagged'
        if old and 'mm' in old and row.get('mm', 0) > old['mm']:
            status = 'increased'
        entry = dict(row, status=status)
        if old and 'mm' in old and 'mm' in row:
            entry['before_mm'] = old['mm']
        active.append(entry)
    active.sort(key=lambda row: (row['status']=='still flagged', -row.get('mm', 0), row['roots']))
    return dict(active=active, no_longer_flagged=[row for key,row in previous.items() if key not in current])


def placement_text(recheck, report, *, final=False):
    active = recheck['active']
    bounded = {code: [row for row in active if row['code']==code][:5] for code in PLACEMENT_REPAIR_CODES}
    counts = {code: sum(row['code']==code for row in active) for code in PLACEMENT_REPAIR_CODES}
    other = review_images.placement_table(dict(issues=[
        issue for issue in report.get('issues', []) if issue['code'] not in PLACEMENT_REPAIR_CODES]), limit=6)
    action = ('Record confirmed unresolved collisions, penetrations or unsupported gaps in limitations.'
              if final else
              'Use this repair round for source-confirmed collisions, penetrations and unsupported gaps. '
              'Preserve intended contacts and move attached or supported items with their support when needed. '
              'Record confirmed issues that still need repair in limitations.')
    return ('PLACEMENT RECHECK (diagnostics in mm): ' +
            json.dumps(dict(counts=counts, priority=bounded, other_diagnostics=other,
                            no_longer_flagged=len(recheck['no_longer_flagged'])), separators=(',', ':')) +
            '\nUse the matching source and clay views to confirm the reported root pairs. '
            'Intentional recesses, cushions, rugs and mountings can overlap. ' + action + '\n')


def evidence_text(evidence, placement=None):
    """A bounded legend, exact image/root mapping and compact placement issues."""
    rows = [{k: o[k] for k in ('id', 'slot', 'source_frame', 'status', 'card') if k in o} for o in evidence['objects']]
    legend = ('Right: source-only reference top view with model footprints and source camera.' if evidence.get('reference_top')
              else 'There is NO reference top panel in these two-panel cards. The separate plan/side views show only the model.')
    card_xray = ('ORANGE lines are this object assembly\'s evaluated feature edges, including rear, bottom and '
                 'occluded edges, with no depth test.' if evidence.get('xray_policy') == 'feature_edges' else
                 'MAGENTA is the model\'s visible silhouette, hatching its hidden silhouette.')
    xray = ('''WHOLE-SCENE X-RAY is included in the image roles below: ORANGE lines are actual evaluated
generated-mesh feature edges projected over the full source photo, including edges behind other surfaces.
These passes have NO depth test. Top/front/side use source-colored reference geometry when available;
missing reference is explicitly labelled. X-ray reveals projected placement and shape; it cannot prove depth fit.
''' if evidence.get('xray') or evidence.get('feature_xray') else '')
    depth = ''
    if evidence.get('depth_review', {}).get('status') == 'available':
        depth = ('Inspect ranked depth region pairs and the depth overview for room structure and missing foreground before object X-rays. '
                 'A residual can contain several objects. Check source/clay silhouettes and other views. '
                 'Focus on visible interior geometry; leave exterior content and glazing appearance out.\n')
    return depth + '''VIDEO GEOMETRY REVIEW EVIDENCE (P2).
All capture cameras and source RGB are unchanged. Neutral mesh renders use fixed Workbench studio
light, exposure 0 and gamma 1, ignoring authored lights/materials. The optional color overview uses
approximate authored diffuse colors for easier structure recognition, not fitted final materials or
ground-truth colors. Judge shape and placement against the source and neutral views.
The comparison overview shows source | neutral mesh. Plan/side are reversible cutaways.
OBJECT CARDS are newly rendered from THIS saved candidate, using the P1 layout: one row per object. Bounded review pages attach individual rows at inspection resolution. Left: original photo; %s This is the PER-OBJECT X-RAY.
GREEN, when present, is an automatically
segmented photo object and may be wrong. Centre: photo | full-scene clay | isolated-object clay,
cropped to IDENTICAL pixel bounds from the same camera, including the model and available source-object evidence.
Full-scene clay preserves occlusion; isolated clay hides other roots and cannot prove visibility. %s
TOP EVIDENCE POLICY: %s
When source-photo boxes exist, select readable local photo observations even if the model is off camera.
Without source boxes, select by model ID visibility, clipping and global source sharpness/exposure; this is model-derived evidence.
Objects with no visible source frame remain explicitly unknown; do not invent source agreement.
Review EVERY declared object exactly once in findings={id,views,finding}; cite the slot/card or say
why it is unknown. Also inspect the full source views for objects missing from the inventory.
OBJECT / FRAME / CARD MAP: %s
%sIMAGE ORDER: %s
The card number in the object map is the object-sheet index, not the overall image index.
%s''' % (card_xray, legend, evidence.get('top_policy', 'unknown'), json.dumps(rows, separators=(',', ':')),xray,
       json.dumps([evidence.get('image_roles',{}).get(p,Path(p).name) for p in evidence.get('images',[])],separators=(',',':')),
       placement or ('PLACEMENT CHECK (diagnostic; metres): ' +
                     json.dumps(evidence.get('placement_rows', []), separators=(',', ':')) +
                     '\nJudge reported issues against the source.\n'))


def prepare_reference(config, data, out, env):
    """Unavailable reference geometry never prevents source/model evidence delivery."""
    out = Path(out)
    if not config.get('reference'):
        write(out / 'reference_status.json', dict(status='unavailable', reason='No reliable source-only reference configured'))
        return None
    target = out / 'reference_top.png'
    try:
        if not Path(str(target) + '.json').exists():
            process([config['runtime']['blender'], '-b', '-t', '8', '--factory-startup', '--disable-autoexec',
                     '--python-exit-code', '1', '-P', HERE.parent / 'engine/reference_bev.py', '--', config['reference'],
                     target, '--display', '--include', *map(str, data.pose(0)[:2, 3])], out / 'reference_top.log', env=env)
        result = read(str(target) + '.json')
        write(out / 'reference_status.json', dict(status='available', image=str(target)))
        return result
    except (RuntimeError, subprocess.TimeoutExpired, ValueError, OSError) as exc:
        write(out / 'reference_status.json', dict(status='unavailable', reason=str(exc), log=str(out / 'reference_top.log')))
        return None


def build_evidence(config, data, scene_path, out, objects, overview_slots=()):
    """Render and compose bound P1 evidence for a saved video geometry candidate."""
    import numpy as np
    from PIL import Image, ImageDraw
    from aha3d.core.image_grid import _grid, scaled_box

    scene_path, out = Path(scene_path).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    depth_source = depth_review.source_spec(config)
    xray_policy = config.get('xray_policy', 'feature_edges')
    if xray_policy not in ('feature_edges', 'per_object'):
        raise ValueError('xray_policy must be feature_edges or per_object')
    coverage_slots = depth_review.review_slots(overview_slots) if depth_source['status'] == 'ready' else []
    depth_slots = depth_review.candidate_slots(data.frames, coverage_slots) if depth_source['status'] == 'ready' else []
    binding = dict(scene=str(scene_path), scene_file=file_record(scene_path), inputs=data.binding,
                   objects=objects, reference=file_record(config['reference']) if config.get('reference') else None,
                   sam3=config['runtime'].get('sam3'), depth_source=depth_source, depth_slots=depth_slots,
                   overview_slots=list(overview_slots), depth_coverage_slots=coverage_slots,
                   options=dict({k: config.get(k) for k in ('coverage_width', 'placement_physics')},
                                xray_policy=xray_policy, xray=config.get('xray', {})),
                   code={p.name: file_record(p) for p in (HERE / 'review_runner.py', HERE / 'surface_depth_blender.py', HERE / 'view_quality.py', Path(depth_review.__file__), Path(__file__),
                         HERE / 'mesh_xray.py', HERE / 'mesh_xray_blender.py',
                         HERE.parent / 'blender/workbench.py',
                         HERE.parent / 'engine/review_images.py', HERE.parent / 'engine/object_masks.py')})
    bound = out / 'binding.json'
    if bound.exists() and read(bound) != binding:
        raise ValueError('Geometry-review inputs/code changed; use a new evidence output')
    write(bound, binding)
    receipt = out / 'evidence.json'
    if receipt.exists():
        result = read(receipt)
        for path, expected in result['image_files'].items():
            if file_record(path) != expected:
                raise ValueError('Saved geometry-review image changed: ' + path)
        return result
    # All Pillow-dependent source measurements finish before any Blender producer.
    source_boxes = {o['id']: o.get('photo_boxes', []) for o in objects}
    source_quality = precompute_source_quality(data, source_boxes)
    runtime = config['runtime']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(HERE.parents[1]))
    top = prepare_reference(config, data, out, env)
    spec = out / 'render_spec.json'
    write(spec, dict(frames=data.frames, top=top, overview_slots=list(overview_slots), coverage_width=config.get('coverage_width', 240),
                     depth_candidate_slots=depth_slots,
                     placement_physics=config.get('placement_physics', 'auto'),
                     source_boxes=source_boxes, source_quality=source_quality))
    renders = out / 'renders'
    if not (renders / 'render_manifest.json').exists():
        process([runtime['blender'], '-b', scene_path, '-t', '8', '--disable-autoexec', '--python-exit-code', '1',
                 '-P', HERE / 'review_runner.py', '--', '--spec', spec, '--out', renders], out / 'render.log',
                timeout=config.get('blender_timeout', 2400), env=env)
    rendered = read(renders / 'render_manifest.json')
    if set(rendered['roots']) != {o['id'] for o in objects}:
        raise ValueError('Review scene roots and declared inventory differ')
    selected = rendered['selected']
    groups = {}
    for identity, view in selected.items():
        if view['slot'] is not None:
            groups.setdefault(view['slot'], []).append(identity)
    slots = list(overview_slots) if overview_slots else sorted(groups)[:8]
    edge_images, edge_roles, edge_manifest, feature_rows = [], {}, None, {}
    if xray_policy == 'feature_edges':
        from aha3d.video_input.mesh_xray import object_overlays
        edge_config = dict(config, xray={'max_slots': len(data.frames), **config.get('xray', {})})
        edge_images, edge_roles, edge_manifest = xray_images(
            edge_config, data, scene_path, slots, out/'feature_xray', individual=True)
        feature_rows = object_overlays(data, edge_manifest, groups, out/'object_feature_xray')
    declarations = {o['id']: o for o in objects}
    sam_jobs, declarations_by_slot, projected_by_slot = [], {}, {}
    sam = runtime.get('sam3')
    for slot, ids in groups.items():
        folder = renders / ('slot_%06d' % slot)
        summary = read(folder / 'summary.json')
        projected = {r['id']: r['projected_bbox_xyxy'] for r in summary['roots']}
        view = read(folder / 'views.json')
        for identity in ids:
            mask = review_images.labels(folder / ('solo_source_%s.png' % identity), view['roots'], view['palette']) == view['roots'].index(identity)
            box = review_images.bbox(mask)
            if box:
                projected[identity] = list(scaled_box(box, mask.shape[::-1], data.size))
        projected_by_slot[slot] = projected
        boxes = {}
        for identity in ids:
            source_box = next((b['bbox_xyxy'] for b in declarations[identity].get('photo_boxes', []) if b['slot'] == slot), None)
            boxes[identity] = source_box or projected[identity]
        declarations_by_slot[slot] = boxes
        if sam:
            from aha3d.engine.improved import phrases
            mask_rows = [dict(id=i, phrases=phrases(declarations[i]), bbox_xyxy=boxes[i]) for i in ids
                         if boxes[i] and not review_images.structural_root(i, declarations[i]['semantic_class'])]
            if mask_rows:
                write(folder / 'mask_objects.json', mask_rows)
                if not (folder / 'masks.json').exists():
                    sam_jobs.append(dict(photo=data.frames[slot]['path'], objects=str(folder / 'mask_objects.json'),
                                         checkpoint=sam['checkpoint'], out=str(folder / 'masks.npz')))
    if sam_jobs:
        from aha3d.runtime import gpu_choices, gpu_env, gpu_slot
        jobs_path = out / 'sam3_jobs.json'; write(jobs_path, sam_jobs)
        with gpu_slot(config.get('gpu_lock') or runtime.get('gpu_lock'), gpu_choices(runtime)) as gpu:
            process([sam['python'], '-I', HERE.parent / 'engine/object_masks.py', '--batch', jobs_path],
                    out / 'sam3.log', timeout=1800, env=dict(os.environ, **gpu_env(gpu)))
        from aha3d.video_input.object_context import wait_for_masks
        wait_for_masks(sam_jobs, timeout=config.get('output_visibility_timeout', 45.))
    row_paths, object_rows = {}, {}
    for slot, ids in groups.items():
        folder = renders / ('slot_%06d' % slot)
        views, summary = read(folder / 'views.json'), read(folder / 'summary.json')
        summary['roots'] = [dict(r, projected_bbox_xyxy=projected_by_slot[slot][r['id']],
                            semantic_class=r['semantic_class'] + ' | slot %d / source frame %s' %
                            (slot, data.frames[slot]['source_frame'])) for r in summary['roots'] if r['id'] in ids]
        masks, notes = {}, {i: 'no independent photo box; selection uses model projection' for i in ids}
        if (folder / 'masks.json').exists():
            masks_report = read(folder / 'masks.json')
            with np.load(folder / 'masks.npz') as z:
                masks = {k: z[k].copy() for k in z.files}
            notes.update({r['id']: r['decision'] for r in masks_report['objects']})
        if not sam:
            notes = {i: 'SAM3 not configured' for i in ids}
        background = None
        if top:
            background = review_images.top_view(out / 'reference_top.png', views['camera'], folder / 'top_background.png', title=False)
        sheets = review_images.object_sheets(folder, data.frames[slot]['path'], summary, str(folder / 'object_cards'),
                                             masks=masks, declared=declarations_by_slot[slot], notes=notes, background=background,
                                             include_declared_only=True, feature_xrays=feature_rows.get(slot))
        ordered = [r for r in views['roots'] if r in ids and
                   (next(x for x in summary['roots'] if x['id'] == r).get('projected_bbox_xyxy') or declarations_by_slot[slot].get(r))]
        row_dir = out / 'object_rows'; row_dir.mkdir(exist_ok=True)
        for index, identity in enumerate(ordered):
            with Image.open(sheets[index // review_images.PER_SHEET]) as image:
                y = (index % review_images.PER_SHEET) * (review_images.HEAD + review_images.HEIGHT + 16)
                row = image.crop((0, y, image.width, y + review_images.HEAD + review_images.HEIGHT))
                path = row_dir / (identity + '.jpg'); row.save(path, quality=91)
            row_paths[identity] = str(path)
            projected_box = projected_by_slot[slot][identity]
            crop = shared_crop(projected_box, declarations_by_slot[slot][identity], data.size,
                               review_images.bbox(masks[identity]) if identity in masks else None)
            crop_dir = out / 'crops' / identity
            if not (crop_dir / 'regions.json').exists():
                write_crops(data.frames[slot]['path'], folder / 'mesh_source.png', [dict(id=identity, bbox_xyxy=crop)], crop_dir)
            object_rows[identity] = dict(id=identity, **selected[identity], source_frame=data.frames[slot]['source_frame'],
                row=str(path), crop=str(crop_dir / (identity + '_comparison.png')), crop_box=crop,
                mask='accepted (automatic)' if identity in masks else notes[identity],
                mask_box_origin='declared source box' if any(b['slot'] == slot for b in declarations[identity].get('photo_boxes', [])) else 'model projection',
                photo=data.frames[slot]['path'], mesh=str(folder / 'mesh_source.png'),
                xray_policy=xray_policy, feature_xray=feature_rows.get(slot, {}).get(identity))
    # Pack rows from DIFFERENT best source frames into four-row P1 sheets.
    cards = pack_object_cards(objects, row_paths, object_rows, selected, out)
    # Existing deterministic review views remain visible alongside the object-specific cards.
    pairs = []
    for slot in slots:
        pairs += [('source slot %d' % slot, data.frames[slot]['path']),
                  ('neutral mesh slot %d' % slot, renders / ('slot_%06d/mesh_source.png' % slot))]
    overview = _grid(pairs, 4, (400, 300), out / 'source_vs_mesh.jpg') if pairs else None
    color_pairs = color_preview_pairs(data, scene_path, slots)
    color_overview = _grid(color_pairs, 4, (400, 300), out / 'source_vs_color_mesh.jpg') if color_pairs else None
    diagnostic = _grid([('neutral plan', renders / 'plan.png'), ('neutral side', renders / 'side.png')],
                       2, (800, 600), out / 'diagnostics.jpg')
    color_paths = color_diagnostic_paths(scene_path)
    color_diagnostic = (_grid([('approximate color plan', color_paths[0]), ('approximate color side', color_paths[1])],
                             2, (800, 600), out / 'color_diagnostics.jpg') if color_paths else None)
    depth = depth_review.build(data, depth_source, renders, out / 'depth_review', depth_slots,
                               rendered['static_summary']['roots'] if depth_slots else (), coverage_slots=coverage_slots)
    images = [p for p in [depth.get('ranked_image'), depth.get('image'), overview, color_overview,
                             diagnostic, color_diagnostic, *edge_images, *cards] if p]
    roles={str(overview):'Source photo | neutral generated mesh',
           str(color_overview):'Source photo | approximate authored-color mesh (not final materials)',
           str(diagnostic):'Neutral plan / side', str(color_diagnostic):'Approximate authored-color plan / side',
           **{p:'Object card %d: per-object X-ray'%(i+1) for i,p in enumerate(cards)}}
    roles.update(edge_roles)
    if depth.get('image'):
        roles[depth['image']] = 'Indoor depth overview, full above / paired below, cyan source nearer / orange mesh nearer'
    if depth.get('ranked_image'):
        roles[depth['ranked_image']] = 'Ranked depth region pairs: source RGB / signed residual at the same camera'
    report = read(renders / 'placement/report.json')
    result = dict(schema_version=1, mode='p2', scene=str(scene_path), scene_file=binding['scene_file'],
        images=images, full_size_images=images, objects=[object_rows[o['id']] for o in objects],
        coverage_frames=len(rendered['coverage']), selected=selected, placement=str(renders / 'placement/report.json'),
        placement_rows=review_images.placement_table(report), placement_summary=report['summary'],
        reference_top=str(out / 'reference_top.png') if top else None,
        reference_status=read(out / 'reference_status.json'), overview_slots=slots,
        depth_review=depth,
        xray_policy=xray_policy, feature_xray=edge_manifest, image_roles={p: roles[p] for p in images},
        top_policy='source-only reference, ceiling clipped' if top else 'No reliable reference; two-panel P1 cards plus neutral model plan',
        image_files={p: file_record(p) for p in images}, source_fidelity='unaccepted', created_at=now())
    write(receipt, result)
    return result
