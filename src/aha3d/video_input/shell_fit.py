"""Source-mask plane fitting and a serializable fixed architectural shell."""
import json
from itertools import combinations
from pathlib import Path
import re

import numpy as np

from aha3d.engine.decision import INTEGER, STRING, array, strict_object
from aha3d.io import file_record, read, write
from aha3d.json_query import command as json_command
from aha3d.video_input import shell_review_context as review_context


NUMBER = dict(type='number')
SCHEMA = strict_object(dict(parts=array(strict_object(dict(
    id=STRING, kind=STRING, xy=array(array(NUMBER)), z=array(NUMBER),
    thickness=NUMBER, color=array(NUMBER),
    plane_mode=dict(type='string', enum=['fitted', 'agent'])))), limitations=array(STRING)))
REVIEW_SCHEMA = strict_object(dict(
    decision=dict(type='string', enum=['accept', 'revise', 'blocked']),
    reviewed_slots=array(INTEGER), findings=array(STRING),
    limitations=array(STRING),
    part_changes=dict(anyOf=[dict(type='null'), strict_object(dict(
        base_id=STRING, upsert=SCHEMA['properties']['parts'], remove=array(STRING)))])))
KINDS = {'wall': 'wall', 'walls': 'wall', 'partition': 'wall', 'interior_wall': 'wall',
         'floor': 'floor', 'flooring': 'floor', 'ceiling': 'ceiling',
         'column': 'column', 'pillar': 'column'}


def kind(semantic_class):
    return KINDS.get(semantic_class.strip('/').split('/')[-1].lower().replace(' ', '_'))


def observations(obj):
    """Use accepted foreground points, with a cap per camera for balanced fitting."""
    rng = np.random.default_rng(0)
    views = []
    for row in obj['views']:
        if row['mask_status'] != 'accepted' or not row.get('points'):
            continue
        with np.load(row['points'], allow_pickle=False) as data:
            xyz = data['xyz']
            valid = np.isfinite(xyz).all(axis=1)
            if 'non_edge' in data:
                valid &= data['non_edge'].astype(bool)
            xyz = xyz[valid]
        if len(xyz) >= 32:
            sample = rng.choice(len(xyz), min(768, len(xyz)), replace=False)
            views.append((row['slot'], np.asarray(row['c2w'])[:3, 3], xyz[sample]))
    return views


def fit_plane(views, surface, tolerance=.055):
    """Fit a vertical wall or level slab, requiring support from two camera poses."""
    if not views:
        return None
    rng = np.random.default_rng(0)
    xyz = np.concatenate([v[2] for v in views])
    weights = np.concatenate([np.full(len(v[2]), 1 / len(v[2])) for v in views])
    if surface == 'wall':
        sample = rng.choice(len(xyz), (256, 2), p=weights / weights.sum())
        a, b = xyz[sample[:, 0], :2], xyz[sample[:, 1], :2]
        tangents = b - a
        length = np.linalg.norm(tangents, axis=1)
        enough = length > 5 * tolerance
        if not enough.any():
            return None
        normal_xy = tangents[enough, ::-1] * [-1, 1] / length[enough, None]
        normals = np.column_stack((normal_xy, np.zeros(len(normal_xy))))
        offsets = np.sum(a[enough] * normal_xy, axis=1)
    else:
        offsets = np.quantile(xyz[:, 2], np.linspace(0, 1, 128))
        normals = np.tile([0., 0., 1.], (len(offsets), 1))
    # Score small blocks to keep memory bounded even when many source views overlap.
    scores = []
    for start in range(0, len(offsets), 32):
        block = slice(start, start + 32)
        residual = np.abs(xyz @ normals[block].T - offsets[block])
        scores.extend(weights @ (residual < tolerance))
    index = int(np.argmax(scores))
    normal, offset = normals[index], offsets[index]
    for _ in range(2):
        inliers = np.abs(xyz @ normal - offset) < tolerance
        pts, support = xyz[inliers], weights[inliers]
        if len(pts) < 32:
            return None
        center = np.average(pts, weights=support, axis=0)
        if surface == 'wall':
            delta = pts[:, :2] - center[:2]
            _, axes = np.linalg.eigh((delta * support[:, None]).T @ delta)
            normal = np.r_[axes[:, 0], 0.]
        offset = float(center @ normal)
    if surface == 'wall' and np.median([camera @ normal for _, camera, _ in views]) < offset:
        normal, offset = -normal, -offset
    per_view, agreeing = [], []
    for slot, camera, points in views:
        residual = np.abs(points @ normal - offset)
        fraction = float(np.mean(residual < tolerance))
        per_view.append(dict(slot=slot, inlier_fraction=round(fraction, 3),
                             median_residual=round(float(np.median(residual)), 4)))
        if fraction >= .55:
            agreeing.append(camera)
    distinct = any(np.linalg.norm(a - b) > 2 * tolerance for a, b in combinations(agreeing, 2))
    lo, hi = np.quantile(pts, [.02, .98], axis=0)
    return dict(normal=normal.tolist(), offset=offset, confirmed=bool(distinct),
                observed_xyz=[lo.tolist(), hi.tolist()], views=per_view)


def source_evidence(index, clouds=None):
    result = []
    for obj in index['objects']:
        surface = kind(obj['semantic_class'])
        if surface and not obj.get('furniture'):
            views = clouds[obj['id']] if clouds is not None else observations(obj)
            plane = fit_plane(views, surface) if surface != 'column' else None
            bounds = None
            if views:
                bounds = np.quantile(np.concatenate([v[2] for v in views]), [.02, .98], axis=0).tolist()
            result.append(dict(id=obj['id'], name=obj['name'], kind=surface, plane=plane,
                               bounds=bounds, observation=obj.get('observation', ''),
                               source_slots=[v['slot'] for v in obj['views']]))
    return result


def checked_polygon(xy):
    if len(xy) < 3 or len(set(map(tuple, xy))) != len(xy):
        raise ValueError('Slab and column profiles need distinct vertices in boundary order')
    edges = list(zip(xy, np.roll(xy, -1, axis=0)))
    for (a, b), (c, d) in combinations(edges, 2):
        if any(np.array_equal(p, q) for p in (a, b) for q in (c, d)):
            continue
        if np.any(np.maximum(a, b) < np.minimum(c, d)) or np.any(np.maximum(c, d) < np.minimum(a, b)):
            continue
        det = lambda u, v: u[0] * v[1] - u[1] * v[0]
        if det(b-a, c-a) * det(b-a, d-a) <= 0 and det(d-c, a-c) * det(d-c, b-c) <= 0:
            raise ValueError('Shell profile crosses itself')
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in edges)
    if abs(area) < 1e-6:
        raise ValueError('Shell profile has no area')
    return xy if area > 0 else xy[::-1]


def proposal_part(part):
    """Project a resolved part back to the proposal fields."""
    return {key: part.get(key, 'fitted' if key == 'plane_mode' else None)
            for key in SCHEMA['properties']['parts']['items']['properties']}


def resolve(proposal, evidence, clouds=None):
    """Commit topology, replacing supported plane coordinates with the measured fit."""
    by_id = {row['id']: row for row in evidence}
    parts, walls, junctions = {}, {}, {}
    for row in proposal['parts']:
        identity, surface = row['id'], row['kind']
        if (not re.fullmatch('[a-z][a-z0-9_]{0,63}', identity) or identity in parts
                or surface not in set(KINDS.values())):
            raise ValueError('Use distinct shell IDs and wall/floor/ceiling/column kinds')
        xy, z, color = (np.asarray(row[key], dtype=float) for key in ('xy', 'z', 'color'))
        thickness = float(row['thickness'])
        if (xy.ndim != 2 or xy.shape[1] != 2 or z.shape != ((2,) if surface in ('wall', 'column') else (1,))
                or color.shape != (3,) or not all(np.isfinite(a).all() for a in (xy, z, color))
                or not np.isfinite(thickness) or not 0 < thickness or np.any((color < 0) | (color > 1))
                or len(z) == 2 and z[0] >= z[1]):
            raise ValueError('Invalid shell dimensions or color for ' + identity)
        mode = row.get('plane_mode', 'fitted')
        if mode not in ('fitted', 'agent'): raise ValueError('Unknown shell plane_mode')
        plane = by_id.get(identity, {}).get('plane')
        confirmed = plane and plane['confirmed'] and mode != 'agent' and surface == by_id[identity]['kind']
        part = dict(proposal_part(row), xy=xy.tolist(), z=z.tolist(), color=color.tolist(),
                    plane_source='agent_override' if mode == 'agent' else ('multiview_depth' if confirmed else 'source_layout'))
        if mode == 'agent': part['replaced_depth_plane'] = plane
        if surface == 'wall':
            if len(xy) != 2 or np.linalg.norm(xy[1] - xy[0]) < 1e-4:
                raise ValueError('A wall needs two distinct inner-face endpoints')
            delta = xy[1] - xy[0]
            length = np.linalg.norm(delta)
            proposal_normal = np.array([-delta[1], delta[0]]) / length
            normal = proposal_normal
            offset = float(xy[0] @ normal)
            if confirmed:
                normal = np.asarray(plane['normal'][:2]); offset = plane['offset']
            walls[identity] = dict(normal=normal, offset=offset, proposal_normal=proposal_normal,
                                   length=length, plane_source=part['plane_source'])
            for position, point in enumerate(xy):
                junctions.setdefault(tuple(point), []).append((identity, position))
        elif confirmed and surface in ('floor', 'ceiling'):
            part['z'] = [plane['offset']]
        parts[identity] = part
    if not parts:
        raise ValueError('Layout needs at least one structural part')
    from aha3d.video_input.shell_corners import fit_returns, room_frame

    fit_evidence = {k:v for k,v in by_id.items() if k in walls and v['kind'] == 'wall' and parts[k].get('plane_mode') != 'agent'}
    fit_clouds = {k:v for k,v in (clouds or {}).items() if k in fit_evidence}
    corner_fits = fit_returns(walls, junctions, fit_evidence, fit_clouds) if clouds else []
    for identity, wall in walls.items():
        parts[identity].update(normal=wall['normal'].tolist(), plane_source=wall['plane_source'])
    anchors = {}
    for point, incident in junctions.items():
        # Shared source-layout corners stay joined when their fitted lines agree.
        normals = np.asarray([walls[identity]['normal'] for identity, _ in incident])
        offsets = np.asarray([walls[identity]['offset'] for identity, _ in incident])
        p = np.asarray(point)
        shift = np.linalg.lstsq(normals, offsets - normals @ p, rcond=1e-4)[0]
        candidate = p + shift
        joined = np.linalg.norm(shift) <= .5 and np.max(np.abs(normals @ candidate - offsets)) < 1e-5
        if joined:
            anchors[point] = candidate.tolist()
        for (identity, position), normal, offset in zip(incident, normals, offsets):
            projected = p + (offset - p @ normal) * normal
            if parts[identity].get('plane_mode') != 'agent':
                parts[identity]['xy'][position] = (candidate if joined else projected).tolist()
    floors = {p['z'][0] for p in parts.values() if p['kind'] == 'floor'}
    ceilings = {p['z'][0] for p in parts.values() if p['kind'] == 'ceiling'}
    for part in parts.values():
        surface = part['kind']
        if surface != 'wall':
            xy = np.asarray(part['xy'])
            if surface in ('floor', 'ceiling') and part.get('plane_mode') != 'agent':
                xy = np.asarray([anchors.get(tuple(p), p) for p in xy])
            part['xy'] = checked_polygon(xy).tolist()
        else:
            xy = np.asarray(part['xy'])
            if np.linalg.norm(xy[1] - xy[0]) < 1e-4:
                raise ValueError('Wall collapsed after applying fitted plane: ' + part['id'])
        if surface in ('wall', 'column') and part.get('plane_mode') != 'agent':
            for i, levels in enumerate((floors, ceilings)):
                if not levels:
                    continue
                closest = min(levels, key=lambda z: abs(z - part['z'][i]))
                if abs(closest - part['z'][i]) <= .15:
                    part['z'][i] = closest
            if part['z'][0] >= part['z'][1]:
                raise ValueError('Shell height collapsed after joining the slabs')
    frame = room_frame([part for part in parts.values()
                        if part['kind'] == 'wall' and part['plane_source'] == 'multiview_depth'])
    return dict(parts=list(parts.values()), limitations=proposal['limitations'], corner_fits=corner_fits,
                room_frame=frame)


def _source_cameras(data, slots):
    return [dict(slot=s, source_frame=data.frames[s]['source_frame'], K=data.K(s).tolist(),
                 c2w=data.pose(s).tolist()) for s in slots]


def prepare(stage, index, plan, measurements):
    from aha3d.video_input import geometry_review_pages
    from aha3d.video_input.shell_overview import render as render_overview

    path = stage.out / 'shell_layout.json'
    if path.is_file():
        validation = stage.out / 'shell_validation/result.json'
        layout = read(path)
        allowed=('accepted','partial') if stage.config.get('geometry_review_mode','advisory')=='advisory' and layout.get('quality_policy')=='advisory' else ('accepted',)
        if layout.get('validation') != str(validation) or read(validation)['status'] not in allowed:
            raise ValueError('Saved shell layout has no accepted validation')
        plan['selected'] = list(dict.fromkeys([*plan['selected'], *layout.get('source_layout_slots', [])]))
        write(stage.out / 'selection/selection.json', plan)
        return dict(path=str(path), file=file_record(path))
    clouds = {o['id']: observations(o) for o in index['objects']
              if kind(o['semantic_class']) and not o.get('furniture')}
    evidence = source_evidence(index, clouds)
    slots = plan.get('initial', plan['selected'])[:6]
    context_path = stage.out / 'source_context.json'
    write(context_path, dict(source_structure=evidence, measurements=measurements,
        input_binding=stage.data.binding, anchor_cameras=[
            dict(slot=s, K=stage.data.K(s).tolist(), c2w=stage.data.pose(s).tolist()) for s in slots]))
    python = stage.config['runtime']['python']
    prompt = (
        'Complete the structural shell before furnishing the room, using the source photos and depth below. '
        'Correct mistaken source inventory identities or kinds and add missing parts supported by the photos. '
        'Inspect objects whenever useful for occlusion, scale or layout; the shell parts table represents walls, floors, ceilings and columns. Use scene XYZ coordinates. '
        'For walls, give xy as the two interior-face endpoints ordered with the room on the left, '
        'z as [bottom, top], and thickness outward. For floors/ceilings use a boundary-ordered XY polygon, '
        'z as [interior surface elevation], and thickness outward. Columns use an XY profile and [bottom, top]. '
        'Reuse identical XY vertices at shared corners and slab joins. Agent endpoints initialize every wall. Set plane_mode=fitted to propose a depth fit, or plane_mode=agent to retain your proposed coordinates; document evidence and uncertainty in limitations when depth is weak or multi-view RGB convinces you the fit is wrong. Pi3X is predicted evidence, never an immutable truth. Default to perpendicular short returns '
        'where the photos support a right-angle junction. Consider predicted plane fits as evidence alongside RGB and '
        'observed spans. Place boundaries and unsupported planes from the best available photo evidence; '
        'record uncertain surfaces and corners in limitations. Give approximate linear RGB in [0,1]. '
        'Door/window openings are added during object modeling. Query the saved evidence by path/IDs/keys instead of dumping whole indexes. '
        'Use --offset/--limit to page, or --all for every matching value; complete files and native tools remain available.\nSOURCE SUMMARY:\n'
        + json.dumps(review_context.source_summary(evidence, context_path, python=python), separators=(',', ':'))
        + '\nREFERENCE QUERY: ' + json_command(context_path, '/measurements', python=python, values=True)
        + '\nEXACT CAMERA QUERY: ' + json_command(context_path, '/anchor_cameras', ['slot', 'K', 'c2w'], python=python))

    def validate(value):
        resolve(value, evidence, clouds)
        return value

    def deliver(requested):
        plan['selected'] = list(dict.fromkeys([*plan['selected'], *requested]))
        write(stage.out / 'selection/selection.json', plan)
        return ([(s, stage.data.frames[s]['path']) for s in requested],
                lambda page: 'Source cameras: ' + json.dumps(_source_cameras(stage.data, page), separators=(',', ':')))

    answer = geometry_review_pages.with_view_requests(
        stage.ask, 'd0_shell_layout', prompt, SCHEMA,
        [str(render_overview(stage.config, stage.data, stage.out / 'reference_overview'))] +
        ([] if plan.get('source_preloaded') else [stage.data.frames[s]['path'] for s in slots]),
        out=stage.out / 'selection/shell_requests', count=len(stage.data.frames),
        shown=plan['selected'] if plan.get('source_preloaded') else slots, deliver=deliver, validate=validate,
        enforce_limits=stage.config.get('evidence_limits') != 'log_only')
    layout = validate_layout(stage, answer, evidence, clouds)
    write(path, dict(layout, source_evidence=evidence, source_layout_slots=plan['selected']))
    return dict(path=str(path), file=file_record(path))


def validation_conflicts(layout, checks):
    overridden = {p['id'] for p in layout['parts'] if p.get('plane_mode') == 'agent'}
    conflicts = [r['id'] for r in checks['walls']
                 if r['status'] in ('missing', 'contradicted') and r['id'] not in overridden]
    conflicts.extend(r['root_id'] for r in checks['capture_camera_clearance']['collisions'])
    return conflicts


def validate_layout(stage, proposal, evidence, clouds):
    """Review the resolved planes and finite spans before emitting a lock record."""
    from aha3d.video_input import geometry_review_pages, shell_validation, shell_camera_checks

    advisory=stage.config.get('geometry_review_mode','advisory')=='advisory'
    out = stage.out / 'shell_validation'
    status_path = out / 'result.json'
    slots = []
    previous_proposal = None
    from itertools import count
    for revision in count():
        layout = resolve(proposal, evidence, clouds)
        checks = shell_validation.diagnostics(layout, evidence, clouds)
        checks['capture_camera_clearance'] = shell_camera_checks.clearance(stage.config, layout)
        if not slots:
            slots = shell_validation.review_slots(stage.data, checks)
            collision_frames = {r['source_frame'] for r in checks['capture_camera_clearance']['collisions']}
            slots = list(dict.fromkeys([*slots, *[i for i, f in enumerate(stage.data.frames) if f['source_frame'] in collision_frames]]))
        folder = out / f'v{revision:02d}'
        images = shell_validation.review_images(stage.data, layout, slots, folder)
        from aha3d.video_input.shell_overview import render as render_overview
        images.append(str(render_overview(stage.config, stage.data, folder / 'top_down', layout)))
        report_path = folder / 'report.json'
        base = review_context.bind_proposal(folder / 'base_proposal.json', proposal, stage.data.binding)
        changed = review_context.changes(previous_proposal, proposal) if previous_proposal is not None else dict(added=[], removed=[], updated=[])
        def save_pending():
            write(report_path, dict(slots=slots, images=images, layout=layout, changes=changed, **checks))
            write(status_path, dict(revision=revision, report=str(report_path), slots=slots, status='pending'))
        save_pending()
        conflicts = validation_conflicts(layout, checks)
        summary = review_context.review_summary(layout, checks, conflicts, base, report_path, changed,
                                               python=stage.config['runtime']['python'])
        prompt = (
            'Validate the proposed shell before locking it. Inspect every attached source/shell pair. '
            'Look for omitted or extra walls, short spans, wrong corners, displaced planes and wrong slab extent. '
            'Known recorded source camera origins must not lie inside solid walls. Inspect capture_camera_clearance; '
            'revise unsupported thickness/endpoints or request refitting when the plane is wrong. Do not move '
            'cameras, change the frozen transform, or cut an unsupported camera hole just to pass. '
            'Inspect furniture/objects when useful to distinguish occlusion from structure; local door/window cuts may be deferred. Open floor boundaries are hypotheses '
            'to check against photos. They can be genuine openings or adjacent spaces. A lack of evidence is a limitation. '
            'If source evidence supports a repair, return decision=revise and part_changes={base_id: the supplied exact base_id, upsert: complete rows for only added/changed IDs, remove: explicitly removed IDs}. '
            'Unmentioned parts retain their current proposal values; query /proposal/parts before changing them. '
            'For a revert, upsert the desired earlier row against the CURRENT base_id. Full parts arrays are not accepted in review answers. '
            'The first top-down reference panels are predicted point evidence; the overlay is this candidate, not GT. '
            'Depth fits are proposals. When depth is sparse or RGB convinces you the fit is wrong, revise that '
            'part with plane_mode=agent and your coordinates. Document uncertain parts in limitations. These parts keep '
            'your direction and position and skip depth/right-angle overwrites. Depth conflicts remain visible '
            'as diagnostics rather than vetoing an explicit source-based override. Check the corrected native '
            'source views before acceptance. Use blocked only if you cannot propose a supported repair. '
            'Use accept when visible shell geometry is supported, with part_changes=null and any '
            'uncertainties in limitations. For blocked use part_changes=null. In findings cite implicated wall IDs and source slots. '
            'When request_slots is nonempty, other review/edit fields are ignored; no finished review or valid delta is needed to inspect or revisit views. '
            'Report the slots actually inspected in reviewed_slots.\nINITIAL SLOTS: ' + json.dumps(slots) +
            '\nREVIEW SUMMARY: ' + json.dumps(summary, separators=(',', ':')) +
            '\nQuery exact paths/IDs/keys before revising; page or use --all for complete results. Full files and repeated source-image requests remain available.')

        if advisory:
            prompt += ('\nADVISORY REVIEW: source-based uncertainty or unresolved predicted support does not block modeling. '
                       'Return blocked if no further supported repair is appropriate; the host will retain this valid '
                       'layout as explicitly partial, not accepted. Camera/source coordinates remain fixed.')

        def check_format(value):
            if 'parts' in value or 'part_changes' not in value:
                raise ValueError('Incompatible shell review format: use the current part_changes protocol')

        def validate(value):
            check_format(value)
            cited = value['reviewed_slots']
            if any(type(s) is not int or not 0 <= s < len(stage.data.frames) for s in cited):
                raise ValueError('Shell review cites a source slot outside this input')
            if value['decision'] == 'revise':
                resolve(review_context.revised_proposal(value, base), evidence, clouds)
            elif value['part_changes'] is not None:
                raise ValueError('Supply part_changes only for a shell revision')
            return value

        def deliver(requested):
            paths = shell_validation.review_images(stage.data, layout, requested, folder / ('requested_%06d' % len(slots)))
            slots.extend(requested)
            images.extend(paths)
            save_pending()
            return [(None, path) for path in paths], 'Matched source/shell views; the source slots are printed on each row.'

        review = geometry_review_pages.with_view_requests(
            stage.ask, f'd0_shell_review_{revision:02d}', prompt, REVIEW_SCHEMA, images.copy(),
            out=folder / 'pages', count=len(stage.data.frames), shown=slots,
            deliver=deliver, validate=validate, enforce_limits=stage.config.get('evidence_limits') != 'log_only')
        receipt = dict(revision=revision, report=str(report_path), slots=slots)
        write(folder / 'decision.json', review)
        if review['decision'] == 'accept' or (advisory and review['decision']=='blocked'):
            status='partial' if advisory and (review['decision']=='blocked' or conflicts) else 'accepted'
            write(status_path, dict(receipt, status=status, decision=str(folder / 'decision.json')))
            diagnostic_limits = ['Unresolved predicted-plane or camera-clearance conflicts: ' + ', '.join(conflicts)] if conflicts else []
            layout['limitations'] = list(dict.fromkeys([*layout['limitations'], *review['limitations'], *diagnostic_limits]))
            return dict(layout, validation=str(status_path), quality_policy='advisory' if advisory else 'strict',
                        formally_accepted=False, unresolved_conflicts=conflicts)
        if review['decision'] == 'blocked':
            break
        next_proposal = review_context.revised_proposal(review, base)
        write(folder / 'applied_revision.json', dict(base={k: base[k] for k in ('path', 'base_id')}, proposal=next_proposal,
            changes=review_context.changes(proposal, next_proposal), mode='delta'))
        previous_proposal, proposal = proposal, next_proposal
    write(status_path, dict(receipt, status='blocked', decision=str(folder / 'decision.json')))
    raise ValueError('Shell validation requires a corrected layout or new source evidence: ' + str(status_path))


def load(record):
    path = Path(record['path'])
    if file_record(path) != record['file']:
        raise ValueError('Fixed shell layout metadata changed: ' + str(path))
    return read(path)


def prompt_text(record):
    if not record:
        return ''
    layout = load(record)
    parts = layout['parts']
    basis = layout.get('room_frame')
    prompt = ('\nLOCKED SHELL: these semantic roots and their geometry are installed before build(ctx). '
            'Declare exactly these structural IDs and kinds in objects; do not add other floor, wall, ceiling '
            'or column roots after locking, including structures beyond a doorway. Report unsupported extensions '
            'as limitations. Use root(id, kind) to reference an existing root. '
            'Keep its geometry and transform fixed. Attach fixtures to their own semantic roots. '
            'For a door or window hole call shell_opening(wall_id, start, end, bottom, top) in build(ctx), '
            'using distances from xy[0] along the listed wall and absolute scene z. Keep this call in '
            'subsequent scripts and adjust only the local bounds if evidence changes. '
            'Use shell_material(id, material) for a custom wall/slab finish.\n'
            + json.dumps([{k: v for k, v in p.items() if k != 'color'} for p in parts], separators=(',', ':')))
    if basis:
        prompt += ('\nROOM COORDINATES: ctx.world_from_room and ctx.room_from_world are Blender matrices. '
                   'Use the room frame to reason about aligned dimensions and furniture yaw. Convert room '
                   'points and transforms to source world before authoring. Shell XY and camera matrices '
                   'use source world. Room axis anchors: ' + json.dumps(basis['anchor_walls']))
    return prompt
