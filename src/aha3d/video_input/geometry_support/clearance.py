"""Source-only finite-wall clearance proposals; never authors or accepts scenes.

The wall occupies a - normal * [0, thickness]. Camera methods follow the
existing aperture stage (native raster, OpenCV c2w). No boundary is inferred.
"""
from itertools import combinations
from collections import Counter
from copy import deepcopy
from pathlib import Path
import shutil
import numpy as np
from aha3d.io import file_record, read, write


def _wall_geometry(wall):
    xy, normal, z = (np.asarray(wall[k], float) for k in ('xy', 'normal', 'z'))
    thickness = float(wall['thickness'])
    if (xy.shape != (2, 2) or normal.shape != (2,) or z.shape != (2,)
            or not all(np.isfinite(v).all() for v in (xy, normal, z))
            or not np.isfinite(thickness) or thickness <= 0 or z[0] >= z[1]):
        raise ValueError('Invalid finite wall domain')
    length = float(np.linalg.norm(xy[1]-xy[0]))
    if length <= 0:
        raise ValueError('Degenerate wall')
    tangent = (xy[1]-xy[0])/length
    if not np.isclose(np.linalg.norm(normal), 1., atol=1e-7, rtol=0) or abs(normal @ tangent) > 1e-7:
        raise ValueError('Wall normal must be unit and perpendicular to tangent')
    return xy, normal, z, thickness, length, tangent


def _review_leaves(review):
    """Explicit aggregate reviews may nest prior/upper/edge-band acknowledgements."""
    if 'accepted_witness_ids' in review:
        if 'rejected_witness_ids' not in review:
            raise ValueError('Reviewed witness acknowledgement lacks rejected IDs')
        return [review]
    leaves = [leaf for name, child in review.items()
              if name.endswith('_review') and isinstance(child, dict)
              for leaf in _review_leaves(child)]
    if not leaves:
        raise ValueError('No explicit reviewed witness acknowledgements')
    return leaves


def native_pixel_observations(reviewed, data, *, mode='clear'):
    """Expand reviewed clear disks to every contained native integer pixel center.

    This certifies a discrete set, not continuous disks or camera uncertainty.
    Caller still binds this record and producer by ordinary file metadata.
    """
    if mode not in ('clear', 'solid'):
        raise ValueError('Witness mode must be clear or solid')
    if (reviewed.get('status') != 'source_'+mode+'_disks_visually_reviewed'
            or reviewed['source_binding'] != data.binding
            or list(reviewed['raster_wh']) != list(data.size)):
        raise ValueError('Clear disk record must match current source binding and raster')
    witnesses = reviewed['witnesses']
    identities = [w['id'] for w in witnesses]
    review = reviewed['review']
    reviews = _review_leaves(review)
    accepted = [identity for r in reviews for identity in r['accepted_witness_ids']]
    if (len(set(identities)) != len(identities) or len(set(accepted)) != len(accepted)
            or set(accepted) != set(identities) or any(r['rejected_witness_ids'] for r in reviews)):
        raise ValueError('Every retained witness must have exact source review acknowledgement')
    by_slot = {}
    for w in witnesses:
        center, radius = np.asarray(w['pixel'], float), float(w['radius_px'])
        if (w['status'] != ('source_clear' if mode == 'clear' else 'source_solid_wall') or center.shape != (2,)
                or not np.isfinite(center).all() or not np.isfinite(radius) or radius < 0
                or (center-radius < 0).any() or (center+radius >= np.asarray(data.size)).any()):
            raise ValueError('Invalid reviewed clear disk')
        rows = by_slot.setdefault(w['slot'], [])
        count = 0
        for x in range(int(np.ceil(center[0]-radius)), int(np.floor(center[0]+radius))+1):
            for y in range(int(np.ceil(center[1]-radius)), int(np.floor(center[1]+radius))+1):
                if np.sum((np.array([x,y])-center)**2) <= radius**2:
                    rows.append(dict(id=w['id']+'@'+str(x)+','+str(y), pixel=[x,y],
                                     clear_note=w['evidence'], source_witness_id=w['id'],
                                     wall_id=w.get('wall_id'), support_plane=w.get('support_plane')))
                    count += 1
        if not count:
            raise ValueError('Reviewed disk contains no native integer pixel centers')
    return [dict(slot=slot, witnesses=rows) for slot, rows in sorted(by_slot.items())]


def trace_observations(data, wall, observations, *, minimum_baseline=.11):
    """Trace all native witnesses against the unchanged finite wall prism."""
    xy, normal, z, thickness, length, tangent = _wall_geometry(wall)
    if not np.isfinite(minimum_baseline) or minimum_baseline <= 0:
        raise ValueError('Invalid minimum camera baseline')
    records, cameras, ids, slots = [], [], set(), set()
    for observation in observations:
        slot = observation['slot']
        if type(slot) is not int or not 0 <= slot < len(data.frames) or slot in slots:
            raise ValueError('Invalid or repeated native source slot')
        slots.add(slot)
        pose, K = np.asarray(data.pose(slot), float), np.asarray(data.K(slot), float)
        if pose.shape != (4, 4) or K.shape != (3, 3) or not np.isfinite(pose).all() or not np.isfinite(K).all():
            raise ValueError('Invalid inferred camera')
        if (not np.allclose(pose[3], [0,0,0,1], atol=1e-7, rtol=0)
                or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-5, rtol=0)
                or not np.isclose(np.linalg.det(pose[:3,:3]), 1., atol=1e-5, rtol=0)
                or K[0,0] <= 0 or K[1,1] <= 0
                or not np.allclose(K[2], [0,0,1], atol=1e-7, rtol=0)):
            raise ValueError('Expected rigid OpenCV c2w and native pinhole intrinsics')
        witnesses = observation['witnesses']
        if not witnesses:
            raise ValueError('Each cited view needs a clear witness')
        cameras.append(pose[:3, 3])
        for witness in witnesses:
            identity, pixel = witness['id'], np.asarray(witness['pixel'], float)
            if not isinstance(identity, str) or not identity or identity in ids:
                raise ValueError('Witness IDs must be unique nonempty strings')
            ids.add(identity)
            if not isinstance(witness.get('clear_note'), str) or not witness['clear_note'].strip():
                raise ValueError('Witness needs a source semantic note')
            if (pixel.shape != (2,) or not np.isfinite(pixel).all()
                    or (pixel < 0).any() or (pixel >= np.asarray(data.size)).any()):
                raise ValueError('Witness outside native source raster')
            ray = pose[:3, :3] @ np.linalg.solve(K, np.r_[pixel, 1.])
            denominator = float(ray[:2] @ normal)
            if abs(denominator)/np.linalg.norm(ray) < .15:
                raise ValueError('Grazing witness is not stable enough')
            hits = []
            for depth in (0., thickness):
                origin = xy[0]-normal*depth
                distance = float((origin-pose[:2, 3]) @ normal)/denominator
                if distance <= 0:
                    raise ValueError('Witness must cross both slab faces ahead of camera')
                point = pose[:3, 3]+distance*ray
                hits.append([float((point[:2]-xy[0]) @ tangent), float(point[2])])
            # Intersect with the FINITE wall prism, not just its infinite faces.
            # A downward ray can leave at floor before reaching the back face.
            local_origin = np.array([(pose[:2,3]-xy[0]) @ tangent, pose[2,3],
                                     -(pose[:2,3]-xy[0]) @ normal])
            local_ray = np.array([ray[:2] @ tangent, ray[2], -ray[:2] @ normal])
            limits = [(0., length, 'start', 'end'), (z[0], z[1], 'floor', 'ceiling'),
                      (0., thickness, 'front', 'back')]
            enter, leave = 0., float('inf')
            entry_face, exit_face = 'camera', None
            misses = False
            for axis, (low, high, low_face, high_face) in enumerate(limits):
                if abs(local_ray[axis]) < 1e-14:
                    if not low <= local_origin[axis] <= high:
                        misses = True
                    continue
                t0, t1 = (low-local_origin[axis])/local_ray[axis], (high-local_origin[axis])/local_ray[axis]
                f0, f1 = low_face, high_face
                if t0 > t1:
                    t0, t1, f0, f1 = t1, t0, f1, f0
                if t0 > enter:
                    enter, entry_face = t0, f0
                if t1 < leave:
                    leave, exit_face = t1, f1
            segment = [] if misses or leave <= enter else [
                (local_origin+enter*local_ray)[:2].tolist(),
                (local_origin+leave*local_ray)[:2].tolist()]
            records.append(dict(id=identity, slot=slot, pixel=pixel.tolist(),
                                source_witness_id=witness.get('source_witness_id', identity),
                                clear_note=witness['clear_note'], front_back_uz=hits,
                                finite_wall_segment_uz=segment,
                                entry_face=entry_face if segment else None,
                                exit_face=exit_face if segment else None,
                                constraint='finite_wall_segment' if segment else 'no_positive_length_wall_intersection'))
    if not records or not any(np.linalg.norm(a-b) > minimum_baseline for a,b in combinations(cameras, 2)):
        raise ValueError('Need witnesses from at least two translated source views')
    return records


def propose_clearance(data, wall, seed_bounds, observations, *, max_expansion,
                      numeric_padding=1e-6, minimum_baseline=.11):
    """Return minimal expansion of a declared seed that opens every witness ray.

    observations: [{slot, witnesses: [{id, pixel: [x,y], clear_note}]}].
    Each point must already have been reviewed as background visible THROUGH
    this aperture, excluding frame, leaf, reflections, and foreground objects.
    max_expansion uses start/end/bottom/top order and is a modeling guardrail,
    not evidence. A blocked guard raises; never clips, drops or averages rays.
    """
    seed = np.asarray(seed_bounds, float)
    caps = np.asarray(max_expansion, float)
    xy = np.asarray(wall['xy'], float)
    normal = np.asarray(wall['normal'], float)
    z = np.asarray(wall['z'], float)
    thickness = float(wall['thickness'])
    if (seed.shape != (4,) or caps.shape != (4,) or xy.shape != (2, 2)
            or normal.shape != (2,) or z.shape != (2,)
            or not all(np.isfinite(v).all() for v in (seed, caps, xy, normal, z))
            or not np.isfinite(thickness) or thickness <= 0
            or (caps < 0).any() or not np.isfinite(numeric_padding)
            or not 0 < numeric_padding <= 1e-4
            or not np.isfinite(minimum_baseline) or minimum_baseline <= 0):
        raise ValueError('Invalid finite geometry, caps, padding or baseline')
    length = float(np.linalg.norm(xy[1]-xy[0]))
    if length <= 0 or z[0] >= z[1]:
        raise ValueError('Degenerate wall')
    tangent = (xy[1]-xy[0])/length
    if not np.isclose(np.linalg.norm(normal), 1., atol=1e-7) or abs(normal @ tangent) > 1e-7:
        raise ValueError('Wall normal must be unit and perpendicular to tangent')

    def inside(bounds):
        a, b, c, d = bounds
        return 0 <= a < b <= length and z[0] <= c < d <= z[1]

    if not inside(seed):
        raise ValueError('Seed leaves unchanged wall domain')
    records = trace_observations(data, wall, observations, minimum_baseline=minimum_baseline)
    hits = np.asarray([hit for row in records for hit in row['finite_wall_segment_uz']])
    if not len(hits):
        raise ValueError('No witness intersects finite wall; no cut constraint established')
    # Padding cannot create wall where none exists. Boundary contacts correspond
    # to explicit prism entry/exit faces, not clamped infinite-plane projections.
    witness_envelope = np.array([max(0., hits[:,0].min()-numeric_padding),
                                 min(length, hits[:,0].max()+numeric_padding),
                                 max(z[0], hits[:,1].min()-numeric_padding),
                                 min(z[1], hits[:,1].max()+numeric_padding)])
    bounds = np.array([min(seed[0], witness_envelope[0]), max(seed[1], witness_envelope[1]),
                       min(seed[2], witness_envelope[2]), max(seed[3], witness_envelope[3])])
    extension = (bounds-seed)*[-1, 1, -1, 1]
    if (extension > caps+1e-12).any():
        raise ValueError('Required enlargement exceeds declared modeling guardrail: '+str(extension.tolist()))
    if not inside(bounds):
        raise ValueError('Clear rays require cut outside locked wall; do not clip or refit automatically')
    return dict(status='unreviewed', bounds=bounds.tolist(),
                boundary_definition='conditional_wall_cut_clearance_hypothesis',
                seed_bounds=seed.tolist(), witness_envelope=witness_envelope.tolist(),
                expansion=extension.tolist(), max_expansion=caps.tolist(),
                numeric_padding=numeric_padding, slots=sorted({r['slot'] for r in records}), witnesses=records,
                assumptions=dict(thickness=thickness, normal=normal.tolist(),
                                 wall_xy=xy.tolist(), wall_z=z.tolist()),
                limitations=['Conditional on unchanged inferred cameras and finite modeled wall prism.',
                             'Only recorded witness ray segments inside this wall are constrained clear.',
                             'Floor/ceiling/endpoint exits do not establish full-thickness visibility or actual background depth.',
                             'Hidden rough cut and true front/rear boundary positions remain unmeasured.',
                             'Enlargement caps are modeling guards, not source observations.',
                             'Needs exact native source/neutral/X-ray review before selection.'])


def check_solid_first_hits(data, wall, openings, observations, *, margin=1e-6):
    """Veto loss of the FIRST structural surface, even if a later jamb remains.

    openings is the complete proposed cut set in this wall, including unchanged
    windows. A source solid point must match its declared finite-prism entry face.
    The returned report is blocking unless every ray is retained with margin.
    """
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('Invalid first-hit retention margin')
    _, _, z, _, length, _ = _wall_geometry(wall)
    for opening in openings:
        values = np.asarray(opening, float)
        if (values.shape != (4,) or not np.isfinite(values).all()
                or not (0 <= values[0] < values[1] <= length and z[0] <= values[2] < values[3] <= z[1])):
            raise ValueError('Opening leaves finite wall domain')
    for view in observations:
        for w in view['witnesses']:
            if w.get('wall_id') != wall['id'] or w.get('support_plane') not in ('front', 'back'):
                raise ValueError('Solid witness needs the exact wall and declared support face')
    traced = trace_observations(data, wall, observations)
    declarations = {w['id']: w for v in observations for w in v['witnesses']}
    violations = []
    for row in traced:
        points = row['finite_wall_segment_uz']
        declared = declarations[row['id']]['support_plane']
        row['declared_support_plane'] = declared
        if not points or row['entry_face'] != declared:
            row.update(retained=False, reason='No first wall hit on declared support face')
        else:
            u, z = points[0]
            conflicts = [i for i, (a,b,c,d) in enumerate(openings)
                         if a-margin <= u <= b+margin and c-margin <= z <= d+margin]
            row.update(retained=not conflicts, conflicting_opening_indices=conflicts,
                       first_hit_uz=points[0], reason='First surface retained' if not conflicts else 'First surface removed or within boundary margin')
        if not row['retained']:
            violations.append(row['id'])
    return dict(status='passed' if not violations else 'blocked', first_hit_margin=margin,
                ray_count=len(traced), retained_count=len(traced)-len(violations),
                violated_ray_ids=violations, rays=traced,
                meaning='Conditional painted wall surface preservation at the first finite-prism hit; a later hit cannot rescue a failed ray')


def _record(path):
    return dict(path=str(Path(path).resolve()), file=file_record(path))


def _checked(record):
    if not isinstance(record, dict) or file_record(record['path']) != record['file']:
        raise ValueError('Clearance artifact metadata changed')
    return read(record['path'])


def _summary(numeric):
    solid = numeric['solid_first_hits']
    return dict(status=numeric['status'], bounds=numeric['bounds'],
                positive_ray_count=len(numeric['witnesses']),
                positive_entry_exit_counts=dict(Counter(str(r['entry_face'])+'->'+str(r['exit_face']) for r in numeric['witnesses'])),
                negative_ray_count=solid['ray_count'], negative_first_hits_retained=solid['retained_count'])


def prepare_manifest(data, shell_record, accepted_manifest_record, target_aperture_id,
                     reviewed_clear_record, reviewed_solid_record, max_expansion, out):
    """Write an unreviewed manifest and numeric evidence in a new claimed folder.

    Caller must own/claim out before calling; this pure numeric factory has no
    reconstruction acceptance scope. Every *_record is {path, file:{size,mtime_ns}}. The existing accepted manifest
    is checked with aperture_stage.load_reviewed. All untargeted aperture objects
    are preserved exactly. Caller then uses the ordinary native build/review path.
    """
    from . import aperture_stage
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Clearance proposal needs a new distinct output folder')
    layout = _checked(shell_record)
    producer = _record(__file__)
    accepted = aperture_stage.load_reviewed(accepted_manifest_record, data.binding, shell_record)
    if accepted.get('status') != 'source_reviewed':
        raise ValueError('Seed manifest must be source reviewed')
    clear, solid = _checked(reviewed_clear_record), _checked(reviewed_solid_record)
    matches = [a for a in accepted['apertures'] if a['id'] == target_aperture_id]
    if len(matches) != 1:
        raise ValueError('Target aperture must resolve exactly once')
    target = matches[0]
    walls = [w for w in layout['parts'] if w.get('kind') == 'wall' and w['id'] == target['wall_id']]
    if len(walls) != 1:
        raise ValueError('Target must belong to one unchanged structural wall')
    wall = walls[0]
    _wall_geometry(wall)
    clear_observations = native_pixel_observations(clear, data)
    solid_observations = native_pixel_observations(solid, data, mode='solid')
    numeric = propose_clearance(data, wall, target['bounds'], clear_observations, max_expansion=max_expansion)
    if target['bounds'][2] == wall['z'][0] and numeric['bounds'][2] != target['bounds'][2]:
        raise ValueError('Floor-reaching opening must retain its fixed floor')
    openings = [numeric['bounds'] if a['id'] == target_aperture_id else a['bounds']
                for a in accepted['apertures'] if a['wall_id'] == wall['id']]
    numeric['solid_first_hits'] = check_solid_first_hits(data, wall, openings, solid_observations)
    if numeric['solid_first_hits']['status'] != 'passed':
        failures = numeric['solid_first_hits']['violated_ray_ids']
        raise ValueError('Clearance veto: source-painted first wall surface would be removed; '
                         +str(len(failures))+' rays, first IDs: '+str(failures[:8]))
    inputs = dict(seed_manifest=accepted_manifest_record, clear_witnesses=reviewed_clear_record,
                  solid_witnesses=reviewed_solid_record, producer=producer)
    numeric.update(status='unreviewed_numeric_constraints_passed', source=data.binding,
                   shell=shell_record, aperture_id=target_aperture_id, wall_id=wall['id'],
                   inputs=inputs, coverage='Every integer native pixel center inside every reviewed disk; no continuous-disk or camera-uncertainty guarantee')
    # Recheck source files after computation and before emitting a bound manifest.
    for record in (shell_record, *inputs.values()):
        if file_record(record['path']) != record['file']:
            raise ValueError('Clearance input changed during proposal')
    # Preserve the actual producer for future code revisions; no content hashes.
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, out/'clearance_producer.py')
    if file_record(out/'clearance_producer.py') != producer['file'] or file_record(__file__) != producer['file']:
        raise ValueError('Producer metadata changed during snapshot')
    inputs['producer'] = _record(out/'clearance_producer.py')
    write(out/'numeric.json', numeric)
    summary = _summary(numeric)
    payload = deepcopy(accepted)
    payload.pop('review', None)
    payload.update(status='unreviewed', producer=inputs['producer'],
                   boundary_definition='per_aperture_definition',
                   measurement='Target cut is conditional source-ray clearance; original edge-fit evidence remains separate')
    for item in payload['apertures']:
        if item['id'] != target_aperture_id:
            continue
        original_fit = deepcopy(item.get('source_edge_fit_diagnostics'))
        if original_fit is None:
            original_fit = dict(bounds=deepcopy(item['bounds']), edges=deepcopy(item.get('edges', {})),
                                boundary_definition=accepted.get('boundary_definition'), seed_manifest=accepted_manifest_record)
        item.update(bounds=numeric['bounds'], edges={}, slots=sorted(set(item['slots']) | set(numeric['slots'])),
                    boundary_definition='conditional_wall_cut_clearance_hypothesis',
                    source_edge_fit_diagnostics=original_fit,
                    clearance_provenance=dict(schema='finite_wall_clearance_v1', numeric=_record(out/'numeric.json'), **inputs),
                    clearance_summary=summary)
    write(out/'apertures.json', payload)
    validate_provenance(payload)
    return dict(manifest=_record(out/'apertures.json'), numeric=_record(out/'numeric.json'), summary=summary)


def validate_provenance(payload):
    """Suggested load_reviewed hook: metadata and exact numeric/manifest binding.

    This is artifact/semantic verification, not renewed visual acceptance.
    """
    current_transitions = []
    has_clearance = False
    for aperture in payload['apertures']:
        provenance = aperture.get('clearance_provenance')
        if provenance is None:
            if (aperture.get('boundary_definition') == 'conditional_wall_cut_clearance_hypothesis'
                    or 'clearance_summary' in aperture):
                raise ValueError('Conditional clearance aperture lacks provenance')
            continue
        if provenance.get('schema') != 'finite_wall_clearance_v1':
            raise ValueError('Unsupported clearance provenance schema')
        has_clearance = True
        _checked(payload['shell'])
        numeric = _checked(provenance['numeric'])
        for name in ('seed_manifest', 'clear_witnesses', 'solid_witnesses', 'producer'):
            record = provenance[name]
            if file_record(record['path']) != record['file'] or numeric['inputs'][name] != record:
                raise ValueError('Clearance provenance metadata or input binding differs')
        if provenance['producer'] == payload.get('producer'):
            current_transitions.append((aperture, _checked(provenance['seed_manifest']), numeric))
        solid = numeric['solid_first_hits']
        if (numeric['status'] != 'unreviewed_numeric_constraints_passed'
                or numeric['source'] != payload['source'] or numeric['shell'] != payload['shell']
                or numeric['aperture_id'] != aperture['id'] or numeric['wall_id'] != aperture['wall_id']
                or numeric['bounds'] != aperture['bounds']
                or solid['status'] != 'passed' or solid['violated_ray_ids']
                or solid['ray_count'] != solid['retained_count']
                or aperture['clearance_summary'] != _summary(numeric)):
            raise ValueError('Clearance numeric result differs from exact manifest or is blocked')
    if not has_clearance:
        return
    if len(current_transitions) != 1:
        raise ValueError('Clearance manifest must identify exactly one current producer transition')
    target, seed, numeric = current_transitions[0]
    current_ids = [a['id'] for a in payload['apertures']]
    seed_ids = [a['id'] for a in seed['apertures']]
    if (len(set(current_ids)) != len(current_ids) or len(set(seed_ids)) != len(seed_ids)
            or current_ids != seed_ids or seed.get('status') != 'source_reviewed'
            or seed['source'] != payload['source'] or seed['shell'] != payload['shell']):
        raise ValueError('Clearance aperture identities or checked seed binding differ')
    untargeted = [a for a in payload['apertures'] if a['id'] != target['id']]
    seed_untargeted = [a for a in seed['apertures'] if a['id'] != target['id']]
    if untargeted != seed_untargeted:
        raise ValueError('Untargeted aperture differs from checked clearance seed manifest')
    seed_target = next(a for a in seed['apertures'] if a['id'] == target['id'])
    if numeric['seed_bounds'] != seed_target['bounds'] or target['wall_id'] != seed_target['wall_id']:
        raise ValueError('Clearance target seed bounds or wall binding differ')
