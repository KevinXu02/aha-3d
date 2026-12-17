"""Separate internal orthogonality from a source-supported gravity reference."""
import os
from pathlib import Path

import numpy as np

from aha3d.io import file_record, file_snapshot, read, write

POLICY = 'source_bound_structural_basis_v1'


def unit(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all() or np.linalg.norm(value) < 1e-8:
        raise ValueError('Gravity/plane normal must be a finite nonzero 3-vector')
    return value / np.linalg.norm(value)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(unit(a) @ unit(b)), 0, 1))))


def classify(planes, gravity=None, tolerance_deg=1., planarity_m=.005):
    """Report structural quality without treating a room recipe as an input invariant."""
    if gravity is not None: gravity = unit(gravity)
    floors = [p for p in planes if p['kind'] == 'floor']
    walls = [p for p in planes if p['kind'] == 'wall']
    diagnostics = []
    if not floors: diagnostics.append('No floor plane observed; floor-relative checks unavailable')
    elif len(floors) > 1: diagnostics.append('Multiple floor surfaces retained; no unique primary floor assumed')
    if not walls: diagnostics.append('No wall plane observed; wall-relative checks unavailable')
    rows = []
    orthogonal = bool(floors and walls)
    for p in planes:
        unit(p['normal'])
        if not np.isfinite(p['planarity_m']) or p['planarity_m'] < 0:
            raise ValueError('Invalid measured structural planarity')
        row = dict(p)
        if p['planarity_m'] > planarity_m:
            diagnostics.append('Surface exceeds diagnostic planarity threshold: ' + p['id'])
        relations = {f['id']: angle(p['normal'], f['normal']) for f in floors}
        row['floor_angles_deg'] = relations
        if len(floors) == 1: row['floor_angle_deg'] = next(iter(relations.values()))
        if p['kind'] == 'wall' and any(abs(90-a) > tolerance_deg for a in relations.values()):
            orthogonal = False
            diagnostics.append('Wall/floor relation differs from an orthogonal-room assumption: ' + p['id'])
        rows.append(row)
    source_angles = {f['id']: angle(f['normal'], gravity) for f in floors} if gravity is not None else {}
    if gravity is None:
        diagnostics.append('Source up direction unestablished; keep the authored working frame explicit')
    elif any(a > tolerance_deg for a in source_angles.values()):
        diagnostics.append('Floor/source-up angle exceeds diagnostic threshold; inspect source support and uncertainty')
    return dict(policy=POLICY, status='diagnostic' if diagnostics else 'passed',
                internal_orthogonality_passed=orthogonal if floors and walls else None,
                source_gravity_angle_deg=next(iter(source_angles.values())) if len(floors) == 1 and source_angles else None,
                source_gravity_angles_deg=source_angles, planes=rows, blockers=[], diagnostics=diagnostics,
                tolerance_deg=tolerance_deg, planarity_tolerance_m=planarity_m,
                quality_thresholds_are_diagnostic=True,
                interpretation='Working-frame and observed-surface diagnostics, not universal RGB reconstruction acceptance criteria')


def gravity_reference(config, data):
    """Keep provenance strict; describe confidence/coverage without a fixed precision gate."""
    path = config.get('gravity_reference')
    diagnostics = {k: data.cameras.get(k) for k in ('floor_alignment', 'structural_alignment')}
    if not path:
        return None, dict(status='unestablished', camera_metadata=diagnostics), {}
    path = Path(path).resolve(); record = read(path)
    if record.get('source_kind') not in ('source_rgb', 'predicted_reference', 'capture_imu'):
        raise ValueError('Gravity reference source_kind must be source_rgb, predicted_reference or capture_imu; evaluation GT cannot condition reconstruction')
    if record.get('source_binding') != data.binding or record.get('space') != 'native':
        raise ValueError('Gravity reference must match the exact current source binding and native coordinate space')
    frames = record.get('source_frames', [])
    if (not isinstance(frames, list) or any(type(f) is not int for f in frames)
            or set(frames) - {f['source_frame'] for f in data.frames}):
        raise ValueError('Unknown gravity source frame')
    files = {str(path): file_record(path)}
    evidence = record.get('evidence_files', {})
    if not isinstance(evidence, dict): raise ValueError('Gravity evidence file bindings must be a mapping')
    for name, expected in evidence.items():
        if file_record(name) != expected: raise ValueError('Gravity evidence changed: ' + name)
        files[name] = expected
    bound = {str(Path(p).resolve()) for p in evidence}
    for required in [data.cameras_path, *[f['path'] for f in data.frames if f['source_frame'] in frames]]:
        if str(Path(required).resolve()) not in bound:
            raise ValueError('Gravity evidence must bind its declared source images and cameras')
    uncertainty = record.get('angular_uncertainty_deg')
    if uncertainty is not None and (type(uncertainty) not in (float, int) or not np.isfinite(uncertainty) or uncertainty < 0):
        raise ValueError('Gravity angular uncertainty must be finite and nonnegative when supplied')
    quality = []
    if record.get('status') != 'reviewed': quality.append('Direction estimate has not been source reviewed')
    if not frames: quality.append('Source-frame coverage unspecified')
    if not record.get('observations') or not record.get('residuals'): quality.append('Observations/residuals incomplete')
    if uncertainty is None: quality.append('Angular uncertainty unspecified')
    if record.get('floor_support_status') != 'reviewed': quality.append('No reviewed floor support; other source cues may supply working up')
    up = unit(record['up_native']) if record.get('up_native') is not None else None
    if up is None: quality.append('No source up estimate supplied')
    return up, dict(record, camera_metadata=diagnostics, diagnostics=quality,
                    confidence_is_diagnostic=True), files


def sam_floor_evidence(record, data):
    """Reuse reviewed SAM patches; their level-constrained fit is not an up check."""
    from . import shell_fit
    evidence = dict(status='unavailable', slots=[], images=[],
        interpretation='Semantic floor review and fitted height are distinct from an explicit up-direction review.')
    files = {}
    if not record.get('shell_layout'):
        return evidence, files
    layout = shell_fit.load(record['shell_layout'])
    patch = layout.get('patch_review')
    if not patch:
        return evidence, files
    patch_path = Path(patch['path']); index_path = patch_path.parent/'reviewed_index.json'
    review = read(patch_path); index = read(index_path)
    for path in (patch_path, index_path): files[str(path)] = file_record(path)
    rows = []
    for obj in index['objects']:
        if obj.get('semantic_class') not in ('floor', 'flooring'): continue
        for view in obj.get('views', []):
            key = '%s:%s' % (obj['id'], view['slot'])
            if key not in review['reviewed_patches'] or key in review.get('rejected_patches', []): continue
            slot = view['slot']; photo = data.frames[slot]['path']
            if (file_record(photo) != view['photo_file'] or Path(photo).resolve() != Path(view['photo']).resolve()
                    or not np.allclose(view['K'], data.K(slot), atol=1e-5, rtol=0)
                    or not np.allclose(view['c2w'], data.pose(slot), atol=1e-5, rtol=0)):
                raise ValueError('SAM floor evidence source/camera mismatch')
            card = view.get('patch_card') or view['evidence_card']
            for name in (photo, card, view['mask_npz'], view['points']): files[name] = file_record(name)
            rows.append(dict(id=obj['id'], slot=slot, source_frame=data.frames[slot]['source_frame'],
                card=card, photo=photo, bbox_xyxy=view['declared_bbox_xyxy'],
                mask_status=view['mask_status'], points=view['points']))
    slots = sorted({r['slot'] for r in rows})
    evidence.update(status='available' if rows else 'unavailable', slots=slots, patches=rows,
        coverage='multiple_views' if len(slots) > 1 else 'single_view' if slots else 'none',
        images=list(dict.fromkeys(p for r in rows for p in (r['card'], r['photo']))),
        semantic_review=review,
        previous_level_constrained_estimates=[r for r in layout.get('source_evidence', []) if r.get('kind') == 'floor'],
        independent_up_direction_review=False)
    return evidence, files


def reviewed_direction(result, review):
    """Record an explained source/working-up choice without requiring SAM floor coverage."""
    if (not isinstance(review, dict)
            or not isinstance(review.get('source_slots', []), list)
            or any(type(s) is not int or s < 0 for s in review.get('source_slots', []))
            or (result.get('available_source_slots') is not None and
                set(review.get('source_slots', [])) - set(result['available_source_slots']))
            or review.get('fit_disposition') not in ('supported', 'overridden', 'unavailable')
            or any(not isinstance(review.get(k), str) or not review[k].strip()
                   for k in ('direction_reason', 'fit_reason'))
            or not isinstance(review.get('uncertainties'), list)):
        raise ValueError('Direction review needs current source slots, reasoning, fit disposition/reason and explicit uncertainties')
    direction = unit(review['up_native']) if review.get('up_native') is not None else None
    value = classify(result['planes'], direction)
    value.update(source_review=review, interpretation='Agent-reviewed working up and source uncertainty; no universal floor or numerical-fit gate')
    return value


def inspect(config, data, candidate, out, root):
    from . import agent_tools, geometry_review
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    record = agent_tools.candidate(candidate, data)
    snapshots = agent_tools.candidate_snapshot(candidate, record)
    gravity, source, files = gravity_reference(config, data)
    semantic, semantic_files = sam_floor_evidence(record, data)
    files.update(semantic_files)
    producer = Path(__file__).with_name('refinement_basis_blender.py')
    spec = dict(objects=record['objects'], scene=record['scene'])
    write(out / 'request.json', spec)
    snapshots.update({p: file_snapshot(p) for p in (*files, data.cameras_path, producer, out / 'request.json')})
    geometry_review.process([config['runtime']['blender'], '-b', record['scene'], '-t', '2',
        '--disable-autoexec', '--python-exit-code', '1', '-P', producer, '--',
        '--spec', out / 'request.json', '--out', out / 'planes.json'], out / 'blender.log',
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(Path(root)/'src')),
        timeout=config.get('blender_timeout', 2400))
    agent_tools.check_snapshots(snapshots)
    measured = read(out / 'planes.json')
    result = classify(measured['planes'], gravity)
    result.update(candidate=candidate, candidate_id=record['candidate_id'],
                  source_gravity=source, extraction=measured, sam_floor_evidence=semantic, images=semantic['images'],
                  available_source_slots=list(range(len(data.frames))),
                  interpretation='Read-only evaluated geometry. Internal orthogonality does not establish gravity. No camera, scene or source-to-capture transform is changed.')
    for p in [candidate, record['scene'], record['camera'], data.cameras_path, producer, Path(__file__),
              out / 'request.json', out / 'planes.json']:
        files[str(p)] = file_record(p)
    write(out / 'receipt.json', dict(operation='inspect_basis', request=dict(candidate=candidate),
        candidate_id=record['candidate_id'], result=result, artifacts=files))
    return result
