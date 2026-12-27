"""Static whole-room diagnostics. No scene edits or acceptance decisions."""
import json
import time

from mathutils import Vector
import numpy as np

from aha3d.placement.config import normalize
from . import grounding
from . import placement_check as placement


def _gap(value, tol):
    status = 'unknown' if value is None else 'contact_observed' if abs(value) <= tol else 'gap' if value > 0 else 'overlap'
    return dict(status=status, gap_m=value)


def _proximity(points, parts, tol):
    nearest = None
    points = np.asarray(points)
    if not len(points):
        return _gap(None, tol)
    for part in parts:
        candidates = points
        if nearest is not None:
            candidates = points[((points >= part['lo']-nearest) & (points <= part['hi']+nearest)).all(1)]
        for p in candidates:
            distance = placement.tree(part).find_nearest(Vector(p))[3]
            if distance is not None and (nearest is None or distance < nearest):
                nearest = distance
    return _gap(nearest, tol)


def audit_room(scene, *, tol_m=.003, feet=None, mounts=None, leads=None):
    """Map root IDs to {foot mesh: support ID}, mount target ID or [(endpoint XYZ m, target ID)]."""
    start = time.monotonic()
    config = normalize(dict(physics='off', penetration_m=tol_m, max_samples=6000,
                            soft_contact_m=tol_m, hard_contact_m=tol_m))
    issues, discovery = [], []
    objects, coverage = placement.discover(scene, config, discovery, strict=True)
    lookup = {o['name']: o for o in objects}
    lookup.update({o['id']: o for o in objects})
    defects, gravity, pads, mounted, endpoints = {}, {}, {}, {}, {}
    mounts, leads = dict(mounts or {}), leads or {}
    for o in objects:
        target = lookup.get(o['support_id'])
        if target and target['role'] in ('wall', 'ceiling') and o['name'] not in mounts:
            mounts.setdefault(o['id'], target['id'])
    # Explicit mounts and leads are separate assets even when legacy names
    # such as "Wall outlet" trigger the structural name heuristic.
    for key in mounts.keys() | leads.keys():
        if key in lookup and lookup[key]['role'] in placement.STRUCTURE:
            lookup[key]['role'] = 'fixture'
    coverage['collisions'] = placement.collision_checks(objects, config, issues, strict=True)
    for o in objects:
        for part in o['parts']:
            if any(part['defects'].values()):
                defects[part['name']] = part['defects']

    def parts(key):
        return lookup[key]['parts'] if key in lookup else []

    def measure(source, key, surfaces=None):
        if isinstance(key, dict):
            key, surfaces = key['support'], key['surfaces']
        if not source or key not in lookup:
            return dict(_gap(None, tol_m), target=key)
        target = lookup[key]
        try:
            surfaces = grounding.support_parts(target['root'], target['parts'], coverage['unit_scale_m'], surfaces)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            return dict(_gap(None, tol_m), target=key, reason=f'Invalid support geometry metadata: {error}')
        contact = grounding.contact(source, surfaces, np.array([0., 0., 1.]))
        row = _gap(contact['gap_m'], tol_m)
        if contact['ambiguous']:
            row['status'] = 'ambiguous_levels'
        return dict(row, target=key, unresolved_samples=contact['unresolved_samples'])

    for key, target in mounts.items():
        points = [p for part in parts(key) for p in grounding.samples(part)]
        mounted[key] = dict(_proximity(points, parts(target), tol_m), target=target)
    for key, ends in leads.items():
        endpoints[key] = [dict(_proximity([xyz], parts(target), tol_m), endpoint_m=list(xyz), target=target)
                          for xyz, target in ends]
    for key, targets in (feet or {}).items():
        pads[key] = {name: measure([p for p in parts(key) if p['name'] == name], target)
                     for name, target in targets.items()}
    automatic = set()
    for o in objects:
        key = o['id']
        if o['role'] in placement.STRUCTURE | {'person'} or any(i in mounts or i in leads for i in (key, o['name'])):
            continue
        if o['support_id']:
            try:
                surfaces = json.loads(o['root'].get('support_surfaces', 'null'))
            except (json.JSONDecodeError, TypeError) as error:
                gravity[key] = dict(_gap(None, tol_m), target=o['support_id'], reason=f'Invalid support_surfaces: {error}')
                continue
            gravity[key] = measure(o['parts'], o['support_id'], surfaces)
        else:
            automatic.add(key)
    # Let automatically checked hardware use verified explicit mounts and supports,
    # while recording failed explicit checks so they cannot anchor other objects.
    for key, row in {**gravity, **mounted}.items():
        if key in lookup:
            if row['status'] == 'contact_observed' and row['target'] in lookup:
                lookup[key]['support'] = dict(row, target=lookup[row['target']]['id'])
            else:
                lookup[key]['support'] = dict(row)
    placement.support_checks(objects, config, [], automatic, strict=True)
    gravity.update({o['id']: o['support'] for o in objects if o['id'] in automatic})
    return dict(units='meters', tolerance_m=tol_m, coverage=coverage, discovery_issues=discovery,
                penetrations=[i for i in issues if i['code'] != 'surface_overlap'],
                crossings=[i for i in issues if i['code'] == 'surface_overlap'], defects=defects,
                gravity=gravity, feet=pads, mounts=mounted, leads=endpoints,
                seconds=time.monotonic()-start)
