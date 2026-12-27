"""Batch placement diagnosis on evaluated saved geometry; never saves the source."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from aha3d.placement.config import normalize
from aha3d.placement.report import write_report

STRUCTURE={'floor','wall','ceiling','structure'}
ARCHITECTURAL={'beam','timber','mullion','molding','moulding','wainscot','backsplash','jamb','sill','gable','roof','baseboard','architrave','worktop','hood'}


def issue(issues, severity, code, objects, message, action, **evidence):
    issues.append(dict(severity=severity, code=code, objects=objects, message=message,
                       next_action=action, evidence=evidence))


def ancestry(obj):
    while obj:
        yield obj
        obj = obj.parent


def geometry_parts(vertices, faces, strict=False):
    """Split connected mesh islands; preserves table-leg and shelf cavities."""
    n_verts = len(vertices)
    if len(faces) == 0:
        return []
    faces_list = faces.tolist()
    parents = list(range(n_verts))
    for f in faces_list:
        r0 = f[0]
        while parents[r0] != r0:
            parents[r0] = parents[parents[r0]]
            r0 = parents[r0]
        for v in f[1:]:
            rv = v
            while parents[rv] != rv:
                parents[rv] = parents[parents[rv]]
                rv = parents[rv]
            if rv != r0:
                parents[rv] = r0
    groups = {}
    for f in faces_list:
        r = f[0]
        while parents[r] != r:
            parents[r] = parents[parents[r]]
            r = parents[r]
        groups.setdefault(r, []).append(f)
    result = []
    single_group = len(groups) == 1
    for fs in groups.values():
        ids_set = {i for f in fs for i in f}
        if single_group and len(ids_set) == n_verts:
            vv = vertices
            ff = np.asarray(faces, dtype=int)
            ff_list = faces_list
        else:
            ids = sorted(ids_set)
            mapping = {i: j for j, i in enumerate(ids)}
            vv = vertices[ids]
            ff_list = [[mapping[i] for i in f] for f in fs]
            ff = np.array(ff_list, dtype=int)
        a = ff[:, (0, 1, 2)]
        b = ff[:, (1, 2, 0)]
        e0 = np.minimum(a, b).ravel()
        e1 = np.maximum(a, b).ravel()
        keys = e0.astype(np.int64) * len(vv) + e1
        keys.sort()
        closed = bool(len(keys) > 0 and len(keys) % 2 == 0
                      and np.all(keys[0::2] == keys[1::2])
                      and np.all(keys[1:-1:2] != keys[2::2]))
        result.append(dict(v=vv, f=ff, tree=None if strict else BVHTree.FromPolygons(vv.tolist(), ff_list, all_triangles=True),
                           lo=vv.min(0), hi=vv.max(0), closed=closed))
    return result


def tree(part):
    if part['tree'] is None:
        part['tree'] = BVHTree.FromPolygons(part['v'].tolist(), part['f'].tolist(), all_triangles=True)
    return part['tree']


def evaluated_parts(scene, roots=None, *, strict=False, depsgraph=None):
    """Yield visible evaluated meshes in world metres, including collection instances."""
    selected = None if roots is None else set(roots)
    if depsgraph is None:
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
    scale = scene.unit_settings.scale_length
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid scene unit scale')
    allowed = set()
    def visit(layer):
        if layer.exclude or layer.collection.hide_render:
            return
        allowed.update(o.name for o in layer.collection.objects)
        for c in layer.children: visit(c)
    visit(bpy.context.view_layer.layer_collection)
    for inst in depsgraph.object_instances:
        obj = inst.object; original = obj.original
        anchor = inst.parent.original if inst.is_instance and inst.parent else original
        if anchor.name not in allowed or any(o.hide_render for o in ancestry(anchor)) or original.hide_render:
            continue
        if obj.type not in {'MESH','CURVE','SURFACE','FONT','META'}:
            continue
        chain = list(ancestry(anchor))
        root = next((o for o in chain if o.get('instance_id')), chain[-1])
        oid = str(root.get('instance_id') or 'object:'+root.name)
        if selected is not None and selected.isdisjoint((root, oid, root.name, original, original.name)):
            continue
        mesh = obj.to_mesh()
        try:
            if not mesh or not mesh.vertices: continue
            mesh.calc_loop_triangles()
            n_tris = len(mesh.loop_triangles)
            if not n_tris: continue
            v_raw = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get('co', v_raw)
            v = v_raw.reshape(-1, 3).astype(np.float64, copy=False)
            m = np.asarray(inst.matrix_world)
            v = (v@m[:3,:3].T+m[:3,3])*scale
            f_raw = np.empty(n_tris * 3, dtype=np.uint32)
            mesh.loop_triangles.foreach_get('vertices', f_raw)
            f = f_raw.reshape(-1, 3)
            if not np.isfinite(v).all(): raise ValueError('Nonfinite geometry: '+obj.name)
            defects = {}
            if strict:
                import bmesh
                bm = bmesh.new()
                bm.from_mesh(mesh)
                defects = dict(edges=sum(not e.is_manifold for e in bm.edges),
                               vertices=sum(not v.is_manifold for v in bm.verts),
                               winding=sum(e.is_manifold and not e.is_contiguous for e in bm.edges))
                bm.free()
        finally:
            obj.to_mesh_clear()
        yield dict(root=root, id=oid, original=original, chain=chain, name=original.name,
                   v=v, f=f, tree=None, matrix=inst.matrix_world.copy(), defects=defects)


def discover(scene, config, issues, strict=False):
    scene.frame_set(config['frame'] if config['frame'] is not None else scene.frame_current)
    groups = {}; excluded = []; used = set()
    for mesh in evaluated_parts(scene, strict=strict):
        root, oid = mesh['root'], mesh['id']
        chain, original = mesh['chain'], mesh['original']
        semantic = bool(root.get('instance_id'))
        override_keys = [k for k in (oid,root.name) if k in config['objects']]
        if len(set(override_keys)) > 1:
            raise ValueError('Conflicting ID and name overrides for '+oid)
        override = config['objects'].get(override_keys[0],{}) if override_keys else {}
        used.update(override_keys)
        if override.get('exclude_reason'):
            excluded.append(dict(object=oid, reason=override['exclude_reason'])); continue
        if oid in groups and groups[oid]['root'] != root:
            raise ValueError('Duplicate instance_id: '+oid)
        if oid not in groups:
            words = re.split(r'[^a-z]+', str(root.get('semantic_class','')).lower())
            surface = str(original.get('surface_role',''))
            role = 'furniture'
            for candidate in ('floor','wall','ceiling','structure','cover','person','fixture','prop'):
                if candidate in words or surface.startswith(candidate): role = candidate; break
            inferred_role = False
            if not semantic and role == 'furniture':
                for candidate in ('floor','wall','ceiling'):
                    if candidate in re.split(r'[^a-z]+',root.name.lower()):
                        role = candidate; inferred_role = True; break
            if not semantic and role=='furniture' and (ARCHITECTURAL & set(re.split(r'[^a-z]+',root.name.lower())) or ('window' in root.name.lower() and any(w in root.name.lower() for w in ('frame','rail','glass','pane')))):
                role='structure'; inferred_role=True
            if set(words)&{'rug','carpet'}:role='cover'
            if set(words)&{'person','human','body','actor'} or 'person_id' in original or any(o.type=='ARMATURE' or 'person_id' in o for o in chain) or any(m.type=='ARMATURE' for m in original.modifiers): role='person'
            animated = any(o.animation_data or o.constraints for o in chain) or bool(original.data and getattr(original.data,'shape_keys',None))
            groups[oid] = dict(id=oid, name=root.name, root=root, grouping='semantic_root' if semantic else 'legacy_parent_hierarchy',
                role=override.get('role',role), role_inferred=inferred_role, parts=[], animated=bool(animated),
                fixed=override.get('fixed', bool(root.get('placement_fixed',False))),
                support_id=override.get('support',root.get('support_id')), override=override,
                asset_id=root.get('asset_id'), meshes=[])
        groups[oid]['animated'] |= any(o.animation_data or o.constraints for o in chain) or bool(getattr(original.data,'shape_keys',None))
        if 'person_id' in original: groups[oid]['role']='person'
        parts = geometry_parts(mesh['v'], mesh['f'], strict)
        for part in parts:
            part['name'] = original.name
            part['defects'] = mesh['defects']
        groups[oid]['parts'].extend(parts)
        groups[oid]['meshes'].append(original.name)
    if set(config['objects'])-used:
        raise ValueError('Object overrides match no visible root: '+', '.join(sorted(set(config['objects'])-used)))
    objects = []
    for oid,o in sorted(groups.items()):
        if not o['parts']: continue
        v = np.concatenate([p['v'] for p in o['parts']]); o.update(lo=v.min(0),hi=v.max(0), number=len(objects)+1)
        objects.append(o)
    legacy = [o['id'] for o in objects if o['grouping']!='semantic_root' and o['role'] not in STRUCTURE|{'person'}]
    if legacy:
        issue(issues,'unverified','legacy_grouping',legacy,'Used existing parent hierarchies; complete furniture identities are unverified.',
              'Review numbered inventory. Tag complete furniture roots with instance_id/semantic_class when grouping is wrong.')
    if not objects:
        issue(issues,'unverified','empty_scene',[],'No visible evaluated geometry was found.','Open the intended saved scene/view layer.')
    open_ids = [o['id'] for o in objects if any(not p['closed'] for p in o['parts'])]
    if open_ids:
        issue(issues,'unverified','open_geometry',open_ids,'Some components are not closed two-manifold surfaces; inside/outside tests are unavailable for them.',
              'Review surface-overlap warnings; use closed collision geometry for volume certification.')
    return objects, dict(structural_name_hints=[o['id'] for o in objects if o['role_inferred']],frame=scene.frame_current,unit_scale_m=scene.unit_settings.scale_length, excluded=excluded,
                         visible_meshes=sum(len(o['meshes']) for o in objects))


def inside(part, point, strict=False):
    """Two-ray parity on closed components, independent of face winding."""
    if not part['closed'] or np.any(point<=part['lo']) or np.any(point>=part['hi']): return False
    votes=[]
    for d in ((.8123,.3317,.4781), (-.293,.873,.397), (.27,-.346,1)):
        if len(votes) == 2 and (not strict or votes[0] == votes[1]):
            break
        direction = Vector(d).normalized()
        origin=Vector(point); faces=set()
        for _ in range(128):
            loc,normal,index,distance=tree(part).ray_cast(origin,direction)
            if loc is None: break
            # Float32 BVH roundoff can re-hit the same bevel triangle after
            # advancing the origin. A straight ray crosses each triangle at
            # most once; repeated hits must not flip containment parity.
            faces.add(index); origin=loc+direction*1e-6
        else: return False
        votes.append(len(faces)%2==1)
    return sum(votes) >= 2


def samples(part, budget=None):
    v=part['v']; centers=v[part['f']].mean(1)
    pts=np.concatenate((v,centers))
    if budget is not None and len(pts)>budget: pts=pts[np.linspace(0,len(pts)-1,budget,dtype=int)]
    return pts


def _interior_samples(src, dst, pairs, side, budget, strict):
    points = src['v']
    if pairs:
        triangles = points[src['f'][np.unique([p[side] for p in pairs])]]
        edges = (triangles + np.roll(triangles, 1, axis=1)) * .5
        centers = triangles.mean(1) if strict else points[src['f']].mean(1)
        points = np.vstack((points, centers, edges.reshape(-1, 3)))
    points = points[np.all((points > dst['lo']) & (points < dst['hi']), axis=1)]
    if len(points) > budget:
        points = points[np.linspace(0, len(points)-1, budget, dtype=int)]
    return points


def collision_checks(objects, config, issues, strict=False):
    count=0; overlapping=0; tol=config['penetration_m']
    broad = .00005 if strict else tol
    part_count = crossings = 0
    lo = np.asarray([obj['lo'] for obj in objects])
    hi = np.asarray([obj['hi'] for obj in objects])
    for ai,a in enumerate(objects):
        if a['role']=='person': continue
        overlap = np.minimum(hi[ai], hi[ai+1:]) - np.maximum(lo[ai], lo[ai+1:])
        if strict:
            overlap = np.minimum(hi[ai]-lo[ai+1:], hi[ai+1:]-lo[ai])
        for bi in ai + 1 + np.flatnonzero(overlap.min(axis=1) > broad):
            b = objects[bi]
            if b['role']=='person' or {a['role'],b['role']} <= STRUCTURE: continue
            count+=1; depth=0.; crossing=False; witness=None
            part_names = {}
            if strict:
                lows = np.array([p['lo'] for p in b['parts']])
                highs = np.array([p['hi'] for p in b['parts']])
            for pa in a['parts']:
                candidates = b['parts']
                if strict:
                    mask = np.minimum(pa['hi']-lows, highs-pa['lo']).min(1) > broad
                    candidates = [candidates[i] for i in np.flatnonzero(mask)]
                for pb in candidates:
                    if not strict and np.min(np.minimum(pa['hi'],pb['hi'])-np.maximum(pa['lo'],pb['lo'])) <= tol:
                        continue
                    part_count += 1
                    pairs = tree(pa).overlap(tree(pb))
                    crossings += bool(pairs)
                    crossing |= bool(pairs)
                    for side, (src, dst, src_id, dst_id) in enumerate(((pa, pb, a['id'], b['id']), (pb, pa, b['id'], a['id']))):
                        if strict or pairs:
                            if not dst['closed']:
                                continue
                            pts = _interior_samples(src, dst, pairs, side, config['max_samples'], strict)
                        else:
                            pts=samples(src,config['max_samples'])
                            pts=pts[np.all((pts>dst['lo'])&(pts<dst['hi']),axis=1)]
                        for p in pts:
                            nearest=tree(dst).find_nearest(Vector(p))
                            if nearest[0] is not None and nearest[3]>max(tol, depth) and inside(dst,p,strict):
                                if nearest[3] > depth:
                                    depth = float(nearest[3])
                                    witness = p.tolist()
                                    nearest_surface = [float(nearest[0][i]) for i in range(3)]
                                    src_root = src_id
                                    dst_root = dst_id
                                    if strict:
                                        part_names = dict(source_part=src['name'], target_part=dst['name'])
            if depth>tol:
                overlapping+=1
                escape_vector_m = [round(float(nearest_surface[i]) - float(witness[i]), 4) for i in range(3)]
                nearest_surface_m = [round(float(nearest_surface[i]), 4) for i in range(3)]
                cover=next((o for o in (a,b) if o['role']=='cover' and o['hi'][2]-o['lo'][2]<=.08),None)
                soft_contact=cover is not None and depth<=config['soft_contact_m']
                issue(issues,'warning' if soft_contact else 'error','soft_cover_contact' if soft_contact else 'penetration',[a['id'],b['id']],f'Interior geometry sample is {depth:.4f} m inside the other object.'+(' Thin floor-cover contact may represent compression; review it.' if soft_contact else ''),
                      'Inspect this pair in the report and source views; correct the offending complete root or geometry and rerun.',
                      sampled_interior_depth_m=depth,witness_m=witness,source_id=src_root,target_id=dst_root,
                      nearest_surface_m=nearest_surface_m,escape_vector_m=escape_vector_m, **part_names)
            elif crossing:
                issue(issues,'warning','surface_overlap',[a['id'],b['id']],'Triangle surfaces intersect; sampling did not establish penetration beyond tolerance.',
                      'Review whether this is intended contact, an open mesh, or a thin crossing; do not resolve from bounds alone.')
    if strict:
        return dict(candidate_pairs=count, candidate_parts=part_count, crossing_parts=crossings,
                    penetrating_pairs=overlapping, penetration_tolerance_m=tol, broad_phase_m=broad)
    return dict(candidate_pairs=count,penetrating_pairs=overlapping,method='component BVH surface overlap plus sampled two-ray containment',
                max_samples_per_component=config['max_samples'],penetration_tolerance_m=tol)


def _bottom_contact(o, candidates, band):
    """Confirm missed rim and overhang contacts on the evaluated bottom band."""
    low = o['lo'][2]
    points = None
    best = None
    for identity, tol, *_, part in candidates:
        if part['hi'][2] < low - tol or part['lo'][2] > low + band:
            continue
        if points is None:
            points = np.concatenate([samples(p) for p in o['parts'] if p['lo'][2] <= low + band])
            points = points[points[:, 2] <= low + band]
        nearby = ((points >= part['lo'] - tol) & (points <= part['hi'] + tol)).all(1)
        for point in points[nearby]:
            loc, normal, _, dist = tree(part).find_nearest(Vector(point), tol)
            if loc is not None and abs(normal.z) > .3 and loc.z <= point[2] + .00005:
                if best is None or dist < best['gap_m']:
                    best = dict(status='contact_observed', target=identity, declared=bool(o['support_id']),
                                gap_m=dist)
    return best


def _grounded(o, target, lookup, *, subjects=None, assume_unchecked=True):
    """Follow gravity and mount contacts to an anchor, rejecting floating loops."""
    seen = {o['id']}
    while target and target['id'] not in seen:
        seen.add(target['id'])
        if assume_unchecked and subjects is not None and target['id'] not in subjects and 'support' not in target:
            return True
        support = target.get('support', {})
        status = support.get('status')
        if status and status not in ('contact_observed', 'not_applicable'):
            return False
        if target['fixed'] or target['role'] in STRUCTURE | {'fixture'}:
            return True
        if status != 'contact_observed':
            return False
        if not support.get('target'):
            return support.get('mount') != 'attached'
        target = lookup.get(support['target'])
    return False


def _mount_contact(o, objects, config, strict, *, lookup=None, attachment_depth=0, lateral=True, subjects=None):
    wall_or_ceiling = lookup is None
    tolerance = config['hard_contact_m'] if strict else max(config['hard_contact_m'], .005)
    nearest = points = None
    for mount in objects:
        if mount is o or mount['role'] == 'person':
            continue
        if (mount['role'] in ('wall', 'ceiling')) != wall_or_ceiling:
            continue
        if np.any(o['hi'] < mount['lo'] - tolerance) or np.any(o['lo'] > mount['hi'] + tolerance):
            continue
        if not wall_or_ceiling:
            if mount.get('support', {}).get('attachment_depth', 0) != attachment_depth:
                continue
            if not _grounded(o, mount, lookup, subjects=subjects):
                continue
        for part in mount['parts']:
            lo, hi = part['lo'] - tolerance, part['hi'] + tolerance
            if np.any(o['hi'] < lo) or np.any(o['lo'] > hi):
                continue
            if not wall_or_ceiling and part['hi'][2] < o['lo'][2]:
                continue
            if points is None:
                points = np.concatenate([samples(p, config['max_samples']) for p in o['parts']])
                # A narrow suspension tip can fall between the sampled indices.
                top = max(o['parts'], key=lambda p: p['hi'][2])['v']
                points = np.vstack((points, top[top[:, 2].argmax()]))
            for point in points[((points >= lo) & (points <= hi)).all(1)]:
                _, normal, _, dist = tree(part).find_nearest(Vector(point))
                if dist is None or dist > tolerance:
                    continue
                # A drape can rest above the gravity band. Leave bottom-band contacts to gravity checks.
                if not wall_or_ceiling and abs(normal.z) >= .5:
                    if normal.z > 0:
                        if (mount['role'] == 'floor'
                                or point[2] <= o['lo'][2] + config['support_sample_band_m']
                                or not _grounded(o, mount, lookup, subjects=subjects, assume_unchecked=False)):
                            continue
                    elif point[2] < o['hi'][2] - tolerance:
                        continue
                elif not lateral:
                    continue
                if nearest is None or dist < nearest['gap_m']:
                    nearest = dict(status='contact_observed', target=mount['id'], declared=False,
                                   gap_m=dist, mount=mount['role'] if wall_or_ceiling else 'attached')
    if nearest:
        nearest['gap_m'] = round(nearest['gap_m'], 5)
    return nearest


def support_checks(objects, config, issues, subjects=None, *, strict=False):
    lookup={o['id']:o for o in objects}; names={o['name']:o for o in objects}
    penetrating = {i for row in issues if row['code'] == 'penetration' for i in row['objects']}
    down = Vector((0, 0, -1))
    band = config['support_sample_band_m']
    pending = []
    for o in objects:
        if subjects is not None and o['id'] not in subjects:
            continue
        o.pop('support', None)
        sid=o['support_id']; declared=bool(sid)
        if sid and sid not in lookup and sid not in names:
            issue(issues,'unverified','missing_support',[o['id']],f'Declared support {sid!r} is absent.', 'Correct support_id or include the support geometry.')
            o['support']=dict(status='missing',declared=sid); continue
        target=lookup.get(sid,names.get(sid)) if sid else None
        if o['role'] in STRUCTURE|{'person','fixture'} or o['fixed']:
            o['support']=dict(status='not_applicable',reason='structure/person/declared fixed'); continue
        if target is o:
            issue(issues,'unverified','invalid_support',[o['id']], 'Object declares itself as its support.', 'Correct the support relationship.')
            o['support']=dict(status='missing'); continue
        if target and target['role'] in ('wall','ceiling'):
            # Mounting forces cannot be recovered from a gravity drop.
            o['fixed']=True
            if mount := _mount_contact(o, [target], config, strict):
                o['support'] = dict(mount, declared=True)
                continue
            issue(issues,'unverified','attachment',[o['id'],target['id']], 'Declared wall/ceiling attachment is held fixed; mounting contact is not certified.',
                  'Review mounting distance and source view; collision checks still apply.')
            o['support']=dict(status='attachment_unverified',target=target['id']); continue
        points=np.concatenate([p['v'] for p in o['parts']]); low=o['lo'][2]
        bottom=points[points[:,2]<=low+band]
        budget = 1200 if strict else 96
        if strict:
            # Corners of stacked sheets can all overhang the layer below.
            centers = [p['v'][p['f']].mean(1) for p in o['parts'] if p['lo'][2] <= low + band]
            bottom = np.vstack([bottom, *centers])
            bottom = bottom[bottom[:, 2] <= low + config['hard_contact_m']]
        if len(bottom) > budget:
            bottom = bottom[np.linspace(0, len(bottom)-1, budget, dtype=int)]
        candidates=[target] if target else [v for v in objects if v is not o and v['role'] not in ('person','wall','ceiling') and v['lo'][2]<low+band]
        candidates = [v for v in candidates if np.all(o['hi'][:2] >= v['lo'][:2]-1e-5)
                      and np.all(o['lo'][:2] <= v['hi'][:2]+1e-5)]
        o_lo0, o_lo1 = float(o['lo'][0]), float(o['lo'][1])
        o_hi0, o_hi1 = float(o['hi'][0]), float(o['hi'][1])
        candidate_parts = []
        for other in candidates:
            tolerance = config['soft_contact_m'] if 'cover' in (o['role'], other['role']) else config['hard_contact_m']
            other_id = other['id']
            for part in other['parts']:
                xlo = float(part['lo'][0] - 1e-5)
                xhi = float(part['hi'][0] + 1e-5)
                ylo = float(part['lo'][1] - 1e-5)
                yhi = float(part['hi'][1] + 1e-5)
                if xhi < o_lo0 or xlo > o_hi0 or yhi < o_lo1 or ylo > o_hi1:
                    continue
                candidate_parts.append((other_id, tolerance, xlo, xhi, ylo, yhi, part))
        hits=[]
        near=[]
        # Cast from above each low surface sample. Penetration is handled separately.
        for p in bottom:
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            origin = Vector((px, py, pz + (.00005 if strict else band)))
            best=None
            contact=None
            for other_id, tolerance, xlo, xhi, ylo, yhi, part in candidate_parts:
                if px < xlo or px > xhi or py < ylo or py > yhi:
                    continue
                loc,normal,index,dist=tree(part).ray_cast(origin,down)
                if loc is not None and abs(normal.z)>.3:
                    gap=float(pz-loc.z)
                    if abs(gap) <= tolerance and (contact is None or abs(gap) < abs(contact[0])):
                        contact = (gap, other_id)
                    if gap >= -band and (best is None or gap < best[0]):
                        best = (gap, other_id)
            if contact is not None:
                near.append(contact)
            if best is not None:
                hits.append(best)
        if near:
            support=Counter(h[1] for h in near).most_common(1)[0][0]
            o['support']=dict(status='contact_observed',target=support,declared=declared,
                              sample_contact_fraction=len(near)/max(len(bottom),1),gap_m=min(gap for gap, identity in near if identity == support))
            additional = sorted({identity for _, identity in near} - {support})
            if additional:
                o['support']['other_contacts'] = additional
            continue
        hit = min(hits) if hits else None
        if hit:
            gap,support=hit
            if gap < 0:
                o['support']=dict(status='overlap',target=support,declared=declared,gap_m=gap)
                continue
        if not declared and (mount := _mount_contact(o, objects, config, strict)):
            o['support'] = mount
            continue
        if contact := _bottom_contact(o, candidate_parts, band):
            o['support'] = contact
            continue
        pending.append((o, target, hit))

    # A hook may appear to rest on the dangling item below. Recheck floating
    # chains, including declared gravity contacts, before certifying any link.
    for o in objects:
        if subjects is not None and o['id'] not in subjects:
            continue
        support = o.get('support', {})
        if support.get('status') == 'contact_observed' and not support.get('mount'):
            target = lookup[support['target']]
            if not _grounded(o, target, lookup, subjects=subjects):
                pending.append((o, target if support['declared'] else None, None))

    # Separate passes make the one extra hop independent of root order.
    for depth in (1, 2):
        unresolved = []
        for o, target, hit in pending:
            if o.get('support') and _grounded(o, lookup[o['support']['target']], lookup, subjects=subjects):
                continue
            targets = [target] if target else objects
            mount = _mount_contact(o, targets, config, strict, lookup=lookup, attachment_depth=depth - 1,
                                   lateral=not hit or hit[0] > .10, subjects=subjects)
            if mount:
                o['support'] = dict(mount, declared=bool(target), attachment_depth=depth)
            else:
                unresolved.append((o, target, hit))
        pending = unresolved
    for o, target, hit in pending:
        if o.get('support') and _grounded(o, lookup[o['support']['target']], lookup, subjects=subjects):
            continue
        declared = bool(target)
        if hit:
            gap,support=hit
            hint = {} if o['id'] in penetrating else dict(suggested_delta_z_m=round(-float(gap), 4))
            o['support']=dict(status='gap',target=support,declared=declared,gap_m=gap, **hint)
            issue(issues,'error' if declared else 'warning','support_gap',[o['id'],support],f'Nearest sampled support is {gap:.4f} m below the object.',
                  'Check the intended support in source views; adjust the complete root or declare its actual mounting relationship.', **hint)
        else:
            o['support']=dict(status='unknown',declared=declared)
            issue(issues,'unverified','support_unknown',[o['id']], 'No support surface was found below sampled bottom geometry.',
                  'Check missing room geometry, shelf containment or wall mounting; supply support_id when known.')
    return dict(method='downward rays and sampled surface proximity',sample_band_m=config['support_sample_band_m'],
                hard_contact_m=config['hard_contact_m'], soft_contact_m=config['soft_contact_m'])


def inventory_support(scene, previous, changed, placement=None):
    """Refresh support for changed roots and objects whose possible support changed."""
    config = normalize({'physics': 'off'})
    discovery_issues = []
    objects, coverage = discover(scene, config, discovery_issues)
    issues = []
    if placement is not None:
        started = time.monotonic()
        collisions = collision_checks(objects, config, issues)
        placement.update(collisions=collisions, issues=issues, discovery=coverage,
                         discovery_issues=discovery_issues,
                         excluded_people=[o['id'] for o in objects if o['role'] == 'person'],
                         collision_seconds=time.monotonic() - started)
    changed = set(changed)
    subjects = None
    if previous is not None:
        changed.update(previous.keys() ^ {o['id'] for o in objects})
        moved = [o for o in objects if o['id'] in changed]
        tol = max(config['hard_contact_m'], .005)
        mounts = [(v['lo'] - tol, v['hi'] + tol) for v in moved if v['role'] != 'person']
        subjects = set(changed)
        for o in objects:
            prior = previous.get(o['id'], {})
            if (not prior or prior.get('target') in changed or changed.intersection(prior.get('other_contacts', ()))
                    or o['support_id'] in changed
                    or any(np.all(o['hi'] >= lo) and np.all(o['lo'] <= hi) for lo, hi in mounts)
                    or any(v['lo'][2] <= o['lo'][2] + config['support_sample_band_m']
                           and np.all(v['lo'][:2] <= o['hi'][:2] + 1e-5)
                           and np.all(v['hi'][:2] >= o['lo'][:2] - 1e-5) for v in moved)):
                subjects.add(o['id'])
        # A stationary attachment can lose grounding through any ancestor, including gravity contacts.
        dependents = {}
        for identity, prior in previous.items():
            if prior.get('target'):
                dependents.setdefault(prior['target'], set()).add(identity)
        pending = list(subjects)
        while pending:
            for identity in dependents.get(pending.pop(), ()):
                if identity not in subjects:
                    subjects.add(identity)
                    pending.append(identity)
        for o in objects:
            if o['id'] not in subjects:
                o['support'] = previous[o['id']]
    if placement is not None:
        placement['refreshed_support'] = sorted(subjects) if subjects is not None else [o['id'] for o in objects]
    support_checks(objects, config, issues.copy(), subjects)
    return {o['id']: o['support'] for o in objects}


def public_object(o):
    parts=[]
    for p in o['parts']:
        v=p['v']
        # Preserve extremal points for diagrams without embedding full meshes.
        ids=set()
        for direction in ((x,y,z) for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1) if (x,y,z)!=(0,0,0)):
            ids.add(int(np.argmax(v@np.array(direction))))
        parts.append(v[sorted(ids)].tolist())
    return {k:o[k] for k in ('id','name','number','grouping','role','role_inferred','animated','fixed','asset_id','meshes','support') } | dict(min=o['lo'].tolist(),max=o['hi'].tolist(),projection_parts=parts)


def check(config=None):
    config=normalize(config); start=time.monotonic(); source_scene=bpy.context.scene
    issues=[]; objects,coverage=discover(source_scene,config,issues)
    print(f'PLACEMENT_DISCOVERY objects={len(objects)} seconds={time.monotonic()-start:.2f}',flush=True)
    coverage['collisions']=collision_checks(objects,config,issues)
    print(f'PLACEMENT_COLLISIONS seconds={time.monotonic()-start:.2f}',flush=True)
    coverage['support']=support_checks(objects,config,issues)
    print(f'PLACEMENT_SUPPORT seconds={time.monotonic()-start:.2f}',flush=True)
    from aha3d.blender.orientation import scene_facing_report
    facing=scene_facing_report(source_scene)
    for row in facing['issues']:
        issue(issues,'error' if row['status']=='fail' else 'unverified','facing',[str(row.get('instance_id') or row.get('object','unknown'))],
              str(row.get('reason') or row), 'Use the existing facing contract and source-view evidence; rerun after correcting the complete root.')
    coverage['facing']=facing
    animated=[o['id'] for o in objects if o['animated'] or o['role']=='person']
    if animated:
        issue(issues,'unverified','animated_scope',animated,'Placement check covers one evaluated frame; animated bodies are excluded from static-room collision checks.',
              'Use the existing full-clip body checks and requested articulation sweep review.')
    from aha3d.placement.physics import simulate
    try:
        coverage['physics']=simulate(objects,config,issues,issue)
    except Exception as exc:
        coverage['physics']=dict(status='failed',error=str(exc))
        issue(issues,'unverified','physics_failed',[],str(exc), 'Inspect the Blender log and geometry proxies; stability was not verified.')
    coverage['source_views']='Existing Pi3X layout review remains required; not regenerated by this room-only check'
    coverage['articulation']='No automatic door/drawer sweep or navigation certification'
    issues.sort(key=lambda i: ({'error':0,'warning':1,'unverified':2}[i['severity']], 0 if any(not o.startswith('object:') for o in i['objects']) else 1, i['code']))
    return dict(schema_version=1,tool='indoor.check-placement',config=config,objects=[public_object(o) for o in objects],issues=issues,
                coverage=coverage,seconds=time.monotonic()-start,blender_version=bpy.app.version_string,
                limits=['A clean diagnostic does not accept source fidelity, metric calibration, or final delivery.',
                        'Sampled containment can miss thin crossings; unresolved triangle intersections remain warnings.',
                        'Internal intersections within one semantic root and structural wall/floor seams are not assessed.',
                        'Support rays establish sampled contact, not a full contact patch or load-bearing capacity.',
                        'Short rigid-body simulation uses inferred uniform density and friction; movement diagnoses a candidate issue, not its cause.',
                        'No continuous collision, human contact repair, automatic placement edits, or source-scene save.'])


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,required=True); parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:]); args.out.mkdir(parents=True,exist_ok=False)
    source=Path(bpy.data.filepath)
    if not source.is_file(): raise ValueError('Open a saved .blend source')
    report=check(json.loads(args.config.read_text())); report['source']=str(source)
    write_report(args.out,report)
    print('PLACEMENT_CHECK '+json.dumps(report['summary']))


if __name__=='__main__': main()
