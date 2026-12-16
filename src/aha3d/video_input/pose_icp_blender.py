"""CPU Blender mesh export, review silhouettes and guarded application for pose ICP."""
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.blender.placement_check import collision_checks, discover
from aha3d.io import file_record, read, write
from aha3d.placement.config import normalize
from aha3d.video_input import camera, review_runner, pose_icp


def scene_geometry(scene):
    config = normalize(dict(physics='off', max_samples=192))
    if not np.isclose(scene.unit_settings.scale_length, 1.):
        return {}, config
    frame, subframe = scene.frame_current, scene.frame_subframe
    try:
        objects, _ = discover(scene, config, [])
    finally:
        scene.frame_set(frame, subframe=subframe)
        bpy.context.view_layer.update()
    return {o['id']: o for o in objects}, config


def mesh_triangles(obj):
    return np.concatenate([part['v'][part['f']] for part in obj['parts']])


def support_height(obj, objects):
    floors = [part['tree'] for o in objects.values() if o['role']=='floor' for part in o['parts']]
    low = np.concatenate([part['v'][part['v'][:,2] <= obj['lo'][2]+.015] for part in obj['parts']])
    hits = []
    for point in low[::max(1, len(low)//64)]:
        origin = Vector(point + [0,0,.055])
        locations = []
        for tree in floors:
            hit, normal, _, _ = tree.ray_cast(origin, Vector((0,0,-1)), .11)
            if hit is not None and normal.z > .995:
                locations.append(float(hit.z))
        if not locations:
            return None
        hits.append(max(locations))
    if np.ptp(hits) > .003 or abs(np.median(hits)-obj['lo'][2]) > .035:
        return None
    return float(np.median(hits))


def supported_by(obj, other):
    """Conservatively preserve separate objects resting near this top surface."""
    if other['support_id'] == obj['id']:
        return True
    if other['role'] not in ('furniture','prop','fixture') or abs(other['lo'][2] - obj['hi'][2]) > .035:
        return False
    overlap = np.minimum(obj['hi'][:2], other['hi'][:2])-np.maximum(obj['lo'][:2], other['lo'][:2])
    return bool(np.all(overlap > .015))


def exclusion_reason(obj, objects):
    if obj is None:
        return 'missing_semantic_root_or_nonmetric_scene'
    if obj['role'] != 'furniture':
        return 'not_furniture'
    if obj['animated'] or obj['fixed']:
        return 'animated_or_fixed'
    parent = obj['root'].parent
    while parent is not None:
        if parent.get('instance_id'):
            return 'nested_semantic_root'
        parent = parent.parent
    if any(supported_by(obj, other) for other in objects.values() if other['id'] != obj['id']):
        return 'supports_separate_object'
    return None


def eligible(obj, objects):
    return exclusion_reason(obj, objects) is None


def nonstatic_geometry(obj, *, protect_camera=False):
    if obj['animated']: return 'animated_geometry'
    root=obj['root'];members=[root,*root.children_recursive]
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        source=instance.parent.original if instance.is_instance and instance.parent else instance.object.original
        if review_runner.owner(source)==root: members.append(instance.object.original)
    static_modifiers = {'BEVEL','WEIGHTED_NORMAL','SOLIDIFY','SUBSURF','TRIANGULATE','WELD','DECIMATE'}
    for member in members:
        if ((protect_camera and member.type == 'CAMERA') or member.animation_data or member.constraints or member.particle_systems
                or getattr(member.data,'animation_data',None) or getattr(member.data,'shape_keys',None)
                or any(m.type not in static_modifiers for m in member.modifiers)):
            return 'camera_or_nonstatic_descendant'
    return None


def plane_exclusion(obj, objects):
    """Generic static semantic geometry; no furniture/floor admission assumption."""
    if obj is None: return 'missing_semantic_root_or_nonmetric_scene'
    if obj['fixed']: return 'fixed_root'
    reason=nonstatic_geometry(obj,protect_camera=True)
    if reason: return reason
    root = obj['root']
    if any(o.get('instance_id') for o in list(root.children_recursive)):
        return 'contains_separate_semantic_root'
    parent = root.parent
    while parent is not None:
        if parent.get('instance_id'): return 'nested_semantic_root'
        parent = parent.parent
    if any(supported_by(obj, other) for other in objects.values() if other['id'] != obj['id']):
        return 'supports_separate_object'
    return None


def nearest(parts, point):
    hits = [part['tree'].find_nearest(Vector(point)) for part in parts]
    hits = [hit for hit in hits if hit[0] is not None]
    if not hits: raise ValueError('Selected contact/support has no evaluated surface')
    return min(hits,key=lambda hit:hit[3])


def named_contact_parts(scene, target, name):
    """Resolve the named evaluated descendant, including collection instances."""
    parts=[]
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        obj=instance.object
        source=instance.parent.original if instance.is_instance and instance.parent else obj.original
        if obj.original.name != name or review_runner.owner(source) != target['root']:
            continue
        if obj.type not in review_runner.GEOMETRY: continue
        mesh=obj.to_mesh()
        if mesh is None: continue
        try:
            mesh.calc_loop_triangles()
            v=np.asarray([tuple(instance.matrix_world@p.co) for p in mesh.vertices],float)
            f=np.asarray([tuple(t.vertices) for t in mesh.loop_triangles],int)
            if len(v) and len(f):
                parts.append(dict(tree=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)))
        finally: obj.to_mesh_clear()
    if not parts: raise ValueError('contact.object_name must name an evaluated geometric descendant of the target')
    return parts


def verified_plane_context(scene, obj, objects, declaration):
    spec=pose_icp.constraint_spec(declaration)
    support=objects.get(spec['support']['root_id'])
    if support is None or support['id']==obj['id'] or nonstatic_geometry(support):
        raise ValueError('support.root_id must identify separate static evaluated scene geometry')
    context=pose_icp.plane_context(spec,np.asarray(obj['root'].matrix_world),mesh_triangles(obj))
    anchor=np.asarray(context['contact_anchor_world']);normal=np.asarray(context['contact_normal_world'])
    _,actual_normal,_,distance=nearest(named_contact_parts(scene,obj,spec['contact']['object_name']),anchor)
    if distance>.003 or np.dot(actual_normal,normal)<np.cos(np.deg2rad(5)):
        raise ValueError('Selected root-local contact point/normal does not match the named evaluated contact face (3mm/5deg tolerance)')
    _,assembly_normal,_,distance=nearest(obj['parts'],anchor)
    if distance>.003 or np.dot(assembly_normal,normal)<np.cos(np.deg2rad(5)):
        raise ValueError('Contact face is not on the admitted complete target geometry')
    vertices=mesh_triangles(obj).reshape(-1,3);signed=(vertices-anchor)@normal
    if signed.max()>.003:
        raise ValueError('Selected contact plane is not an outer supporting face of the complete target assembly')
    origin=np.asarray(spec['plane']['origin']);n=np.asarray(spec['plane']['normal'])
    _,support_normal,_,distance=nearest(support['parts'],origin)
    if distance>.003 or np.dot(support_normal,n)<np.cos(np.deg2rad(5)):
        raise ValueError('Selected world plane origin/normal does not match the named support surface (3mm/5deg tolerance)')
    contact=vertices[np.abs(signed)<.003]
    contact=np.unique(np.vstack([anchor,contact]),axis=0)
    context.update(contact_points_world=contact.tolist(),support_geometry_verified=True,
                   geometry_tolerance=.003,normal_tolerance_deg=5.,
                   interpretation='Agent-selected evaluated outer contact face/support plane; not source-fidelity acceptance')
    return context


def plane_contact_ok(obj, moved, transform, context, support):
    spec=context['spec'];n=np.asarray(spec['plane']['normal']);origin=np.asarray(spec['plane']['origin'])
    matrix=np.asarray(transform);anchor=matrix[:3,:3]@context['contact_anchor_world']+matrix[:3,3]
    normal=matrix[:3,:3]@context['contact_normal_world']
    if abs((anchor-origin)@n-context['normal_offset_expected'])>1e-6: return False
    expected=-1. if spec['mode']=='align_contact' else float(np.asarray(context['contact_normal_world'])@n)
    if abs(normal@n-expected)>1e-6: return False
    points=np.asarray(context['contact_points_world'])@matrix[:3,:3].T+matrix[:3,3]
    for point in points:
        projected=point-((point-origin)@n)*n
        _,actual_normal,_,distance=nearest(support['parts'],projected)
        if distance>.003 or np.dot(actual_normal,n)<np.cos(np.deg2rad(5)): return False
    if spec['mode']=='align_contact' and np.min((mesh_triangles(moved).reshape(-1,3)-origin)@n)<-.003:
        return False
    return True


def plane_binding_matches(scene, obj, move, objects, fit):
    """Only exact target/support and declared transform integrity gate application."""
    if plane_exclusion(obj,objects): return False
    context=fit['constraint']
    if not pose_icp.plane_transform_valid(move,context): return False
    actual=verified_plane_context(scene,obj,objects,context['spec'])
    if actual['spec']!=context['spec']: return False
    for key in ('baseline_transform','contact_anchor_world','contact_normal_world','baseline_pivot_world','contact_points_world'):
        if np.asarray(actual[key]).shape!=np.asarray(context[key]).shape or not np.allclose(actual[key],context[key],atol=1e-6,rtol=0):
            return False
    support=objects[context['spec']['support']['root_id']]
    if not plane_support_matches(support,fit): return False
    return True


def safe_plane_move(scene, obj, move, objects, config, fit):
    """Advisory placement score; a reviewed plane proposal may still be tried."""
    if not plane_binding_matches(scene,obj,move,objects,fit):return False
    context=fit['constraint']
    support=objects[context['spec']['support']['root_id']]
    moved=transformed(obj,move)
    if not plane_contact_ok(obj,moved,move,context,support): return False
    for other in objects.values():
        if other['id']==obj['id']: continue
        before,after=[],[]
        collision_checks([moved,other],config,after)
        if not after: continue
        collision_checks([obj,other],config,before)
        previous={i['code']:i.get('sampled_interior_depth_m',0.) for i in before}
        if any(i['code'] not in previous or i.get('sampled_interior_depth_m',0.)>previous[i['code']]+.005 for i in after):
            return False
    return True


def plane_support_matches(support, fit):
    if support is None or nonstatic_geometry(support): return False
    with np.load(fit['mesh'],allow_pickle=False) as saved:
        return bool(mesh_triangles(support).shape==saved['support_triangles'].shape
            and np.allclose(mesh_triangles(support),saved['support_triangles'],atol=1e-5,rtol=0)
            and np.allclose(support['root'].matrix_world,saved['support_root'],atol=1e-5,rtol=0))


def transformed(obj, T):
    parts = []
    for part in obj['parts']:
        v = part['v'] @ T[:3,:3].T + T[:3,3]
        tree = BVHTree.FromPolygons(v.tolist(), part['f'].tolist(), all_triangles=True)
        parts.append(dict(part, v=v, tree=tree, lo=v.min(0), hi=v.max(0)))
    return dict(obj, parts=parts, lo=np.min([p['lo'] for p in parts], axis=0),
                hi=np.max([p['hi'] for p in parts], axis=0))


def safe_move(obj, move, objects, config):
    if not eligible(obj, objects):
        return False
    moved = transformed(obj, move)
    base_floor = support_height(obj, objects)
    floor = support_height(moved, objects)
    if base_floor is None or floor is None or abs(floor-base_floor) > .003 or abs(moved['lo'][2]-floor) > .003:
        return False
    for other in objects.values():
        if other['id'] == obj['id']:
            continue
        if np.any(np.minimum(moved['hi'],other['hi'])-np.maximum(moved['lo'],other['lo']) <= config['penetration_m']):
            continue
        before, after = [], []
        collision_checks([moved, other], config, after)
        if not after:
            continue
        collision_checks([obj, other], config, before)
        previous = {i['code']:i.get('sampled_interior_depth_m',0.) for i in before}
        if any(i['code'] not in previous or i.get('sampled_interior_depth_m',0.) > previous[i['code']]+.005
               for i in after):
            return False
    return True


def selection_state(obj, fit):
    if not (pose_icp.plane_transform_valid(fit['transform'],fit['constraint']) if fit.get('constraint') else pose_icp.rigid_floor_transform(fit['transform'])):
        return 'invalid_transform'
    try:
        if fit.get('mesh_file') and file_record(fit['mesh']) != fit['mesh_file']:
            return 'stale'
        with np.load(fit['mesh'], allow_pickle=False) as saved:
            if obj:
                return pose_icp.application_state(mesh_triangles(obj), np.asarray(obj['root'].matrix_world),
                                                   saved['triangles'], saved['root'], fit['transform'],constraint=fit.get('constraint'))
    except (OSError, ValueError, KeyError):
        pass
    return 'stale'


def apply_selected(scene, selections, *, strict_geometry=False):
    if not selections:
        return []
    if len({fit['id'] for fit in selections}) != len(selections):
        raise ValueError('ICP selections contain duplicate object IDs')
    objects, config = scene_geometry(scene)
    selected_ids={fit['id'] for fit in selections}
    if any(fit.get('constraint',{}).get('spec',{}).get('support',{}).get('root_id') in selected_ids for fit in selections):
        raise ValueError('A selected support root cannot move in the same application; use separately reviewed stages')
    states = [selection_state(objects.get(fit['id']), fit) for fit in selections]
    if strict_geometry:
        stale = [fit['id'] for fit, state in zip(selections, states) if state not in ('ready', 'already_applied')]
        if stale:
            raise ValueError('ICP selected target mesh or transform changed; prepare fresh proposals: ' + ', '.join(stale))
    result = []
    for fit, state in zip(selections, states):
        identity = fit['id']
        obj = objects.get(identity)
        if state == 'invalid_transform':
            result.append(dict(id=identity, status='skipped: transform is not rigid translation/yaw'))
            continue
        transform = np.asarray(fit['transform'], dtype=float)
        if state == 'already_applied':
            if fit.get('constraint'):
                support=objects.get(fit['constraint']['spec']['support']['root_id'])
                status = ('already_applied' if not plane_exclusion(obj,objects)
                          and plane_support_matches(support,fit)
                          else 'skipped: support geometry changed after application')
            else:
                status = 'already_applied'
        elif state != 'ready':
            status = 'skipped: authored geometry or pose changed'
        elif not (plane_binding_matches(scene,obj,transform,objects,fit) if fit.get('constraint') else safe_move(obj,transform,objects,config)):
            status = 'skipped: target/support binding or transform changed'
        else:
            placement_error=None
            try:
                placement_ok=(safe_plane_move(scene,obj,transform,objects,config,fit) if fit.get('constraint') else True)
            except Exception as error:
                placement_ok=None;placement_error=str(error)
            obj['root'].matrix_world = Matrix(transform.tolist()) @ obj['root'].matrix_world
            bpy.context.view_layer.update()
            objects[identity] = transformed(obj, transform)
            status = 'applied'
        result.append(dict(id=identity,status=status,**({'placement_ok':placement_ok,'placement_error':placement_error,
            'placement_interpretation':'Advisory support/clearance; review source and post-edit diagnostics'} if status=='applied' else {})))
    return result


def export(scene, out):
    objects, _ = scene_geometry(scene)
    ids = []
    rows = []
    spec = read(out/'input.json')
    for identity in spec['ids']:
        obj = objects.get(identity)
        constraints=spec.get('constraints')
        if constraints is not None:
            reason=plane_exclusion(obj,objects)
            if reason:
                rows.append(dict(id=identity,status='excluded',reason=reason)); continue
            try:
                context=verified_plane_context(scene,obj,objects,constraints[identity])
            except ValueError as error:
                rows.append(dict(id=identity,status='excluded',reason='invalid_contact_constraint: '+str(error))); continue
            support=objects[context['spec']['support']['root_id']]
            np.savez_compressed(out/(identity+'.npz'),triangles=mesh_triangles(obj),root=np.asarray(obj['root'].matrix_world),
                support_triangles=mesh_triangles(support),support_root=np.asarray(support['root'].matrix_world))
            ids.append(identity);rows.append(dict(id=identity,status='exported',constraint=context));continue
        reason = exclusion_reason(obj, objects)
        if reason:
            rows.append(dict(id=identity, status='excluded', reason=reason))
            continue
        floor = support_height(obj, objects)
        if floor is not None:
            np.savez_compressed(out/(identity+'.npz'), triangles=mesh_triangles(obj),
                                root=np.asarray(obj['root'].matrix_world), floor=floor)
            ids.append(identity)
            rows.append(dict(id=identity, status='exported', floor=floor))
        else:
            rows.append(dict(id=identity, status='excluded', reason='no_flat_floor_support'))
    write(out/'meshes.json', ids)
    write(out/'export.json', rows)


def export_dimensions(scene, out):
    """Export one static furniture mesh without moving its support or supported roots."""
    objects, _ = scene_geometry(scene)
    identity = read(out/'input.json')['id']
    obj = objects.get(identity)
    reason = exclusion_reason(obj, objects)
    if reason and reason != 'supports_separate_object':
        write(out/'export.json', dict(reason=reason))
        return
    np.savez_compressed(out/'mesh.npz', triangles=mesh_triangles(obj),
                        root=np.asarray(obj['root'].matrix_world))
    write(out/'export.json', dict(reason=None))


def contact_surfaces(scene, out):
    """Paged numeric candidates only; the agent selects contact/support, never us."""
    spec=read(out/'input.json');objects,_=scene_geometry(scene);results=[]
    dg=bpy.context.evaluated_depsgraph_get()
    for identity in spec['object_ids']:
        obj=objects.get(identity)
        if obj is None or nonstatic_geometry(obj):
            results.append(dict(id=identity,status='unavailable',reason='missing_or_nonstatic_evaluated_geometry',surfaces=[]));continue
        root = np.asarray(obj['root'].matrix_world)
        try:
            inverse = np.linalg.inv(root)
        except np.linalg.LinAlgError:
            results.append(dict(id=identity, status='unavailable', reason='singular_root_transform', surfaces=[]))
            continue
        groups = {}
        assembly=mesh_triangles(obj).reshape(-1,3)
        for instance in dg.object_instances:
            evaluated=instance.object
            source=instance.parent.original if instance.is_instance and instance.parent else evaluated.original
            if review_runner.owner(source)!=obj['root'] or evaluated.type not in review_runner.GEOMETRY:continue
            if source.hide_render or evaluated.original.hide_render or evaluated.original.name not in obj['meshes']:continue
            mesh=evaluated.to_mesh()
            if mesh is None:continue
            try:
                mesh.calc_loop_triangles()
                vertices=np.asarray([tuple(instance.matrix_world@v.co) for v in mesh.vertices])
                for triangle in mesh.loop_triangles:
                    points=vertices[list(triangle.vertices)];normal=np.cross(points[1]-points[0],points[2]-points[0]);area=float(np.linalg.norm(normal)/2)
                    if area<1e-12:continue
                    normal/=2*area;point=points.mean(0);distance=float(normal@point)
                    key=(evaluated.original.name,*np.round(normal,5),round(distance,5))
                    row=groups.setdefault(key,dict(object_name=evaluated.original.name,area=0.,largest=0.))
                    row['area']+=area
                    if area>row['largest']:row.update(largest=area,point=point,normal=normal)
            finally:evaluated.to_mesh_clear()
        surfaces=[]
        for number,row in enumerate(sorted(groups.values(),key=lambda r:(-r['area'],r['object_name']))):
            point,normal=row['point'],row['normal'];local=inverse[:3,:3]@point+inverse[:3,3]
            local_normal=root[:3,:3].T@normal;local_normal/=np.linalg.norm(local_normal)
            surfaces.append(dict(surface_id=identity+':surface_'+str(number),object_name=row['object_name'],
                point_world=point.tolist(),normal_world=normal.tolist(),point_local=local.tolist(),normal_local=local_normal.tolist(),
                area_scene_units_squared=row['area'],outer_supporting_plane=bool(np.max((assembly-point)@normal)<=.003)))
        if not surfaces:
            results.append(dict(id=identity, status='unavailable', reason='no_usable_faces', surfaces=[]))
            continue
        total_surfaces = len(surfaces)
        component_names = (spec.get('components') or {}).get(identity)
        if component_names:
            missing = set(component_names)-{f['object_name'] for f in surfaces}
            if missing:
                results.append(dict(id=identity, status='unavailable', surfaces=[],
                                    reason='No evaluated faces for components: ' + ', '.join(sorted(missing))))
                continue
            surfaces = [f for f in surfaces if f['object_name'] in component_names]
        selection = spec.get('selection', 'all')
        if selection == 'support_candidates':
            surfaces = pose_icp.support_surface_order(surfaces, assembly, spec['working_up'])
        offset,limit=spec['offset'],spec['limit']
        results.append(dict(id=identity,status='available',root_matrix_world=root.tolist(),bounds_world=[obj['lo'].tolist(),obj['hi'].tolist()],
            movable_admission=plane_exclusion(obj,objects),selection=selection,total_surfaces=len(surfaces),unfiltered_total_surfaces=total_surfaces,components=component_names,offset=offset,
            next_offset=offset+limit if offset+limit<len(surfaces) else None,surfaces=surfaces[offset:offset+limit]))
    write(out/'contacts.json',dict(policy=pose_icp.PLANE_POLICY,roots=results,
        selection=spec.get('selection', 'all'), working_up=spec.get('working_up'),
        interpretation='Evaluated geometric face candidates. Stable surface IDs come from area order; support_candidates prioritizes low downward outer faces and upward support planes in the accepted working basis. Ranking is not a contact/support selection or source-fidelity acceptance; all faces remain queryable with offset/limit.'))


def camera_record(scene):
    """Capture keyed camera calibration while restoring its current saved state."""
    if scene.camera is None:
        raise ValueError('Saved ICP application requires the existing scene camera')
    cam, render = scene.camera, scene.render
    original = scene.frame_current, scene.frame_subframe
    calibration = cam.data.lens, cam.data.shift_x, cam.data.shift_y, render.pixel_aspect_x, render.pixel_aspect_y
    frames = {scene.frame_start, scene.frame_end, scene.frame_current}
    for owner in (cam, cam.data):
        if owner.animation_data and owner.animation_data.action:
            frames.update(int(round(point.co[0])) for curve in camera.fcurves(owner) for point in curve.keyframe_points)
    keys = []
    try:
        for frame in sorted(frames):
            K, c2w = camera.evaluated(scene, frame)
            keys.append(dict(timeline_frame=frame, K=K.tolist(), c2w=c2w.tolist()))
    finally:
        scene.frame_set(original[0], subframe=original[1])
        cam.data.lens, cam.data.shift_x, cam.data.shift_y, render.pixel_aspect_x, render.pixel_aspect_y = calibration
        bpy.context.view_layer.update()
    return dict(name=cam.name, size_wh=[render.resolution_x, render.resolution_y],
                resolution_percentage=render.resolution_percentage,
                fps=render.fps, fps_base=render.fps_base,
                frame_start=scene.frame_start, frame_end=scene.frame_end, frame_current=original[0],
                frame_subframe=original[1], keys=keys)


def apply_saved(scene, out):
    before_camera = camera_record(scene)
    selections = read(out/'input.json')['selections']
    # Validate every target before mutating any root. Exact support geometry stays
    # bound; collision scores see earlier applied moves but do not veto plane fits.
    results = apply_selected(scene, selections, strict_geometry=True)
    write(out/'results.json', results)
    after_camera = camera_record(scene)
    if before_camera != after_camera:
        raise ValueError('ICP changed the saved scene camera/timing')
    write(out/'camera.json', after_camera)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'room.blend'))


def preview(scene, out):
    objects, config = scene_geometry(scene)
    size = read(out/'input.json')['size']
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    ids = {o['instance_id']:i for i,o in enumerate(scene.objects) if o.get('instance_id')}
    before = {}
    proposals = read(out/'candidates.json')
    for fit in proposals:
        identity = fit['id']
        obj = objects[identity]
        transform = np.asarray(fit['transform'])
        try:
            fit['placement_ok'] = (safe_plane_move(scene,obj,transform,objects,config,fit) if fit.get('constraint')
                                   else safe_move(obj, transform, objects, config))
        except Exception as error:
            fit.update(placement_ok=None,placement_error=str(error))
        for v in fit['views']:
            slot = v['slot']
            if slot not in before:
                k, pose = camera.evaluated(scene, v['timeline'])
                if not (np.allclose(k, v['K'], atol=.03) and np.allclose(pose, v['c2w'], atol=2e-4)):
                    raise ValueError('Pose review camera differs from source at slot %s' % slot)
                before[slot] = review_runner.first_surfaces(scene, size, k, pose, ids)['owner']
        output = {}
        root = obj['root']
        matrix = root.matrix_world.copy()
        try:
            root.matrix_world = Matrix(transform.tolist()) @ matrix
            bpy.context.view_layer.update()
            for v in fit['views']:
                slot = v['slot']
                k, pose = camera.evaluated(scene, v['timeline'])
                surface = review_runner.first_surfaces(scene, size, k, pose, ids)
                output['before_'+str(slot)] = before[slot] == ids[identity]
                output['after_'+str(slot)] = surface['owner'] == ids[identity]
        finally:
            root.matrix_world = matrix
            bpy.context.view_layer.update()
        np.savez_compressed(out/('preview_'+identity+'.npz'), **output)
    write(out/'candidates.json', proposals)


if __name__ == '__main__':
    command, directory = sys.argv[sys.argv.index('--')+1:]
    {'export':export, 'dimensions':export_dimensions, 'contacts':contact_surfaces, 'preview':preview,
     'apply':apply_saved}[command](bpy.context.scene, Path(directory))
