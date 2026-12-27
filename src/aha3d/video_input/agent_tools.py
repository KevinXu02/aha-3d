"""One requested operation at a time, with saved candidates and typed receipts."""
import json
import os
from pathlib import Path
import re
import shutil
import stat
import uuid

import numpy as np

from aha3d.io import file_matches, file_record, file_snapshot, read, write
from aha3d.engine.geometry import compile_script
from aha3d.video_input import adaptive_tools as atomic
from aha3d.video_input import agent_policy, context_query, depth_review, fixed_inputs, image_errors, object_context, pose_icp, shell_fit, source_inventory
from aha3d.video_input.geometry_review import process

OPERATIONS = ('read_source_view', 'create_scene', 'edit_scene', 'render_views',
              'build_object_context', 'read_context', 'fit_shell', 'inspect_xray',
              'compare_depth', 'check_placement', 'suggest_views', 'inspect_pose_contacts', 'propose_pose_fit', 'apply_pose_fit', 'finish')
HERE = Path(__file__).resolve().parent


def candidate(path, data):
    record = read(path)
    if record['source'] != data.binding:
        raise ValueError('Candidate source binding changed')
    if not file_matches(record['scene'], record.get('scene_file'), required=True):
        raise ValueError('Candidate scene file changed')
    if not file_matches(record['camera'], record.get('camera_file'), required=True):
        raise ValueError('Candidate camera record changed')
    dependencies = record.get('dependencies', {})
    if not isinstance(dependencies, dict):
        raise ValueError('Candidate dependencies must map files to size records')
    for resource, expected in dependencies.items():
        if not file_matches(resource, expected, required=True):
            raise ValueError('Candidate external dependency changed: ' + resource)
    if 'shell_layout' in record or 'shell_state' in record:
        for key in ('shell_layout', 'shell_state'):
            bound = record.get(key)
            if not bound or not file_matches(bound['path'], bound.get('file'), required=True):
                raise ValueError('Candidate protected ' + key + ' changed')
        shell_state = read(record['shell_state']['path'])
        if not isinstance(shell_state, dict) or shell_state.get('shell_layout') != record['shell_layout']:
            raise ValueError('Candidate protected shell state belongs to another layout; migrate the binding explicitly')
    return record


def candidate_snapshot(path, record):
    paths = [record['scene'], record['camera'], *record.get('dependencies', {})]
    if path:
        paths.append(path)
    paths.extend(record[key]['path'] for key in ('shell_layout', 'shell_state', 'aperture_manifest')
                 if record.get(key))
    return {p: file_snapshot(p) for p in paths}


def check_snapshots(snapshots):
    for path, original in snapshots.items():
        if file_snapshot(path) != original:
            raise ValueError(f'Input changed during operation: {path}')


def save_candidate(scene, camera, objects, data, out, parent=None):
    record = dict(candidate_id=uuid.uuid4().hex, scene=str(scene), scene_file=file_record(scene),
                  camera=str(camera), camera_file=file_record(camera), objects=objects,
                  source=data.binding, parent=parent, accepted=False)
    dependencies=scene.parent/'dependencies.json'
    if dependencies.is_file():record['dependencies']=read(dependencies)
    path = out / 'candidate.json'
    write(path, record)
    return str(path)


def native_source(data, request, out):
    """Decode exact original frame indices; extra RGB carries no invented depth/pose."""
    import cv2
    wanted = request['frames']
    total = data.manifest.get('source_frame_count')
    if (not isinstance(wanted, list) or not wanted or len(set(wanted)) != len(wanted)
            or any(type(i) is not int or i < 0 or total is not None and i >= total for i in wanted)):
        raise ValueError('frames must contain distinct original zero-based frame indices')
    prepared = {row['source_frame']: slot for slot, row in enumerate(data.frames)}
    source = data.manifest.get('source')
    rows = []
    missing = sorted(set(wanted) - prepared.keys())
    decoded = {}
    if missing:
        if not source or not data.manifest.get('source_file') or not file_matches(source, data.manifest['source_file']):
            raise ValueError('Extra RGB frames require the original bound video')
        capture = cv2.VideoCapture(str(source))
        pending, index = set(missing), 0
        try:
            while pending:
                if not capture.grab(): break
                if index in pending:
                    ok, pixels = capture.retrieve()
                    path = out / ('source_%08d.png' % index)
                    if not ok or pixels.shape[1::-1] != data.size or not cv2.imwrite(str(path), pixels):
                        raise ValueError('Native source decode raster/save failed')
                    decoded[index] = str(path)
                    pending.remove(index)
                index += 1
        finally:
            capture.release()
        if pending: raise ValueError('Original video ended before requested frames: ' + str(sorted(pending)))
    for frame in wanted:
        slot = prepared.get(frame)
        row = dict(source_frame=frame, slot=slot, path=data.frames[slot]['path'] if slot is not None else decoded[frame],
                   depth_support='prepared predicted observation only' if slot is not None else 'unavailable',
                   camera_support='prepared calibrated estimate' if slot is not None else
                                  'no per-frame estimate; saved scene camera interpolates between prepared keys')
        if slot is not None:
            row.update(K=data.K(slot).tolist(), c2w=data.pose(slot).tolist())
        row['file'] = file_record(row['path'])
        rows.append(row)
    return dict(status='available', images=rows, source_is_ground_truth=False)


def validate_objects(objects):
    if not isinstance(objects, list) or not objects:
        raise ValueError('Declare nonempty semantic roots')
    ids = set()
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError('Each root declaration must be an object')
        identity = obj.get('id', '')
        if not isinstance(identity, str) or not re.fullmatch('[a-z][a-z0-9_]{0,63}', identity) or identity in ids:
            raise ValueError('Use distinct stable lower_snake_case root IDs')
        if any(not isinstance(obj.get(k), str) or not obj[k].strip() for k in ('semantic_class', 'name')):
            raise ValueError('Each root needs semantic_class and name')
        if not source_inventory.valid_slots(obj.get('source_slots', [])):
            raise ValueError(f'{identity}: source_slots must be a list of integer frame slots')
        if not isinstance(obj.get('region', ''), str):
            raise ValueError(f'{identity}: region must be a string')
        ids.add(identity)
    return objects


def resolve_edit_objects(previous, request):
    """Resolve complete declarations for a new scene or an edit to a saved parent."""
    incremental = 'add_objects' in request or 'update_objects' in request
    if previous is None:
        if incremental:
            raise ValueError('add_objects and update_objects require an existing parent candidate')
        return validate_objects(request.get('objects'))
    if 'objects' in request:
        if incremental:
            raise ValueError('Supply either objects or incremental add_objects/update_objects, not both')
        return validate_objects(request['objects'])

    add_objects = request.get('add_objects', [])
    update_objects = request.get('update_objects', [])
    for key, objects in (('add_objects', add_objects), ('update_objects', update_objects)):
        if not isinstance(objects, list):
            raise ValueError(key + ' must be a list of objects')
        if objects:
            validate_objects(objects)

    scope = request.get('edit_scope') or {}
    if not isinstance(scope, dict):
        scope = {}
    remove_ids = set(scope.get('remove', []))
    add_ids = set(scope.get('add', []))
    parent_ids = {obj['id'] for obj in previous['objects']}
    merged = [dict(obj) for obj in previous['objects'] if obj['id'] not in remove_ids]
    by_id = {obj['id']: index for index, obj in enumerate(merged)}
    for obj in update_objects:
        identity = obj['id']
        if identity in remove_ids:
            raise ValueError('Cannot update a removed root: ' + identity)
        if identity not in by_id:
            raise ValueError('update_objects requires an existing root ID: ' + identity)
        merged[by_id[identity]] = dict(obj)
    for obj in add_objects:
        if obj['id'] in parent_ids:
            raise ValueError('add_objects ID already exists in parent candidate: ' + obj['id'])
        merged.append(dict(obj))
    if 'edit_scope' in request and {obj['id'] for obj in add_objects} != add_ids:
        raise ValueError('Declare exactly the edit_scope.add roots in add_objects, or supply objects')
    return validate_objects(merged)


def adopt(config,data,request,out,root):
    """Copy a native-script artifact into host-owned immutable candidate storage."""
    previous=candidate(request['candidate'],data)
    source=Path(request['scene']).resolve()
    snapshots = candidate_snapshot(request['candidate'], previous)
    for scene, _ in config.get('_coverage_replacements', []):
        snapshots[scene] = file_snapshot(scene)
    original=file_snapshot(source)
    objects=resolve_edit_objects(previous,request)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    scope = request['edit_scope']
    expected = ({r['id'] for r in previous['objects']} | set(scope.get('add', []))) - set(scope.get('remove', []))
    declared = {r['id'] for r in objects}
    if declared != expected:
        raise ValueError(f'Adopt declarations differ from edit scope: missing={sorted(expected-declared)}, extra={sorted(declared-expected)}')
    spec=dict(scene=str(source),camera=previous['camera'],size=list(data.size),
              root_classes={r['id']: r['semantic_class'] for r in objects})
    if config.get('_coverage_replacements'):
        spec['replacements'] = config['_coverage_replacements']
    write(out/'adopt.json',spec)
    process([config['runtime']['blender'],'-b','-t','4','--disable-autoexec','--python-exit-code','1',
             '-P',HERE/'adopt_blender.py','--',out/'adopt.json',out/'built'],out/'adopt.log',
            timeout=config.get('blender_timeout',2400),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',
            PYTHONPATH=str(Path(root)/'src')))
    if file_snapshot(source)!=original: raise ValueError('Submitted scene changed while copying')
    check_snapshots(snapshots)
    saved=save_candidate(out/'built/room.blend',out/'built/camera.json',objects,data,out,previous['candidate_id'])
    record=read(saved)
    record['dependencies']=read(out/'built/dependencies.json')
    record['native_submission']=dict(path=str(source),file=dict(size=original[0]))
    if not request.get('edit_scope',{}).get('structural'):
        for key in ('shell_layout','shell_state','structural_revision','aperture_manifest','authoring_frame'):
            if key in previous:record[key]=previous[key]
    else:
        record['structural_revision']=dict(kind='authored',parent=request['candidate'])
        if previous.get('shell_layout'):
            record['authoring_frame']=shell_fit.load(previous['shell_layout'])
    write(saved,record)
    return dict(status='saved',candidate=saved)


def scratch_build(config, script, objects, out, *, shell=None, slots=None):
    """Build from Python source or a Path, without registering a scene operation."""
    from .reconstruction_scripts import ROOT
    if shell is not None:
        config = dict(config, _agent_shell=shell)
    data = fixed_inputs.load_inputs(config['frames'], config['cameras'])
    source = dict(script_path=script) if isinstance(script, Path) else dict(script=script)
    if slots is not None:
        source['slots'] = slots
    out = Path(out).resolve()
    out.mkdir(parents=True)
    return build(config, data, dict(objects=objects, **source), out, config.get('project_root', ROOT))


def _build_inputs(config, data, spec, previous, script):
    # Inputs already resolves each photo once when loading the calibrated manifest.
    paths = [script.resolve(), data.frames_path, data.cameras_path, *(row['path'] for row in data.frames)]
    if config.get('reference'):
        paths.append(Path(config['reference']).resolve())
    paths.extend(spec[k]['path'] for k in ('shell_layout', 'aperture_manifest') if k in spec)
    inputs = {str(p): file_snapshot(p) for p in paths}
    if previous:
        inputs.update(candidate_snapshot(None, previous))
    return inputs


def _build_outputs(folder, spec):
    required = {'room.blend', 'camera.json', 'authoring.json', 'dependencies.json', 'scene_summary.json'}
    if 'shell_layout' in spec:
        required.update(('shell_state.json', 'edit_guard.json'))
    paths = set(folder.iterdir()) | {folder / name for name in required}
    outputs = {}
    for path in paths:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('Expected local scratch artifacts')
        outputs[str(path)] = (info.st_size, info.st_mtime_ns)
    outputs.update({p: file_snapshot(p) for p in read(folder / 'dependencies.json')})
    return outputs


def _matching_build(path, config, data, spec, previous, objects, script):
    scratch = path.parent.resolve()
    folder = scratch / 'built'
    source = scratch / 'author.py'
    snapshot = scratch / 'build_snapshot.json'
    if path.name != 'candidate.json' or any(p.is_symlink() for p in (path, folder, source, snapshot)):
        return None
    record = candidate(path, data)
    dependencies = read(folder / 'dependencies.json')
    if (not isinstance(dependencies, dict) or dependencies
            or Path(record['scene']).resolve() != folder / 'room.blend'
            or Path(record['camera']).resolve() != folder / 'camera.json'
            or ('shell_layout' in spec and (not isinstance(record.get('shell_state'), dict)
                                            or Path(record['shell_state']['path']).resolve() != folder / 'shell_state.json'))
            or record['parent'] != (previous and previous['candidate_id'])
            or record['objects'] != objects
            or read(folder / 'authoring.json')['context'] != spec
            or source.read_text() != script.read_text()):
        return None
    expected = _build_inputs(config, data, spec, previous, source) | _build_outputs(folder, spec)
    return expected if read(snapshot) == {p: list(stamp) for p, stamp in expected.items()} else None


def build_artifacts(config, data, request, out, runner, spec, objects, previous):
    """Reuse only a successful build with the same inputs. Always issue a new candidate."""
    write(out / 'context.json', spec)
    script, folder = out / 'author.py', out / 'built'
    if path := request.get('scratch_candidate'):
        try:
            snapshots = _matching_build(Path(path), config, data, spec, previous, objects, script)
        except (OSError, ValueError, KeyError, TypeError):
            snapshots = None
        if snapshots:
            shutil.copytree(Path(path).parent / 'built', folder)
            check_snapshots(snapshots)
            write(out / 'promotion.json', dict(scratch_candidate=str(path)))
            return
    scratch = not (out / 'request.json').exists()
    if scratch:
        inputs = _build_inputs(config, data, spec, previous, script)
    process([config['runtime']['blender'], '-b', '-t', str(config['runtime'].get('threads', 4)),
             '--disable-autoexec', '--python-exit-code', '1', '-P', runner, '--',
             '--script', script, '--context', out / 'context.json', '--out', folder],
            out / 'build.log', timeout=config.get('blender_timeout', 2400),
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(Path(spec['project_root']) / 'src')))
    if scratch:
        check_snapshots(inputs)
        write(out / 'build_snapshot.json', inputs | _build_outputs(folder.resolve(), spec))


def build(config, data, request, out, root, previous=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # A reviewed structural revision belongs to this candidate, not the older
    # configuration that originally prepared the room.
    snapshots = candidate_snapshot(request.get('candidate'), previous) if previous else {}
    shell = previous.get('shell_layout') if previous is not None else config.get('_agent_shell')
    if shell and not request.get('edit_scope',{}).get('structural'):
        from aha3d.video_input.geometry_support import structure
        result = structure.build(config, data, request, out, root, previous=previous, shell=shell)
        check_snapshots(snapshots)
        return result
    from .reconstruction_scripts import build_source
    script = compile_script(build_source(request))
    objects = resolve_edit_objects(previous, request)
    slots = atomic.selected_slots(data, request.get('slots', [0]))
    path = out / 'author.py'; path.write_text(script)
    spec = dict(frames=str(data.frames_path), cameras=str(data.cameras_path), size=list(data.size),
                slots=slots, version=previous['candidate_id'] if previous else 'initial',
                project_root=str(root), build_only=True,
                expected_roots=[o['id'] for o in objects], render_samples=config.get('render_samples', 16))
    if previous:
        spec.update(source_scene=previous['scene'], source_camera=previous['camera'])
        if shell:
            spec['authoring_frame_layout']=shell_fit.load(shell)
        elif previous.get('authoring_frame'):
            spec['authoring_frame_layout']=previous['authoring_frame']
    build_artifacts(config, data, request, out, HERE / 'fixed_runner.py', spec, objects, previous)
    check_snapshots(snapshots)
    folder = out / 'built'
    saved = save_candidate(folder / 'room.blend', folder / 'camera.json', objects, data, out,
                           previous['candidate_id'] if previous else None)
    if spec.get('authoring_frame_layout'):
        saved_record=read(saved);saved_record['authoring_frame']=spec['authoring_frame_layout'];write(saved,saved_record)
    return dict(status='saved', candidate=saved, root_ids=[o['id'] for o in objects],
                camera_deviation=read(folder / 'scene_summary.json')['camera_deviation'],
                review='Unreviewed. Request render_views for this exact candidate before finish.')


def _legacy(record):
    return dict(candidate_id=record['candidate_id'], scene=dict(path=record['scene']), roots=record['objects'])


def verify_receipt(path):
    value = read(path)
    for p, metadata in value['artifacts'].items():
        if file_record(p) != metadata: raise ValueError('Receipt artifact changed: ' + p)
    return value


def pose_request_constraints(request):
    required={'candidate','object_context','targets','slots','constraints','contact_receipts'}
    if set(request)!=required:
        raise ValueError('propose_pose_fit requires exactly candidate, object_context, targets, slots, constraints, contact_receipts. Read inspect_pose_contacts first and select its target/support surfaces. Declare each plane/contact/mode and allow_rotation explicitly; no support plane is guessed. Bounds belong inside each constraint.')
    targets=request['targets']
    if (not isinstance(targets,dict) or not targets
            or any(not isinstance(k,str) or not k.strip() or not isinstance(v,str) or not v.strip() for k,v in targets.items())
            or len(set(targets.values()))!=len(targets)):
        raise ValueError('targets must be an unambiguous {source_id: target_root_id} mapping of nonempty strings')
    constraints=request['constraints']
    if not isinstance(constraints,dict) or set(constraints)!=set(targets.values()):
        raise ValueError('constraints must map exactly every target root ID to its explicit contact-plane declaration')
    receipts=request['contact_receipts']
    if (not isinstance(receipts,list) or not receipts or any(not isinstance(p,str) or not p.strip() for p in receipts)
            or len(set(receipts))!=len(receipts)):
        raise ValueError('contact_receipts must list distinct bound inspect_pose_contacts receipt paths')
    return {key:pose_icp.constraint_spec(value) for key,value in constraints.items()}


def contact_evidence(request, constraints, candidate_id, *, diagnostics=None):
    surfaces={};root_matrices={};bound={}
    for path in request['contact_receipts']:
        receipt=verify_receipt(path)
        if (receipt['operation']!='inspect_pose_contacts' or receipt['candidate_id']!=candidate_id
                or Path(receipt['request']['candidate']).resolve()!=Path(request['candidate']).resolve()):
            raise ValueError('Contact catalog must match the exact candidate and inspect_pose_contacts operation')
        bound[str(Path(path).resolve())]=file_record(path);bound.update(receipt['artifacts'])
        for root in receipt['result']['roots']:
            if root['status']!='available':continue
            root_matrices[root['id']]=np.asarray(root['root_matrix_world'])
            for face in root['surfaces']:surfaces[root['id'],face['surface_id']]=face
    for target,spec in constraints.items():
        contact=surfaces.get((target,spec['contact']['surface_id']))
        support=surfaces.get((spec['support']['root_id'],spec['support']['reference']))
        if contact is None or support is None:
            raise ValueError('Select contact.surface_id and support.reference from bound target/support catalog pages; request next_offset for additional surfaces')
        matrix=root_matrices[target];point=matrix[:3,:3]@spec['contact']['point_local']+matrix[:3,3]
        normal=np.linalg.solve(matrix[:3,:3].T,spec['contact']['normal_local']);normal/=np.linalg.norm(normal)
        if (spec['contact']['object_name']!=contact['object_name']
                or not np.allclose(normal,contact['normal_world'],atol=1e-6,rtol=0)
                or abs((point-contact['point_world'])@normal)>.003):
            raise ValueError('Contact declaration must select the actual catalog component face and normal; anchor may vary on that same actual face')
        if diagnostics is not None:
            diagnostics[target] = dict(contact_object=contact['object_name'], contact_surface=contact['surface_id'],
                whole_root_outer=bool(contact['outer_supporting_plane']), support_object=support['object_name'])
        n=np.asarray(spec['plane']['normal']);origin=np.asarray(spec['plane']['origin'])
        if not np.allclose(n,support['normal_world'],atol=1e-6,rtol=0) or abs((origin-support['point_world'])@n)>.003:
            raise ValueError('Support plane must match the selected catalog surface; origin may vary on that actual plane')
    return bound


def run(operation, config, data, request, out, root):
    """Run a single requested operation without selecting a candidate."""
    if operation not in OPERATIONS or operation == 'finish':
        raise ValueError('Unknown host operation')
    shell_options = agent_policy.shell_options(config)
    if operation == 'fit_shell' and shell_options is not None and not shell_options['enabled']:
        raise ValueError('fit_shell is disabled by shell_stage.enabled=false')
    out = Path(out)
    if (out / 'receipt.json').is_file():
        receipt = verify_receipt(out / 'receipt.json')
        if receipt['operation'] != operation or receipt['request'] != request:
            raise ValueError('Operation output belongs to a different request')
        if operation == 'read_context' and receipt.get('context_binding_policy') != 'selected_outputs_v1':
            raise ValueError('Legacy context receipt lacks selected-output binding; requery into a new output')
        if (operation=='propose_pose_fit' or operation=='inspect_xray' and request.get('include_rgb_errors', False)) and receipt['result'].get('image_errors', {}).get('policy') != image_errors.POLICY:
            raise ValueError('Legacy diagnostic receipt lacks source-image errors; use a new output')
        if operation == 'render_views':
            renderer = receipt.get('result', {}).get('renderer', {})
            current = candidate(request['candidate'], data)
            settings = atomic.render_settings(config, request.get('style', 'clay'), request.get('samples', 8),
                request.get('percent', 100), request.get('diagnostic_mode'), request.get('engine'))
            if receipt.get('candidate_id') != current['candidate_id']:
                raise ValueError('Render receipt belongs to another renderer/mode/candidate; use a new output')
            try:
                atomic.validate_render_result(settings, receipt['result'])
            except ValueError as error:
                raise ValueError('Render receipt belongs to another renderer/mode/candidate: '+str(error)) from error

        return receipt
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'request.json', dict(operation=operation, request=request))
    record = candidate(request['candidate'], data) if request.get('candidate') else None
    snapshots = candidate_snapshot(request['candidate'], record) if record and operation != 'edit_scene' else {}
    bound = _legacy(record) if record else None
    if operation not in ('create_scene', 'read_source_view', 'build_object_context', 'read_context', 'fit_shell') and not record:
        raise ValueError('Operation requires a saved candidate')
    if operation == 'read_source_view':
        result = native_source(data, request, out)
    elif operation in ('create_scene', 'edit_scene'):
        result = build(config, data, request, out, root, previous=record if operation == 'edit_scene' else None)
    elif operation == 'render_views':
        diagnostic = fixed_inputs.diagnostic_inputs(data, config.get('_diagnostic_frames') or out / 'frames')
        result = atomic.render_views(config, diagnostic, bound, atomic.selected_slots(data, request['slots']),
                                     out / 'render', request.get('style', 'clay'), request.get('samples', 8),
                                     request.get('percent', 100), request.get('diagnostic_mode'), request.get('engine'))
        result['source_images'] = [dict(slot=s, path=diagnostic.frames[s]['path']) for s in request['slots']]
    elif operation == 'inspect_xray':
        review = None if request.get('mode') else atomic.room_review(config, data, record, out)
        if review and review.current.meta['static']:
            result = review.xray_view(request['slots'], roots=request.get('object_ids'), crop=request.get('crop', False))
        else:
            result = atomic.inspect_xray(config, data, bound, request, out)
        if request.get('include_rgb_errors', False):
            result['image_errors'] = image_errors.reference(image_errors.render, config, data, bound,
                atomic.selected_slots(data, request['slots']), out / 'image_errors', request.get('roi_boxes', []))
        else:
            result['image_errors'] = dict(status='not_requested')
    elif operation == 'suggest_views':
        result = atomic.suggest_views(config, data, bound, request, out)
    elif operation == 'compare_depth':
        before = candidate(request['before'], data) if request.get('before') else None
        if before:
            snapshots.update(candidate_snapshot(request['before'], before))
        review = None if 'slots' in request else atomic.room_review(config, data, record, out, before)
        if review and all(side.meta['static'] for side in review.sides):
            result = dict(review.depth_table(request.get('stride', 2)), room_table=True)
        else:
            records = dict(after=bound)
            if before:
                records['before'] = _legacy(before)
            source_depth = depth_review.source_spec(config)
            slots = request['slots'] if 'slots' in request else list(range(len(data.frames)))
            result = atomic.compare_depth(config, data, records, atomic.selected_slots(data, slots),
                                          out, source_depth, request.get('roi_xyxy'),
                                          ranked=request.get('ranked', True))
            result['visual'] = request.get('visual', request.get('ranked', False))
    elif operation == 'check_placement':
        atomic.blender(config, record['scene'], out / 'placement', 'check_placement',
                       placement={'physics': 'off', **request.get('options', {})})
        report = read(out / 'placement/report.json')
        result = dict(status='available', issues=report['issues'], coverage=report['coverage'],
                      report=str(out / 'placement/report.json'), visual_report=str(out / 'placement/report.html'))
        if request.get('options',{}).get('physics') == 'auto':
            physics=report['coverage'].get('physics',{})
            proposals=dict(candidate=request['candidate'],candidate_id=record['candidate_id'],
                source_scene=record['scene'],source_file=file_record(record['scene']),
                status=physics.get('status','unavailable'),proposals=physics.get('objects',[]),
                skipped=physics.get('skipped',[]),automatic_application=False,
                interpretation='Optional gravity-based world transforms, not source-correct poses. Review source/X-ray and apply only through a new declared edit/adoption with automatic feedback.')
            write(out/'pose_proposals.json',proposals)
            result['physics_proposals']=dict(path=str(out/'pose_proposals.json'),status=proposals['status'],
                count=len(proposals['proposals']),automatic_application=False)
        if request.get('object_ids'):
            from aha3d.video_input.placement_evidence import selected_pairs
            result.update(selected_pairs(report, request['object_ids'], out / 'selected'))
    elif operation == 'build_object_context':
        objects = object_context.validate_objects(request['objects'], data)
        masks = object_context.run_masks(config, data, objects, out / 'masks')
        index = object_context.build(data, config['reference'], objects, masks, out / 'context')
        result = dict(status='available', object_context=str(out / 'context/index.json'),
                      object_count=index['object_count'])
    elif operation == 'read_context':
        path, index = atomic.source_context(dict(config, object_context=request['object_context']), data)
        result = context_query.prepared_query(path, request['source_id'], request['fields'], request.get('slots'),
                     request.get('offset', 0), request.get('limit', 2),
                     include_supported=request.get('include_supported', False),
                     review_all_objects=request.get('review_all_objects', False))
    elif operation == 'fit_shell':
        path, index = atomic.source_context(dict(config, object_context=request['object_context']), data)
        evidence = shell_fit.source_evidence(index)
        result = dict(status='available', evidence=evidence)
        if request.get('proposal'):
            layout = shell_fit.resolve(request['proposal'], evidence)
            write(out / 'shell_layout.json', layout)
            result.update(layout=layout, path=str(out / 'shell_layout.json'),
                          policy='Optional measured proposal only; apply with an explicit author edit')
    elif operation == 'inspect_pose_contacts':
        if set(request)-{'candidate','object_ids','offset','limit','selection','components'} or not {'candidate','object_ids'}<=set(request):
            raise ValueError('inspect_pose_contacts accepts candidate, object_ids and optional offset/limit/selection/components')
        selection = request.get('selection', 'all')
        working_up = config.get('_refinement_working_up')
        up_authority = 'configured_working_direction' if working_up is not None else 'unestablished'
        if record.get('shell_layout'):
            layout = shell_fit.load(record['shell_layout'])
            frame = np.asarray((layout.get('structural_frame') or {}).get('world_from_parts', np.eye(4)), float)
            if frame.shape != (4, 4) or not np.isfinite(frame).all():
                raise ValueError('Candidate authored room frame is invalid')
            working_up = frame[:3, 2].tolist()
            up_authority = 'candidate_structural_frame_not_physical_gravity'
        delivered_selection = 'all' if selection == 'support_candidates' and working_up is None else selection
        result=pose_icp.inspect_contacts(config,record['scene'],request['object_ids'],out/'contacts',
            offset=request.get('offset',0),limit=request.get('limit',12),
            selection=delivered_selection,working_up=working_up,components=request.get('components'))
        result.update(requested_selection=selection, working_up_authority=up_authority)
        if delivered_selection != selection:
            result['ranking_status'] = 'unavailable_working_up; delivered unranked face catalog'
            result['next_action'] = 'Choose an observed support plane from the face catalog; no physical up direction is inferred'
    elif operation == 'propose_pose_fit':
        constraints=pose_request_constraints(request)
        protect_pose_targets(record, request['targets'].values())
        contact_scope = {}
        contact_files=contact_evidence(request,constraints,record['candidate_id'],diagnostics=contact_scope)
        path, index = atomic.source_context(dict(config, object_context=request['object_context']), data)
        targets = request['targets']
        roots = {o['id']: o for o in record['objects']}
        if (not isinstance(targets, dict) or not targets or len(set(targets.values())) != len(targets)
                or set(targets) - {o['id'] for o in index['objects']} or set(targets.values()) - roots.keys()):
            raise ValueError('Provide an unambiguous source-to-root mapping')
        slots = atomic.selected_slots(data, request['slots'])
        selected = []; semantic_mapping = []; exclusions = []
        for obj in index['objects']:
            if obj['id'] not in targets: continue
            target = targets[obj['id']]
            semantic_mapping.append(dict(source_id=obj['id'], target_id=target, source_class=obj.get('semantic_class'),
                target_class=roots[target].get('semantic_class'), class_names_match=obj.get('semantic_class')==roots[target].get('semantic_class'),
                authority='Explicit agent source-to-root mapping; class names are advisory, not identity proof'))
            if not contact_scope[target]['whole_root_outer']:
                exclusions.append(dict(id=target,status='excluded',reason='component_contact_inside_semantic_assembly: whole-root rigid ICP is not applicable; use reviewed local component edit and post-edit feedback',
                    contact_scope=contact_scope[target], local_authored_edit_available=True, whole_root_application_allowed=False))
                continue
            selected.append(dict(obj, id=target, explicit_target_mapping=True, views=[v for v in obj['views'] if v['slot'] in slots]))
        eligible = {obj['id'] for obj in selected}
        fits = pose_icp.prepare(dict(config, pose_icp_max_views=None), data, dict(index, objects=selected),
                                [dict(roots[t], furniture=True) for t in targets.values() if t in eligible],
                                record['scene'], out / 'fit',constraints={t:v for t,v in constraints.items() if t in eligible}) if eligible else dict(proposals=[],images=[],admissions=[])
        fits['admissions'].extend(exclusions)
        result = dict(status='available', proposals=[dict(p, proposal_id=str(i)) for i, p in enumerate(fits['proposals'])],
                      images=fits['images'], admissions=fits['admissions'],constraints=constraints,
                      semantic_mapping=semantic_mapping,contact_scope=contact_scope,
                      constraint_policy=pose_icp.PLANE_POLICY,proposal_applied=False,
                      interpretation='Agent-selected evaluated contact/support constraint. Pseudo-depth fitting is not GT or visual acceptance; apply_pose_fit is a separate explicit action.')
        for proposal in result['proposals']:
            proposal['source_files'].update(contact_files)
        result['image_errors'] = image_errors.reference(image_errors.proposals, config, data, bound, slots,
            result['proposals'], out / 'image_errors')
    else:  # apply_pose_fit, explicitly separate from proposing.
        if 'constraints' in request or 'contact_receipts' in request:
            raise ValueError('apply_pose_fit uses the exact receipt-bound constraints; request a new proposal to change them')
        fit = verify_receipt(request['fit_receipt'])
        if fit['operation'] != 'propose_pose_fit' or fit['candidate_id'] != record['candidate_id']:
            raise ValueError('ICP receipt belongs to a different candidate')
        if fit['result'].get('constraint_policy') != pose_icp.PLANE_POLICY:
            raise ValueError('Agent application requires an explicit contact-plane proposal; prepare a new constrained fit instead of a legacy floor-only proposal')
        proposals = {p['proposal_id']: p for p in fit['result']['proposals']}
        ids = request['proposal_ids']
        if not ids or len(set(ids)) != len(ids) or set(ids) - proposals.keys():
            raise ValueError('Select distinct bound proposal IDs')
        protect_pose_targets(record, [proposals[i]['id'] for i in ids])
        result = pose_icp.apply_saved(config, record['scene'], [proposals[i] for i in ids], out / 'applied')
        result.update(constraint_policy=pose_icp.PLANE_POLICY,
                      constraints={proposals[i]['id']:proposals[i]['constraint']['spec'] for i in ids})
        if record.get('shell_layout'):
            # Reopen the applied scene through the existing protected builder.
            # Its Blender guard verifies exact shell geometry/hierarchy after
            # the pose edit, including indirect transforms through parent roots.
            parent = dict(record, scene=result['scene'], scene_file=file_record(result['scene']))
            guarded = build(config, data, dict(script='def build(ctx):\n    pass\n'),
                            out / 'protected', root, previous=parent)
            result['candidate'] = guarded['candidate']
            result['scene'] = read(guarded['candidate'])['scene']
            result['shell_layout'] = record['shell_layout']
        else:
            result['candidate'] = save_candidate(result['scene'], record['camera'], record['objects'], data, out,
                                                 record['candidate_id'])
    if operation=='apply_pose_fit' and result.get('candidate') and record.get('dependencies'):
        saved=read(result['candidate']);saved.setdefault('dependencies',record['dependencies']);write(result['candidate'],saved)
    check_snapshots(snapshots)
    from . import receipt_dependencies
    from aha3d.engine.evidence import display, pair
    raw = images(dict(operation=operation, result=result))
    if operation == 'render_views':
        source = {v['slot']:v['path'] for v in result['source_images']}
        label = 'Neutral Workbench' if atomic.geometry_render(result) else 'Material preview'
        result['displays'] = [dict(slot=v['slot'], role='pair', source=source[v['slot']], render=v['path'],
            path=pair(source[v['slot']], v['path'], v['slot'], out/f"pair_{v['slot']}.jpg", label))
            for v in result['images']]
    elif raw and operation != 'read_context':
        result['displays'] = [dict(original=p, path=display(p, out/f'preview_{i}.jpg',
            overlay=operation in ('inspect_xray','compare_depth'))) for i,p in enumerate(raw)]
    paths = [out/'request.json', *raw, *images(dict(operation=operation, result=result))]
    artifacts = {}
    if record:
        artifacts.update(receipt_dependencies.candidate_files(request['candidate']))
    if result.get('candidate'):
        artifacts.update(receipt_dependencies.candidate_files(result['candidate']))
    if operation in ('create_scene', 'edit_scene'):
        paths.extend([out/'author.py', out/'context.json'])
    if operation in ('compare_depth', 'inspect_xray') and result.get('details'):
        paths.extend(receipt_dependencies.review_paths(result['details'], data))
        if request.get('before'):
            artifacts.update(receipt_dependencies.candidate_files(request['before']))
    if operation == 'compare_depth' and not result.get('room_table'):
        paths.extend([data.frames_path, data.cameras_path, HERE/'depth_review.py'])
        for name, stamp in source_depth.get('files', {}).items():
            artifacts[str(Path(source_depth['path'])/name)] = stamp
        paths.extend(receipt_dependencies.depth_paths(result))
        for side in ('after', 'before') if request.get('before') else ('after',):
            if (out/side/'worker.json').is_file():
                paths.append(out/side/'worker.json')
                paths.extend(out/side/('slot_%06d.npz' % slot) for slot in slots)
        if request.get('before'):
            artifacts.update(receipt_dependencies.candidate_files(request['before']))
    if operation == 'inspect_xray':
        paths.extend([result.get('manifest'), result.get('binding')])
        for name, stamp in result.get('artifacts', {}).items():
            artifacts[str(out/'xray'/name)] = stamp
        for image in result.get('target_images', []):
            paths.extend([image['path'], image.get('sample_path'), image.get('feature_edges_path')])
    paths.extend([result.get('report'), result.get('visual_report'), result.get('ranking_report'),
                  result.get('physics_proposals', {}).get('path')])
    if operation in ('suggest_views', 'inspect_xray') and result.get('binding') and not result.get('manifest'):
        # Reuse the producer's named source/camera/code inputs.
        paths.extend(read(result['binding'])['files'])
        paths.append(result['binding'])
    if operation == 'fit_shell':
        paths.append(result.get('path'))
    if operation == 'build_object_context':
        index = Path(result['object_context'])
        paths.extend([index, index.parent/'receipt.json', index.parent/'binding.json',
                      data.frames_path, data.cameras_path, config['reference'], object_context.__file__])
        artifacts.update(read(index.parent/'receipt.json')['outputs'])
        for mask in read(index.parent/'binding.json')['mask_sources'].values():
            paths.extend([mask['npz'], mask['report']])
    if operation == 'inspect_pose_contacts':
        paths.append(out/'contacts/contacts.json')
    if operation == 'apply_pose_fit':
        paths.append(request['fit_receipt'])
        if 'files' in result:
            paths.append(out/'applied/application.json')
    errors = result.get('image_errors', {})
    for series in [errors, errors.get('before', {}), *(p.get('after', {}) for p in errors.get('proposals', []))]:
        paths.extend(receipt_dependencies.rgb_paths(series))
    artifacts.update(receipt_dependencies.records(paths))
    if operation in ('inspect_xray', 'propose_pose_fit'):
        paths = [Path(request['candidate']), Path(record['scene']), Path(record['camera']),
                 data.frames_path, data.cameras_path,
                 *[Path(data.frames[slot]['path']) for slot in request['slots']],
                 Path(image_errors.__file__), HERE / 'adaptive_tools.py', HERE / 'adaptive_blender.py',
                 HERE / 'camera.py', HERE / 'review_runner.py',
                 HERE.parent / 'runtime.py', HERE.parent / 'owned_process.py', HERE.parent / 'blender/workbench.py']
        for path in paths:
            artifacts[str(path.resolve())] = file_record(path)
    if operation == 'render_views':
        paths = [Path(request['candidate']), Path(record['scene']), Path(record['camera']),
                 data.frames_path, data.cameras_path,
                 *[Path(data.frames[slot]['path']) for slot in request['slots']],
                 HERE / 'adaptive_tools.py', HERE / 'adaptive_blender.py',
                 HERE / 'camera.py', HERE / 'review_runner.py',
                 HERE.parent / 'runtime.py', HERE.parent / 'owned_process.py',
                 HERE.parent / 'blender/workbench.py', HERE.parent / 'xvfb_guard.py']
        if request.get('style', 'clay') == 'material':
            paths.append(HERE.parent / 'blender/rendering.py')
        if config.get('scope_software_gl_dri'):
            paths.append(Path(config['scope_software_gl_dri']) / 'swrast_dri.so')
        for path in paths:
            artifacts[str(path.resolve())] = file_record(path)
    # Diagnostic semantics are part of the binding, not just output timestamps.
    if operation in ('inspect_xray', 'suggest_views'):
        for name in ('adaptive_tools.py', 'adaptive_blender.py', 'mesh_xray.py',
                     'mesh_xray_blender.py', 'surface_depth_blender.py', 'group_xray.py', 'group_xray_blender.py',
                     'gpu_visibility.py', 'gpu_visibility_blender.py'):
            p = HERE / name
            artifacts[str(p)] = file_record(p)
        p=HERE.parent/'workbench_runtime.py';artifacts[str(p)]=file_record(p)
    if operation == 'compare_depth':
        for name in ('adaptive_tools.py','adaptive_blender.py','surface_depth_blender.py','depth_roi_card.py'):
            p=HERE/name
            if p.is_file(): artifacts[str(p)]=file_record(p)
    if operation == 'propose_pose_fit':
        context_path=Path(request['object_context']).resolve()
        for p in [context_path,context_path.parent/'receipt.json',context_path.parent/'binding.json']:
            artifacts[str(p)]=file_record(p)
        for proposal in result['proposals']:
            artifacts.update(proposal.get('source_files',{}))
            if proposal.get('mesh'):
                artifacts[proposal['mesh']] = proposal['mesh_file']
        artifacts.update(contact_files)
    if operation in ('inspect_pose_contacts','propose_pose_fit','apply_pose_fit'):
        for name in ('pose_icp.py','pose_icp_blender.py'):
            artifacts[str(HERE/name)]=file_record(HERE/name)
    receipt = dict(operation=operation, request=request, candidate_id=record['candidate_id'] if record else None,
                   receipt_id=uuid.uuid4().hex, result=result, artifacts=artifacts)
    if operation == 'read_context':
        context_path = Path(request['object_context']).resolve()
        external = [context_path, context_path.parent/'receipt.json', context_path.parent/'binding.json']
        external += [Path(p) for p in images(receipt)]
        packets = [result, *result.get('members', [])]
        external += [Path(item['path']) for packet in packets for item in packet.get('data_files', [])]
        for p in external:
            artifacts[str(p)] = file_record(p)
        receipt['context_binding_policy'] = 'selected_outputs_v1'
    write(out / 'receipt.json', receipt)
    return receipt


def protect_pose_targets(record, targets):
    """Pose tools may move furniture; structural changes require shell review."""
    if record.get('shell_layout'):
        protected = {part['id'] for part in shell_fit.load(record['shell_layout'])['parts']}
        if protected.intersection(targets):
            raise ValueError('Pose updates cannot modify protected structural roots; stop_partial and reopen shell preparation')


def images(receipt):
    """Only declared display attachments; recommendation/provenance paths are data.

    Explicit legacy adapters retain depth panels and paired renders. Never scan
    arbitrary result metadata: projected_candidates.photo is not a request to
    display that source image.
    """
    found = []
    def append(value):
        if isinstance(value, dict) and 'path' in value:
            append(value['path'])
        elif isinstance(value, list):
            for item in value: append(item)
        elif isinstance(value, str) and Path(value).suffix.lower() in ('.png', '.jpg', '.jpeg'):
            if not stat.S_ISREG(Path(value).stat().st_mode):
                raise ValueError('Declared evidence image is not a file: ' + value)
            if value not in found: found.append(value)
    result = receipt['result']
    operation = receipt.get('operation')
    if 'displays' in result:
        append(result['displays'])
        return found
    if operation == 'compare_depth' and result.get('visual') is False:
        return []
    if operation == 'compare_depth' and 'roi_images' in result:
        append(result['roi_images'])
        return found  # ROI requests must not accidentally attach old full-frame diagnostics.
    declared = result.get('images', [])
    if isinstance(declared, dict):  # Explicit named depth-image series.
        for value in declared.values(): append(value)
    else:
        append(declared)
    if operation == 'render_views':
        append(result.get('source_images', []))
    elif operation == 'compare_depth':
        for panel in result.get('panels', {}).values():
            append(panel.get('image'))
            append(panel.get('ranked_image'))
    elif operation == 'inspect_xray' and not declared:
        append(result.get('overview'))
        append(result.get('source_overview'))
        # Whole-scene edge diagnostics explicitly expose these two displays.
        # Individual native overlays remain selectable via object mode.
    return found
