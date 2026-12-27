"""Paged geometry review and continuation from an explicitly saved candidate."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import json
import shutil

import numpy as np


from aha3d.io import file_record, read, write, now
from aha3d.engine.evidence import MAX_IMAGES, display, pages as image_pages
from aha3d.engine.decision import BOOLEAN, INTEGER, STRING, NO_TOOLS, Thread, array, strict_object
from aha3d.engine.geometry import FINDING
from aha3d.video_input import geometry_review, geometry_review_pages, pose_icp


PAGE_SCHEMA = strict_object(dict(page_id=STRING, inspected=BOOLEAN,
    findings=array(FINDING), scene_findings=array(STRING), repair_ids=array(STRING),
    repair_slots=array(INTEGER), limitations=array(STRING)))
POSE_SCHEMA = strict_object(dict(selected_ids=array(STRING), findings=array(FINDING), limitations=array(STRING)))


def decision_directory(directory, name, attempts=3):
    """Reuse a validated call; preserve failed attempts without retrying a live call."""
    directory = Path(directory)
    for number in range(1, attempts+1):
        candidate = directory / ('attempt_%02d' % number)
        state_path = candidate / 'thread.json'
        if not state_path.exists():
            return candidate
        records = [r for r in read(state_path).get('calls', []) if r.get('name') == name]
        if not records:
            return candidate
        status = records[-1].get('status')
        if status in ('validated', 'retry_authorized'):
            return candidate
        if status != 'failed':
            raise ValueError(f'Decision stopped with {status}. Inspect {candidate} before retrying.')
    raise ValueError('Decision failed after retained attempts: ' + str(directory))


def _call(config, directory, name, prompt, schema, images, validate):
    """One bounded evidence context; completed page decisions can resume independently."""
    directory = Path(directory)
    if len(next(image_pages(images), [])) != len(images):
        raise ValueError('Review call exceeds page attachment limits: ' + name)
    thread = Thread(decision_directory(directory, name), config=config,
                    model=config.get('review_model', config.get('model')),
                    effort=config.get('review_reasoning_effort', config.get('reasoning_effort', 'high')),
                    deadline_unix=config.get('geometry_deadline_unix'))
    if config.get('reconstruction_local_tools'):
        from .reconstruction_scripts import configure_thread
        configure_thread(thread, config, config['project_root'])
    try:
        result = thread.ask(name, NO_TOOLS + '\n' + prompt, schema, images=images, validate=validate)
        write(directory / 'usage.json', thread.usage())
        return result
    finally:
        thread.close()


from aha3d.furniture_priors import RULES as FURNITURE_RULES, BLENDER_API

PHOTO_BOX = strict_object(dict(slot=INTEGER, bbox_xyxy=array(INTEGER)))
OBJECT = strict_object(dict(id=STRING, semantic_class=STRING, name=STRING, furniture=BOOLEAN,
                            observation=STRING, photo_boxes=array(PHOTO_BOX)))
REVIEW_FIELDS = dict(repair=BOOLEAN, edits=array(strict_object(dict(old=STRING, new=STRING))),
                     script=STRING, objects=array(OBJECT), findings=array(FINDING), limitations=array(STRING))
RULES = '''FIXED VIDEO GEOMETRY. Build ONE editable static room from the source RGB views and calibrated
cameras. Preserve one common scene across all views; no per-view geometry or billboards.
Declare every semantic root with stable lower_snake_case IDs.
Script contract: def build(ctx).
''' + '\n' + FURNITURE_RULES + BLENDER_API


def page_review(stage, current, name, *, final=False):
    """Inspect all pages before a separate consolidated script-edit decision."""
    out = stage.out / 'paged_reviews' / name
    evidence = dict(current['evidence'])
    evidence['source_images'] = [dict(slot=s, source_frame=stage.data.frames[s]['source_frame'],
        path=stage.data.frames[s]['path']) for s in stage.review_slots]
    pinned = list(getattr(stage, 'recheck_slots', ()))
    ranked = evidence.get('depth_review', {}).get('ranked_frames', [])
    slots = list(dict.fromkeys([*pinned, *(row['slot'] for row in ranked)]))
    pairs = geometry_review.repair_view_pairs(stage.config, stage.data, evidence, slots, out / 'pairs') if slots else []
    evidence['repair_view_images'] = [dict(row, recheck=row['slot'] in pinned) for row in pairs]
    pages = geometry_review_pages.prepare_pages(evidence, out / 'pages')
    pair_slots = {str(Path(row['path']).resolve()): row['slot'] for row in pairs}
    source_slots = {str(Path(row['path']).resolve()): row['slot'] for row in evidence['source_images']}
    object_slots = {row['id']: row.get('slot') for row in evidence['objects']}

    def review(page):
        visible = {str(Path(row['source']).resolve()) for row in page['image_records']}
        allowed = {s for path, s in (pair_slots | source_slots).items() if path in visible}
        if any(row['role'].lower().startswith('source photo |') for row in page['image_records']):
            allowed.update(evidence.get('overview_slots', stage.review_slots))
        allowed.update(object_slots[i] for i in page['object_ids'] if object_slots[i] is not None)

        def validate(value):
            geometry_review_pages.validate_page_response(page, value)
            if not value['inspected']:
                raise ValueError('Page images were not inspected; incomplete evidence cannot become keep')
            ids = value['repair_ids']
            if len(set(ids)) != len(ids) or any(i not in page['object_ids'] for i in ids):
                raise ValueError('repair_ids must be distinct IDs from this page')
            requested = value.get('repair_slots', [])
            if len(set(requested)) != len(requested) or any(type(s) is not int or s not in allowed for s in requested):
                raise ValueError('repair_slots must be distinct comparison slots on this page')
            return value
        prompt = (page['text'] + '\nInspect shape, pose, missing furniture and interior shell before fine details. '
            'Exterior content beyond doors/windows is outside this repair. Put source-confirmed actionable '
            'object defects in repair_ids; put missing-inventory or room-wide defects in scene_findings. '
            'Record uncertainty in limitations. inspected=true requires viewing the supplied images. '
            'List only the slots on this page that show an actionable defect in repair_slots. '
            'Allowed slots for this page: ' + json.dumps(sorted(allowed)) +
            '. Use [] when no comparison supports a repair. Do not author scripts in this page decision.')
        value = _call(stage.config, out / 'decisions' / page['page_id'], 'inspect', prompt,
                      PAGE_SCHEMA, page['images'], validate)
        write(out / (page['page_id'] + '.json'), value)
        return value

    workers = max(1, min(3, int(stage.config.get('review_page_workers', 3))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(review, pages))
    answers = geometry_review_pages.validate_acknowledgements(pages, answers)
    combined = {}
    for answer in answers:
        for row in answer['findings']:
            if row['id'] not in combined:
                combined[row['id']] = dict(row)
            elif row != combined[row['id']]:
                combined[row['id']]['finding'] += '\n' + row['finding']
                combined[row['id']]['views'] += '; ' + row['views']
    findings = [combined[i] for i in current['root_ids']]
    repair_ids = sorted({i for answer in answers for i in answer['repair_ids']})
    scene_findings = list(dict.fromkeys(s for answer in answers for s in answer['scene_findings']))
    triggers = list(dict.fromkeys([*(s for answer in answers for s in answer.get('repair_slots', [])),
                                  *(object_slots[i] for i in repair_ids if object_slots[i] is not None)]))
    if scene_findings and not triggers and ranked:
        triggers.append(ranked[0]['slot'])
    # Keep a second ranked angle when it depicts a root already implicated.
    affected = set(repair_ids) | {identity for row in ranked if row['slot'] in triggers
                                for identity in row.get('render_hits', []) if identity not in {'floor', 'ceiling'}}
    def complementary(slot):
        pose = stage.data.pose(slot)
        return all(np.linalg.norm(pose[:3,3] - stage.data.pose(s)[:3,3]) > .25
                   or pose[:3,2] @ stage.data.pose(s)[:3,2] < np.cos(np.deg2rad(12))
                   for s in triggers)

    companion = next((row['slot'] for row in ranked if row['slot'] not in triggers
                      and affected.intersection(row.get('render_hits', []))
                      and complementary(row['slot'])), None)
    if triggers and companion is not None:
        triggers.append(companion)
    limits = list(dict.fromkeys(s for answer in answers for s in answer['limitations']))
    placement = read(evidence['placement']) if evidence.get('placement') else None
    placement_text = geometry_review.placement_text(
        geometry_review.placement_recheck(geometry_review.placement_issues(placement), None),
        placement, final=final) if placement else ''
    review = dict(repair=False, edits=[], script='', objects=[], findings=findings,
                  limitations=limits, reviewed_pages=[p['page_id'] for p in pages],
                  remaining_repair_ids=repair_ids, scene_findings=scene_findings,
                  trigger_slots=triggers, rechecked_slots=pinned,
                  page_manifest=str(out / 'pages/manifest.json'), complete_evidence_review=True)
    if not final and (repair_ids or scene_findings):
        schema = strict_object({k: v for k, v in REVIEW_FIELDS.items() if k != 'findings'})
        objects = [{k:o[k] for k in ('id', 'semantic_class', 'name', 'furniture')} for o in stage.review_objects]
        actionable = [combined[i] for i in repair_ids]
        prompt = (RULES + '\nContinue this saved scene. All evidence pages were independently inspected. '
            'Use the exact script below as the edit base; preserve unrelated geometry and stable IDs. '
            'Use furniture design priors for repaired/new furniture; untouched legacy furniture '
            'may retain its old construction. Do not rebuild unrelated chairs just to add priors. '
            'Return a consolidated repair using exact old/new edits where possible; objects=[] unless '
            'the inventory changes. Pose ICP is fitted separately after this mesh rebuild, so do not '
            'copy a previous ICP matrix onto changed geometry.\nOBJECTS:' + json.dumps(objects) +
            '\nCONFIRMED OBJECT FINDINGS:' + json.dumps(actionable) +
            '\nSCENE FINDINGS:' + json.dumps(scene_findings) +
            '\nREPAIR EVIDENCE SLOTS:' + json.dumps(triggers) + '\n' + placement_text +
            '\nLATEST VALIDATED SCRIPT:\n' + current['script'])
        generated = getattr(stage, 'generated_object_assets', {})
        manual = stage.config.get('object_assets', {})
        if generated or manual:
            prompt += ('\nEXTERNAL ASSETS: ' + json.dumps(sorted(set(generated) | set(manual))) +
                '. The controller imports these after build(ctx). Change placement in build(ctx); '
                'edit imported mesh parts in refine_object_assets(ctx).')
        if generated:
            prompt += ('\nIf the reviewed evidence calls for keeping an authored fallback for an '
                'automatically generated object, add its ID to ctx.retain_authored_geometry in build(ctx). '
                'Automatically generated IDs: ' + json.dumps(sorted(generated)) + '.')
        def validate(value):
            return stage.validate_repair(dict(value, findings=findings), current['script'],
                                         dict(script=current['script'], objects=stage.review_objects))
        # The repair model receives compact findings and a small room context;
        # the full object-image history belongs to the independent page contexts.
        room = next((p['images'] for p in pages if p['role'] == 'room_depth'), [])
        by_slot = {row['slot']: row['path'] for row in pairs}
        extra = [slot for slot in triggers[:2] if slot not in by_slot]
        if extra:
            by_slot.update({r['slot']: r['path'] for r in geometry_review.repair_view_pairs(
                stage.config, stage.data, evidence, extra, out / 'repair_focus')})
        focus = [by_slot[slot] for slot in triggers[:2]]
        previews = [display(path, out / f'focus_{i}.jpg') for i, path in enumerate((focus or room)[:2])]
        decision = _call(stage.config, out / 'consolidated', 'repair', prompt, schema,
                         next(image_pages(previews), []), validate)
        review.update(decision)
        review['limitations'] = list(dict.fromkeys(limits + decision['limitations']))
    write(out / 'review.json', review)
    return review


def inspect_saved(stage, folder, scene, script):
    """Build actual evidence for a saved mesh without rebuilding its geometry."""
    folder, scene = Path(folder), Path(scene)
    evidence = geometry_review.build_evidence(stage.config, stage.data, scene,
        folder / 'review', stage.review_objects, stage.review_slots)
    renders = Path(evidence['placement']).parent.parent
    rendered = read(renders / 'render_manifest.json')
    views = [read(renders / ('slot_%06d/summary.json' % s)) for s in stage.review_slots]
    summary = dict(root_ids=rendered['roots'], views=views, outside_review_views=[], lights=[])
    current = dict(folder=str(folder), scene=str(scene), scene_file=file_record(scene),
        root_ids=rendered['roots'], summary=summary, evidence=evidence,
        images=evidence['images'], script=script, pose_icp=dict(proposals=[]))
    write(folder / 'saved_inspection.json', {k:v for k,v in current.items() if k != 'script'})
    return current


def refresh_pose(stage, current, name):
    """Fit current geometry, select bounded candidates, then inspect the applied scene."""
    if not getattr(stage, 'pose_index', None):
        return current
    out = stage.out / 'pose_refresh' / name
    proposals = pose_icp.prepare(stage.config, stage.data, stage.pose_index, stage.review_objects,
        current['scene'], out / 'fit')
    fits = proposals.get('proposals', [])
    selected = []
    for number, start in enumerate(range(0, len(fits), MAX_IMAGES)):
        cohort = fits[start:start + MAX_IMAGES]
        cards = [dict(index=i, path=display(p['image'], out / f'pose_{start+i}.jpg', overlay=True))
                 for i, p in enumerate(cohort) if p.get('image')]
        # Keep proposals without cards in order alongside their illustrated neighbors.
        batches = list(image_pages(cards)) or [[]]
        first = 0
        for group_index, batch in enumerate(batches):
            end = batches[group_index+1][0]['index'] if group_index+1 < len(batches) else len(cohort)
            group = cohort[first:end]
            first = end
            ids = [p['id'] for p in group]
            eligible = {p['id'] for p in group if p['selectable']}
            brief = [{k:p[k] for k in ('id','fit_frames','held_out','yaw_deg','translation_xy',
                'yaw_ambiguous','pose_checks','selectable') if k in p} for p in group]
            def validate(value):
                geometry_review.validate_findings(value, ids)
                chosen = value['selected_ids']
                if len(chosen) != len(set(chosen)) or any(i not in eligible for i in chosen):
                    raise ValueError('Select distinct eligible current-mesh pose IDs')
                return value
            answer = _call(stage.config, out / ('decision_%02d_%02d' % (number,group_index)),
                'pose', 'Compare original/fitted source silhouettes and multiview point-to-mesh errors. '
                'Select supported pose improvements from eligible IDs; ambiguous facing remains uncertain. '
                'This decision applies only a current-mesh floor-supported translation/yaw. No script edits.\n' +
                json.dumps(brief), POSE_SCHEMA, [card['path'] for card in batch], validate)
            selected.extend(answer['selected_ids'])
    write(out / 'selection.json', dict(selected_ids=selected, proposal_ids=[p['id'] for p in fits],
                                      input_scene=current['scene']))
    if not selected:
        current['pose_icp'] = proposals
        return current
    applied = pose_icp.apply_saved(stage.config, current['scene'],
                                  [p for p in fits if p['id'] in selected], out / 'applied')
    refreshed = inspect_saved(stage, out / 'applied', applied['scene'], current['script'])
    refreshed['pose_application'] = applied
    refreshed['pose_icp'] = proposals
    refreshed['summary']['pose_icp'] = applied['results']
    return refreshed


def _seed(previous):
    result = read(previous)
    if 'geometry' in result:
        result = result['geometry']
    if file_record(result['scene']) != result['scene_file']:
        raise ValueError('Selected source geometry metadata changed')
    if result.get('author_program'):
        program = Path(result['author_program'])
        if result.get('author_program_file') != file_record(program):
            raise ValueError('Selected author program metadata changed')
        return result, program.read_text()
    version = Path(result['geometry_version'])
    record = read(version.parent / 'state.json')['versions'][str(int(version.name[1:]))]
    return result, record['script']


def _placement_history(history):
    """Persist serializable observations, comparing each reviewed candidate."""
    versions, previous = [], None
    for row in history:
        if row.get('placement'):
            issues = geometry_review.placement_issues(read(row['placement']))
            versions.append(dict(version=row['scene'], report=row['placement'],
                                 **geometry_review.placement_recheck(issues, previous)))
            previous = issues
    return versions


def _saved_review(row):
    """Validate the exact saved page acknowledgements and their image metadata."""
    review = row['review']
    manifest_path = Path(review['page_manifest'])
    directory = manifest_path.parent.parent
    manifest = read(manifest_path)
    pages = manifest['pages']
    expected = [page['page_id'] for page in pages]
    if (not pages or len(set(expected)) != len(expected)
            or manifest['required_page_ids'] != expected
            or review.get('reviewed_pages') != expected
            or not review.get('complete_evidence_review')
            or read(directory / 'review.json') != review):
        raise ValueError('Saved review must acknowledge every exact page')
    binding = manifest['binding']
    if (binding['scene'] != row['scene']
            or file_record(row['scene']) != binding['scene_file']):
        raise ValueError('Saved review scene binding changed')
    records = dict(manifest['original_files'])
    records.update(binding['source_files'])
    answers = []
    for page in pages:
        if set(page['images']) != set(page['image_files']):
            raise ValueError('Saved review page image metadata is incomplete')
        records.update(page['image_files'])
        answer = read(directory / (page['page_id'] + '.json'))
        if answer.get('inspected') is not True:
            raise ValueError('Saved review page was not inspected')
        repair_ids = answer.get('repair_ids', [])
        if len(set(repair_ids)) != len(repair_ids) or not set(repair_ids) <= set(page['object_ids']):
            raise ValueError('Saved page repair IDs differ from its objects')
        answers.append(answer)
    for path, expected_file in records.items():
        if file_record(path) != expected_file:
            raise ValueError('Saved review image metadata changed: ' + path)
    geometry_review_pages.validate_acknowledgements(pages, answers)
    ids = [obj['id'] for obj in binding['objects']]
    coverage = {identity: [p['page_id'] for p in pages if identity in p['object_ids']] for identity in ids}
    if (len(set(ids)) != len(ids) or any(not v for v in coverage.values())
            or manifest['object_pages'] != coverage
            or {i for p in pages for i in p['object_ids']} != set(ids)):
        raise ValueError('Saved pages do not cover the exact object inventory')
    geometry_review.validate_findings(review, ids)
    return ids


def recover_saved(config, previous_result, completed_geometry_out, new_out, root, *, selected_revision=None):
    """Publish a completed continuation from receipts, without executing any stage.

    All reviewed revisions remain in history and consume their authored budget,
    including revisions after an explicitly selected earlier complete candidate.
    """
    from aha3d.video_input.fixed_inputs import load_inputs
    from aha3d.video_input.fixed_selection import select_views

    root, out = Path(root).resolve(), Path(new_out).resolve()
    previous, completed = Path(previous_result).resolve(), Path(completed_geometry_out).resolve()
    if out == completed or out.is_relative_to(completed) or completed.is_relative_to(out):
        raise ValueError('Recovery requires a distinct output outside the completed producer')
    parent, seed_script = _seed(previous)
    data = load_inputs(config['frames'], config['cameras'])
    if data.binding != parent['input_binding']:
        raise ValueError('Recovery RGB/cameras differ from the parent input binding')
    binding = read(completed / 'resume_binding.json')
    if (binding['previous'] != str(previous) or binding['previous_file'] != file_record(previous)
            or binding['scene'] != parent['scene'] or binding['scene_file'] != parent['scene_file']):
        raise ValueError('Completed continuation parent metadata/binding changed')
    saved_inputs = load_inputs(binding['config']['frames'], binding['config']['cameras'])
    if saved_inputs.binding != data.binding:
        raise ValueError('Completed continuation input binding differs')
    history_path = completed / 'continuation_history.json'
    history = read(history_path)
    rows = history['revisions']
    prior, added, limit = history['parent_repairs'], history['added_repairs'], history['repair_limit']
    if (any(type(v) is not int or v < 0 for v in (prior, added, limit))
            or prior != parent.get('repair_count', 0) or limit != parent.get('repair_limit', 3)
            or prior + added > limit or [r['revision'] for r in rows] != list(range(added + 1))):
        raise ValueError('Completed continuation repair history/budget is inconsistent')
    if rows[-1]['review'].get('repair') and prior + added < limit:
        raise ValueError('Continuation has unfinished authorized repair rounds')
    chosen = added if selected_revision is None else selected_revision
    if type(chosen) is not int or not 0 <= chosen <= added:
        raise ValueError('Selected revision is absent from completed history')
    # Validate every page, even when visual selection rolls back a later repair.
    reviewed_ids = [_saved_review(row) for row in rows]
    objects = parent['objects']
    observed = {o['id'] for o in objects}
    for row in rows[:chosen]:
        if row['review'].get('objects'):
            objects = row['review']['objects']
            observed.update(o['id'] for o in objects)
    selected = rows[chosen]
    scene = Path(selected['scene'])
    state = read(completed / 'state.json') if added else dict(versions={})
    authored = (read(completed / 'seed/saved_inspection.json') if chosen == 0
                else state['versions'][str(chosen)])
    if file_record(authored['scene']) != authored['scene_file']:
        raise ValueError('Associated authored geometry metadata changed')
    script = seed_script if chosen == 0 else authored['script']
    pose = selected.get('pose_application')
    if pose:
        if (pose['scene'] != str(scene) or pose['binding']['scene'] != authored['scene']
                or pose['binding']['file'] != authored['scene_file']):
            raise ValueError('Selected pose is not bound to its authored version')
        for path, record in pose['files'].items():
            if file_record(path) != record:
                raise ValueError('Selected pose output metadata changed: ' + path)
        current = read(scene.parent / 'saved_inspection.json')
        camera = pose['camera']
    else:
        current = authored
        camera = parent['camera'] if chosen == 0 else str(Path(authored['folder']) / 'camera.json')
    actual = current['root_ids']
    if (current['scene'] != str(scene) or file_record(scene) != current['scene_file']
            or len(set(actual)) != len(actual) or set(actual) != set(reviewed_ids[chosen])
            or set(actual) != {o['id'] for o in objects} or not observed <= set(actual)):
        raise ValueError('Selected scene/inventory lost prior observed IDs or differs from reviewed objects')
    evidence = current['evidence']
    if (evidence['scene'] != str(scene) or evidence['scene_file'] != current['scene_file']
            or evidence.get('placement') != selected.get('placement')):
        raise ValueError('Selected evidence does not bind the reviewed scene/placement')
    review = selected['review']
    recovery_binding = dict(previous=str(previous), previous_file=file_record(previous),
        completed_geometry_out=str(completed), history_file=file_record(history_path),
        selected_revision=chosen, scene=str(scene), scene_file=file_record(scene),
        camera=str(camera), camera_file=file_record(camera), input_binding=data.binding)
    if out.exists() and any(out.iterdir()):
        if (not (out / 'geometry_result.json').is_file()
                or read(out / 'recovery_binding.json') != recovery_binding):
            raise ValueError('Recovery output is occupied; use a distinct output')
        result = read(out / 'geometry_result.json')
        for key in ('scene', 'camera', 'author_program'):
            if file_record(result[key]) != result[key + '_file']:
                raise ValueError('Published recovery output metadata changed')
        return result
    final = out / 'final'
    final.mkdir(parents=True)
    from aha3d.blender.portable_paths import publish_scene
    publish_scene(config['runtime']['blender'], scene, final / 'scene.blend')
    shutil.copy2(camera, final / 'camera.json')
    program = out / 'selected_program.py'
    program.write_text(script)
    # Keep the producer history unmodified and retain its exact semantic receipts.
    write(out / 'continuation_history.json', history)
    write(out / 'placement_review.json', dict(versions=_placement_history(rows),
        selected_revision=chosen, selected_scene=str(scene), selected_report=evidence.get('placement')))
    write(out / 'recovery_binding.json', recovery_binding)
    result = dict(parent, scene=str(final / 'scene.blend'), scene_file=file_record(final / 'scene.blend'),
        camera=str(final / 'camera.json'), camera_file=file_record(final / 'camera.json'), objects=objects,
        repair_count=prior + added, repair_limit=limit, added_repair_count=added,
        parent_geometry=str(previous), geometry_version=current['folder'], selected_revision=chosen,
        review_slots=select_views(data, int(binding['config'].get('review_views', 12))),
        review_recheck_slots=review.get('rechecked_slots', []), repair_trigger_slots=review.get('trigger_slots', []),
        findings=review['findings'], limitations=review['limitations'],
        remaining_repair_ids=review['remaining_repair_ids'], scene_findings=review['scene_findings'],
        review_page_manifest=review['page_manifest'], complete_evidence_review=True,
        continuation_history=str(out / 'continuation_history.json'),
        recovered_from=str(completed), recovery_binding=str(out / 'recovery_binding.json'),
        source_fidelity='unaccepted', reference_reinferred=False, inventory_recreated=False,
        depth_review={k:v for k,v in evidence.get('depth_review', {}).items() if k != 'brief'},
        placement_review=str(out / 'placement_review.json'),
        placement_report=evidence.get('placement'),
        pose_icp=pose.get('results', []) if pose else [],
        pose_history=[r['pose_application'] for r in rows if r.get('pose_application')],
        author_program=str(program), author_program_file=file_record(program), finished_at=now())
    if chosen and 'object_assets' in binding['config']:
        result['object_assets'] = binding['config']['object_assets']
    write(out / 'geometry_result.json', result)
    return result


def resume(config, previous, out, root):
    raise NotImplementedError('Legacy fixed_geometry resume has been removed; use agent_geometry')
