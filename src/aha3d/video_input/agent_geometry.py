"""Direct first authoring and an agent-selected sequence of atomic room tools."""
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import json
import os
import uuid
import subprocess
import tempfile
from threading import Event
import time
from pathlib import Path

import numpy as np

from aha3d.oss_config import DEFAULT_COVERAGE_MODE, DEFAULT_PARALLEL_WORKERS, DEFAULT_REFINEMENT_ROUNDS, geometry_feedback
from aha3d.engine import evidence
from aha3d.engine.budget import BudgetStop, acp_usage
from aha3d.engine.decision import (
    AuthenticationRequired, DecisionError, PendingDecision, PermissionDenied, RESUMABLE_STOPS, STRING, Thread, array,
    strict_object, _finite_json_float,
)
from aha3d.io import file_record, lock, read, write, write_frozen
from aha3d.owned_process import cancel_event
from aha3d.video_input import agent_inbox, agent_policy, agent_tools, source_inventory, material_geometry_feedback as feedback
from aha3d.video_input import refinement_workflow as workflow
from aha3d.video_input import refinement_session as session, refinement_runtime as runtime
from aha3d.video_input import coverage_conversation, coverage_dispatch, coverage_queue, diagnostic_worker, refinement_context
from aha3d.video_input.fixed_inputs import load_inputs
from aha3d.video_input.fixed_selection import overview
from aha3d.video_input.frames import spread
from aha3d.video_input.quick_review import review_cache
from aha3d.video_input.survey import Survey, render_sections

OPERATION_RULES_VERSION = 'atomic_tools_v26_reaudit'

OPERATIONS = (*agent_tools.OPERATIONS, *workflow.OPERATIONS, *session.OPERATIONS, 'update_inventory', 'update_coverage', 'dispatch_coverage', 'sync_workflow', 'stop_partial')


class _RecoveredTerminalFailure(RuntimeError):
    pass


def operation_schema(parallel):
    role_ops = [op for op in OPERATIONS if parallel or op != 'dispatch_coverage']
    return strict_object(dict(operation=dict(type='string', enum=role_ops),
                              arguments_json=STRING, observations=array(STRING), findings=array(STRING)))


RULES = '''Build one editable static room across calibrated views. Preserve camera keys and world alignment.
Use the shell working frame, scale 1 and stable semantic IDs. One root per independently placeable object.
Model real shapes and ordinary colors/lights. Model artwork and screens with one plain image face; leave imagery to appearance. Join trim with miters or non-overlapping butt joints. No photo billboards.
Use source_views.json for native photos and cameras. Predicted depth and projections are uncertain.
Return one operation with arguments_json, concise observations and unresolved findings. Stay below 24k characters.
Use create_scene or edit_scene with a build(ctx) script_path, or adopt_scene for a saved copy.
In parallel coverage, include any shell_aliases with create_scene, then begin_refinement and dispatch_coverage before serial local edits.
In Round 1 align positions, footprints and heights before marking roots accepted or fixed. Workbench pairs alone can hide shifts.
Before accepting major furniture, doors, appliances or edits, match calibrated X-rays to source photos within ~3–5 px across complementary views.
Check silhouettes, structural corners, drawer/panel gaps, profiles, legs, rims and orientation. Fix or flag visible offsets >5 px.
Pair X-rays with the signed depth error map. Look for gradients from depth or rotation errors and check white rims (>= +80 mm) for missing foreground.
Use quick_review action=sections for complementary X-ray disagreement >5 px, aligned contours with |signed depth residual| >50 mm, tight clearances or bedding layers.
Where evidence is weak or surfaces are dark and reflective, preserve uncertainty if speculative geometry worsens depth across views.
In Round 2+ re-audit all zones, including accepted roots. Prioritize unresolved issues, missing objects/details and remaining offsets.
Use compare_depth {candidate,before?,stride?:2} for room triage.
For a calibrated contour use inspect_xray {candidate,slots,object_ids?,crop?}. Slots are zero-based.
diagnose {candidate,object_ids?|group_ids?|bbox?,before?,slots?,modalities?,per_object?} returns
V5b X-rays and signed optical Z (+ farther / − nearer). A group or world XYZ box is context only.
Valid modalities are xray, signed_depth and rgb. Example per_object: {"root_id": {"slots": [0], "modalities": ["xray", "rgb"]}}.
Request rgb for omissions and color regressions. Explicit pose:true requests ICP. Never infer contact from projection.
For edits use diagnostic_decision {decision:"trigger",reason,object_ids,modalities?} or {decision:"skip",reason}.
Skip still reports impact and contacts.
Inspect dense groups with close-up preview_compare and contact_report. Fix or record severe gaps and penetrations.
update_coverage {candidate,dispositions:[{id,status:"fixed"|"accepted"|"deferred",issue,reason}],close:true}.
Use render_views {candidate,slots} for neutral Workbench pairs, up to 12 slots per request. Finish requires
all pages of each cited receipt delivered for the exact selected candidate. finish {candidate,render_receipts,limitations}.
Use stop_partial {candidate?,reason} for incomplete work. Only dispatch_coverage can launch workers.'''


REFERENCE = '''Declare stable roots with only id, semantic_class, name (no mandatory boxes).
Build script: def build(ctx), globals bpy,np,math,random,Vector,Matrix,Euler,root(identity,semantic_class),
attach(obj,parent),box(name,location,dimensions,material=None,target=None,edge=.008,**semantics),make_material(name,spec),
area_light(name,position,target,energy,size),place_asset(identity,**kwargs),tag_root,tag_surface,furniture_frame,
place_on_support(root,support,feet=[foot]),flush_to_wall(root,wall,inward_world_normal),pillow_craft(ctx,item),cloth_drape(ctx,item),
part_clearance(subject,target),support_height(support,xy) in world meters.
ctx.scene,K,c2w,size,photo,frames,cameras are available. Use root(identity,semantic_class) for existing roots in edits.
Scripts may import helpers, read/write files, render and save distinct outputs. Preserve source calibration
and saved inputs. Use script_path for reusable build(ctx) files; the host snapshots the executed source.
When sections are supplied, read wall-to-front distances before create_scene (10 cm grid, labels every 50 cm).
Axes are world coordinates unless marked Shell parts (use world_from_parts). For a custom world slice,
set geometry to the Path containing operations.md and run
from aha3d.video_input.quick_review import review_cache
from aha3d.video_input.survey import Survey, render_sections
from aha3d.io import read
context = read(geometry/"decisions/reconstruction_context.json")
s = Survey.open(context, scratch=review_cache(context, geometry/"diagnostic_frames/review")/"survey")
render_sections(s.section_points(), geometry/"custom_sections", bands=[("Z", 0.4, 0.6)])
Operation arguments (encode an object as arguments_json; paths returned by host must be used exactly):
dispatch_coverage (parallel coverage mode only): {candidate,groups?:integer}. During an active episode,
choose 1..{parallel_workers} zones. Dispatch all remaining zones or limit the batch with groups.
For direct work, consolidate the remaining IDs into one group with update_coverage(groups=...).
Use parallel workers freely for a whole-scene recheck or repartition with update_coverage(groups=...).
Inspect the merged revision, child dispositions, failures and cross-group seams. Open groups stay together.
update_coverage: {candidate,dispositions?:[{id,status:"fixed"|"accepted"|"deferred",issue,reason}],close?:true,
 finish?:true,reason?:string,groups?:[[remaining assigned IDs],...]}. Work through coverage.assigned on the current verified revision.
Only coverage workers may opt into finish=true with close=true. The top-level reason requires finish=true.
For accepted contacts identify the pair and source basis in issue/reason. The disposition only covers that issue.
To supersede a deferred finding on a reopened root, reuse its exact issue text.
Closing requires a disposition per assigned ID. Only review_objects records evidence-backed audit judgments.
Each episode must close at least one coverage group before end_refinement/finish unless the queue is exhausted.
Include each remaining ID exactly once when repartitioning. Keep active targets in each cluster together. Other cluster members are read-only context.
Read coverage_queues[candidate].groups and .clusters in agent_state.json.
Closing retains this revision and advances within the same episode. To undo a group's attempt, select_candidate
with coverage.working_parent. abort_refinement rolls back the entire episode. Use stop_partial for interrupted work.
update_inventory: {upsert?:[{id,name?,semantic_class?,region?,source_slots?,observation?,
 status?:"observed"|"uncertain"|"excluded",model_root_ids?:[actual root IDs]}],remove?:[source IDs],uncertainties?:[strings]}.
Upsert changes only supplied fields. Add, remove, split, merge or reclassify source observations
at any time, including after the repair budget. model_root_ids defaults to [id]; correct it for
renamed/split/grouped model roots, or use [] for an unmodeled item. This changes the list, not geometry.
Automatic coverage lists possible omissions, not proven absence: root presence is not visual fidelity.
Default inventory feedback contains changes only, with abbreviated examples and paths to full details.
No notification means no inventory/correspondence change, not that geometry has passed visual review.
Read any or all source objects, views and evidence from those files/native tools as useful; no quantity limit.
Workflow snapshots and deltas reflect your role. Read the full candidate audit and coverage dispositions
in agent_state.json as needed. If a delta's base_version is missing from context (for example
after compaction), read its snapshot or return sync_workflow:{} to receive a fresh snapshot.
Unchanged workflow is silent; pending/unreviewed roots never mean visually accepted.
quick_review action=inspect_objects (roots or bbox, optional k=3) uses Survey.best_views to auto-pick the k best complementary views and crop to the targets.
For many frames, pick views directly with s.best_views(xyz_or_bounds, k=5). Use inspect_xray for explicit slots.
Across complementary views, match calibrated V5b X-rays to source photos within ~3–5 px. Check silhouettes, drawer/panel gaps, profiles, legs, rims and orientation.
Fix or flag visible offsets >5 px. Check the first X-ray's paired signed depth error map for gradients from depth or rotation errors.
Badges show local medians in mm. Check white-rimmed regions (>= +80 mm) against RGB for missing foreground.
Use quick_review action=sections (roots or bbox, optional slot) for world-axis plan and elevation on a 10 cm grid.
Check front-to-side corners, feet and tops from useful angles alongside preview_compare crops. Recheck after moving objects.
create_scene: {script?:Python,script_path?:absolute_path,objects:[{id,semantic_class,name}],slots?:[prepared slot]}.
To promote a matching scratch_build or compare_candidate result, include scratch_candidate (candidate.json path)
with create_scene or edit_scene. Keep script, declarations and slots identical (default [0]). Mismatches rebuild.
ctx.version identifies the input revision ("initial" or the parent candidate ID).
For adopt_scene submit the scratch .blend directly for native verification and copying.
Include optional shell_aliases:{source_id:[shell_root_ids]} with create_scene for unmapped structural observations of the same kind. Use update_inventory for mixed surfaces or revisions.
For create_scene, edit_scene and adopt_scene, objects_path may replace objects. Supply a JSON list in the current task output directory.
On edit_scene and adopt_scene, omit objects to inherit parent declarations and drop edit_scope.remove roots automatically.
Supply add_objects:[{id,semantic_class,name,source_slots?,observation?,region?}] for edit_scope.add roots and update_objects:[{id,semantic_class,name}] for renamed or reclassified roots.
adopt_scene: {candidate,scene,edit_scope,objects?}. scene is a separate saved .blend.
edit_scene: {candidate,edit_scope,instructions?,script?:Python,script_path?:absolute_path,objects?}. Supply one script source.
edit_scope takes targets, neighbors?, add?, remove?, reclassify?, components?, structural?. Use structural:true for shell edits.
After submission the host checks candidate integrity and reports the affected scope. Selected diagnostics return X-ray/depth/RGB feedback.
Unaffected object reviews inherit original provenance through the existing sampled change report;
changed/affected roots need fresh review. Inherited images/proposals remain historical.
Diagnostic failures never prevent another correction or selecting a valid earlier revision.
Depth and RGB errors are reference diagnostics, not GT or automatic rollback/acceptance.
read_source_view: {frames:[original zero-based video indices]} returns native RGB, including outside
prepared slots when the original bound video exists. Extra frames have no predicted depth.
render_views: {candidate,slots:[prepared slots],style?:"clay"|"material",engine?:"workbench"|"cycles"|"eevee",diagnostic_mode?:"material"|"gray",samples?:8,percent?:100}.
Default style=clay is the fixed Workbench geometry diagnostic, using authored base colors or optional gray;
it does not evaluate shaders/lighting and Workbench AA is fixed.
For authored textures and lighting choose style=material, engine=cycles (admitted GPU, default) or eevee (explicitly configured hardware GPU GL).
Material previews preserve source cameras and authored color settings and include resized reference photos.
For texture extraction and fine detail, crop native photos from source_views using native intrinsics.
Show the relevant crop for inspection. Request a full native frame with read_source_view when needed.
Do not supply diagnostic_mode for a material preview. Material preview receipts inform edits but cannot replace
the neutral Workbench render receipts required by geometry finish. Both paths preserve the saved source scene.
build_object_context: {objects:[{id,semantic_class,name,furniture,observation,photo_boxes:[{slot,bbox_xyxy}]}]}
runs SAM3 only on requested objects/boxes. Boxes use native source pixels. The initial inventory
does not automatically run segmentation; build detailed source context only as useful.
read_context: {object_context,source_id,fields:["rgb","points","cameras"],slots?,offset?,limit?,
 include_supported?:false,review_all_objects?:false}. RGB/mask/depth together return compact cards.
include_supported adds declared and plausible support-related objects (unverified hypotheses).
review_all_objects additionally includes unknown/outside group members; requires include_supported.
fit_shell: {object_context,proposal?}; measured structural evidence/proposal only, no implicit editing.
For feature lines use inspect_xray {candidate,slots,mode:"edges",edge_angle_degrees?:25}. For hidden lines use
inspect_xray: {candidate,slots,mode:"object",object_ids,edge_angle_degrees?:25,
 targets?:[{id:"tool-local target ID",root_id:"stable semantic root",object_names?:["exact evaluated names"]}],
 display?:"joint"|"single"|"focus",focus?:"target ID",roi_boxes?:[{slot,bbox_xyxy}]}.
Omit object_names for a complete root; exact names select only those root-scoped subobjects.
joint shows all targets together. single shows only focus (required when multiple targets).
focus shows focus features with other targets as faint contour context only. Color identifies the target;
solid=model-visible; dashed=model-hidden (self or other); bold=projected contour; faint gray=context only.
include_rgb_errors:true also returns image_errors: matched plain material-color renders versus source RGB,
MSE/RMSE/MAE/PSNR per requested view and explicit ROI. X-ray overlays themselves are never scored.
Subobject evidence addresses the selected components; describe remaining uncertainty. Visibility is evaluated model geometry, not source GT.
The angle is a feature-edge threshold in degrees. For smooth objects with no retained feature edges,
request a lower angle or 0 for explicitly labeled full evaluated wireframe, including tessellation.
suggest_views: {candidate,object_ids,slots?:[candidate slots],count?:2}; visible-area ranking and
complementary cameras, no image attachments or geometry changes. Unavailable roots remain explicit.
compare_depth: {candidate,slots,before?:candidate,roi_xyxy?,ranked?:true,visual?:false}; predicted depth consistency.
Choose pose:true on a diagnostic trigger to request ICP using source masks/depth and a labeled authored support-plane hypothesis. Default motion
is support-plane translation+yaw, preserving current normal offset/tilt. Read before/after depth and
RGB MSE/PSNR, proposed motion and regressions; apply_pose_fit is YOUR explicit choice, never automatic.
Missing points, failed fitting or worse errors are feedback, not permission gates for further edits.
inspect_basis {candidate}. inspect_coarse {candidate,slots,before?}. review_coarse {candidate,evidence_receipts?,findings?,resolved_findings?}.
query_repair_priorities {candidate,evidence_receipt,fields?,offset?,limit?} uses inspect_coarse.
propose_object_views {candidate,object_ids:[one_root],offset?,limit?,ranking_receipt?}.
query_object_evidence {candidate,evidence_receipt,object_ids?,fields?} uses diagnose. Fields include summary, metrics, catalog, images, icp, transforms.
review_objects {candidate,objects:[{id,reason,evidence_receipts,checks}]} uses delivered individual diagnose visuals.
Rate each of shape, placement, neighbors, source_alignment as supported, issue or uncertain.
check_placement: {candidate,options?:{physics:"off"|"auto"},object_ids?:[distinct known IDs]}.
Automatic placement counts pair issues once. See each audit row for partners, sampled depth and support.
After creation and edits the source inventory coverage rows include measured support gaps by model root,
supporting object, millimetres and source slots. projected_slots are model-visible source cameras. Gap measurements are available when evaluating contacts.
Use the report to plan repairs. Suspected collisions do not block edits.
physics:auto runs a disposable gravity simulation and saves candidate-bound world-transform proposals
for eligible roots; unsupported shapes stay explicitly skipped. Proposals never alter the source.
Inspect source/X-ray before adopting any simulated pose through an ordinary declared edit and feedback.
object_ids requests selected top/front/side geometry projections and support details, not contact proof.
inspect_pose_contacts: {candidate,object_ids:[target root,support root],selection?:"support_candidates"|"all",offset?:0,limit?:12}.
Read actual evaluated face candidates first. Each gives exact object_name, root matrix, point/normal
in root-local AND world coordinates, area and outer_supporting_plane flag; page with next_offset.
Choose the contact face/support from this evidence, or review and adjust the automatic plane hypothesis.
propose_pose_fit: {candidate,object_context,targets:{source_id:root_id},slots,contact_receipts:[bound catalog receipt paths],constraints:{target_root_id:{
 plane:{origin:[worldXYZ],normal:[worldXYZ]}, contact:{surface_id:"selected target catalog surface",object_name:"exact target mesh name",
 point_local:[root-local XYZ],normal_local:[root-local outward face normal]},
 support:{root_id:"actual separate support root",reference:"selected support catalog surface_id"},
 rationale:"why this contact and plane",mode:"lock_current_offset"|"align_contact",allow_rotation?:true,
 max_translation?:0.22,max_rotation_deg?:30}}}. Constraint declaration is mandatory for every target.
Inspect target/support catalog details as needed; contact_receipts must bind
this exact candidate. Select their surfaces; your anchor may vary on that same actual face and
your plane origin on that selected support plane. Select monitor base/desktop, AC back/wall, etc. Plane normal points out of
support toward the target. Contact anchor/normal must match an actual outer face of the complete
assembly. Do not infer a floor for props/fixtures. lock_current_offset preserves the current signed
normal offset and contact-normal angle. align_contact explicitly aligns outward face normal to
-plane.normal and anchors that face to the selected plane before the in-plane fit.
Default motion is in-plane translation plus yaw about the support normal (default30 degrees, at most180).
allow_rotation:false locks yaw (max_rotation_deg defaults to 0). No scale fit, camera move or
implicit normal-axis translation. Returned proposal/preview is not applied, GT or acceptance.
Review source/pose/contact/collision evidence; apply_pose_fit is a separate explicit action.
apply_pose_fit: {candidate,fit_receipt,proposal_ids,edit_scope:{targets:[fitted root IDs]}}; saves a new candidate needing new render review.
propose_pose_fit automatically returns before/after source-image errors for each selectable proposal
on a separate preview copy. No formal candidate is changed. These are Workbench color diagnostics,
not final lighting/shader scores. Lower error alone does not prove correct contact, geometry or visibility.
finish: {candidate,render_receipts:[paths],limitations:[strings]}. Cite render receipts you actually
received for the exact selected candidate. State remaining findings; finish records model review,
never formal scene acceptance. Final review must refer to the exact selected revision; partial results retain explicit gaps.
stop_partial: {candidate?,reason}. Preserve a saved candidate without claiming completed review when
source contradictions, exhausted refinement rounds or unavailable evidence prevent completion.
'''


def _page(state, pending, limit, *, deferred=False):
    """Plan without consuming. Only a completed decision advances the queue."""
    queue = state.setdefault('display_queue', [])
    notes = []
    while True:
        try:
            # Keep reporting missing generated previews when a new receipt displaces a page.
            head = queue[0] if queue else None
            if pending and not deferred and head and head['receipt'] != pending and head['remaining']:
                owner = head['receipt']
                preview = Path(head['remaining'][0])
                if preview.is_relative_to(Path(owner).parent):
                    preview.stat()
            if pending:
                owner = pending
                _prioritize_receipt(state, queue, pending)
            if deferred or not queue:
                return [], ''.join(notes)
            owner = queue[0]['receipt']
            images, note = _receipt_page(queue, limit)
            return images, ''.join(notes) + note
        except FileNotFoundError as error:
            # Only recover generated previews of the receipt being accessed.
            if not error.filename or Path(error.filename).suffix.lower() not in ('.png', '.jpg', '.jpeg'):
                raise
            missing = Path(error.filename).resolve()
            if not missing.is_relative_to(Path(owner).resolve().parent):
                raise
            queue[:] = [item for item in queue if item['receipt'] != owner]
            if pending == owner:
                pending = state['pending_receipt'] = None
            notes.append('\n' + json.dumps(dict(status='unavailable', receipt=owner,
                reason=f'Missing generated image {missing}. Request fresh evidence.')))


def _prioritize_receipt(state, queue, pending):
    for i, item in enumerate(queue):
        if item['receipt'] == pending:
            queue.insert(0, queue.pop(i))
            break
    else:
        receipt = agent_tools.verify_receipt(pending)
        prior = state['delivered_receipts'].get(pending, {}).get('images', [])
        remaining = [p for p in agent_tools.images(receipt) if p not in prior]
        if remaining or pending not in state['delivered_receipts']:
            queue.insert(0, dict(receipt=pending, remaining=remaining))


def _receipt_page(queue, limit):
    item = queue[0]
    receipt = agent_tools.verify_receipt(item['receipt'])
    images = next(evidence.pages(item['remaining'], limit=limit), [])
    total = len(agent_tools.images(receipt))
    shown = total-len(item['remaining'])+len(images)
    return images, f"\n{receipt['operation']} {item['receipt']} shown {shown}/{total}, queued receipts {len(queue)-1}."


def _credit(state, attached, number, conversation):
    queue = state.get('display_queue', [])
    if not queue:
        return
    item = queue[0]
    path = item['receipt']
    shown = runtime.delivered_images(item['remaining'], attached)
    if item['remaining'] and not shown:
        return
    prior = state['delivered_receipts'].get(path, {}).get('images', [])
    images = list(dict.fromkeys(prior+shown))
    state['delivered_receipts'][path] = dict(turn=number, images=images, conversation=conversation)
    runtime.delivered(state, path, images)
    item['remaining'] = [p for p in item['remaining'] if p not in shown]
    if not item['remaining']:
        queue.pop(0)


def validate_action(value):
    if not isinstance(value, dict) or value.get('operation') not in OPERATIONS:
        raise ValueError('Select one known operation')
    args = json.loads(value['arguments_json'], parse_float=_finite_json_float, parse_constant=_finite_json_float)
    if not isinstance(args, dict): raise ValueError('arguments_json must encode an object')
    if value['operation'] == 'create_scene' and 'edit_scope' in args and not isinstance(args['edit_scope'], dict):
        raise ValueError('edit_scope must be an object')
    if any(not isinstance(value.get(k), list) or any(not isinstance(x, str) for x in value[k])
           for k in ('observations', 'findings')):
        raise ValueError('Use concise string observations and findings')
    return dict(value, arguments=args)


def _load_objects_path(request, out, decision_name):
    if 'objects' in request:
        raise ValueError('Supply objects or objects_path once')
    if 'add_objects' in request or 'update_objects' in request:
        raise ValueError('Supply either objects_path or incremental add_objects/update_objects, not both')
    snapshot = out / 'decisions' / (decision_name + '_request.json')
    if snapshot.is_file():
        return read(snapshot)
    request = dict(request)
    declaration_path = (out / request.pop('objects_path')).resolve()
    declaration_path.relative_to(out.resolve())
    request['objects'] = read(declaration_path)
    write(snapshot, request)
    return request


def source_view_index(config, data, out):
    from aha3d.json_query import command as json_command
    view_index = out / 'source_views.json'
    if not view_index.exists():
        write(view_index, dict(size_wh=list(data.size), frames=[dict(slot=i, source_frame=f['source_frame'],
            path=f['path'], K=data.K(i).tolist(), c2w=data.pose(i).tolist()) for i,f in enumerate(data.frames)]))
    return dict(path=str(view_index), count=len(data.frames),
        query=json_command(view_index, '/frames', ['slot','source_frame','path'], python=config['runtime']['python']),
        detail_query=json_command(view_index, '/frames/0', ['slot','source_frame','path','K','c2w'], python=config['runtime']['python']),
        note='Replace /frames/0 with any prepared slot; these are exact native source paths, not a directory search. Reuse the returned slot/frame/path map across stages; query a missing detail instead of printing it again. --all returns all rows.')


def initial_evidence(config, data, out, reviewer=None):
    slots = spread(data.manifest, min(2,int(config.get('agent_initial_views', 2))))
    overview_slots = spread(data.manifest, min(24,int(config.get('agent_overview_views', 24))))
    native = getattr(reviewer, 'state', {})
    from PIL import Image
    supplied = agent_policy.supplied_images(native)
    sheets, previews, previous = [], [], []
    for i in range(0, len(overview_slots), 12):
        path = out/f'locator_{i}.jpg'
        if not path.exists():
            with Image.open(overview(data, overview_slots[i:i+12], out/f'overview_{i}.jpg')) as im:
                im.thumbnail((960,585), Image.Resampling.LANCZOS)
                evidence.display(im, path)
        if str(path.resolve()) not in supplied:
            sheets.append(str(path.resolve()))
    for slot in slots:
        path = out/f'source_preview_{slot}.jpg'
        if not path.exists():
            with Image.open(data.frames[slot]['path']) as im:
                im.thumbnail((960,960), Image.Resampling.LANCZOS)
                evidence.display(im, path)
        if str(path.resolve()) in supplied:
            previous.append(slot)
        else:
            previews.append(dict(slot=slot, path=str(path.resolve()), role='preview'))
    reference = dict(path=config.get('reference'), interpretation='Predicted approximate geometry, not GT')
    if config.get('reference') and not hasattr(data, '_reference_bounds'):
        with np.load(config['reference'], allow_pickle=False) as archive:
            vertices = archive['vertices']
            mask = np.isfinite(vertices).all(1)
            if 'measurement_valid' in archive: mask &= archive['measurement_valid'].astype(bool)
            if 'layer' in archive: mask &= archive['layer'] == 0
            data._reference_bounds = np.percentile(vertices[mask], [2, 98], axis=0).tolist() if mask.any() else None
    if getattr(data, '_reference_bounds', None):
        reference['bounds_percentile_2_98'] = data._reference_bounds
    source_views = source_view_index(config, data, out)
    payload = dict(source_views=source_views, task_instructions=config.get('task_instructions'), source_video=data.manifest.get('source'), source_frame_count=data.manifest.get('source_frame_count'),
                   source_size_wh=list(data.size), reference=reference,
                   initial_views=previews,
                   image_order=['locator']*len(sheets)+[f"preview slot {v['slot']}" for v in previews])
    if previous:
        payload['previously_supplied_slots'] = previous
    return payload, [*sheets, *[v['path'] for v in previews]]


def selection_findings(state, selected):
    quality = workflow.quality_findings(state, selected)
    evidence=session.initialize(state)['evidence'].get(selected,{})
    if evidence.get('status')!='computed_with_availability':
        quality.append(dict(status='uncertain',reason='Visual/depth diagnostics unavailable or not computed'))
    return quality


def check_refinement_coverage(config, state, candidate, record, *, finishing):
    """Validate the proposed endpoint and return a partial-finish reason at the episode cap."""
    q = coverage_queue.refresh(state, candidate, record)
    s = session.initialize(state)
    active = s['active_episode']
    if state.get('coverage_assignment'):
        if coverage_queue.current(q) or (active is not None and q['last_closed_episode'] != active):
            raise ValueError('Close the assigned group before ending worker refinement')
        return
    if config.get('_material_return'):
        return
    pending, persistent = coverage_dispatch.round_target_sets(state, candidate)
    episodes = session.completed_episode_ids(state, candidate)
    episode = active if active is not None else next(reversed(episodes), None)
    if active is None and not finishing:
        return
    if episode is not None and episode >= 1:
        if q.get('reopened_episode') != episode:
            raise ValueError(f'Round {episode + 1} requires reopening coverage on this revision.')
        persistent |= q['effort'].keys() & set(q['required_roots'])
    if (pending or persistent) and active is not None and q['last_closed_episode'] != active:
        raise ValueError('Close at least one coverage group on the selected revision in this episode '
                         'before ending it, or use stop_partial with the unresolved reason')
    limit = config.get('max_refinement_rounds')
    if pending and limit and len(s['episodes']) >= limit:
        if active is not None:
            raise ValueError('Close the pending coverage groups before ending the final round. '
                             'Dispatch remaining groups as needed or use stop_partial.')
        return 'Started episode budget exhausted with pending coverage groups on this candidate.'
    if episode is not None and episode >= 1:
        missing = sorted(i for i in persistent if q['closed_episodes'].get(i) != episode)
        if missing:
            raise ValueError(f'Round {episode + 1} still needs review of {", ".join(missing)} on this revision. '
                             'Select a reviewed revision or use stop_partial.')
        if q['effort'] and episode not in q['closed_episodes'].values():
            raise ValueError(f'Round {episode + 1} needs a coverage group reviewed on this revision. '
                             'Select a revision from the current re-audit or use stop_partial.')
    if not finishing or (not limit and active is None):
        return
    # An active episode will select this candidate only after finish passes every check.
    completed = len(episodes) + int(active is not None)
    if limit and completed < limit:
        progress = f'Completed {completed} of {limit} refinement rounds on this candidate lineage.'
        if active is not None:
            raise ValueError('Ending this episode would leave more rounds to review. Use end_refinement first.')
        if len(s['episodes']) < limit:
            raise ValueError(progress + ' Use begin_refinement to review the remaining targets.')
        if all(e['status'] == 'selected' for e in s['episodes']):
            raise ValueError(progress + ' Select the reviewed revision or use stop_partial.')
        return progress + ' Started episode budget exhausted.'
    if pending:
        raise ValueError('Close the pending coverage groups on this candidate before finishing.')


def finish(request, state, data):
    workflow.validate(state, 'finish', request, data)
    selected = request['candidate']
    if selected not in state['candidates']:
        raise ValueError('Select a candidate saved by this conversation')
    record = agent_tools.candidate(selected, data)
    paths = request.get('render_receipts', [])
    if not paths or len(paths) != len(set(paths)):
        raise ValueError('Finish requires distinct received render receipts')
    limitations = request.get('limitations', [])
    if not isinstance(limitations, list) or any(not isinstance(x, str) for x in limitations):
        raise ValueError('Finish limitations must be a list of strings')
    slots = []
    for path in paths:
        if path not in state['delivered_receipts']:
            raise ValueError('Render receipt has not been delivered to the model')
        if state.get('receipt_files', {}).get(path) != file_record(path):
            raise ValueError('Final render receipt changed or predates mandatory workflow')
        receipt = agent_tools.verify_receipt(path)
        if receipt['operation'] != 'render_views' or receipt['candidate_id'] != record['candidate_id']:
            raise ValueError('Finish render evidence must match the exact selected candidate')
        if not agent_tools.atomic.geometry_render(receipt['result']):
            raise ValueError('Geometry finish requires neutral Workbench evidence; material previews are separate')
        delivered = state['delivered_receipts'][path]
        expected = agent_tools.images(receipt)
        if not expected or any(p not in delivered['images'] for p in expected):
            raise ValueError('Render image evidence was not attached to the completed decision')
        slots.extend(receipt['request']['slots'])
    quality = selection_findings(state, selected)
    queue = state['coverage_queues'][selected]
    complete = not coverage_queue.current(queue) and not queue['needs_decision']
    return dict(record, candidate=selected, status='completed_G' if complete else 'partial_G', accepted=False,
                quality_status='partial' if quality else 'reviewed', unresolved_quality_findings=quality,
                review_complete=complete, review_slots=sorted(set(slots)), render_receipts=paths,
                limitations=request.get('limitations', []),
                object_review_modes={i:('inherited_' if r.get('inherited_from') else '')+r.get('review_mode', 'unreviewed')
                    for i,r in state.get('object_audit',{}).get(selected,{}).get('objects',{}).items()},
                object_review_provenance={i:{k:r[k] for k in ('reviewed_on','inherited_from','evidence_receipts') if k in r}
                    for i,r in state.get('object_audit',{}).get(selected,{}).get('objects',{}).items()},
                source_fidelity='Model-reviewed on listed source views; formal acceptance pending')


SHELL_DECISIONS = ('shell/decisions', 'shell/recovery_01/decisions', 'shell/recovery_02/decisions')


def _record_preparation_usage(state, out, preparation=None):
    """Recompute from each conversation once, including interrupted shell attempts."""
    if state.get('preparation_mode') != 'independent':
        state['preparation_usage'] = preparation.usage()
        return

    def saved(directory):
        path = out / directory
        meta = read(path / 'thread.json')
        if meta['transport'] == 'acp':
            return acp_usage(meta)
        return Thread(path, model=meta['model'], effort=meta['effort']).usage()

    if preparation is not None:
        main = preparation.usage()
    elif (out / 'preparation/decisions/thread.json').is_file():
        main = saved('preparation/decisions')
    else:
        previous = state.get('preparation_usage', {})
        main = previous.get('main', previous)
    shell = {directory: saved(directory) for directory in SHELL_DECISIONS
             if (out / directory / 'thread.json').is_file()}
    state['preparation_usage'] = coverage_conversation.usage(main, shell)


def _parallel_preparation(inventory, shell_config, data, out, root):
    stop = cancel_event.get() or Event()

    def prepare(action, *args):
        token = cancel_event.set(stop)
        try:
            if stop.is_set():
                raise CancelledError()
            return action(*args)
        except (PermissionDenied, AuthenticationRequired, CancelledError, KeyboardInterrupt, BudgetStop):
            stop.set()
            raise
        finally:
            cancel_event.reset(token)

    with ThreadPoolExecutor(max_workers=1) as pool:
        shell = pool.submit(prepare, agent_policy.prepare_shell, shell_config, data, out / 'shell', root)
        try:
            prepare(inventory)
        except BaseException as error:
            other = shell.exception()
            if other is not None:
                if isinstance(error, CancelledError) and not isinstance(other, CancelledError):
                    raise other from error
                # A pending decision requires explicit recovery even if the other side stopped.
                if isinstance(error, Exception) and not isinstance(error, PendingDecision) and (
                        isinstance(other, PendingDecision) or
                        isinstance(other, BudgetStop) and not isinstance(error, BudgetStop)):
                    raise other from error
                error.add_note(f'Shell preparation also failed: {type(other).__name__}: {other}')
            raise
        return shell.result()


def _cleanup(action, *args, **kwargs):
    """ExitStack callback that keeps a preparation error primary."""
    def finish(exc_type, error, traceback):
        try:
            action(*args, **kwargs)
        except (Exception, KeyboardInterrupt) as secondary:
            if error is None:
                raise
            error.add_note(f'Preparation cleanup: {type(secondary).__name__}: {secondary}')
    return finish


def prepare_geometry(config, data, state, out, root, modeling_thread):
    """Source inventory and shell preparation; both roles share the G budget."""
    from .reconstruction_scripts import configure_thread
    separate = config['geometry_agent_mode'] == 'separate'
    prep_config = agent_policy.preparation_settings(config)
    prep_model = prep_config['shell_model']
    need_inventory = 'source_inventory' not in state
    need_shell = not state['candidates']
    options = agent_policy.shell_options(config) or {}
    if ('preparation_mode' not in state and separate and need_inventory and need_shell
            and options.get('enabled') and not options.get('record') and not options.get('repair_seed')
            and not any(config.get(key) for key in ('structure_layout_seed', 'structure_seed', 'structure_mask_seed'))
            and not (out / 'preparation/decisions/thread.json').exists()
            and not (out / 'shell/binding.json').exists()):
        # Freeze the absence of inventory hints before either branch can publish.
        state['preparation_mode'] = 'independent'
        write(out / 'agent_state.json', state, compact=True)
    independent = state.get('preparation_mode') == 'independent'
    deadline = config.get('geometry_deadline_unix')

    def inventory():
        payload, images = initial_evidence(config, data, out, preparation)
        payload = dict(payload, geometry_agent_mode=config['geometry_agent_mode'],
                       object_coverage=agent_policy.object_coverage(config))
        inv_effort = config.get('source_inventory_reasoning_effort')
        if inv_effort is None and config.get('reasoning_effort') == 'low':
            inv_effort = 'low'
        inv_kwargs = dict(effort=inv_effort) if inv_effort is not None else {}
        source_inventory.prepare(preparation, state, out, payload, images, prep_model, **inv_kwargs)
        write(out / 'agent_state.json', state, compact=True)

    with ExitStack() as cleanup:
        cleanup.push(_cleanup(write, out / 'agent_state.json', state, compact=True))
        # Build the same grid used by room review while inventory and shell fitting run.
        cloud = None
        if need_shell and state['next_turn'] == 0 and (config.get('reference') or config.get('pi3x')):
            cache = review_cache(config, Path(config['_diagnostic_frames']) / 'review')
            survey = Survey.open(config, scratch=cache / 'survey')
            cloud = cleanup.enter_context(ThreadPoolExecutor(max_workers=1)).submit(survey.section_points)
        preparation = None if separate else modeling_thread
        if separate and (need_inventory or not independent):
            preparation = Thread(out / 'preparation/decisions', config=prep_config, model=prep_model,
                                 effort=config.get('reasoning_effort', 'high'), deadline_unix=deadline)
            cleanup.push(_cleanup(preparation.close))
        if separate:
            cleanup.push(_cleanup(_record_preparation_usage, state, out, preparation))
            if preparation is not None:
                configure_thread(preparation, prep_config, root)

        shell = None
        if independent and need_shell:
            shell_config = dict(config)
            shell_config.pop('_source_inventory_hints', None)
            if need_inventory:
                shell = _parallel_preparation(inventory, shell_config, data, out, root)
            else:
                shell = agent_policy.prepare_shell(shell_config, data, out / 'shell', root, thread=None)
        elif need_inventory:
            inventory()
        if deadline is not None and time.time() >= deadline:
            raise BudgetStop('Geometry deadline reached after source inventory')
        if need_shell and not independent:
            bound = out / 'shell/binding.json'
            if bound.exists():
                hints = read(bound).get('source_inventory_hints')
            elif (out / 'shell/shell_record.json').exists():
                hints = None
            else:
                hints = source_inventory.shell_hints(state, out)
            shell_config = dict(config, _source_inventory_hints=hints) if hints else config
            shell = agent_policy.prepare_shell(shell_config, data, out / 'shell', root, thread=preparation)
        if shell:
            layout = read(shell['path'])
            roots = [dict(id=p['id'], semantic_class=p['kind']) for p in layout['parts']]
            if source_inventory.reconcile_aliases(state, dict(objects=roots)):
                state['source_inventory']['revision'] += 1
                source_inventory.persist(state, out)
        handoff = dict(mode=config['geometry_agent_mode'],
            source_binding=str(out / 'binding.json'),
            source_views=state.get('source_inventory', {}).get('source_views', {}),
            inventory=source_inventory.summarize(state, out), shell=shell,
            instruction='Preparation observations and fitted shell are reference evidence, not authored geometry or visual acceptance. Query complete inventory and shell files as useful; correct hypotheses and revisit native images freely. Build in the supplied original camera/world convention.')
        if cloud is not None:
            handoff['sections'] = render_sections(cloud.result(), out/'sections', read(shell['path']) if shell else None)
        write(out / 'preparation/handoff.json', handoff)
        state['preparation_handoff'] = str(out / 'preparation/handoff.json')
        return shell


def initial_modeling_evidence(config, data, state, out, reviewer):
    """Only omit source attachments actually supplied to this conversation."""
    if state.get('coverage_assignment'):
        candidate = state['active_candidate']
        source_view_index(config, data, out)
        return coverage_conversation.startup(state, data, config, out, candidate, read(candidate))
    payload, images = initial_evidence(config, data, out, reviewer)
    inventory = state.get('source_inventory', {})
    identity = getattr(reviewer, 'state', {}).get('thread')
    if isinstance(identity, str) and identity and inventory.get('conversation_id') == identity:
        payload = dict(payload, image_order=[], source_images='Previously supplied for source inventory in this conversation; request views again as useful.')
        images = []
    if state.get('preparation_handoff'):
        payload = dict(payload, preparation_handoff=state['preparation_handoff'])
        if not state['candidates'] and (sections := read(state['preparation_handoff']).get('sections')):
            payload['sections'] = dict(directory=str(out/'sections'),
                guide='Read wall-to-front depths before create_scene. Pi3X plan and four elevations, 10 cm grid, 50 cm labels. Custom Survey slices in operations.md.')
            payload['image_order'].extend(Path(p).name for p in sections)
            images.extend(sections)
    return payload, images


def conversation_effort(directory, config):
    effort = config.get('reasoning_effort', 'high')
    if directory.startswith('coverage_decisions/merge_'):
        merge_effort = config.get('merge_reasoning_effort')
        if merge_effort is not None:
            return merge_effort
        if effort in ('high', 'xhigh'):
            return 'medium'
    return effort


def run(config, out, root, thread=None, executor=None, *, material_feedback=None, continuation_deadline=None, runtime_overrides=None):
    root, out = Path(root).resolve(), Path(out).resolve()
    config = dict(config, project_root=str(root), _geometry_out=str(out),
                  geometry_agent_mode=config.get('geometry_agent_mode', 'separate'))
    if config.get('token_budget'):
        config.setdefault('_token_ledger', str(out / 'token_budget.json'))
    if config['geometry_agent_mode'] not in ('separate', 'shared'):
        raise ValueError('geometry_agent_mode must be separate or shared')
    config.setdefault('coverage_mode', DEFAULT_COVERAGE_MODE)
    config.setdefault('parallel_workers', DEFAULT_PARALLEL_WORKERS)
    config.setdefault('max_refinement_rounds', DEFAULT_REFINEMENT_ROUNDS)
    if config['coverage_mode'] not in ('agent', 'parallel'):
        raise ValueError('coverage_mode must be agent or parallel')
    config['object_coverage'] = agent_policy.object_coverage(config)
    agent_policy.refinement_limit(config)
    agent_policy.preparation_settings(config)
    out.mkdir(parents=True, exist_ok=True)
    data = load_inputs(config['frames'], config['cameras'])
    binding = dict(config=config, source=data.binding)
    shell_options = agent_policy.shell_options(config)
    if shell_options and shell_options.get('record'):
        binding['shell_record_file'] = file_record(shell_options['record'])
    write_frozen(out / 'binding.json', binding)
    if runtime_overrides is not None:
        if set(runtime_overrides) - {'runtime', 'gpu_lock', 'blender_timeout'}:
            raise ValueError('Geometry resume may override runtime admission only')
        config = dict(config, **runtime_overrides)
    image_limit = geometry_feedback(config)['auto_image_limit']
    reference = out/'operations.md'
    reference.write_text(RULES+'\n'+REFERENCE.replace('{parallel_workers}', str(config['parallel_workers'])))
    rules = RULES+'\nDetailed operation signatures and build API in '+str(reference)
    config = dict(config, _diagnostic_frames=config.get('_diagnostic_frames') or str(out / 'diagnostic_frames'))
    state_path = out / 'agent_state.json'
    execute = executor or agent_tools.run
    with ExitStack() as resources:
        resources.enter_context(lock(out / '.agent.lock'))
        # Only the coordinator owns the cache. Close diagnostic workers before removing it.
        cache = config.get('_preview_cache') or os.environ.get('AHA3D_PREVIEW_CACHE')
        if not cache:
            tmp = '/tmp' if Path('/tmp').is_dir() and os.access('/tmp', os.W_OK) else None
            cache = resources.enter_context(tempfile.TemporaryDirectory(prefix='aha3d-preview-', dir=tmp))
        config['_preview_cache'] = cache
        workers = resources.enter_context(diagnostic_worker.episode_scope(out / 'diagnostic_workers'))
        state = read(state_path) if state_path.exists() else dict(control_policy=session.POLICY,decision_prefix='action_'+uuid.uuid4().hex[:12],candidates=[], delivered_receipts={},
            receipts=[], next_turn=0, findings=[], pending_receipt=None, observation=None, repairs=0)
        parallel = config['coverage_mode'] == 'parallel' and not state.get('coverage_assignment')
        if parallel:
            # Refresh, merge recovery and episode reopening share the coordinator's limit.
            state['parallel_workers'] = config['parallel_workers']
        if state.get('coverage_assignment'):
            config = dict(config, _workbench_parallel_worker=True)
        if state.get('control_policy') != session.POLICY:
            raise ValueError('Use a new output for the autonomous controller; initial_candidate can preserve saved geometry')
        workflow.initialize(state)
        workers.session = session.initialize(state)
        for directory in dict.fromkeys(('decisions', 'preparation/decisions', *SHELL_DECISIONS,
                                        state.get('coverage_conversation', 'decisions'))):
            thread_path = out / directory / 'thread.json'
            if thread_path.is_file():
                for call in read(thread_path).get('calls', []):
                    if call['status'] == 'running':
                        if state.get('preparation_mode') == 'independent' and directory in (
                                'preparation/decisions', *SHELL_DECISIONS):
                            resources.push(_cleanup(write, state_path, state, compact=True))
                            resources.push(_cleanup(_record_preparation_usage, state, out))
                        raise PendingDecision(call['name'], thread_path.parent)
        cached_result=out/'geometry_result.json' if (out/'geometry_result.json').is_file() else out/'geometry_partial.json'
        if material_feedback is None and state.get('material_returns'):
            last_return = state['material_returns'][-1]
            if not (out/last_return['directory']/'result.json').exists():
                material_feedback = last_return['feedback']
        if material_feedback is None and cached_result.is_file() and read(cached_result).get('review_complete'):
            result = read(cached_result)
            record = agent_tools.candidate(result['candidate'], data)
            if result.get('refinement_policy') != workflow.POLICY:
                raise ValueError('Legacy completion lacks mandatory object review; use an explicit continuation')
            if not state.get('material_returns') and (incomplete := check_refinement_coverage(
                    config, state, result['candidate'], record, finishing=True)):
                raise ValueError(incomplete)
            finish(dict(candidate=result['candidate'], render_receipts=result['render_receipts'],
                        limitations=result.get('limitations', [])), state, data)
            if source_inventory.refresh_views(config, data, state, record, out, retry=True):
                result['source_inventory'] = source_inventory.summarize(state, out, record)
                write(state_path, state, compact=True)
                write(cached_result, result)
            return result
        feedback_dir = None
        material_return = None
        if material_feedback is not None:
            config['_material_return'] = True
            controller_dir = state.get('controller_conversation', 'decisions')
            coverage_conversation.switch(state, controller_dir)
            packet = feedback.load(material_feedback, data)
            if packet['candidate'] not in state['candidates']:
                raise ValueError('Material feedback candidate is not owned by this geometry conversation')
            if thread is None or controller_dir != 'decisions':
                thread_path = out / controller_dir / 'thread.json'
                if state.get('planned_controller') != controller_dir and (not thread_path.exists() or not read(thread_path).get('thread')):
                    raise ValueError('Original geometry thread is missing; refusing to launch a new agent')
            key = str(Path(material_feedback).resolve())
            returns = state.setdefault('material_returns', [])
            record = next((r for r in returns if r['feedback'] == key), None)
            if record is None:
                if returns and not (out / returns[-1]['directory'] / 'result.json').exists():
                    raise ValueError('Resume the pending material feedback before starting another')
                record = dict(feedback=key, file=file_record(key), directory='material_returns/%03d' % len(returns))
                packet = dict(packet, images=[evidence.display(p, out/record['directory']/f'preview_{i}.jpg')
                                              for i,p in enumerate(packet['images'])])
                record['displays'] = packet['images']
                returns.append(record)
                # Older controllers stopped before advancing the terminal decision index.
                calls = read(out / controller_dir / 'thread.json').get('calls', []) if (out / controller_dir / 'thread.json').exists() else []
                used = [int(c['name'][7:]) for c in calls if c['name'].startswith('action_') and c['name'][7:].isdigit()]
                state['next_turn'] = max(state['next_turn'], max(used, default=-1) + 1)
                state['active_candidate']=packet['candidate']
                state['observation'] = dict(material_feedback=key,
                    issue_count=len(packet['geometry_issues']), issues=packet['geometry_issues'][:3],
                    instruction='Resume your original candidate in this same context. Inspect material evidence, repair supported geometry issues, then render/review. Existing selected materials will be rebound afterwards. Keep cumulative refinement count and capture conditions fixed.')
                state['pending_receipt'] = None
                write(state_path, state, compact=True)
            elif record['file'] != file_record(key):
                raise ValueError('Material feedback changed during continuation')
            packet = dict(packet, images=record['displays'])
            material_return = record
            feedback_dir = out / record['directory']
            if (feedback_dir / 'result.json').exists():
                result = read(feedback_dir / 'result.json')
                if result.get('candidate'): agent_tools.candidate(result['candidate'], data)
                if result.get('review_complete'):
                    finish(dict(candidate=result['candidate'], render_receipts=result['render_receipts'],
                                limitations=result.get('limitations', [])), state, data)
                return result
            # Preserve previous result before replacing the authoritative latest selection.
            for name in ('geometry_result.json', 'geometry_partial.json'):
                path = out / name
                if path.exists():
                    backup = feedback_dir / ('previous_' + name)
                    if not backup.exists(): write(backup, read(path))
                    path.unlink()
        def partial(reason, selected=None):
            selected = selected or session.selected(state)
            if selected:
                session.require_valid(state,selected)
                session.select(state,selected,'Partial selection: '+reason)
            value = dict(status='partial_G' if selected else 'no_candidate', accepted=False,
                         review_complete=False, stop_reason=reason)
            if selected:
                if selected not in state['candidates']:
                    raise ValueError('Partial selection must be a saved candidate')
                value.update(agent_tools.candidate(selected, data), candidate=selected)
                value.update(status='partial_G', accepted=False, review_complete=False)
            return value
        deadline = continuation_deadline if material_feedback is not None and continuation_deadline is not None else config.get('geometry_deadline_unix')
        if deadline is not None and (type(deadline) not in (int, float) or deadline <= 0):
            raise ValueError('geometry_deadline_unix must be a positive Unix timestamp')
        from .reconstruction_scripts import configure_thread

        def open_conversation(directory, supplied=None):
            merge = config.get('merge', {}) if directory.startswith('coverage_decisions/merge_') else {}
            settings = dict(config, **merge, decision_deadline_unix=deadline)
            reviewer = supplied or Thread(out / directory, config=settings, model=settings.get('model'),
                effort=merge.get('reasoning_effort', conversation_effort(directory, config)), deadline_unix=deadline)
            configure_thread(reviewer, settings, root)
            if hasattr(reviewer, 'deadline_unix'):
                reviewer.deadline_unix = deadline
            return reviewer

        main = reviewer = open_conversation('decisions', thread)
        directory = 'decisions'

        def sync_shell(shell, *, refresh=False):
            if not refresh and shell == config.get('_agent_shell'):
                return
            if shell is None:
                config.pop('_agent_shell', None)
            else:
                config['_agent_shell'] = shell
            for folder in {'decisions', directory}:
                write(out / folder / 'reconstruction_context.json', dict(config, decision_deadline_unix=deadline))

        last_proposal = None
        schema = operation_schema(parallel)
        result = None
        failure = None
        resumable = False
        @contextmanager
        def recovery_step(label):
            try:
                yield
            except (Exception, KeyboardInterrupt) as secondary:
                if failure is None:
                    raise
                failure.add_note(f'{label}: {type(secondary).__name__}: {secondary}')

        def fresh_output(path):
            return path / ('retry_' + uuid.uuid4().hex) if path.exists() else path

        class CheckpointError(Exception):
            pass

        def checkpoint():
            try:
                write(state_path, state, compact=True)
            except (OSError, TypeError, ValueError) as error:
                raise CheckpointError(str(error)) from error

        def operation_failed(operation, request, folder, mutation_attempt, error):
            if mutation_attempt:
                mutation_attempt.update(status='failed', reason=str(error))
            state['pending_receipt'] = None
            log = folder / ('adopt.log' if operation == 'adopt_scene' else 'build.log')
            state['observation'] = dict(status='operation_failed', operation=operation,
                error=str(error), next_actions=workflow.recovery(state, operation, request), log=str(log) if log.exists() else None,
                traceback=log.read_text(errors='replace')[-5000:] if log.exists() else None,
                retained_candidate=session.selected(state))
            mismatch = folder/'built/ownership.json'
            if operation == 'adopt_scene' and mismatch.is_file():
                state['observation']['ownership'] = read(mismatch)

        context_resync_required = True
        old_deadline=os.environ.get('AHA3D_DEADLINE_UNIX')
        if deadline is not None:os.environ['AHA3D_DEADLINE_UNIX']=str(deadline)
        try:
            agent_inbox.start(out)
            if deadline is None or time.time() < deadline:
                if config.get('initial_candidate') and not state['candidates']:
                    seed=agent_tools.candidate(config['initial_candidate'],data)
                    seeded=agent_tools.adopt(config,data,dict(candidate=config['initial_candidate'],scene=seed['scene'],edit_scope={'targets':[]}),out/'seed',root)['candidate']
                    state['candidates'].append(seeded)
                    revision = session.register(state, seeded, status='valid', reason='Copied seed; camera and ownership verified')
                    revision['copied_from'] = config['initial_candidate']
                    write(state_path,state, compact=True)
                preparing = material_feedback is None and (not state['candidates'] or 'source_inventory' not in state)
                if preparing:
                    shell = prepare_geometry(config, data, state, out, root, reviewer)
                    enabled = any(p['enabled'] for p in config.get('plugins', []))
                    if shell or enabled:
                        sync_shell(shell, refresh=enabled)
                    if shell and enabled and config['geometry_agent_mode'] == 'shared':
                        configure_thread(reviewer, dict(config, decision_deadline_unix=deadline), root)
                if state['candidates'] and not state.get('pending_save'):
                    selected=state.get('active_candidate') or state['candidates'][-1]
                    selected_record = agent_tools.candidate(selected, data)
                    sync_shell(selected_record.get('shell_layout'))
                    runtime.refresh_support(config, state, selected_record,
                        out/'source_inventory'/'support'/selected_record['candidate_id'], retry=True, candidate=selected)
                    source_inventory.refresh_views(config, data, state, selected_record, out, retry=True)
                    write(state_path, state, compact=True)
                # Host entrypoints may reuse preparation without calling our producer.
                contract = out/'preparation/authoring_contract.json'
                if preparing or not contract.is_file():
                    from .authoring_handoff import prepare
                    handoff_path = out/'preparation/handoff.json'
                    handoff = read(state['preparation_handoff']) if state.get('preparation_handoff') else {}
                    handoff['authoring'] = prepare(config, data, state, out, config.get('_agent_shell') or handoff.get('shell'))
                    write(handoff_path, handoff)
                    state['preparation_handoff'] = str(handoff_path)
                    checkpoint()
            while True:
                workers.sync()
                target = state.get('coverage_conversation', 'decisions')
                if directory != target:
                    if reviewer is not main:
                        reviewer.close()
                    reviewer = main if target == 'decisions' else open_conversation(target)
                    directory = target
                    context_resync_required = True
                if coverage_conversation.return_from_merge(state, reviewer):
                    checkpoint()
                    continue
                if pending := state.get('pending_save'):
                    path = pending['receipt']
                    folder = Path(path).parent
                    receipt = read(path)
                    saved = receipt['result']['candidate']
                    request = pending['request']
                    parent = request.get('candidate')
                    attempt = session.initialize(state)['attempts'][-1]
                    revision = session.initialize(state)['revisions'][saved]
                    try:
                        if revision['integrity'] != 'valid':
                            runtime.verify_integrity(config, data, state, saved, parent, request,
                                                     fresh_output(folder/'integrity'), root)
                            attempt['status'] = 'integrity_valid'
                            checkpoint()

                        runtime.refresh_verified_support(config, state, saved, parent, request,
                                                         folder/'integrity', revision['change_report'])
                        source_inventory.refresh_views(config, data, state, read(saved), out,
                                                       aliases=request.get('shell_aliases'))
                        runtime.remember(state, receipt, path)
                        if parent:
                            runtime.after_edit(dict(config, _coverage_post_edit=bool(state.get('coverage_assignment'))),
                                               data, state, parent, saved, request,
                                               fresh_output(folder/'automatic_feedback'), root)
                        if rows := revision.get('coverage_dispatch'):
                            runtime.restore_depth(state, data)
                            state['observation'] = coverage_dispatch.apply(state, saved, read(saved), rows)
                            source_inventory.persist(state, out)
                            state['pending_receipt'] = None
                            coverage_conversation.rotate(state, reviewer, state['next_turn'], 'merge', config)
                    except (BudgetStop, DecisionError):
                        raise
                    except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as error:
                        operation_failed(receipt['operation'], request, folder, attempt, error)
                        if rows := revision.get('coverage_dispatch'):
                            state['observation']['groups'] = coverage_dispatch.summarize(rows)
                    if pending['opens_episode']:
                        coverage_conversation.rotate(state, reviewer, state['next_turn'], 'episode', config)
                    del state['pending_save']
                    state['next_turn'] += 1
                    checkpoint()
                    continue
                # Continue already-authorized host finalization before replay or limits. No model call is needed.
                if pf := state.get('pending_coverage_finish'):
                    s = session.initialize(state)
                    active_ep = s['active_episode']
                    end_req = dict(candidate=pf['candidate'], reason=pf['reason'])
                    if (active_ep is None or pf.get('committed') is not False
                            or pf.get('terminal_outcome') in ('failed', 'stopped')):
                        reason = pf.get('stop_reason')
                        if pf.get('terminal_outcome') == 'failed':
                            raise _RecoveredTerminalFailure(
                                reason if isinstance(reason, str) else 'Post-closure coverage finish failed')
                        if pf.get('terminal_outcome') == 'stopped':
                            result = partial(reason if isinstance(reason, str) else 'Coverage finish stopped')
                            if pf.get('resource_stop'):
                                result['resource_stop'] = pf['resource_stop']
                            break
                        try:
                            ep_idx = pf.get('episode')
                            ep = s['episodes'][ep_idx] if type(ep_idx) is int and 0 <= ep_idx < len(s['episodes']) else None
                            if (ep is None or ep.get('status') != 'selected' or ep.get('selected') != pf.get('candidate')
                                    or pf.get('committed') is not True or pf.get('receipt_status') != 'selected'):
                                raise _RecoveredTerminalFailure('Invalid or uncommitted coverage finish state during recovery')
                            rpath = pf.get('receipt')
                            if not (isinstance(rpath, str) and rpath in state['receipts'] and state['receipt_files'].get(rpath)):
                                invalid = 'Committed coverage finish receipt missing or invalid during recovery'
                                try:
                                    rec = read(rpath) if isinstance(rpath, str) and Path(rpath).is_file() else None
                                except (OSError, ValueError) as error:
                                    raise _RecoveredTerminalFailure(invalid) from error
                                if (not isinstance(rec, dict) or not isinstance(rec.get('result'), dict)
                                        or rec['result'].get('status') != 'selected'):
                                    raise _RecoveredTerminalFailure(invalid)
                                runtime.register_receipt(state, rpath, rec, data)
                                runtime.remember(state, rec, rpath)
                            state['next_turn'] = max(state['next_turn'], pf['turn'] + 1)
                            result = dict(agent_tools.candidate(pf['candidate'], data), candidate=pf['candidate'],
                                          status='partial_G', accepted=False, review_complete=False,
                                          coverage_group_closed=True)
                        except _RecoveredTerminalFailure as error:
                            pf.update(terminal_outcome='failed', stop_reason=str(error))
                            raise
                        except Exception as error:
                            pf.update(terminal_outcome='failed', stop_reason=f'{type(error).__name__}: {error}')
                            raise
                        break
                    if agent_inbox.pending(out, agent_inbox.messages(out)):
                        del state['pending_coverage_finish']
                        state['next_turn'] = max(state['next_turn'], pf['turn'] + 1)
                        checkpoint()
                        continue
                    end_folder = out / 'operations' / ('%03d_end_refinement' % pf['turn'])
                    try:
                        end_folder = fresh_output(end_folder)
                        workflow.validate(state, 'end_refinement', end_req, data)
                        record = agent_tools.candidate(pf['candidate'], data)
                        check_refinement_coverage(config, state, pf['candidate'], record, finishing=False)
                        if workers.pending_baseline is not None:
                            workers.prepare_baseline(None)
                        exec_cfg = dict(config, _agent_shell=record['shell_layout']) if record.get('shell_layout') else config
                        receipt = runtime.run('end_refinement', exec_cfg, data, state, end_req, end_folder, root,
                                              checkpoint=checkpoint)
                        path = str(end_folder / 'receipt.json')
                        runtime.register_receipt(state, path, receipt, data)
                        runtime.remember(state, receipt, path)
                        if session.initialize(state)['active_episode'] is None:
                            status = receipt['result'].get('status')
                            result = dict(agent_tools.candidate(pf['candidate'], data), candidate=pf['candidate'],
                                          status='partial_G', accepted=False, review_complete=False,
                                          coverage_group_closed=status == 'selected')
                            pf.update(committed=True, receipt=path, receipt_status=status)
                            state['next_turn'] = max(state['next_turn'], pf['turn'] + 1)
                            break
                    except PendingDecision:
                        raise
                    except (BudgetStop, DecisionError) as error:
                        pf.update(terminal_outcome='stopped', stop_reason=str(error),
                                  resource_stop=error.resource_stop)
                        raise
                    except Exception as error:
                        if session.initialize(state)['active_episode'] is None:
                            pf.update(terminal_outcome='failed', stop_reason=f'{type(error).__name__}: {error}')
                            raise
                        if isinstance(error, (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError)):
                            operation_failed('end_refinement', end_req, end_folder, None, error)
                            del state['pending_coverage_finish']
                            state['next_turn'] = max(state['next_turn'], pf['turn'] + 1)
                            checkpoint()
                            continue
                        raise
                    del state['pending_coverage_finish']
                    state['next_turn'] = max(state['next_turn'], pf['turn'] + 1)
                    checkpoint()
                    continue
                number = state['next_turn']
                turn_name = '%s_%05d' % (state['decision_prefix'],number)
                if material_return:
                    # A retry or cached decision from before admission has a different identity.
                    turn_name += '_material_' + feedback_dir.name
                native_state = getattr(reviewer, 'state', {})
                calls = native_state.get('calls', []) if isinstance(native_state, dict) else []
                interrupted = next((c for c in calls if c['status'] in ('running', 'retry_authorized')
                                    and (c['name'] == turn_name or c['name'].startswith(turn_name + '_update_'))), None)
                if interrupted and interrupted['status'] == 'running':
                    raise PendingDecision(interrupted['name'], out/directory)
                if deadline is not None and time.time() >= deadline:
                    result = partial('Geometry deadline reached between operations')
                    break
                policy=config.get('model_budget')
                if policy and Path(policy['ledger']).is_file() and read(policy['ledger']).get('status')=='budget_stopped':
                    result=partial('G model budget reached after the last completed decision')
                    result['resource_stop']='model_budget'
                    break
                capped = agent_policy.at_cap(config, state)
                if capped and not config.get('continue_after_refinement_cap', True):
                    result=partial('Started repair episode cap reached; no paid G finalization')
                    result['resource_stop']='refinement_episode_cap'
                    break
                updates = agent_inbox.messages(out)
                unseen = agent_inbox.pending(out, updates)
                decision_name = interrupted['name'] if interrupted else turn_name
                if unseen and not interrupted:
                    decision_name += '_update_' + unseen[-1]['id']
                prior = next((c for c in calls if c['name'] == decision_name), None)
                cached = prior if prior and prior['status'] == 'validated' else None
                replay = interrupted or cached
                if (not prior or interrupted) and isinstance(reviewer, Thread) and reviewer.reconnect():
                    coverage_conversation.redeliver(state)
                    context_resync_required = True
                    checkpoint()
                conversation = getattr(reviewer, 'thread_id', None)
                if not isinstance(conversation, str):
                    conversation = str((out/directory).resolve())
                material_remaining = []
                if material_return:
                    pages = material_return.get('deliveries', {}).get(conversation, {})
                    seen = {p for images in pages.values() for p in images}
                    material_remaining = [p for p in packet['images'] if p not in seen]
                page_note = ""
                if number == 0:
                    payload, attached = initial_modeling_evidence(config, data, state, out, reviewer)
                    label = 'ASSIGNED COVERAGE STARTUP AND PRIORITIES' if state.get('coverage_assignment') else 'INITIAL SOURCE'
                    prompt = rules + '\n' + label + ': ' + json.dumps(payload, separators=(',', ':'))
                else:
                    attached = []
                    from .tool_response import observation as summarize_response
                    observation = summarize_response(state['observation'], coverage_child=bool(state.get('coverage_assignment')))
                    if (observation and observation.get('operation') == 'begin_refinement'
                            and len(session.initialize(state)['episodes']) >= 2 and material_feedback is None):
                        observation['instruction'] = workflow.REAUDIT
                    if observation and len(json.dumps(observation, separators=(',',':')).encode()) > 4096 and not observation.get('receipt'):
                        duplicates = observation.get('possible_duplicates', [])
                        observation = dict(status=observation.get('status'), details=str(state_path),
                                           pointer='/observation', instruction='Read the saved observation for this turn.')
                        if duplicates:
                            observation.update(possible_duplicates=duplicates[:8], duplicate_pair_count=len(duplicates))
                    attached, page_note = _page(state, state['pending_receipt'], image_limit, deferred=bool(material_remaining))
                    if observation and observation.get('status') in ('operation_failed', 'decision_failed'):
                        observation = {k:v for k,v in observation.items() if k != 'traceback'}
                        for field in ('error', 'reason'):
                            if field in observation:
                                observation[field] = observation[field][:180]
                    prompt = 'Use native tools as needed, then choose the next pipeline operation or finish.\n' + json.dumps(observation, separators=(',', ':'))
                prompt += page_note
                if number != 0 and (context_resync_required or state.get('operation_rules_version') != OPERATION_RULES_VERSION):
                    prompt += '\nCURRENT ATOMIC TOOL CONTRACT (replaces earlier tool signatures):\n' + rules
                if material_remaining:
                    attached = next(evidence.pages(material_remaining, limit=image_limit))
                    prompt += '\nMATERIAL RETURN EVIDENCE: ' + json.dumps(dict(path=str(material_feedback), remaining=len(material_remaining)-len(attached)))
                current=state.get('active_candidate') or (state['candidates'][-1] if state['candidates'] else None)
                if current:
                    selected_record = agent_tools.candidate(current, data)
                    sync_shell(selected_record.get('shell_layout'))
                    runtime.refresh_support(config, state, selected_record,
                        out/'source_inventory'/'support'/selected_record['candidate_id'], candidate=current)
                    source_inventory.refresh_views(config, data, state, selected_record, out)
                    if session.initialize(state)['revisions'].get(current, {}).get('integrity') == 'valid':
                        runtime.restore_depth(state, data)
                        previous = state.get('coverage_queues', {}).get(current)
                        queue = coverage_queue.refresh(state, current, selected_record)
                        if not previous or (parallel and queue['groups'] != previous['groups']):
                            checkpoint()
                group_conversation = ('merge_review' not in state
                                      and directory != state.get('controller_conversation', 'decisions'))
                inventory_delta, inventory_snapshot = ('', None) if group_conversation or state.get('coverage_assignment') else source_inventory.notification(
                    state, out, selected_record if current else None)
                prompt += inventory_delta
                prompt += agent_policy.prompt(config, state, material_return=material_feedback is not None)
                if context_resync_required or state.get('workflow_prompt_policy') != workflow.prompt_policy(config):
                    prompt += '\n' + workflow.prompt(config)
                allowed = [op for op in OPERATIONS if not capped or op not in session.MUTATIONS and op != 'begin_refinement']
                shell_options = agent_policy.shell_options(config)
                if shell_options is not None and not shell_options['enabled']:
                    allowed.remove('fit_shell')
                if not parallel or not current or session.initialize(state)['active_episode'] is None:
                    allowed.remove('dispatch_coverage')
                if assignment := state.get('coverage_assignment'):
                    if number == 0 or context_resync_required:
                        prompt += '\n'+coverage_conversation.WORKER_FINISH
                prompt += '\nAllowed operations now: ' + ', '.join(allowed)
                findings = workflow.quality_findings(state, current)
                summary = workflow.summary(config, data, state, findings)
                sources = []
                proposal = None
                if assignment:
                    summary, findings = coverage_conversation.child_context(
                        state, out, selected_record, summary, findings)
                    if number == 0:
                        sources = [] if material_remaining else attached
                        prompt += f'\nCoverage RGB previews. Use source_views for {data.size} originals and native intrinsics.'
                    else:
                        _, slots = coverage_conversation.assignment_source_slots(config, state, data, selected_record)
                        sources = coverage_conversation.assignment_photos(data, config, slots)
                elif parallel:
                    findings = workflow.finding_summary(findings)
                    summary['full_state'] = str(state_path)
                    if 'dispatch_coverage' in allowed and summary['coverage']:
                        q = state['coverage_queues'][current]
                        tail = q['groups'][q['cursor']:]
                        if any(tail):
                            proposal = (directory, current, q['cursor'], tail, q['regions'], q['priorities'])
                            if proposal != last_proposal or context_resync_required:
                                prompt += coverage_queue.preview(q)
                elif group_conversation and current:
                    q = state['coverage_queues'][current]
                    summary, findings, sources = coverage_conversation.context(
                        state, data, config, out, q, selected_record, summary, findings)
                if sources:
                    resolution = 'preview'
                    if not assignment:
                        sources = [evidence.display(p, out/'previews'/Path(p).with_suffix('.jpg').name) for p in sources]
                    delivery = state.get('coverage_source_delivery', {}).get(directory, {})
                    delivered = (delivery.get('images', []) if delivery.get('conversation') == conversation
                                 and delivery.get('resolution') == resolution else [])
                    if not replay and (number > 0 or not assignment):
                        seen_sources = {str(Path(path).resolve()) for path in (*delivered, *attached)}
                        source_images = []
                        for path in sources:
                            resolved = str(Path(path).resolve())
                            if resolved not in seen_sources:
                                seen_sources.add(resolved)
                                source_images.append(path)
                        attached = attached + source_images
                attached = next(evidence.pages(attached, limit=image_limit), [])
                if attached:
                    prompt += '\nImages '+json.dumps({i:Path(p).name for i,p in enumerate(attached, 1)})
                context_text, context_checkpoint = ('', None) if cached else refinement_context.prepare(
                    state, out, decision_name, summary, findings, conversation=conversation,
                    reset=context_resync_required, python=config.get('runtime',{}).get('python'))
                prompt += context_text
                prompt += agent_inbox.prompt(updates)
                # An authorized retry sends the saved prompt and attachment list. Updates
                # queued since that attempt must still reach a fresh decision before execution.
                if replay:
                    attached = [row['path'] for row in replay['images']]
                if interrupted:
                    prompt = (Path(interrupted['directory'])/'prompt_base_01.md').read_bytes().decode()
                    unseen = [r for r in unseen if f"[{r['id']}] {r['text']}" in prompt]
                    if context_text and context_text not in prompt:
                        context_checkpoint = None
                        context_resync_required = True
                    if inventory_delta and inventory_delta not in prompt:
                        inventory_snapshot = None
                compactions_before = len((getattr(reviewer, 'state', None) or {}).get('context_compactions', ()))
                try:
                    try:
                        action = reviewer.ask(decision_name,prompt,schema,images=attached,validate=validate_action,corrections=1,
                                              resync=context_resync_required and number > 0)
                    finally:
                        if state.get('planned_controller') == directory and isinstance(getattr(reviewer, 'thread_id', None), str):
                            del state['planned_controller']
                except DecisionError as error:
                    if not getattr(error,'recoverable',False):
                        raise
                    state['observation']=dict(status='decision_failed',reason=str(error),instruction='Correct the response or diagnose the failure in this same conversation.')
                    state['next_turn']+=1
                    checkpoint()
                    if deadline is not None and time.time()>=deadline:
                        result=partial('Geometry deadline reached during decision');break
                    continue
                # A successful answer proves delivery, including a stale action that
                # will be discarded for a newer user instruction. Failed asks do not.
                last_proposal = proposal
                delivered_conversation = getattr(reviewer, 'thread_id', conversation)
                if not isinstance(delivered_conversation, str):
                    delivered_conversation = conversation
                if number and not material_remaining:
                    _credit(state, attached, number, delivered_conversation)
                shown_paths = {str(Path(p).resolve()) for p in attached}
                if material_remaining:
                    shown = [p for p in material_remaining if str(Path(p).resolve()) in shown_paths]
                    if shown:
                        pages = material_return.setdefault('deliveries', {}).setdefault(delivered_conversation, {})
                        pages[decision_name] = shown
                        material_remaining = [p for p in material_remaining if p not in shown]
                source_images = [p for p in sources if str(Path(p).resolve()) in shown_paths]
                refinement_context.delivered(state, context_checkpoint, conversation=conversation)
                if context_checkpoint is not None:
                    state['workflow_context_delivered']['conversation'] = delivered_conversation
                    if context_checkpoint['mode'] == 'snapshot':
                        context_resync_required = False
                    checkpoint()
                if len((getattr(reviewer, 'state', None) or {}).get('context_compactions', ())) > compactions_before:
                    context_resync_required = True
                if source_images:
                    if delivered_conversation != conversation:
                        delivered = []
                    state.setdefault('coverage_source_delivery', {})[directory] = dict(
                        conversation=delivered_conversation, resolution=resolution,
                        images=list(dict.fromkeys([*delivered, *source_images])), decision=decision_name)
                source_inventory.delivered(state, inventory_snapshot)
                agent_inbox.delivered(out, unseen, decision_name)
                # A message arriving during a long model turn must precede its next
                # operation, especially finish/stop. Do not execute a stale action.
                if agent_inbox.pending(out):
                    state['next_turn'] += 1
                    state['observation'] = dict(status='new_user_instruction',
                        instruction='New user scope arrived during the decision; reconsider before executing the proposed operation.')
                    checkpoint()
                    continue
                state['operation_rules_version'] = OPERATION_RULES_VERSION
                state['workflow_prompt_policy'] = workflow.prompt_policy(config)
                state['findings'] = action['findings']
                if 'merge_review' in state and not state.get('display_queue'):
                    state['merge_review']['turn'] = number
                operation, request = action['operation'], action['arguments']
                folder = out / 'operations' / ('%03d_%s' % (number, operation))
                mutation_attempt=None
                dispatch_rows = None
                episode = session.initialize(state)['active_episode']
                try:
                    if operation not in allowed:
                        raise ValueError('Operation disabled by the shell/refinement policy; render, review or stop_partial')
                    if operation in ('create_scene', 'edit_scene', 'adopt_scene') and 'objects_path' in request:
                        request = _load_objects_path(request, out, decision_name)
                    from . import diagnostic_choice
                    choice = diagnostic_choice.validate(request.get('diagnostic_decision'), slot_count=len(data.frames))
                    baseline = diagnostic_choice.validate(request.get('baseline_diagnostics'), slot_count=len(data.frames))
                    tool_request = {k:v for k,v in request.items() if k not in ('diagnostic_decision','baseline_diagnostics')}
                    if baseline and (operation not in session.MUTATIONS or not request.get('candidate')):
                        raise ValueError('baseline_diagnostics needs an edit to a saved candidate')
                    choice_hooks = ('begin_refinement','end_refinement','abort_refinement','retry_candidate_verification')
                    if choice and operation not in choice_hooks and not (operation in session.MUTATIONS and request.get('candidate')):
                        if choice['decision'] != 'skip':
                            raise ValueError('Use diagnose for selected evidence before this operation')
                        diagnostic_choice.record(state,request.get('candidate') or session.selected(state),operation,
                            choice,out/'operations'/('%03d_choice'%number))
                    if operation == 'dispatch_coverage':
                        if request['candidate'] != current:
                            raise ValueError('Dispatch requires the current verified candidate')
                        session.require_valid(state, current)
                        q = state['coverage_queues'][current]
                        plan = folder/'groups.json'
                        if plan.exists():
                            batch = read(plan)['batch']
                        else:
                            batch = coverage_dispatch.groups(config, request, q)
                            write(plan, dict(batch=batch, queue=q))
                        workers.close()  # Free the host's Workbench place for the dispatch batch.
                        dispatch_rows = coverage_dispatch.dispatch(dict(config, geometry_deadline_unix=deadline),
                            state, current, batch, folder, root, instructions=updates)
                        for row in dispatch_rows:
                            state.setdefault('coverage_usage', {})[row['directory']] = row.pop('usage')
                        if not any(row['status'] == 'closed' for row in dispatch_rows):
                            state['observation'] = dict(status='coverage_dispatched', candidate=current,
                                groups=coverage_dispatch.summarize(dispatch_rows), seams=q['seams'], assigned=coverage_queue.current(q))
                            state['pending_receipt'] = None
                            state['next_turn'] += 1
                            checkpoint()
                            continue
                        request, replacements = coverage_dispatch.merge_request(current, dispatch_rows, data)
                        tool_request = request
                        operation = 'adopt_scene'
                        folder = fresh_output(folder/'merge')
                    if operation == 'update_coverage':
                        if 'finish' in request:
                            if type(request['finish']) is not bool:
                                raise ValueError('finish must be a boolean')
                            if request['finish'] is True:
                                if not state.get('coverage_assignment'):
                                    raise ValueError('update_coverage finish=true is only allowed for coverage workers')
                                if request.get('close') is not True:
                                    raise ValueError('update_coverage finish=true requires close=true')
                        if 'reason' in request:
                            if request.get('finish') is not True:
                                raise ValueError('update_coverage reason requires finish=true')
                            if not isinstance(request['reason'], str) or not request['reason'].strip():
                                raise ValueError('update_coverage reason must be a nonempty string')
                        if state.get('coverage_assignment') and 'groups' in request:
                            raise ValueError('Keep the one assigned worker group together')
                        candidate = request['candidate']
                        if candidate != current:
                            raise ValueError('Update coverage on the current verified candidate')
                        session.require_valid(state, candidate)
                        q = state['coverage_queues'][candidate]
                        cursor = q['cursor']
                        queue_request = {k: v for k, v in request.items() if k not in ('finish', 'reason')}
                        obs = coverage_queue.update(state, q, queue_request, parallel=parallel)
                        state['observation'] = obs
                        if (request.get('finish') is True and obs.get('status') == 'coverage_updated'
                                and q['cursor'] == 1 and not coverage_queue.current(q)
                                and all(q['dispositions'].get(i) for i in state['coverage_assignment'])):
                            ep_index = session.initialize(state)['active_episode']
                            state['pending_receipt'] = None
                            state['pending_coverage_finish'] = dict(
                                turn=number, candidate=candidate,
                                reason=request['reason'].strip() if 'reason' in request else 'Assigned coverage group closed',
                                episode=ep_index, committed=False)
                            checkpoint()
                            continue
                        if q['cursor'] != cursor and not parallel and not state.get('coverage_assignment') and material_feedback is None:
                            if coverage_queue.current(q):
                                coverage_conversation.rotate(state, reviewer, number, 'group', config)
                            else:
                                coverage_conversation.switch(state, state.get('controller_conversation', 'decisions'), reviewer)
                        state['pending_receipt'] = None
                        state['next_turn'] += 1
                        checkpoint()
                        continue
                    if operation == 'sync_workflow':
                        context_resync_required = True
                        state['pending_receipt'] = None
                        state['observation'] = dict(status='workflow_resync_requested')
                        state['next_turn'] += 1
                        checkpoint()
                        continue
                    if operation == 'update_inventory':
                        source_inventory.update(state, tool_request)
                        source_inventory.persist(state, out)
                        state['pending_receipt'] = None
                        state['observation'] = dict(status='inventory_updated')
                        state['next_turn'] += 1
                        checkpoint()
                        continue
                    if operation == 'stop_partial':
                        if not isinstance(request.get('reason'), str) or not request['reason'].strip():
                            raise ValueError('stop_partial requires an explicit unresolved reason')
                        result = partial(request['reason'], request.get('candidate'))
                        state['next_turn'] += 1
                        break
                    if dispatch_rows is None:
                        workflow.validate(state, operation, tool_request, data)
                    if operation in ('finish', 'end_refinement'):
                        selected = request['candidate']
                        record = agent_tools.candidate(selected, data)
                        if operation == 'finish' and not state.get('coverage_assignment'):
                            runtime.refresh_support(config, state, record, out/'source_inventory'/'support'/record['candidate_id'],
                                                    retry=True, candidate=selected)
                        incomplete = check_refinement_coverage(config, state, selected, record, finishing=operation == 'finish')
                        if operation == 'finish' and state.get('coverage_assignment'):
                            operation = 'end_refinement'
                            request = dict(candidate=selected, reason='Finish assigned group')
                    if workers.pending_baseline is not None and (
                            operation in ('abort_refinement', 'end_refinement', 'finish') or
                            request.get('candidate', workers.pending_baseline) != workers.pending_baseline):
                        workers.prepare_baseline(None)
                    if operation in session.MUTATIONS:
                        if baseline and baseline['decision'] == 'trigger':
                            workers.prepare_baseline(request['candidate'])
                        if runtime.before_edit(config,data,state,request,out/'operations'/('%03d_pre_diagnostics'%number),root):
                            state['next_turn']+=1;checkpoint();continue
                        mutation_attempt=session.attempt(config,state,operation,request,
                            refresh_depth=lambda c: runtime.boundary_depth(config, data, state, c, folder, root))
                        diagnostic_choice.attach_review_scope(state,request.get('candidate'))
                    if operation == 'finish':
                        candidate = request['candidate']
                        if group_conversation:
                            coverage_conversation.switch(state, state.get('controller_conversation', 'decisions'), reviewer)
                            state['next_turn'] += 1
                            state['observation'] = dict(status='final_review_on_main', candidate=candidate)
                            state['pending_receipt'] = None
                            checkpoint()
                            continue
                        if material_remaining:
                            raise ValueError('Review remaining material feedback image pages before finishing')
                        reviewed = finish(request, state, data)
                        if episode is not None:
                            receipt=runtime.run('end_refinement',config,data,state,dict(candidate=request['candidate'],reason='Final episode comparison'),out/'operations'/('%03d_endpoint'%number),root,checkpoint=checkpoint)
                            runtime.remember(state,receipt,out/'operations'/('%03d_endpoint'%number)/'receipt.json')
                            state['next_turn']+=1;checkpoint();continue
                        session.select(state, candidate, 'Final selected render review')
                        result = reviewed
                        if incomplete:
                            result.update(status='partial_G', review_complete=False,
                                          stop_reason=incomplete)
                        state['next_turn'] += 1
                        break
                    if operation == 'propose_pose_fit':
                        agent_tools.pose_request_constraints(tool_request)
                    if config.get('continuation') and operation == 'create_scene':
                        raise ValueError('Continuation must edit a saved candidate; rebuilding is not authorized')
                    if operation in ('create_scene', 'edit_scene'):
                        from .reconstruction_scripts import build_source
                        build_source(tool_request)
                    execution_config = config
                    if request.get('candidate'):
                        selected_record=agent_tools.candidate(request['candidate'],data)
                        if selected_record.get('shell_layout'):execution_config=dict(config,_agent_shell=selected_record['shell_layout'])
                    if operation == 'inspect_pose_contacts' and request.get('selection') == 'support_candidates':
                        execution_config = dict(execution_config, _refinement_working_up=workflow.working_up(state, request['candidate'], data))
                    if dispatch_rows is not None:
                        execution_config = dict(execution_config, _coverage_replacements=replacements)
                    if operation == 'retry_candidate_verification' and state.get('coverage_assignment'):
                        execution_config = dict(execution_config, _coverage_post_edit=True)
                    receipt = (runtime.run(operation,execution_config,data,state,request,folder,root,checkpoint=checkpoint) if operation in session.OPERATIONS else
                               workflow.run(operation, execution_config, data, state, tool_request, folder, root, checkpoint=checkpoint)
                               if operation in workflow.OPERATIONS else
                               execute(operation, execution_config, data, tool_request, folder, root))
                    path = str(folder / 'receipt.json')
                    if operation == 'read_context':
                        # The context adapter exposes native cards for direct callers.
                        cards = agent_tools.images(receipt)
                        displays = [dict(original=p, path=evidence.display(p, folder/f'card_{i}.jpg'))
                                    for i,p in enumerate(cards)]
                        receipt['result']['displays'] = displays
                        for card in displays:
                            receipt['artifacts'][card['path']] = file_record(card['path'])
                        write(path, receipt)
                    runtime.register_receipt(state, path, receipt, data)
                    saved = receipt['result'].get('candidate') if operation in session.MUTATIONS else None
                    if saved and saved not in state['candidates']:
                        state['candidates'].append(saved)
                        session.register(state, saved, request.get('candidate'), status='unknown')
                        mutation_attempt.update(candidate=saved, status='saved_unverified')
                        source_inventory.summarize(state, out, agent_tools.candidate(saved, data))
                        state['pending_save'] = dict(receipt=path, request=request,
                            opens_episode=episode is None and session.initialize(state)['active_episode'] is not None)
                        if dispatch_rows is not None:
                            session.initialize(state)['revisions'][saved].update(
                                coverage_dispatch=dispatch_rows, dispatch_plan=str(plan))
                        checkpoint()
                        continue
                    runtime.remember(state,receipt,path)
                    if (state.get('coverage_assignment') and operation == 'end_refinement'
                            and session.initialize(state)['active_episode'] is None):
                        candidate = request['candidate']
                        result = dict(agent_tools.candidate(candidate, data), candidate=candidate,
                                      status='partial_G', accepted=False, review_complete=False,
                                      coverage_group_closed=receipt['result']['status'] == 'selected')
                        state['next_turn'] += 1
                        break
                    if saved and request.get('candidate'):
                        runtime.after_edit(dict(config, _coverage_post_edit=bool(state.get('coverage_assignment'))),
                                           data, state, request['candidate'], saved, request,
                                           folder/'automatic_feedback', root)
                    # Transfer the new receipt before its first page. Keep a multi-render review together.
                    if (operation in ('render_views', 'diagnose', 'inspect_coarse', 'compare_depth')
                            and not group_conversation and material_feedback is None
                            and not any(d.get('render_candidate') == request['candidate']
                                        for d in state['delivered_receipts'].values())):
                        coverage_conversation.rotate(state, reviewer, number, 'review', config)
                    if operation == 'retry_candidate_verification' and receipt['result'].get('dispatch'):
                        source_inventory.persist(state, out)
                        coverage_conversation.rotate(state, reviewer, number, 'merge', config)
                except (BudgetStop, DecisionError, PendingDecision):
                    raise
                except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as error:
                    operation_failed(operation, request, folder, mutation_attempt, error)
                    if dispatch_rows is not None:
                        state['observation']['groups'] = coverage_dispatch.summarize(dispatch_rows)
                if episode is None and session.initialize(state)['active_episode'] is not None:
                    coverage_conversation.rotate(state, reviewer, number, 'episode', config)
                state['next_turn'] += 1
                checkpoint()
        except (BudgetStop, DecisionError) as error:
            if error.resource_stop in RESUMABLE_STOPS:
                # Keep the active episode and working revision for an explicit retry.
                checkpoint()
                resumable = True
            result = partial(str(error))
            if error.resource_stop:
                result['resource_stop'] = error.resource_stop
        except CheckpointError as error:
            failure = error.__cause__
        except PendingDecision as error:
            failure = error
        except (Exception, KeyboardInterrupt) as error:
            failure = error
            with recovery_step('Prepare exception partial'):
                state = deepcopy(state)
                selected = session.selected(state)
                reason = str(error) if isinstance(error, _RecoveredTerminalFailure) else f'{type(error).__name__}: {error}'
                result = dict(status='partial_G' if selected else 'no_candidate', candidate=selected,
                              accepted=False, review_complete=False, stop_reason=reason)
                if selected:
                    result.update(partial(reason, selected))
                if isinstance(error, (CancelledError, KeyboardInterrupt)):
                    resumable = True
                    result['resource_stop'] = 'cancelled'
        finally:
            with recovery_step('Restore deadline'):
                if old_deadline is None:os.environ.pop('AHA3D_DEADLINE_UNIX',None)
                else:os.environ['AHA3D_DEADLINE_UNIX']=old_deadline
            with recovery_step('Seal instruction inbox'):
                pending_instructions = agent_inbox.seal(out)
                if result is not None:
                    result['pending_user_instructions'] = [r['id'] for r in pending_instructions]
                    if result['pending_user_instructions']:
                        result.update(status='partial_G' if result.get('candidate') else 'no_candidate',
                                      review_complete=False, accepted=False)
                        outcome = state.get('pending_coverage_finish', {}).get('terminal_outcome')
                        if failure is None and outcome not in ('failed', 'stopped'):
                            result['stop_reason'] = 'Stage stopped with undelivered user instructions'
            if result is not None:
                candidate = result.get('candidate')
                with recovery_step('Record selection'):
                    session.close(state,reason=result.get('stop_reason','Stage ended'),status='selected' if result.get('review_complete') else 'partial')
                    if candidate:
                        result['handoff'] = session.handoff(state, candidate)
                with recovery_step('Record coverage queue'):
                    q = state.get('coverage_queues', {}).get(candidate, {})
                    if candidate and 'objects' in result:
                        q = coverage_queue.refresh(state, candidate, result)
                    result['coverage_queue'] = coverage_queue.report(q)
                if not result.get('review_complete'):
                    with recovery_step('Record quality findings'):
                        result['unresolved_quality_findings'] = selection_findings(state, candidate) if candidate else []
            if reviewer is not main:
                with recovery_step('Read worker usage'):
                    state.setdefault('coverage_usage', {})[directory] = reviewer.usage()
                with recovery_step('Close worker'):
                    reviewer.close()
            # A worker result is the dispatcher's durable completion marker.
            # Publish it only after the worker's terminal queue is on disk.
            worker_result = state.get('coverage_assignment') and result is not None
            if failure is None and not worker_result and not resumable:
                write(state_path, state, compact=True)
            if result is not None:
                with recovery_step('Record result metadata'):
                    result.update(refinement_policy=workflow.POLICY, control='agent_geometry', input_binding=data.binding, findings=state['findings'],
                                  geometry_agent_mode=config['geometry_agent_mode'], preparation_usage=state.get('preparation_usage'),
                                  preparation_handoff=state.get('preparation_handoff'), first_candidate=state['candidates'][0] if state['candidates'] else None,
                                  refinement_rounds=len(session.initialize(state)['episodes']),
                                  mutation_attempts=len(session.initialize(state)['attempts']),
                                  max_refinement_rounds=config.get('max_refinement_rounds'))
                    result['usage'] = coverage_conversation.usage(main.usage(), state.get('coverage_usage', {}))
                    result['source_inventory'] = source_inventory.summarize(state, out, result if candidate else None)
                    ledger = config.get('_token_ledger') or (config.get('model_budget') or {}).get('ledger')
                    if ledger and Path(ledger).exists():
                        result['budget'] = read(ledger)
                filename = 'geometry_result.json' if result['status'] == 'completed_G' else 'geometry_partial.json'
                if failure is None and not state.get('coverage_assignment') and result.get('handoff', {}).get('integrity') == 'valid':
                    from aha3d.blender.portable_paths import publish_scene
                    published = out / 'final' / result['candidate_id'] / 'scene.blend'
                    publish_scene(config['runtime']['blender'], result['scene'], published)
                    result.update(scene=str(published), scene_file=file_record(published))
                if state.get('coverage_assignment'):
                    result['worker_terminal'] = not isinstance(failure, KeyboardInterrupt)
                    result['worker_failed'] = failure is not None
                with recovery_step('Write geometry result'):
                    if worker_result and result['worker_terminal'] and not resumable:
                        write(state_path, state, compact=True)
                    write(out / filename, result)
                if feedback_dir is not None:
                    with recovery_step('Write material return'):
                        write(feedback_dir / ('exception_partial.json' if failure is not None or resumable else 'result.json'), result)
            if thread is None:
                with recovery_step('Close main conversation'):
                    main.close()
            if failure is not None:
                with recovery_step('Close diagnostic workers and release lock'):
                    resources.close()
                raise failure
        return result
