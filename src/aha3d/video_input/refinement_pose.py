"""Automatic optional support-plane ICP, after a saved authored revision.

Observed masks/depth and authored contact suggestions stay separate. Nothing here
applies or selects a pose. Each usable proposal is an ordinary bound tool receipt.
"""
from itertools import product
from pathlib import Path

import numpy as np

from aha3d.engine.budget import BudgetStop
from aha3d.io import file_record, read, write
from . import agent_tools, adaptive_tools, pose_icp, refinement_session, shell_fit


def _remember(state, folder):
    path=str(Path(folder)/'receipt.json')
    if path not in state.setdefault('receipts',[]):state['receipts'].append(path)
    state.setdefault('receipt_files',{})[path]=file_record(path)
    return path


def _call(operation, config, data, state, request, folder, root):
    receipt=agent_tools.run(operation,config,data,request,folder,root)
    return receipt,_remember(state,folder)


def _working_up(config, record):
    if record.get('shell_layout'):
        layout=shell_fit.load(record['shell_layout'])
        frame=np.asarray((layout.get('structural_frame') or {}).get('world_from_parts',np.eye(4)),float)
        up=frame[:3,2]
        authority='candidate authored structural frame, not measured gravity'
    else:
        up=np.asarray(config.get('_refinement_working_up',[0.,0.,1.]),float)
        authority='configured working direction' if '_refinement_working_up' in config else 'authored Blender Z axis assumption, not measured gravity'
    if up.shape!=(3,) or not np.isfinite(up).all() or np.linalg.norm(up)<1e-8:
        raise ValueError('No finite authored working direction')
    return up/np.linalg.norm(up),authority


def suggest_constraint(target, catalog, up):
    """Choose an evaluated contact/support hypothesis; never move or certify it."""
    obj=catalog[target]; up=np.asarray(up,float)
    if obj.get('movable_admission'):
        raise ValueError('Whole-root pose unavailable: '+str(obj['movable_admission'])+'; use a local component edit')
    faces=[f for f in obj['surfaces'] if f.get('outer_supporting_plane') and np.dot(f['normal_world'],up)<-.7]
    choices=[]
    for contact in faces:
        anchor=np.asarray(contact['point_world']);cn=np.asarray(contact['normal_world'])
        for identity,support in catalog.items():
            if identity==target or support.get('status')!='available':continue
            for face in support['surfaces']:
                normal=np.asarray(face['normal_world']);origin=np.asarray(face['point_world'])
                if not face.get('outer_supporting_plane') or normal@up<.7 or cn@normal>-.7:continue
                gap=float((anchor-origin)@normal)
                if gap < -.003:continue
                # Bounds only rank a plausible support. Actual surface/source checks
                # and saved preview remain authoritative evidence for the agent.
                frame=pose_icp.plane_frame(normal)
                lo,hi=np.asarray(support['bounds_world'])
                corners=np.asarray(list(product(*zip(lo,hi))))@frame[:,:2]
                projected=anchor@frame[:,:2]
                outside=np.maximum(0,np.maximum(corners.min(0)-projected,projected-corners.max(0)))
                if np.any(outside>1e-6):continue
                choices.append((gap,-contact['area_scene_units_squared'],-face['area_scene_units_squared'],identity,contact,face))
    if not choices:raise ValueError('No compatible evaluated outer contact/support pair; agent may select another plane or edit components')
    _,_,_,support_id,contact,support=min(choices,key=lambda row:row[:4])
    return pose_icp.constraint_spec(dict(
        plane=dict(origin=support['point_world'],normal=support['normal_world']),
        contact={k:contact[k] for k in ('surface_id','object_name','point_local','normal_local')},
        support=dict(root_id=support_id,reference=support['surface_id']),
        mode='lock_current_offset',allow_rotation=True,
        rationale='Host-authored support hypothesis from evaluated outer faces and nearby support bounds. Keep current normal offset/tilt; optimize translation and yaw in this plane. Not physical truth; agent may reject or supply another constraint.'))


def _diagnostics(state,candidate):
    evidence=refinement_session.initialize(state)['evidence'].get(candidate,{})
    path=evidence.get('result')
    return {row['id']:row for row in read(path).get('objects',[])} if path and Path(path).is_file() else {}


def _contexts(config,data,state):
    paths=[]
    if isinstance(config.get('object_context'),(str,Path)):paths.append(str(config['object_context']))
    mappings={}
    for path in reversed(state.get('receipts',[])):
        try:
            receipt=agent_tools.verify_receipt(path)
            if receipt['operation']=='build_object_context':paths.append(receipt['result']['object_context'])
            elif receipt['operation']=='propose_pose_fit':
                context=receipt['request']['object_context'];paths.append(context)
                for source,target in receipt['request']['targets'].items():mappings.setdefault(target,(context,source))
        except (OSError,ValueError,KeyError):continue
    found={};failures=[]
    for name in dict.fromkeys(paths):
        try:
            path,index=adaptive_tools.source_context(dict(config,object_context=name),data)
            found[str(path)]=index
        except (OSError,ValueError,KeyError) as error:failures.append(dict(path=name,reason=str(error)))
    return found,mappings,failures


def _bootstrap(config,data,state,record,targets,diagnostics,out,root):
    objects=[]
    declared={row['id']:row for row in record['objects']}
    for identity in targets:
        boxes=[];seen=set()
        for view in diagnostics.get(identity,{}).get('view_proposals',[]):
            slot=view['slot'];box=view.get('bbox_xyxy')
            if slot in seen or not box:continue
            seen.add(slot);boxes.append(dict(slot=slot,bbox_xyxy=box))
            if len(boxes)==2:break
        if len(boxes)>=2:
            objects.append(dict(declared[identity],photo_boxes=boxes,
                association_status='host_model_projection_prompt_unverified'))
    if not objects:return None,[]
    receipt,path=_call('build_object_context',config,data,state,dict(objects=objects),out/'source_context',root)
    context,index=adaptive_tools.source_context(dict(config,object_context=receipt['result']['object_context']),data)
    write(out/'source_context_origin.json',dict(candidate=record['candidate_id'],objects=[o['id'] for o in objects],
        policy='Model-projected source boxes prompt SAM3; only accepted source masks and calibrated observed depth enter ICP. Box association is a hypothesis, never ground truth.'))
    return (str(context),index),[path]


def _metric_summary(result):
    errors=result.get('image_errors',{});before=errors.get('before',{}).get('aggregate')
    rows=[]
    rgb={row['proposal_id']:row for row in errors.get('proposals',[])}
    for fit in result.get('proposals',[]):
        view=rgb.get(fit['proposal_id'],{})
        rows.append(dict(proposal_id=fit['proposal_id'],target=fit['id'],
            translation_scene_units=np.asarray(fit['transform'])[:3,3].tolist(),
            in_plane_translation=fit.get('in_plane_translation'),yaw_deg=fit.get('rotation_about_normal_deg',fit.get('yaw_deg')),
            depth_objective=dict(before=fit.get('before'),after=fit.get('after'),improved=fit.get('objective_improved'),
                interpretation='Robust predicted point/surface objective, not measured depth GT'),
            rgb=dict(status=view.get('status',errors.get('status','unavailable')),before=before,
                after=view.get('after',{}).get('aggregate'),delta=view.get('delta_after_minus_before',{}).get('aggregate'),
                reason=view.get('reason',errors.get('reason'))),
            placement_ok=fit.get('placement_ok'),source_coverage_available=any(v.get('source_coverage',[0,0])[1]>0 for v in fit.get('checks',[])),
            selectable=fit.get('selectable'),translation_bound_reached=fit.get('translation_bound_reached',False),
            automatic_application=False))
    return rows


def contact_roots(state,record,targets,candidate,up):
    """Shortlist supports from existing reports/bounds, without another scene scan."""
    selected=set(targets)
    support=state.get('inventory_support',{}).get(record['candidate_id'],{}).get('report')
    if support:
        for identity,row in read(support).items():
            if identity in targets:
                if row.get('target'):selected.add(row['target'])
                selected.update(row.get('other_contacts',[]))
    revision=refinement_session.initialize(state)['revisions'].get(candidate,{})
    bounds=revision.get('change_report',{}).get('world_aabbs',{})
    plane=pose_icp.plane_frame(up)[:,:2]
    def projected(box):
        points=np.asarray(list(product(*zip(*box))))@plane
        return points.min(0),points.max(0)
    for target in targets:
        box=bounds.get(target,{}).get('after')
        if not box:continue
        low,high=projected(box)
        for identity,row in bounds.items():
            other=row.get('after')
            if other:
                other_low,other_high=projected(other)
                if np.all(other_low<=high) and np.all(other_high>=low):selected.add(identity)
    known={o['id'] for o in record['objects']}
    return sorted(selected & known)


def after_edit(config,data,state,parent,candidate,request,out,root):
    """Attempt source-bound plane proposals; return compact nonblocking feedback."""
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    summary=dict(status='unavailable',candidate=candidate,parent=parent,objects=[],automatic_application=False,
        interpretation='Optional support-plane ICP hypotheses. Agent applies, adjusts or rejects. Missing source evidence/fit or worse errors never block authored edits; details retain all transforms and observations.')
    detail=dict(**summary,receipts=[],context_failures=[])
    try:
        record=agent_tools.candidate(candidate,data);known={o['id'] for o in record['objects']}
        scope=request.get('edit_scope',{})
        targets=list(dict.fromkeys(scope.get('targets',[])+scope.get('add',[])+scope.get('reclassify',[])))
        targets=[t for t in targets if t in known]
        diagnostics=_diagnostics(state,candidate)
        from .diagnostic_schedule import repeated
        dense={o['id'] for o in record['objects'] if repeated(o)}
        individual={i for i,r in diagnostics.items() if r.get('level','object')=='object'
                    and r.get('member_count',1)==1}
        deferred=[t for t in targets if t in dense and t not in individual]
        if deferred:
            targets=[t for t in targets if t not in deferred]
            detail['deferred_dense_targets']=deferred
            summary['deferred_dense_count']=len(deferred)
            summary['deferred_reason']='Dense objects use hierarchical diagnostics first. Expand a local group to granularity:object before optional per-root source-mask/ICP bootstrap; authored edits remain unrestricted.'
        contexts,mappings,failures=_contexts(config,data,state);detail['context_failures']=failures
        sources={}
        for target in targets:
            mapped=mappings.get(target)
            if mapped and mapped[0] in contexts:sources[target]=mapped
            else:
                match=next(((path,target) for path,index in contexts.items() if any(o['id']==target for o in index['objects'])),None)
                if match:sources[target]=match
        missing=[t for t in targets if t not in sources]
        if missing:
            try:
                built,receipts=_bootstrap(config,data,state,record,missing,diagnostics,out,root)
                detail['receipts']+=receipts
                if built:
                    path,index=built;contexts[path]=index
                    for obj in index['objects']:sources[obj['id']]=(path,obj['id'])
            except BudgetStop:raise
            except Exception as error:detail['context_failures'].append(dict(stage='source_mask_bootstrap',reason=str(error)))
        eligible={}
        for target in targets:
            if target not in sources:
                summary['objects'].append(dict(id=target,status='unavailable',reason='No source-bound object context or two automatic source-view box prompts; request build_object_context/diagnose with other views'))
                continue
            path,source=sources[target]
            obj=next(o for o in contexts[path]['objects'] if o['id']==source)
            declared=next(o for o in record['objects'] if o['id']==target)
            jobs=pose_icp.jobs(data,dict(objects=[dict(obj,id=target,explicit_target_mapping=True)]),[dict(declared,furniture=True)],max_views=None)
            requested_slots = request.get('slots_by_root', {}).get(target)
            slots = [v['slot'] for v in jobs[0]['views'] if requested_slots is None or v['slot'] in requested_slots] if jobs else []
            if len(slots) < 2:
                summary['objects'].append(dict(id=target,status='unavailable',reason='Insufficient accepted calibrated source masks/points for ICP; source context remains queryable',object_context=path))
                continue
            eligible[target]=(path,source,slots)
        if eligible:
            up,authority=_working_up(config,record);detail['working_up']=dict(direction=up.tolist(),authority=authority)
            catalog={};contact_receipts=[];pending=contact_roots(state,record,list(eligible),candidate,up);offset=0;page_size=128
            while pending:
                receipt,path=_call('inspect_pose_contacts',config,data,state,dict(candidate=candidate,object_ids=pending,
                    selection='all',offset=offset,limit=page_size),out/('contacts_%05d'%offset),root)
                contact_receipts.append(path);detail['receipts'].append(path)
                following=[];remaining=[]
                for row in receipt['result']['roots']:
                    if row['id'] not in catalog:catalog[row['id']]=dict(row,surfaces=list(row.get('surfaces',[])))
                    else:catalog[row['id']]['surfaces']+=row.get('surfaces',[])
                    if row.get('next_offset') is not None:
                        following.append(row['id']);remaining.append(row['total_surfaces']-row['next_offset'])
                pending=following;offset+=page_size;page_size=max(remaining,default=128)
            detail['contact_catalog']=catalog
            for number,(target,(path,source,slots)) in enumerate(eligible.items()):
                try:
                    constraint=suggest_constraint(target,catalog,up)
                    proposal_request=dict(candidate=candidate,object_context=path,targets={source:target},slots=slots,
                        constraints={target:constraint},contact_receipts=contact_receipts)
                    receipt,receipt_path=_call('propose_pose_fit',config,data,state,proposal_request,out/('fit_%03d'%number),root)
                    detail['receipts'].append(receipt_path)
                    result=receipt['result'];proposals=_metric_summary(result)
                    detail.setdefault('fits',[]).append(dict(target=target,request=proposal_request,result=result,fit_receipt=receipt_path))
                    summary['objects'].append(dict(id=target,status='available' if proposals else 'no_proposal',
                        fit_receipt=receipt_path,proposal_count=len(proposals),proposals=proposals,
                        admissions=[{k:r[k] for k in ('id','status','reason') if k in r} for r in result.get('admissions',[])],
                        support_hypothesis=dict(root_id=constraint['support']['root_id'],mode=constraint['mode'],allow_rotation=True)))
                except BudgetStop:raise
                except Exception as error:summary['objects'].append(dict(id=target,status='unavailable',reason=str(error)))
        summary['status']=('available' if any(o['status']=='available' for o in summary['objects']) else
            'deferred_to_hierarchical_diagnostics' if deferred and not targets else 'unavailable')
    except BudgetStop:raise
    except Exception as error:summary['reason']=str(error)
    detail.update(status=summary['status'],objects=summary['objects'])
    detail_path=str(out/'details.json');write(detail_path,detail)
    summary.update(details=detail_path,receipts=detail['receipts'])
    write(out/'summary.json',summary)
    refinement_session.initialize(state)['evidence'].setdefault(candidate,{})['icp']=summary
    return summary
