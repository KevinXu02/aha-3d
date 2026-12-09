"""Candidate-bound diagnostic hierarchy: furniture, dense groups, then individuals.

Bounding-box volume is a size estimate in authored scene units, not solid volume
or metric truth. Grouping/sorting are advisory hypotheses, never edit restrictions
or per-member quality judgments. Explicit targets and expansions have no quota.
"""
from pathlib import Path
import os
import numpy as np

from aha3d.io import read, write, file_record, signature
from aha3d.engine.budget import BudgetStop
from . import agent_tools, shell_fit
from .bounds_projection import project
from .geometry_review import process

POLICY = 'hierarchical_diagnostics_v1'
LAYOUT_MODULE = 'aha3d.video_input.diagnostic_layout_blender'
REPEATED = {'book', 'books', 'magazine', 'magazines', 'record', 'cd', 'dvd', 'file', 'binder'}
STRUCTURE = {'wall','floor','ceiling','window','door','light','area_light'}
FURNITURE = {'cabinet','bookcase','bookshelf','shelf','shelving','mattress','sideboard','desk','table','chair','armchair',
             'stool','bench','counter','sofa','couch','beanbag','bed','wardrobe','dresser','nightstand','ottoman'}
EQUIPMENT = {'monitor','computer','laptop','speaker','stereo','printer','tv','television'}


def kind(obj):
    value=str(obj.get('semantic_class','')).strip('/').split('/')[-1].lower().replace('-','_').replace(' ','_')
    # Preserve authored labels/IDs while recognizing office_chair, side_table,
    # storage_shelf and desktop_computer as their scheduling families.
    value = {'bed_frame': 'bed', 'shelving_unit': 'shelving'}.get(value, value)
    families=FURNITURE | EQUIPMENT | REPEATED
    if value in families:return value
    return next((family for family in sorted(families,key=lambda s:(-len(s),s))
                 if value.endswith('_'+family)),value)


def repeated(obj):
    return kind(obj) in REPEATED


def _layout(config, data, state, candidate, record, out):
    cached = state.setdefault('diagnostic_layouts', {}).get(record['candidate_id'])
    if cached:
        try:
            if all(file_record(p) == expected for p,expected in cached['artifacts'].items()):
                return read(cached['path'])
        except OSError:
            pass
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    frame = record.get('authoring_frame') or {}
    if record.get('shell_layout'):
        frame = shell_fit.load(record['shell_layout'])
    world = (frame.get('structural_frame') or {}).get('world_from_parts', np.eye(4).tolist())
    worker = Path(__file__).with_name('diagnostic_layout_blender.py')
    request, output = out/'request.json', out/'layout.json'
    write(request, dict(policy=POLICY, candidate_id=record['candidate_id'], world_from_frame=world))
    before = file_record(record['scene'])
    try:
        process([str(config['runtime']['blender']), '-b', record['scene'], '--disable-autoexec',
                 '--python-exit-code','1','-P',str(worker),'--',str(request),str(output)],
            out/'blender.log', timeout=config.get('blender_timeout',2400),
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(worker.parents[2])))
        value = read(output)
        if (value['policy'] != POLICY or value['candidate_id'] != record['candidate_id']
                or value.get('scene_saved') is not False or value.get('rendered') is not False
                or value.get('GPU_used') is not False or file_record(record['scene']) != before):
            raise ValueError('Diagnostic layout source/policy/preservation differs')
        artifacts = {str(p):file_record(p) for p in (candidate, record['scene'], worker, __file__, output)}
        state['diagnostic_layouts'][record['candidate_id']] = dict(path=str(output), artifacts=artifacts)
        return value
    except BudgetStop:
        raise
    except Exception as error:
        return dict(objects={}, world_from_frame=world, status='unavailable', reason=str(error))


def _box(bounds, ids):
    rows = [bounds[i] for i in ids if i in bounds]
    if not rows:
        return None
    return np.min([r['min'] for r in rows], axis=0), np.max([r['max'] for r in rows], axis=0)


def _components(ids, connected):
    remaining, result = set(ids), []
    while remaining:
        pending = [min(remaining)]; remaining.remove(pending[0]); part = []
        while pending:
            current = pending.pop(); part.append(current)
            neighbors = sorted(i for i in remaining if connected(current,i))
            remaining.difference_update(neighbors); pending.extend(neighbors)
        result.append(sorted(part))
    return result


def _local_groups(ids, bounds):
    if any(i not in bounds for i in ids):
        return [ids]
    median_height = max(float(np.median([bounds[i]['max'][2]-bounds[i]['min'][2] for i in ids])), 1e-8)
    def same_row(a,b):
        aa,bb = bounds[a],bounds[b]
        gap = np.maximum(np.maximum(np.asarray(aa['min'])-bb['max'], np.asarray(bb['min'])-aa['max']),0)
        return abs(aa['min'][2]-bb['min'][2]) <= .4*median_height and np.linalg.norm(gap[:2]) <= median_height
    groups = []
    for row in _components(ids, same_row):
        pending = [row]
        while pending:
            part = pending.pop(); low,high = _box(bounds,part)
            axis = int(np.argmax((high-low)[:2]))
            if len(part) == 1 or high[axis]-low[axis] <= 3*median_height:
                groups.append(part); continue
            ordered = sorted(part,key=lambda i:sum((bounds[i]['min'][axis],bounds[i]['max'][axis])))
            middle = len(ordered)//2
            pending.extend((ordered[:middle], ordered[middle:]))
    return groups


def build(record, bounds, *, gaps=None, anomalies=None, projections=None, completed=(), expanded=()):
    """Pure planner, shared by automatic feedback and explicit group expansion."""
    objects = {o['id']:o for o in record['objects']}
    gaps, anomalies, projections = gaps or {}, anomalies or {}, projections or {}
    kinds = {i:kind(o) for i,o in objects.items()}
    repeat = [i for i,o in objects.items() if repeated(o)]
    furniture = [i for i in objects if kinds[i] in FURNITURE]
    parents = {}
    for identity in repeat:
        if identity not in bounds:
            parents[identity] = None; continue
        b = bounds[identity]; low,high = np.asarray(b['min']),np.asarray(b['max'])
        volume = max(float(np.prod(np.maximum(high-low,0))), 1e-12)
        matches = []
        for parent in furniture:
            if parent not in bounds:
                continue
            p = bounds[parent]
            overlap = np.maximum(np.minimum(high,p['max'])-np.maximum(low,p['min']),0)
            if np.prod(overlap)/volume > .5:
                matches.append(parent)
        parents[identity] = min(matches, key=lambda i:bounds[i]['bbox_volume']) if matches else None
    buckets = {}
    for identity,parent in parents.items():
        buckets.setdefault(parent,[]).append(identity)
    dense = []
    for parent,ids in buckets.items():
        if parent is not None:
            dense.append((parent,sorted(ids))); continue
        known,unknown = [i for i in ids if i in bounds], [i for i in ids if i not in bounds]
        def neighbors(a,b):
            aa,bb=bounds[a],bounds[b]
            gap=np.maximum(np.maximum(np.asarray(aa['min'])-bb['max'], np.asarray(bb['min'])-aa['max']),0)
            scale=max(float(np.max(np.asarray(aa['max'])-aa['min'])),float(np.max(np.asarray(bb['max'])-bb['min'])),1e-8)
            return np.linalg.norm(gap) <= scale
        dense.extend((None,part) for part in _components(known,neighbors))
        if unknown: dense.append((None,sorted(unknown)))
    units = {}
    def unit(identity, ids, level, parent=None):
        box = _box(bounds,ids)
        volume = float(np.prod(np.maximum(box[1]-box[0],0))) if box is not None else None
        affected = [i for i in ids if i in gaps]
        relative = max((abs(gaps[i].get('gap_mm',0))/1000 /
            max(float(np.max(np.asarray(bounds[i]['max'])-bounds[i]['min'])),1e-8)
            for i in affected if i in bounds),default=0)
        # Coherent support defects outrank size. No metric scale claim is made.
        severe = 2 if affected and len(affected)/len(ids)>=.5 and relative>.05 else 1 if relative>.05 else 0
        defect=max((anomalies.get(i,0) for i in ids),default=0)
        severe=max(severe,defect)
        views = [v for i in ids for v in projections.get(i,[])]
        area = max((v.get('projected_fraction',0) for v in views),default=0)
        row = dict(id=identity,object_ids=sorted(ids),member_count=len(ids),level=level,parent=parent,children=[],
            bbox_volume=volume,volume_kind='authored-frame AABB; scene units cubed; not solid volume',
            projected_area_fraction=area,projected_views=len({v['slot'] for v in views}),
            visibility='Projected bounds, occlusion unverified',
            support_gap_count=len(affected),anomaly_count=sum(i in anomalies for i in ids),severity=severe,
            status='diagnosed_group' if identity in completed and len(ids)>1 else 'diagnosed' if identity in completed else 'pending')
        units[identity]=row
        if parent in units:units[parent]['children'].append(identity)
        return row
    for identity in sorted(objects):
        unit(identity,[identity],'object')
    grouped = set()
    for parent,ids in dense:
        if len(ids)<2: continue
        gid='diag:repeat:'+signature(ids)[:16]; unit(gid,ids,'overview',parent)
        grouped.update(ids)
        for local in _local_groups(ids,bounds):
            lid='diag:local:'+signature(local)[:16]
            unit(lid,local,'local',gid)
            for identity in local:
                units[identity]['parent']=lid;units[lid]['children'].append(identity)
        units[gid]['severity']=max([units[gid]['severity']]+[units[i]['severity'] for i in units[gid]['children']])
    overview = [i for i in objects if i not in grouped and kinds[i] not in STRUCTURE]
    overview += [i for i,r in units.items() if r['level']=='overview']
    overview = list(dict.fromkeys(overview + [i for i in expanded if i in units]))
    reference_volume=max(float(np.median([v['bbox_volume'] for v in bounds.values() if v['bbox_volume']>0]))
        if any(v['bbox_volume']>0 for v in bounds.values()) else 1,1e-12)
    max_area=max((r['projected_area_fraction'] for r in units.values()),default=0) or 1
    max_views=max((r['projected_views'] for r in units.values()),default=0) or 1
    for row in units.values():
        volume_term=float(np.log1p((row['bbox_volume'] or 0)/reference_volume))
        area_term=float(np.sqrt(row['projected_area_fraction']/max_area))
        view_term=row['projected_views']/max_views
        row['priority_score']=.6*volume_term+.25*area_term+.15*view_term+.1*(row['severity']==1)
        row['priority_components']=dict(volume=.6*volume_term,screen_area=.25*area_term,
            cross_view=.15*view_term,warning=.1*(row['severity']==1))
    def order(identity):
        r=units[identity]
        kind=kinds.get(identity,'dense_group')
        tier=0 if kind in FURNITURE else 1 if kind in EQUIPMENT else 2
        return (-(r['severity']>=2),tier,-r['priority_score'],identity)
    overview.sort(key=order)
    # A support/container is inspected before descendants of equal severity.
    pending=list(overview); ordered=[]
    while pending:
        ready=next((i for i in pending if units[i]['parent'] not in pending or
                    units[i]['severity']>units[units[i]['parent']]['severity']),pending[0])
        ordered.append(ready);pending.remove(ready)
    for rank,identity in enumerate(ordered,1):units[identity]['rank']=rank
    return dict(policy=POLICY,candidate_id=record['candidate_id'],units=units,queue=ordered,
        interpretation='Hierarchy changes diagnostics, never authored roots. Expand overview -> local -> object. '
        'Group diagnostics do not verify every member. Unknown bounds/visibility stay unknown. '
        'Severity overrides size; furniture/support precedes equipment then small items. No target/read quota.')


def plan(config,data,state,candidate,record,out, *, root_projections=None):
    layout=_layout(config,data,state,candidate,record,Path(out)/'layout')
    support_record=state.get('inventory_support',{}).get(record['candidate_id'],{})
    support=dict(support_record.get('gaps',{}));anomalies={};evidence_artifacts={}
    if support_record.get('report') and Path(support_record['report']).is_file():
        path=support_record['report'];evidence_artifacts[path]=file_record(path)
        for identity,row in read(path).items():
            if row.get('status') in ('gap','overlap'):
                support[identity]=dict(gap_mm=1000*abs(row.get('gap_m',0)))
    placement=state.get('refinement_session',{}).get('evidence',{}).get(candidate,{}).get('placement',{})
    if placement.get('receipt'):
        value=agent_tools.verify_receipt(placement['receipt'])
        if value.get('candidate_id')!=record['candidate_id']:
            raise ValueError('Diagnostic priority evidence belongs to another revision')
        evidence_artifacts.update(value['artifacts'])
        evidence_artifacts[placement['receipt']]=file_record(placement['receipt'])
        for issue in value['result'].get('issues',[]):
            if issue.get('severity') not in ('error','warning'):continue
            for identity in issue.get('objects',[]):
                anomalies[identity]=max(anomalies.get(identity,0),2 if issue['severity']=='error' else 1)
    completed=state.setdefault('diagnostic_completed_units',{}).get(record['candidate_id'],[])
    expanded=state.setdefault('diagnostic_expanded_units',{}).get(record['candidate_id'],[])
    projections = project(data,layout['objects'],layout['world_from_frame'])
    if root_projections is not None:
        for identity in root_projections:
            root_projections[identity] = {r['slot']:r['bbox_xyxy'] for r in projections.get(identity, [])}
    value=build(record,layout['objects'],gaps=support,anomalies=anomalies,
        projections=projections,completed=completed,expanded=expanded)
    value.update(layout_status=layout.get('status','available'),layout_reason=layout.get('reason'))
    value['candidate']=candidate
    value['source_artifacts']=dict(state.get('diagnostic_layouts',{}).get(record['candidate_id'],{}).get('artifacts',{}),**evidence_artifacts)
    path=Path(out)/'plan.json';write(path,value)
    return value,str(path)


def select(plan, targets=None, group_ids=None, granularity='overview'):
    if granularity not in ('overview','local','object'):
        raise ValueError('Diagnostic granularity must be overview/local/object')
    units=plan['units']
    if group_ids is not None:
        if not isinstance(group_ids,list) or not group_ids or len(set(group_ids))!=len(group_ids) or set(group_ids)-units.keys():
            raise ValueError('Select distinct group IDs from this candidate diagnostic plan')
        wanted=set(i for gid in group_ids for i in units[gid]['object_ids'])
    else:
        if targets is not None and (not isinstance(targets,list) or not targets or
                any(not isinstance(i,str) or not i for i in targets) or len(set(targets))!=len(targets)):
            raise ValueError('Diagnostic object_ids requires distinct nonempty root IDs')
        wanted=set(targets) if targets is not None else None
    if wanted is not None:
        for identity in wanted-set(i for r in units.values() for i in r['object_ids']):
            # Missing/added roots retain source/render diagnostics; they do not
            # become authored objects or silently disappear from explicit cohorts.
            units[identity]=dict(id=identity,object_ids=[identity],level='object',member_count=1,
                parent=None,children=[],status='pending',support_gap_count=0,anomaly_count=0,missing_root=True)
    choices=[]
    pool=group_ids if group_ids is not None else plan['queue']
    for identity in pool:
        row=units[identity]
        if wanted is not None and wanted.isdisjoint(row['object_ids']):continue
        if granularity=='overview' or row['level'] in ('object',granularity):choices.append(row);continue
        if granularity=='local':
            choices.extend(units[i] for i in row['children'] if wanted is None or
                not wanted.isdisjoint(units[i]['object_ids']))
            continue
        choices.extend(units[i] for i in row['object_ids'])
    if granularity=='object' and wanted is not None:
        choices=[r for r in choices if r['id'] in wanted]
    if wanted is not None:
        covered=set(i for r in choices for i in r['object_ids'])
        choices.extend(units[i] for i in sorted(wanted-covered))
    if wanted is None:
        # Existing automatic one-target behavior now selects a priority unit,
        # rather than the first declared root. Explicit cohorts remain complete.
        choices=next(([r] for r in choices if r['status']=='pending'),[])
    return list({r['id']:r for r in choices}.values())
