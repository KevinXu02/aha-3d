"""Re-review a prepared shell using its exact reviewed source patches and planes.

This stage never runs SAM3 or repeats source inventory. A blocked predecessor is
only evidence/proposal input; a fresh source/shell review must accept the result.
"""
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

from aha3d.engine.decision import Thread
from aha3d.io import file_record, file_snapshot, lock, read, write, write_frozen
from aha3d.video_input import shell_corners, shell_fit, shell_validation, wall_geometry


@contextmanager
def fit_policy(config, data, evidence):
    """Preserve specified confirmed free planes, retaining every other return fit."""
    from .structure import correction_slots
    preserved=set(config.get('preserve_measured_plane_ids',[]))
    by_id={e['id']:e for e in evidence}
    for identity in preserved:
        item=by_id.get(identity,{})
        if (item.get('kind')!='wall' or not (item.get('plane') or {}).get('confirmed')
                or (item.get('curve') or {}).get('confirmed')):
            raise ValueError('Preserving a measured free plane requires confirmed wall evidence: '+identity)
    original_fit=shell_corners.fit_returns
    original_slots=shell_validation.review_slots
    slots=correction_slots(config,data)

    def fit(walls,junctions,measured,clouds):
        # The core resolver has already installed each confirmed plane. Omitting
        # only its return-fit cloud prevents snapping; as a neighbor/main anchor
        # it stays available to every other return. Nothing is hand-angled.
        before={i:(np.asarray(walls[i]['normal']).copy(),float(walls[i]['offset']))
                for i in preserved if i in walls}
        result=original_fit(walls,junctions,measured,{i:c for i,c in clouds.items() if i not in preserved})
        for identity,(normal,offset) in before.items():
            if not np.array_equal(walls[identity]['normal'],normal) or walls[identity]['offset']!=offset:
                raise ValueError('Protected measured plane unexpectedly changed: '+identity)
            result.append(dict(return_wall=identity,applied=False,selection='preserve_confirmed_free_plane',
                               plane_source='multiview_depth',normal=normal.tolist(),offset=offset,
                               reason='Explicit shell correction; only automatic perpendicular snapping is excluded'))
        return result

    shell_corners.fit_returns=fit
    shell_validation.review_slots=lambda d,r:list(dict.fromkeys([*original_slots(d,r),*slots]))
    try:
        yield
    finally:
        shell_corners.fit_returns=original_fit
        shell_validation.review_slots=original_slots


def load_seed(config,data,seed):
    seed=Path(seed).resolve()
    binding=read(seed/'binding.json')
    shell_fit.check_shell_inputs(config, data, binding)
    context=seed/'object_context'
    index=read(context/'reviewed_index.json')
    if index!=read(context/'index.json'):
        raise ValueError('Prepared-layout reviewed index differs from published context')
    context_binding=read(context/'binding.json');receipt=read(context/'receipt.json')
    if context_binding['input_binding']!=data.binding or receipt['index_file']!=file_record(context/'index.json'):
        raise ValueError('Prepared-layout source context binding changed')
    for path,expected in receipt['outputs'].items():
        if file_record(path)!=expected:
            raise ValueError('Prepared-layout source evidence changed: '+path)
    inventory=read(seed/'structure_inventory.json');plan=read(seed/'selection/selection.json')
    if ({o['id'] for o in index['objects']}!={o['id'] for o in inventory['objects']} or
            sorted(plan['available'])!=list(range(len(data.frames)))):
        raise ValueError('Prepared-layout source identities/slots differ')
    patch_review=read(context/'patch_review.json')
    required={f"{o['id']}:{v['slot']}" for o in index['objects'] for v in o['views']}
    if set(patch_review['reviewed_patches']) - required:
        raise ValueError('Prepared-layout review cites unknown patches')
    support=read(seed/'numeric_support.json')
    status=read(seed/'shell_validation/result.json')
    report_path=Path(status['report']).resolve();decision_path=Path(status['decision']).resolve()
    if not report_path.is_relative_to(seed) or not decision_path.is_relative_to(seed):
        raise ValueError('Prepared-layout validation links leave the declared seed')
    report=read(report_path);decision=read(decision_path)
    proposal=dict(parts=[shell_fit.proposal_part(p) for p in report['layout']['parts']],
                  limitations=report['layout'].get('limitations',[]))
    files={str(seed/name):file_record(seed/name) for name in (
        'binding.json','structure_inventory.json','selection/selection.json','numeric_support.json',
        'object_context/index.json','object_context/reviewed_index.json','object_context/binding.json',
        'object_context/receipt.json','object_context/patch_review.json','shell_validation/result.json')}
    files.update({str(p):file_record(p) for p in (report_path,decision_path)})
    files.update(receipt['outputs'])
    return dict(path=str(seed),index=index,context_binding=context_binding,context_receipt=receipt,
                inventory=inventory,plan=plan,patch_review=patch_review,support=support,
                validation_status=status['status'],decision=decision,proposal=proposal,files=files)


def run(config,data,out,root,*,seed,thread=None):
    from . import structure,structure_patches
    root,out=Path(root).resolve(),Path(out).resolve()
    model = config.get('shell_model', config.get('model'))
    config=dict(config,project_root=str(root),model=model,author_model=model,
                evidence_limits='log_only')
    saved=load_seed(config,data,seed)
    snapshots = {path: file_snapshot(path) for path in saved['files']}
    out.mkdir(parents=True,exist_ok=True)
    binding=dict(shell_fit.shell_inputs(config, data), mode='prepared_shell_repair',
                 model=model,effort=structure.effort(config, 'd0_shell_review_00'),
                 harness=config.get('harness'), token_budget=config.get('token_budget'), model_budget=config.get('model_budget'),seed=dict(path=saved['path'],files=saved['files']),
                 structure_corrections=config.get('structure_corrections',[]),
                 preserve_measured_plane_ids=config.get('preserve_measured_plane_ids',[]),
                 producer={p.name:file_record(p) for p in (Path(__file__),Path(structure.__file__),Path(shell_fit.__file__),
                           Path(shell_corners.__file__),Path(shell_validation.__file__),Path(structure_patches.__file__),
                           Path(wall_geometry.__file__))})
    write_frozen(out/'binding.json', binding)
    with lock(out/'.prepare.lock'):
        if (out/'shell_record.json').exists():
            record=read(out/'shell_record.json');structure.accepted_layout(record);return record
        write(out/'recovery_binding.json',dict(binding,previous_review_status=saved['validation_status'],
              previous_findings=saved['decision'].get('findings',[]),sam_calls=0,inventory_calls=0,
              policy='Previous validation is not acceptance. Reuse reviewed source evidence, require new layout review.'))
        write(out/'structure_inventory.json',saved['inventory'])
        write(out/'selection/selection.json',saved['plan'])
        context=out/'object_context';index=saved['index']
        write(context/'index.json',index);write(context/'reviewed_index.json',index)
        write(context/'binding.json',saved['context_binding']);write(context/'patch_review.json',saved['patch_review'])
        write(context/'receipt.json',dict(saved['context_receipt'],index_file=file_record(context/'index.json')))
        clouds, evidence = structure_patches.evidence_state(index)
        support = structure_patches.record_support(index, out, clouds, evidence)
        write(out/'recovery_proposal.json',saved['proposal'])
        reviewer = thread or Thread(out / 'decisions', model=model, config=config,
                                    effort=config.get('reasoning_effort', 'high'),
                                    deadline_unix=config.get('geometry_deadline_unix'))
        if any(p['enabled'] for p in config.get('plugins', [])):
            from aha3d.video_input.reconstruction_scripts import configure_thread
            configure_thread(reviewer, config, root, role='shell')
        stage=structure.Stage(config,data,out,root,reviewer)
        stage.extra_prompt=(
            '\nPREPARED-SHELL RECOVERY: This is a new validation, not approval of the old blocked result. '
            'The current correction requires the observed distinct faces and folds; no conventional45-degree '
            'chamfer or nonorthogonality at both joints is assumed. Only explicitly listed measured faces '
            'skip automatic perpendicular snapping. Their directions come from the existing confirmed '
            'multiview plane, and shared intersections are recomputed. The source images paired with the '
            'new shell are the authority for endpoint placement; inspect whether the previous displaced/'
            'widened fold is repaired. Revise the proposal if source evidence requires further endpoint/'
            'topology repair. User now permits explicit plane_mode=agent wall overrides when depth is weak or '
            'multiview RGB shows the numerical plane is wrong. Record reason and reviewed slots; the new '
            'source render must be reviewed. Previous review findings '
            '(the old both-joints-nonorthogonality requirement is superseded): '+
            json.dumps(saved['decision'].get('findings',[]))+
            '\nPRESERVED MEASURED PLANES: '+json.dumps([e for e in evidence if e['id'] in config.get('preserve_measured_plane_ids',[])]))
        try:
            with fit_policy(config,data,evidence):
                layout=shell_fit.validate_layout(stage,saved['proposal'],evidence,clouds)
            structure.check_corrections(layout,config)
            for path,expected in snapshots.items():
                if file_snapshot(path)!=expected:raise ValueError('Recovery source changed during review: '+path)
            slots=read(layout['validation'])['slots']
            layout.update(source_evidence=evidence,source_layout_slots=list(dict.fromkeys([*saved['plan']['selected'],*slots])),
                          numeric_support=dict(path=str(out/'numeric_support.json'),file=file_record(out/'numeric_support.json')),
                          patch_review=dict(path=str(context/'patch_review.json'),file=file_record(context/'patch_review.json')),
                          structure_corrections=config.get('structure_corrections',[]),
                          preserve_measured_plane_ids=config.get('preserve_measured_plane_ids',[]),
                          recovery_binding=dict(path=str(out/'recovery_binding.json'),file=file_record(out/'recovery_binding.json')))
            layout['limitations']=list(dict.fromkeys([*layout['limitations'],*saved['patch_review']['limitations'],
                *(['Unconfirmed structural planes remain photo hypotheses: '+', '.join(support['unsupported_ids'])]
                  if support['unsupported_ids'] else [])]))
            path=out/'shell_layout.json';write(path,layout);record=dict(path=str(path),file=file_record(path))
            structure.accepted_layout(record);write(out/'shell_record.json',record)
            return record
        finally:
            write(out/'usage.json',reviewer.usage())
            if thread is None:reviewer.close()
