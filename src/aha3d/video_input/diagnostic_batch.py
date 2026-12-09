"""Raw diagnostics shared per call and from an explicitly bound parent packet.

ROI metrics and X-ray cards are still independent. The two Workbench policies
are intentionally rendered separately; their cavity/outline settings differ.
No cache discovery, renderer substitution or reduced sampling.
"""
from pathlib import Path
import errno
import os
import shutil

from aha3d.engine.budget import BudgetStop
from aha3d.io import file_record, read, write



def reuse_file(source, target):
    """Retain receipt paths while sharing immutable raw pixels/rays on one filesystem."""
    try:
        os.link(source, target)
        return 'hardlink'
    except OSError as error:
        if error.errno != errno.EXDEV: raise
        shutil.copy2(source, target)
        return 'cross_filesystem_copy'


def prepare(config, data, candidate, before, slots, out, root, *, panels, xray_targets=None, per_target_slots=None, producer_slots=None):
    from . import adaptive_tools as atomic, agent_tools, depth_review
    from aha3d.video_input.geometry_support import rendering
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    cohorts = {kind: list(slots) if producer_slots is None else producer_slots.get(kind, []) for kind in ('depth', 'rgb', 'panel')}
    if config.get('_diagnostic_worker') is None and config.get('workbench_device','cpu') == 'gpu':
        config = dict(config, _workbench_session={'directory':str(out/'workbench_gpu')})
    settings={k:v for k,v in config.items() if not k.startswith('_') and k!='panel_receipts'}
    batch = dict(source=data.binding, size=list(data.size), views=atomic.views(data, slots), records=[],settings=settings)
    prior_path=config.get('_diagnostic_parent_batch')
    try:prior=read(prior_path) if prior_path else None
    except (OSError,ValueError):prior=None
    if prior and (prior['source']!=batch['source'] or prior['size']!=batch['size'] or prior.get('settings')!=settings):
        prior=None
    panel_receipts = list(config.get('panel_receipts', []))
    gpu_visibility = {}
    try:
        depth_ready = depth_review.source_spec(config)['status'] == 'ready'
    except Exception:
        depth_ready = False  # The ordinary per-target producer records its own error.
    for label, path in [('after', candidate), *([('before', before)] if before else [])]:
        try:
            record = agent_tools.candidate(path, data)
        except BudgetStop: raise
        except Exception as error:
            batch.setdefault('unavailable_candidates', []).append(dict(label=label, candidate=path, reason=str(error)))
            continue  # Keep the other side's evidence; per-target producers report this failure.
        row = dict(candidate=path, candidate_id=record['candidate_id'], scene=record['scene'],
                   scene_file=record['scene_file'], failures={})
        batch['records'].append(row)
        if prior and label=='before':
            try:
                cached=_entry({'_diagnostic_batch':prior},data,agent_tools._legacy(record),slots)
            except (ValueError,KeyError,OSError):cached=None
            if cached:
                for kind in ('depth','rgb','panel'):
                    if kind not in cached or not cohorts[kind]:continue
                    try:
                        if kind=='depth':
                            source=Path(cached[kind]['directory'])
                            for name in ['worker.json', *['slot_%06d.npz'%s for s in cohorts[kind]]]:
                                p=source/name
                                if file_record(p)!=cached[kind]['files'][str(p)]:raise ValueError('Parent sample changed')
                            atomic.read_samples(source,data,cohorts[kind])
                        else:
                            receipt=agent_tools.verify_receipt(cached[kind])
                            if receipt['candidate_id']!=record['candidate_id']:raise ValueError('Parent render differs')
                            result=receipt['result']
                            if not set(cohorts[kind]).issubset(r['slot'] for r in result['images']):
                                continue
                            if kind=='rgb':atomic.validate_render_result(atomic.render_settings(config,'clay',8,100,'material'),result)
                            elif not rendering.matches(result['renderer'], config, rendering.mode(config)):
                                raise ValueError('Parent panel renderer differs')
                        row[kind]=cached[kind]
                    except (ValueError,KeyError,OSError):pass
                reused=[kind for kind in ('depth','rgb','panel') if kind in row]
                if reused:row.update(reused_from=str(prior_path),reused_modalities=reused)
        if panels and cohorts['panel'] and label=='after' and xray_targets:
            from . import group_xray
            try:
                atlas=group_xray.prepare_visibility(config,data,agent_tools._legacy(record),xray_targets,cohorts['panel'],out/'after_gpu_visibility',
                    per_target_slots=per_target_slots,angle=group_xray._angle(config,{}))
                gpu_visibility[record['candidate_id']]=atlas
            except BudgetStop:raise
            except Exception as error:row['failures']['gpu_visibility']=str(error)
        if cohorts['depth'] and depth_ready and 'depth' not in row:
            folder = out/(label+'_depth')
            try:
                atomic.blender(config, record['scene'], folder, 'sample_depth',
                    size=data.size, views=atomic.views(data, cohorts['depth']))
                # This uses the same native camera/sample checks as the per-ROI path.
                atomic.read_samples(folder, data, cohorts['depth'])
                row['depth'] = dict(directory=str(folder), files={str(p):file_record(p)
                    for p in [folder/'worker.json', *[folder/('slot_%06d.npz'%s) for s in cohorts['depth']]]})
            except BudgetStop: raise
            except Exception as error: row['failures']['depth'] = str(error)
        if cohorts['rgb'] and 'rgb' not in row:
            try:
                folder = out/(label+'_rgb_atomic')
                agent_tools.run('render_views', config, data,
                    dict(candidate=path, slots=cohorts['rgb'], style='clay', samples=8, percent=100, diagnostic_mode='material'),
                    folder, root)
                row['rgb'] = str(folder/'receipt.json')
            except BudgetStop: raise
            except Exception as error: row['failures']['rgb'] = str(error)
        if panels and cohorts['panel']:
            try:
                if 'panel' not in row:
                    folder = out/(label+'_rgb_panel')
                    rendering.run('render_views', config, data,
                        dict(candidate=path, slots=cohorts['panel'], style='clay', samples=8, percent=100), folder, root)
                    row['panel']=str(folder/'receipt.json')
                panel_receipts.append(row['panel'])
            except BudgetStop: raise
            except Exception as error: row['failures']['panel'] = str(error)
    write(out/'batch.json', batch)
    return dict(config, _diagnostic_batch=batch, _gpu_visibility=gpu_visibility, panel_receipts=panel_receipts)


def _entry(config, data, record, slots):
    from . import adaptive_tools as atomic
    batch = config.get('_diagnostic_batch')
    if not batch:
        return None
    if batch['source'] != data.binding or batch['size'] != list(data.size):
        raise ValueError('Shared diagnostic source/raster differs')
    entry = next((r for r in batch['records'] if r['candidate_id'] == record['candidate_id']), None)
    if entry is None:
        return None
    if entry['scene'] != record['scene']['path'] or file_record(entry['scene']) != entry['scene_file']:
        raise ValueError('Shared diagnostic candidate scene changed')
    cameras = {r['slot']:r for r in batch['views']}
    for view in atomic.views(data, slots):
        if cameras.get(view['slot']) != view:
            raise ValueError('Shared diagnostic slot/camera differs')
    return entry


def depth_samples(config, data, record, slots, out):
    """Share exact sampled rays; downstream ROI residuals remain independent."""
    entry = _entry(config, data, record, slots)
    if entry is None or 'depth' not in entry:
        return None
    source = Path(entry['depth']['directory']); out = Path(out)
    names = ['worker.json', *['slot_%06d.npz'%slot for slot in slots]]
    for name in names:
        path = source/name
        if file_record(path) != entry['depth']['files'][str(path)]:
            raise ValueError('Shared depth sample changed: '+str(path))
    out.mkdir(parents=True, exist_ok=False)
    links = {name: reuse_file(source/name, out/name) for name in names}
    write(out/'reused_from.json', dict(directory=str(source), slots=slots, reuse=links,
        interpretation='Raw sampled rays reused from this produce call; ROI metrics computed separately'))
    return read(out/'worker.json')


def rgb_views(config, data, record, slots, out):
    """Reuse only the atomic material-color policy, never panel/overlay pixels."""
    from . import adaptive_tools as atomic, agent_tools
    entry = _entry(config, data, record, slots)
    if entry is None or 'rgb' not in entry:
        return None
    receipt = agent_tools.verify_receipt(entry['rgb'])
    if (receipt['candidate_id'] != record['candidate_id'] or receipt['operation'] != 'render_views'
            or receipt['request']['candidate'] != entry['candidate']):
        raise ValueError('Shared RGB candidate differs')
    result = receipt['result']
    settings = atomic.render_settings(config, 'clay', 8, 100, 'material')
    atomic.validate_render_result(settings, result)
    by_slot = {r['slot']:r for r in result['images']}
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    images = []
    for slot in slots:
        row = by_slot[slot]; path = out/('slot_%06d.png'%slot)
        reuse_file(row['path'], path)
        images.append(dict(row, path=str(path)))
    write(out/'reused_from.json', dict(receipt=entry['rgb'], slots=slots,
        interpretation='Exact raw atomic Workbench RGB; per-target ROI metrics are independent'))
    return dict(result, images=images)
