"""Atomic host helpers ported from the adaptive prototype; metadata records only."""
from pathlib import Path
import os
import sys
import numpy as np
from aha3d.io import file_record, file_matches, file_snapshot, read, write
from aha3d.video_input import context_query, depth_review, mesh_xray
from aha3d.video_input.geometry_review import process
HERE = Path(__file__).resolve().parent
RENDER_POLICY = 'atomic_workbench_geometry_v1'


def render_settings(config, style='clay', samples=8, percent=100, diagnostic=None, engine=None):
    """Keep geometry diagnostics fixed; opt into shader previews explicitly."""
    if style not in ('clay', 'material'):
        raise ValueError('Render style must be clay (geometry) or material (shader preview)')
    if type(samples) is not int or samples < 1 or (style == 'clay' and samples > 128):
        raise ValueError('Samples must be a positive integer; Workbench AA accepts1..128')
    if type(percent) is not int or not 10 <= percent <= 100:
        raise ValueError('Render percentage must be 10 to 100')
    if style == 'clay':
        if engine not in (None, 'workbench'):
            raise ValueError('Geometry diagnostics require Workbench; use style=material for shaders')
        return dict(style=style, engine='workbench', samples=samples, percent=percent,
                    execution_device=config.get('workbench_device', 'cpu'),
                    diagnostic_mode=diagnostic_mode(config, diagnostic), policy=RENDER_POLICY)
    if diagnostic is not None:
        raise ValueError('diagnostic_mode applies only to Workbench geometry diagnostics')
    engine = engine or 'cycles'
    if engine not in ('cycles', 'eevee'):
        raise ValueError('Material previews require cycles or eevee; Workbench does not evaluate shaders')
    return dict(style=style, engine=engine, samples=samples, percent=percent,
                diagnostic_mode=None)


def geometry_render(result):
    """Shader previews are useful feedback but cannot replace finish evidence."""
    renderer = result.get('renderer', {})
    return (renderer.get('policy') == RENDER_POLICY
            and renderer.get('engine') in (None, 'BLENDER_WORKBENCH')
            and renderer.get('shader_materials') is not True)


def diagnostic_mode(config, value=None):
    mode = value if value is not None else config.get('scope_preview_mode', 'material')
    if mode not in ('material', 'gray'):
        raise ValueError('Geometry diagnostic_mode must be material (base colors) or gray')
    return mode


def verify_files(files):
    for path, expected in files.items():
        if not Path(path).is_file() or file_record(path) != expected:
            raise ValueError('Bound file changed or is missing: ' + path)



def selected_slots(data, slots):
    if (not isinstance(slots, list) or not slots
            or any(type(s) is not int or not 0 <= s < len(data.frames) for s in slots)
            or len(set(slots)) != len(slots)):
        raise ValueError('Provide distinct valid calibrated source slots')
    return slots



def views(data, slots):
    """K is at data.size; source_wh is the raster the saved scene camera was calibrated at."""
    native = getattr(data, 'native', data)
    return [dict(slot=s, source_frame=native.frames[s]['source_frame'],
                 timeline_frame=native.frames[s]['timeline_frame'],
                 K=data.K(s).tolist(), c2w=data.pose(s).tolist(), source_wh=list(native.size)) for s in slots]



def preview_views(data, slots, percent):
    from .frames import calibrated_preview
    return calibrated_preview(data.size, views(data, slots), percent)


def blender(config, scene, out, operation, **inputs):
    out.mkdir()
    spec = out / 'request.json'
    write(spec, dict(operation=operation, **inputs))
    runtime = config['runtime']
    command = [str(runtime['blender']), '-b', str(scene), '-t', str(runtime.get('threads', 4)),
               '--disable-autoexec', '--python-exit-code', '1', '-P', str(HERE / 'adaptive_blender.py'),
               '--', str(spec), str(out)]
    env = dict(os.environ, PYTHONPATH=str(HERE.parents[1]))
    material = operation == 'render_views' and inputs.get('style') == 'material'
    workbench = operation == 'render_views' and not material
    if not workbench or config.get('workbench_device', 'cpu') == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
    gpu_binding = None
    session = config.get('_diagnostic_worker')
    compatible = workbench or operation == 'sample_depth'
    if compatible and (session is not None or config.get('workbench_device') == 'gpu'):
        from . import diagnostic_worker
        with diagnostic_worker.episode_worker(config, create=workbench) as session:
            if session is not None:
                worker = session.request('adaptive', dict(scene=str(scene), spec=str(spec), out=str(out)))
                write(out / 'worker.json', worker)
                if workbench: write(out / 'gpu_execution.json', session.binding)
                return worker
    if session is not None and material:
        raise ValueError('Material rendering must run outside the geometry diagnostic worker')
    if material:
        if inputs.get('engine') == 'eevee':
            display = config.get('scope_gpu_gl_display')
            if not display or type(config.get('scope_gpu_gl_device')) is not int:
                raise ValueError('EEVEE GPU preview needs scope_gpu_gl_display and scope_gpu_gl_device; choose Cycles without a hardware GL context')
            env.update(DISPLAY=str(display),LIBGL_ALWAYS_SOFTWARE='0',__GLX_VENDOR_LIBRARY_NAME='nvidia')
        from aha3d.runtime import gpu_choices, gpu_env, gpu_slot
        if not config.get('gpu_lock'):
            raise ValueError('Cycles material previews require the shared GPU lock')
        with gpu_slot(config['gpu_lock'], gpu_choices(runtime)) as gpu:
            if inputs.get('engine') == 'eevee' and config['scope_gpu_gl_device'] != gpu:
                raise ValueError('Hardware GL display is configured for another GPU')
            process(command, out / 'blender.log', timeout=config.get('blender_timeout', 2400), env=env | gpu_env(gpu))
    elif workbench:
        from aha3d import workbench_runtime
        gpu_binding = workbench_runtime.run(config, command, out / 'blender.log', env=env)
    else:
        process(command, out / 'blender.log', timeout=config.get('blender_timeout', 2400), env=env)
    if (out / 'worker.json').is_file():
        worker = read(out / 'worker.json')
        if workbench:
            workbench_runtime.verify(worker, gpu_binding)
        return worker



def depth_losses(source, depths, mask):
    """Sufficient statistics on one shared set of valid rays, without thresholding."""
    reference = source[mask].astype(np.float64)
    result = {}
    for name, depth in depths.items():
        error = depth[mask].astype(np.float64) - reference
        result[name] = np.array([len(reference), np.abs(error).sum(), (error ** 2).sum(),
                                 (np.abs(error) / reference).sum(), error.sum()])
    return result



def summarize_losses(stats):
    result = {}
    for name, (count, abs_sum, sq_sum, relative, signed) in stats.items():
        result[name] = dict(
            count=int(count), mae=float(abs_sum / count) if count else None,
            rmse=float(np.sqrt(sq_sum / count)) if count else None,
            abs_rel=float(relative / count) if count else None,
            signed_bias=float(signed / count) if count else None)
    if len(result) == 2:
        result['delta_after_minus_before'] = {
            key: (result['after'][key] - result['before'][key]) if result['after']['count'] else None
            for key in ('mae', 'rmse', 'abs_rel', 'signed_bias')}
    return result



def read_samples(folder, data, slots, *, cache=None):
    samples = {}
    for slot in slots:
        path = folder / ('slot_%06d.npz' % slot)
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        saved = cache.get('depth_samples', {}).get(key) if cache is not None else None
        if saved is None:
            with np.load(path, allow_pickle=False) as archive:
                saved = {name: archive[name] for name in archive.files}
            if cache is not None:
                for value in saved.values(): value.setflags(write=False)
                cache.setdefault('depth_samples', {})[key] = saved
        samples[slot] = dict(saved)
        sample = samples[slot]
        if not (np.allclose(sample['K'], data.K(slot), atol=.03)
                and np.allclose(sample['c2w'], data.pose(slot), atol=2e-4)):
            raise ValueError('Sample camera differs from source at slot %s' % slot)
    return samples



def validate_roi(roi, size):
    if roi is not None and (not isinstance(roi, list) or len(roi) != 4
                            or any(type(v) is not int for v in roi)
                            or not (0 <= roi[0] < roi[2] <= size[0] and 0 <= roi[1] < roi[3] <= size[1])):
        raise ValueError('roi_xyxy must be a nonempty box in the original source raster')



def valid_pixels(sample, reference, roots):
    """Same first-surface exclusions as the current depth-review backend."""
    source, good_source = reference
    rendered, ids = sample['depth'], sample['owner']
    excluded = [i for i, root in enumerate(roots)
                if (root['semantic_class'] or '').lower() == 'window'
                or any(depth_review.UNCERTAIN_SURFACE.search(root.get(key) or '')
                       for key in ('id', 'semantic_class'))]
    return (good_source & np.isfinite(source) & (source > 0) & np.isfinite(rendered)
            & (rendered > 0) & (ids >= 0) & ~sample['glass'] & ~np.isin(ids, excluded))


def compare_depth(config, data, records, slots, out, source_spec, roi=None, ranked=False, frame_panels=False):
    validate_roi(roi, data.size)
    if source_spec['status'] != 'ready':
        report = dict(status='unavailable', reason=source_spec['reason'], unavailable_slots=slots, losses=None)
        write(out / 'depth_report.json', report)
        return dict(report, report=str(out / 'depth_report.json'))
    if type(ranked) is not bool:
        raise ValueError('ranked must be a boolean')
    samples, roots = {}, {}
    for name, record in records.items():
        folder = out / name
        from .diagnostic_batch import depth_samples
        worker = depth_samples(config, data, record, slots, folder)
        if worker is None:
            worker = blender(config, record['scene']['path'], folder, 'sample_depth',
                             size=data.size, views=views(data, slots))
        roots[name] = worker['roots']
        samples[name] = read_samples(folder, data, slots, cache=config.get('_diagnostic_cache'))
    reference = depth_review.source_depths(data, source_spec, samples['after'], cache=config.get('_diagnostic_cache'))
    totals = {name: np.zeros(5) for name in samples}
    rows, panels, counts = [], {name: [] for name in samples}, {name: 0 for name in samples}
    depth_images = {name: [] for name in samples}
    width, height = depth_review.grid_size(data.size)
    in_roi = np.ones((height, width), dtype=bool)
    if roi:
        x = (np.arange(width) + .5) * data.size[0] / width
        y = (np.arange(height) + .5) * data.size[1] / height
        in_roi = ((x >= roi[0]) & (x < roi[2]))[None, :] & ((y >= roi[1]) & (y < roi[3]))[:, None]
    roi_pixels = int(in_roi.sum())
    if not roi_pixels:
        raise ValueError('No depth sampling rays fall inside roi_xyxy')
    total_pixels = len(slots) * roi_pixels
    unavailable = []
    from .quick_review import SIGN, stats as signed_stats, _groups
    signed = {name: {} for name in samples}
    residuals = out / 'residuals'
    residuals.mkdir()
    for slot in slots:
        if slot not in reference:
            unavailable.append(slot)
            continue
        ref = reference[slot]
        masks = {name: valid_pixels(value[slot], ref, roots[name]) & in_roi
                 for name, value in samples.items()}
        common = np.logical_and.reduce(list(masks.values()))
        coverage = {name: int(mask.sum()) for name, mask in masks.items()}
        for name, count in coverage.items():
            counts[name] += count
        for name, value in samples.items():
            if coverage[name]:
                info, full, paired = depth_review.compare(value[slot], (ref[0], ref[1] & in_roi), roots[name])
                for region in info['regions']:
                    region['source_object_ids'] = None
                info.update(slot=slot, source_frame=data.frames[slot]['source_frame'],
                            valid_coverage=coverage[name] / roi_pixels)
                panels[name].append((info, full, paired))
                if frame_panels:
                    from PIL import Image
                    path = out / name / ('depth_slot_%06d.png' % slot)
                    Image.fromarray(full).save(path)
                    depth_images[name].append(dict(slot=slot, path=str(path)))
        depths = {name: value[slot]['depth'] for name, value in samples.items()}
        residual_path = residuals / ('slot_%06d.npz' % slot)
        deltas = {name + '_delta_z': np.subtract(depth, ref[0], where=masks[name],
                                                  out=np.full(depth.shape, np.nan))
                  for name, depth in depths.items()}
        np.savez_compressed(residual_path, source_z=ref[0], joint_valid=common, **deltas)
        for name, series in samples.items():
            errors = deltas[name + '_delta_z'][common]*1000
            for index, idx in _groups(series[slot]['owner'][common]):
                signed[name].setdefault(roots[name][index]['id'], []).append(errors[idx])
        stats = depth_losses(ref[0], depths, common)
        for name, values in stats.items():
            totals[name] += values
        if not common.any():
            unavailable.append(slot)
        rows.append(dict(slot=slot, source_frame=data.frames[slot]['source_frame'],
                         grid_wh=[width, height], sample_count=roi_pixels, residuals=str(residual_path),
                         valid_counts=coverage, joint_valid_count=int(common.sum()),
                         losses=summarize_losses(stats)))
    reports = {}
    for name, value in panels.items():
        if not value:
            continue
        reports[name] = depth_review.packet(out / name, value)
        if ranked:
            regions = depth_review.rank_regions(value, samples[name], roots[name])
            reports[name]['ranked_regions'] = regions
            if regions:
                reports[name]['ranked_image'] = depth_review.ranked_packet(out / name, regions, value, data)
    losses = summarize_losses(totals)
    metric = source_spec['mode'] == 'provided_rgbd' or str(data.cameras.get('units', '')).lower() in {
        'm', 'meter', 'meters', 'metre', 'metres'}
    report = dict(status='available' if totals['after'][0] else 'unavailable',
                  depth_units='metres' if metric else 'scene units (metric scale unverified)',
                  source_mode=source_spec['mode'], requested_slots=slots, unavailable_slots=unavailable,
                  roi_xyxy=roi, sign=SIGN,
                  signed_rows={name: sorted((dict(root=k, **signed_stats(np.concatenate(v)))
                      for k, v in series.items()), key=lambda r: -r['rays']) for name, series in signed.items()},
                  loss_domain='jointly valid optical-Z pixels on the same calibrated rays; pooled by pixel',
                  residual='candidate minus source', region_threshold='max(0.08 scene units, 0.08 * source_z)',
                  exclusions='invalid depth, unowned first hits, glass/windows and flagged uncertain surfaces',
                  grid_pixel_count=total_pixels, coverage={name: count / total_pixels for name, count in counts.items()},
                  joint_coverage=float(totals['after'][0] / total_pixels), losses=losses, frames=rows, panels=reports)
    if not totals['after'][0]:
        report['reason'] = 'No jointly valid rays in the requested views and ROI'
    if frame_panels:
        report['images'] = depth_images
    if roi and rows:
        from aha3d.video_input.depth_roi_card import cards
        report['roi_images'] = cards(data, rows, roi, out / 'roi_cards',
                                    report['depth_units'], source_spec['mode'])
    write(out / 'depth_report.json', report)
    return dict(report, report=str(out / 'depth_report.json'))



def _object_ids(request):
    objects = request.get('object_ids')
    if (not isinstance(objects, list) or not objects
            or any(not isinstance(obj, str) or not obj.strip() for obj in objects)
            or len(set(objects)) != len(objects)):
        raise ValueError('Provide distinct nonempty object_ids')
    return objects


def _diagnostic_start(policy, data, record, slots, out, options):
    """Metadata-bound cache; old policies/incomplete outputs never borrow results."""
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    paths = [Path(record['scene']['path']).resolve(), data.frames_path, data.cameras_path,
             *[Path(data.frames[s]['path']) for s in slots],
             Path(__file__), HERE / 'adaptive_blender.py', HERE / 'surface_depth_blender.py',
             HERE / 'mesh_xray.py', HERE / 'camera.py', HERE / 'view_quality.py',
             HERE / 'group_xray.py', HERE / 'group_xray_blender.py',
             HERE / 'gpu_visibility.py', HERE / 'gpu_visibility_blender.py',
             HERE / 'gpu_xray_blender.py', HERE / 'diagnostic_worker.py', HERE / 'diagnostic_worker_blender.py', HERE.parent/'workbench_runtime.py',
             HERE / 'geometry_review.py', HERE / 'review_runner.py',
             HERE.parents[0] / 'appearance' / 'source_texture_blender.py']
    snapshots = {str(p): file_snapshot(p) for p in paths}
    binding = dict(policy=policy, candidate_id=record.get('candidate_id'),
                   scene=str(paths[0]), size=list(data.size), views=views(data, slots),
                   options=options, files={p: dict(size=size) for p, (size, _) in snapshots.items()})
    existing = out / 'binding.json'
    if existing.exists():
        if read(existing) != binding:
            raise ValueError('Diagnostic policy/input binding differs; use a distinct output')
        if not (out / 'result.json').is_file() or not (out / 'artifacts.json').is_file():
            raise ValueError('Diagnostic output is incomplete; preserve it and use a distinct output')
        verify_files(read(out / 'artifacts.json'))
        return out, snapshots, read(out / 'result.json')
    # A legacy producer directory must never be silently promoted to this policy.
    if (out / 'xray').exists() or (out / 'visibility').exists() or (out / 'result.json').exists():
        raise ValueError('Unbound diagnostic output already exists; use a distinct output')
    write(existing, binding)
    return out, snapshots, None


def _diagnostic_finish(out, snapshots, result):
    for path, snapshot in snapshots.items():
        if file_snapshot(path) != snapshot:
            raise ValueError('Diagnostic input changed during processing: ' + path)
    result = dict(result, binding=str(out / 'binding.json'), report=str(out / 'result.json'))
    write(out / 'result.json', result)
    paths = [result['binding'], result['report'], result.get('ranking_report')]
    paths.extend(row['path'] for row in result.get('images', []))
    for row in result.get('target_images', []):
        paths.extend([row['path'], row.get('data'), row.get('sample_path'), row.get('feature_edges_path')])
    write(out / 'artifacts.json', {p: file_record(p) for p in set(paths) if p})
    return result


def _mask_bbox(mask, size):
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    scale = np.asarray(size) / np.asarray(mask.shape[::-1])
    return [int(np.floor(x.min()*scale[0])), int(np.floor(y.min()*scale[1])),
            int(np.ceil((x.max()+1)*scale[0])), int(np.ceil((y.max()+1)*scale[1]))]


def room_review(config, data, record, out, before=None):
    """One active pair per run. Immutable candidates share the on-disk exports."""
    if not config.get('runtime', {}).get('blender'):
        return None
    from .quick_review import Review, review_cache
    cache = Path(config.get('_diagnostic_frames') or out) / 'review'
    context = dict(config, frames=str(data.frames_path), cameras=str(data.cameras_path))
    from . import shell_fit
    frame = record.get('authoring_frame') or {}
    if record.get('shell_layout'):
        frame = shell_fit.load(record['shell_layout'])
    context['_review_frame'] = (frame.get('structural_frame') or {}).get('world_from_parts', np.eye(4).tolist())
    key = (review_cache(context, cache), context['_review_frame'],
           record['candidate_id'], before and before['candidate_id'])
    if getattr(data, '_review_key', None) != key:
        data._review = Review(context, record['scene'], out, before=before and before['scene'], cache=cache)
        data._review_key = key
    data._review.out = Path(out).resolve()
    return data._review


def inspect_xray(config, data, record, request, out):
    slots = selected_slots(data, request['slots'])
    mode = request.get('mode', 'edges')
    angle = request.get('edge_angle_degrees', config.get('xray', {}).get('edge_angle_degrees', 25.))
    if type(angle) not in (int, float) or not np.isfinite(angle) or not 0 <= angle <= 180:
        raise ValueError('edge_angle_degrees must be a finite number from 0 to 180; 0 requests full evaluated wireframe, including tessellation')
    edge_mode = 'full_evaluated_wireframe' if angle == 0 else 'boundary_and_crease_edges'
    if mode == 'edges':
        xray_config = dict(config, reference=None, reference_review=None,
                           xray={**config.get('xray', {}), 'edge_angle_degrees': angle})
        result = mesh_xray.render_xray(xray_config, data, record['scene']['path'], slots, out / 'xray',
                                      validate_cameras=True)
        result.update(edge_angle_degrees=angle, edge_mode=edge_mode,
                      edge_interpretation='Full evaluated wireframe includes tessellation' if angle == 0
                      else 'Boundary/nonmanifold and crease edges at the requested angle threshold')
        return dict(status='available', **result)
    if mode != 'object':
        raise ValueError('X-ray mode must be edges or object')
    from . import group_xray
    return group_xray.inspect(config, data, record, request, out)


def suggest_views(config, data, record, request, out):
    """GPU first-surface ID coverage for roots, exact parts and root unions."""
    from . import group_xray
    return group_xray.rank(config,data,record,request,out)


def validate_render_result(settings, result):
    style, samples = settings['style'], settings['samples']
    renderer = result['renderer']
    if result.get('purpose') != ('material_preview' if style == 'material' else 'geometry_diagnostic'):
        raise ValueError('Worker renderer differs from the requested render purpose')
    if style == 'clay':
        if (renderer.get('mode') != settings['diagnostic_mode'] or not geometry_render(result)
                or renderer.get('execution_device', 'cpu') != settings['execution_device']):
            raise ValueError('Geometry worker renderer differs from requested Workbench policy')
    elif (renderer.get('mode') != 'material' or renderer.get('shader_materials') is not True
            or renderer.get('engine') not in ({'CYCLES'} if settings['engine'] == 'cycles' else {'BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'})
            or renderer.get('samples') != samples
            or (settings['engine'] == 'cycles' and renderer.get('cycles_device') != 'GPU')
            or (settings['engine'] == 'eevee' and 'nvidia' not in (str(renderer.get('graphics_vendor',''))+' '+str(renderer.get('graphics_renderer',''))).lower())):
        raise ValueError('Material worker renderer differs from requested shader engine/settings')
    return renderer


def render_views(config, data, record, slots, folder, style='clay', samples=8, percent=100, diagnostic=None, engine=None):
    settings = render_settings(config, style, samples, percent, diagnostic, engine)
    expected, frames = preview_views(data, slots, percent)
    worker = blender(config, record['scene']['path'], folder, 'render_views', size=expected,
                     views=frames, **dict(settings, percent=100))
    renderer = validate_render_result(settings, worker)
    from PIL import Image
    for view in frames:
        with Image.open(folder / ('slot_%06d.png' % view['slot'])) as image:
            if image.size != expected:
                raise ValueError('Geometry render raster differs from requested source camera raster')
    return dict(status='available', renderer=renderer, render_percent=percent,
                purpose='geometry_diagnostic' if style == 'clay' else 'material_preview',
                images=[dict(view, path=str(folder / ('slot_%06d.png' % view['slot']))) for view in frames])



def source_context(config, data):
    path = Path(config['object_context']).resolve(strict=True)
    index = read(path)
    receipt = read(path.parent / 'receipt.json')
    if not file_matches(path, receipt.get('index_file')):
        raise ValueError('Source object context changed after completion')
    binding = read(path.parent / 'binding.json')['input_binding']
    for key, source_path in (('frames', data.frames_path), ('cameras', data.cameras_path)):
        if not file_matches(source_path, binding.get(key + '_file')):
            raise ValueError('Source object context ' + key + ' differ')
    return path, index



def validate_transforms(transforms, record):
    known = {row['id'] for row in record['roots']}
    seen = set()
    if not isinstance(transforms, list) or not transforms:
        raise ValueError('Provide a list of world-space rigid transforms')
    for item in transforms:
        if set(item) - {'id', 'translation_m', 'yaw_deg', 'pivot_m'} or item['id'] not in known - seen:
            raise ValueError('Each transform must identify a different known root')
        seen.add(item['id'])
        for key in ('translation_m', 'pivot_m', 'yaw_deg'):
            if key not in item:
                continue
            numbers = [item[key]] if key == 'yaw_deg' else item[key]
            if (not isinstance(numbers, list) or len(numbers) != (1 if key == 'yaw_deg' else 3)
                    or any(type(v) not in (int, float) or not np.isfinite(v) for v in numbers)):
                raise ValueError('Invalid finite world-space transform field: ' + key)
