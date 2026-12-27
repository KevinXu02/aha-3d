"""Prepare observations for Minimum Mode or the geometry and appearance stages."""
import fcntl
import os
from pathlib import Path

from aha3d import plugins
from aha3d.runtime import try_file_locks
from aha3d.io import file_matches, file_record, read, write, write_frozen
from aha3d.scale_bundle import rescale_inputs
from aha3d.video_input import frames
from aha3d.video_input.fixed_inputs import load_inputs


def run(config, out, root, *, stage='all'):
    if stage not in ('geometry', 'appearance', 'all', 'minimum'):
        raise ValueError('Unknown video pipeline stage: ' + str(stage))
    root, out = Path(root).resolve(), Path(out).resolve()
    # Never archive an interrupted workspace while its producer is still writing.
    with try_file_locks([(out / '.pipeline.lock', fcntl.LOCK_EX)]) as locks:
        if locks is None:
            raise RuntimeError(f'A reconstruction is already running in {out}')
        return _run(config, out, root, stage)


def _run(config, out, root, stage):
    config = dict(config, project_root=str(root))
    saved_geometry = out / 'geometry/geometry_result.json'
    if not saved_geometry.exists() and (out / 'geometry/geometry_partial.json').exists():
        saved_geometry = out / 'geometry/geometry_partial.json'
    if stage == 'appearance' and not config.get('source_scene') and not saved_geometry.exists():
        raise ValueError('Appearance stage needs existing geometry or source_scene')
    runtime = config.get('runtime')
    if not runtime:
        name = config.get('runtime_name', 'local')
        path = root / 'configs/runtimes' / (name + '.local.json')
        runtime = read(path if path.exists() else path.with_name(name + '.json'))
    config['runtime'] = runtime
    frame_path = config.get('frames')
    extracted_from_pi3x = False
    if frame_path:
        frame_path = Path(frame_path)
        if frame_path.is_dir():
            frame_path /= 'manifest.json'
    else:
        if not config.get('pi3x'):
            raise ValueError('Provide frames/cameras or a prepared Pi3X input bundle')
        pi3x_dir = Path(config['pi3x'])
        obs_path = pi3x_dir / 'observations.json'
        source = pi3x_dir / 'inputs.json'
        meta = read(source) if source.is_file() else None
        if config.get('video') and meta and Path(config['video']).resolve() != Path(meta['source']).resolve():
            raise ValueError('Configured video differs from the prepared Pi3X source')
        if obs_path.is_file():
            frame_path = obs_path.resolve()
        elif meta and meta.get('source_kind') in ('unposed_rgb_sequence', 'posed_rgb_sequence'):
            frame_path = Path(meta['source']).resolve()
            if frame_path.is_dir():
                frame_path /= 'manifest.json'
        else:
            if meta is None:
                raise FileNotFoundError(f'Missing {source}')
            frame_path = out / 'source_frames/manifest.json'
            if not frame_path.exists():
                frames.extract(source, frame_path.parent)
            extracted_from_pi3x = True
    data = load_inputs(frame_path, config['cameras'])
    if extracted_from_pi3x:
        meta = read(Path(config['pi3x']) / 'inputs.json')
        video = Path(meta['source']).resolve()
        if (Path(data.manifest['source']).resolve() != video
                or not file_matches(video, meta.get('source_file'))
                or not file_matches(video, data.manifest.get('source_file'))
                or [f['source_frame'] for f in data.frames] != meta['frame_indices']):
            raise ValueError('Prepared Pi3X/video frame identity changed')
    binding = dict(config=config, control='fixed_video', inputs=data.binding,
                   reference=file_record(config['reference']) if config.get('reference') else None)
    bound = out / 'pipeline_binding.json'
    if bound.exists() and read(bound) != binding:
        raise ValueError('Pipeline configuration or input binding changed; use a new output')
    write_frozen(bound, binding)
    observations = dict(data.manifest, frames=data.frames)
    if observations != data.manifest:
        frame_path = out / 'observations.json'
        if not frame_path.is_file() or read(frame_path) != observations:
            write(frame_path, observations)
    config['frames'] = str(frame_path)
    config['cameras'] = str(data.cameras_path)
    if artifacts := plugins.run_after_prep(config, out, data):
        config['plugin_artifacts'] = artifacts
    scales = plugins.artifact_paths(config, 'metric_scale')
    if len(scales) > 1:
        raise ValueError('Multiple metric_scale artifacts are not allowed')
    if scales:
        if stage == 'appearance' and config.get('source_scene') and (
                not saved_geometry.exists() or read(saved_geometry).get('scene') != config['source_scene']):
            raise ValueError('metric_scale cannot rescale cameras for an external source_scene. '
                             'Use geometry from this run or supply matching metric inputs without the scale hook.')
        config = rescale_inputs(config, out, read(scales[0])['scale'])
        data = load_inputs(config['frames'], config['cameras'])
    result = dict(control='fixed_video', frames=len(data.frames), input_binding=data.binding)
    service_tier = runtime.get('service_tier') if isinstance(runtime, dict) else None
    prev_service_tier = os.environ.get('AHA3D_SERVICE_TIER')
    if service_tier is not None:
        os.environ['AHA3D_SERVICE_TIER'] = str(service_tier)
    else:
        os.environ.pop('AHA3D_SERVICE_TIER', None)
    try:
        if stage == 'minimum':
            from aha3d.video_input import minimum_mode
            min_config = dict(config, **config.get('minimum', {}))
            result['minimum'] = minimum_mode.run(min_config, out / 'minimum', root)
        if stage in ('geometry', 'all'):
            geometry_config = dict(config, **config.get('geometry', {}))
            from aha3d.video_input import agent_geometry
            geometry = result['geometry'] = agent_geometry.run(geometry_config, out / 'geometry', root)
            stopped = geometry.get('resource_stop') in ('permission_denied', 'authentication_required', 'cancelled')
            if stopped or (geometry.get('status') != 'completed_G' and geometry.get('handoff', {}).get('integrity') != 'valid'):
                result['status'] = result['geometry'].get('status', 'partial_G')
                write(out / ('%s_result.json' % stage), result)
                return result
        if stage in ('appearance', 'all'):
            from aha3d.video_input import direct_appearance

            geometry = result.get('geometry')
            if stage == 'appearance' and saved_geometry.exists():
                saved = read(saved_geometry)
                if not config.get('source_scene') or saved.get('scene') == config['source_scene']:
                    if not saved.get('scene') or (saved.get('status') != 'completed_G' and
                            saved.get('handoff', {}).get('integrity') != 'valid'):
                        raise ValueError('Saved geometry has no usable scene for appearance')
                    geometry = saved
            source_scene = geometry['scene'] if geometry else config['source_scene']
            data = load_inputs(config['frames'], config['cameras'])
            handoff = geometry or config.get('geometry_result')
            if handoff and handoff.get('candidate'):
                from aha3d.video_input import agent_tools
                agent_tools.candidate(handoff['candidate'], data)
                if handoff['input_binding'] != data.binding:
                    raise ValueError('Candidate source binding changed')
            if geometry and not file_matches(source_scene, geometry.get('scene_file')):
                raise ValueError('Saved geometry changed before appearance')
            appearance_config = dict(config, **config.get('appearance', {}))
            appearance_config['source_scene'] = source_scene
            result['appearance'] = direct_appearance.run(appearance_config, out / 'appearance', data)
    finally:
        if prev_service_tier is None:
            os.environ.pop('AHA3D_SERVICE_TIER', None)
        else:
            os.environ['AHA3D_SERVICE_TIER'] = prev_service_tier
    write(out / ('%s_result.json' % stage), result)
    return result
