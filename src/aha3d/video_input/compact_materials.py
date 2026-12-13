"""Video appearance stage: window screens, keyframes, then the compact appearance controller."""
from pathlib import Path

from aha3d.io import file_record, read, write
from aha3d.video_input.fixed_inputs import load_inputs

METHOD = 'compact_appearance_v1'


def texture_code():
    """Photo-texture code shared by every apply (edge margin, rectified seamless swatches, family
    axes, planar completion, joint gains); bound so a resumed run cannot mix code versions."""
    from aha3d.appearance import source_texture, texture_completion, tile_frame
    from aha3d.workflow import appearance_fit
    return [Path(source_texture.__file__), Path(source_texture.__file__).with_name('source_texture_blender.py'),
            Path(texture_completion.__file__), Path(tile_frame.__file__), Path(appearance_fit.__file__)]


def run(config, out, root):
    geometry=config.get('geometry_result') or {}
    if geometry.get('candidate'):
        from . import agent_tools
        from types import SimpleNamespace
        agent_tools.candidate(geometry['candidate'],SimpleNamespace(binding=geometry['input_binding']))
    out, root = Path(out).resolve(), Path(root).resolve()
    data = load_inputs(config['frames'], config['cameras'])
    if config.get('mode') == 'agent_direct':
        from . import direct_appearance
        return direct_appearance.run(config, out, data)
    from aha3d.video_input import keyframes, fixed_appearance, window_screens
    binding = dict(method=METHOD, config=config, inputs=data.binding,
        scene=file_record(config['source_scene']), code={p.name:file_record(p) for p in
            [Path(__file__), Path(fixed_appearance.__file__),
             Path(__file__).with_name('window_screens.py'), Path(__file__).with_name('window_screens_blender.py'),
             Path(__file__).with_name('window_glass_sam3.py'), *texture_code()]})
    bound = out/'compact_binding.json'
    if bound.exists():
        if read(bound) != binding: raise ValueError('Compact method/input changed; use a new appearance output')
    elif out.exists() and any(out.iterdir()):
        raise ValueError('Existing appearance output has another controller; explicit new output required')
    if not bound.exists(): write(bound, binding)
    result_path = out/'materials_result.json'
    if result_path.exists():
        result = read(result_path)
        if result.get('appearance_method') != METHOD or any(file_record(p)!=v for p,v in result['artifacts'].items()):
            raise ValueError('Selected compact appearance artifacts changed')
        return result
    appearance = dict(config, texture_check=config.get('texture_check', True),
        skip_failed_operations=config.get('skip_failed_operations', True))
    if window_screens.option(config, 'window_screens', True):
        # Before lighting: window glazing and backlit blinds become screens.
        screens = window_screens.run(config, appearance['source_scene'], appearance['frames'], appearance['cameras'],
                                     out/'window_screens', config['runtime'])
        appearance.update(source_scene=screens['scene'], window_screens=str(out/'window_screens/result.json'))
    plan_path = out/'keyframes/keyframes.json'
    if not plan_path.exists():
        extra = (dict(reference_bundle=config['reference_bundle'])
                 if config.get('reference_source') == 'provided_rgbd' else {})
        keyframes.select(appearance['source_scene'], appearance['frames'], appearance['cameras'],
            config.get('pi3x'), config['runtime']['blender'], plan_path.parent,
            count=config.get('lighting_fit_views'), **extra)
    appearance['keyframes'] = str(plan_path)
    selected = fixed_appearance.run(appearance, out/'closed_loop', root)
    lighting_policy = dict(fast_analytical='analytical_lighting', full='authored_lighting')
    result = dict(selected, appearance_method=METHOD, scene_file=file_record(selected['scene']),
        accepted=False, formal_acceptance=False, source_fidelity='unaccepted',
        initial_A_saved_versions=1, extra_refinement_attempts=0, extra_refinement_successes=0,
        internal_apply_budget=dict(fixed_appearance.backend.BUDGET),
        lighting_policy=lighting_policy[selected.get('mode')],
        joint_policy='program_albedo_fit_and_real_render_selection' if selected.get('mode') == 'full'
        else 'program_albedo_fit')
    result['artifacts'] = {result['scene']:result['scene_file'], str(bound):file_record(bound)}
    write(result_path, result)
    return result
