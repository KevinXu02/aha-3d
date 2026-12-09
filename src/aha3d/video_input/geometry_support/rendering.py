"""Source-camera Workbench diagnostics; official appearance scoring is unchanged."""
import os
from pathlib import Path

from aha3d.io import file_record, read, write
from aha3d.video_input import adaptive_tools, agent_tools

POLICY = 'workbench_geometry_v2'
HERE = Path(__file__).resolve().parent


def mode(config, request=None):
    value = (request or {}).get('diagnostic_mode', config.get('scope_preview_mode', 'material'))
    if value not in ('gray', 'material'):
        raise ValueError('diagnostic_mode must be gray or material (authored base colors only)')
    return value


def matches(renderer, config, selected_mode):
    return (renderer.get('policy') == POLICY and renderer.get('mode') == selected_mode
            and renderer.get('execution_device', 'cpu') == config.get('workbench_device', 'cpu'))


def run(operation, config, data, request, out, root):
    if operation != 'render_views':
        return agent_tools.run(operation, config, data, request, out, root)
    if request.get('style', 'clay') != 'clay':
        raise ValueError('Geometry-stage views use Workbench: style=clay with diagnostic_mode=gray or material. Cycles shader/lighting rendering belongs to the material stage.')
    out = Path(out).resolve(); record = agent_tools.candidate(request['candidate'], data)
    selected_mode = mode(config, request)
    slots = adaptive_tools.selected_slots(data, request['slots'])
    percent = request.get('percent', 100)
    samples = request.get('samples', 8)
    if type(percent) is not int or not 10 <= percent <= 100 or type(samples) is not int or not 1 <= samples <= 128:
        raise ValueError('Use render percent10..100 and samples1..128; Workbench uses fixed AA')
    receipt_path = out/'receipt.json'
    if receipt_path.exists():
        receipt = agent_tools.verify_receipt(receipt_path)
        renderer = receipt.get('result', {}).get('renderer', {})
        if (receipt['operation'] != operation or receipt['request'] != request
                or receipt['candidate_id'] != record['candidate_id']
                or not matches(renderer, config, selected_mode)):
            raise ValueError('Diagnostic output belongs to another request/renderer/candidate')
        return receipt
    out.mkdir(parents=True, exist_ok=False)
    folder = out/'render'; folder.mkdir()
    expected_size, frames = adaptive_tools.preview_views(data, slots, percent)
    spec = dict(size=list(expected_size), views=frames, percent=100, mode=selected_mode)
    write(folder/'request.json', spec)
    runtime = config['runtime']
    command = [str(runtime['blender']), '-b', record['scene'], '-t', str(runtime.get('threads', 4)),
        '--disable-autoexec', '--python-exit-code', '1', '-P', str(HERE/'rendering_blender.py'),
        '--', str(folder/'request.json'), str(folder)]
    from aha3d import workbench_runtime
    env = dict(os.environ, PYTHONPATH=str(Path(root)/'src')+os.pathsep+str(root))
    session = config.get('_diagnostic_worker')
    if session is None:
        gpu_binding = workbench_runtime.run(config, command, folder/'blender.log', env=env)
        worker = read(folder/'worker.json')
    else:
        worker = session.request('rendering', dict(scene=record['scene'], spec=str(folder/'request.json'), out=str(folder)))
        gpu_binding = session.binding
        write(folder/'gpu_execution.json', gpu_binding)
        write(folder/'worker.json', worker)
    workbench_runtime.verify(worker, gpu_binding)
    if not matches(worker['renderer'], config, selected_mode):
        raise ValueError('Diagnostic worker renderer differs from requested policy')
    if agent_tools.candidate(request['candidate'], data) != record:
        raise ValueError('Diagnostic rendering changed its saved input')
    from PIL import Image
    images = []
    for view in frames:
        path = folder/('slot_%06d.png' % view['slot'])
        with Image.open(path) as picture:
            if picture.size != expected_size:
                raise ValueError('Rendered raster differs from exact requested camera raster')
        images.append(dict(view, path=str(path)))
    result = dict(status='available', renderer=worker['renderer'], render_percent=percent,
        images=images, source_images=[dict(slot=s,path=data.frames[s]['path']) for s in slots])
    artifacts = {str(p):file_record(p) for p in out.rglob('*') if p.is_file() and not p.name.startswith('.nfs')}
    for path in [request['candidate'], record['scene'], record['camera'], str(HERE/'rendering_blender.py')]:
        artifacts[str(Path(path).resolve())] = file_record(path)
    for relative in ('src/aha3d/blender/workbench.py', 'src/aha3d/xvfb_guard.py',
                     'src/aha3d/video_input/adaptive_blender.py', 'src/aha3d/video_input/camera.py',
                     'src/aha3d/video_input/review_runner.py'):
        path = Path(root)/relative
        artifacts[str(path.resolve())] = file_record(path)
    for s in slots:
        artifacts[data.frames[s]['path']] = file_record(data.frames[s]['path'])
    driver = config.get('scope_software_gl_dri') if config.get('workbench_device','cpu') == 'cpu' else None
    if driver:
        path = Path(driver)/'swrast_dri.so'
        artifacts[str(path.resolve())] = file_record(path)
    receipt = dict(operation=operation, request=request, candidate_id=record['candidate_id'], result=result, artifacts=artifacts)
    write(receipt_path, receipt)
    return receipt
