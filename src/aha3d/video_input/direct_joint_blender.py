"""Fit regional lighting, diffuse color and surface response from input views."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.blender.rendering import configure_render
from aha3d.io import read, write
from aha3d.video_input import camera


def open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    return bpy.context.scene


def preview_pairs(scene, frames, out, *, percent=24, samples=8, python=None):
    """Render Survey frames and pair them using a host Python with Pillow."""
    python = python or os.environ.get('AHA3D_PYTHON')
    if not python or not shutil.which(python):
        raise RuntimeError('Pass python= or set AHA3D_PYTHON to an executable Python with Pillow')
    frames, out = list(frames), Path(out).resolve()
    r = scene.render
    image = r.image_settings
    raster = r.resolution_x, r.resolution_y, r.resolution_percentage
    settings = image.media_type, image.file_format, image.color_mode, image.color_depth
    current, subframe = scene.frame_current, scene.frame_subframe
    filepath, count = r.filepath, scene.cycles.samples
    try:
        image.media_type = 'IMAGE'
        r.resolution_percentage = percent
        scene.cycles.samples = samples
        renders = camera.render_frames(scene, [f['timeline_frame'] for f in frames], out)
    finally:
        r.resolution_x, r.resolution_y, r.resolution_percentage = raster
        image.media_type, image.file_format, image.color_mode, image.color_depth = settings
        r.filepath, scene.cycles.samples = filepath, count
        camera.set_frame(scene, current, subframe=subframe)

    jobs = [(str(f['path']), path, f['slot'], str(out / f"pair_{f['slot']}.jpg"), 'Preview')
            for f, path in zip(frames, renders)]
    pair = ('import json, sys\nfrom aha3d.engine.evidence import pair\n'
            'print(json.dumps([pair(*args) for args in json.load(sys.stdin)]))')
    pairs = subprocess.check_output([python, '-c', pair],
                                    input=json.dumps(jobs), text=True,
                                    env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2])))
    return dict(renders=renders, pairs=json.loads(pairs))


def geometry(scene, frames):
    """Compare actual evaluated surface arrays, transforms and source camera keys across saves."""
    r = scene.render
    keys = [camera.evaluated(scene, f['timeline_frame']) for f in frames]
    camera.set_frame(scene, frames[0]['timeline_frame'])
    dg = bpy.context.evaluated_depsgraph_get()
    objects = {}
    for obj in scene.objects:
        if obj.type == 'LIGHT':
            continue
        ev = obj.evaluated_get(dg)
        values = [obj.type, obj.parent and obj.parent.name, obj.get('instance_id'), obj.hide_render,
                  obj.visible_camera, np.array(ev.matrix_world)]
        if obj.type in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}:
            mesh = ev.to_mesh()
            for collection, key, size, dtype in [(mesh.vertices, 'co', 3, np.float32),
                                                  (mesh.loops, 'vertex_index', 1, np.int32),
                                                  (mesh.polygons, 'loop_start', 1, np.int32)]:
                data = np.empty(len(collection) * size, dtype=dtype)
                collection.foreach_get(key, data)
                values.append(data)
            ev.to_mesh_clear()
        objects[obj.name] = values
    objects[scene.camera.name].extend([scene.frame_start, scene.frame_end, r.fps, r.fps_base,
                                      r.resolution_x, r.resolution_y, r.resolution_percentage,
                                      np.stack([k for k, _ in keys]), np.stack([p for _, p in keys])])
    return objects


def verify(scene, frames, original):
    current = geometry(scene, frames)
    if original.keys() != current.keys():
        raise ValueError('Changed non-light objects: ' + str(original.keys() ^ current.keys()))
    for name, expected in original.items():
        for a, b in zip(expected, current[name], strict=True):
            if isinstance(a, np.ndarray):
                same = a.shape == b.shape and np.allclose(a, b, atol=1e-5, rtol=0)
            else:
                same = a == b
            if not same:
                raise ValueError('Direct appearance changed geometry or calibration: ' + name)
    images = [im for im in bpy.data.images if im.users and im.source == 'FILE']
    if bpy.data.libraries or any(not im.packed_file for im in images):
        raise ValueError('Direct appearance must pack its assets')
    return dict(non_light_objects=len(current), camera_keys=len(frames), packed_images=len(images))


def rgb(path):
    import OpenImageIO as oiio
    image = oiio.ImageInput.open(str(path))
    try:
        return np.asarray(image.read_image(format='float'), dtype=np.float32)[..., :3]
    finally:
        image.close()


def light_groups(scene):
    """One variable per independent lamp data block or named zone, plus the World."""
    groups = {}
    for obj in scene.objects:
        if obj.type != 'LIGHT' or obj.hide_render or obj.data.energy <= 0:
            continue
        key = 'lamp:' + str(obj.get('appearance_light_group') or obj.data.name)
        groups.setdefault(key, []).append(obj)
    world = scene.world
    if world and world.node_tree:
        sockets = [n.inputs['Strength'] for n in world.node_tree.nodes if n.type == 'BACKGROUND']
        if sockets and all(not s.is_linked for s in sockets) and any(s.default_value > 0 for s in sockets):
            groups['world'] = [world]
    return groups


def register_passes(scene):
    # Light groups give the contribution of each region in the same path trace.
    layers = {}
    for key, members in light_groups(scene).items():
        name = bpy.context.view_layer.lightgroups.add(name=f'Direct{len(layers)}').name
        for member in members:
            member.lightgroup = name
        layers[key] = 'Combined_' + name
    return layers


def read_layers(path):
    import OpenImageIO as oiio
    image = oiio.ImageInput.open(str(path))
    if image is None:
        raise ValueError('Cannot read render layers: ' + str(path))
    layers, index = {}, 0
    try:
        while image.seek_subimage(index, 0):
            spec = image.spec()
            name = spec.getattribute('name') or ''
            layers[name.split('.', 1)[-1]] = np.asarray(image.read_image(format='float'), dtype=np.float32)
            index += 1
    finally:
        image.close()
    return layers


def render_layers(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return read_layers(path)


def configure(scene, spec):
    settings = scene.render.image_settings
    settings.media_type = 'MULTI_LAYER_IMAGE'
    settings.file_format = 'OPEN_EXR_MULTILAYER'
    settings.color_depth = '32'
    scene.render.use_compositing = False
    scene.render.resolution_percentage = int(spec.get('resolution_percentage', 50))


def render(scene, frame, path, layers=None):
    camera.set_frame(scene, frame['timeline_frame'])
    if layers is not None:
        configure(scene, dict(resolution_percentage=scene.render.resolution_percentage))
        layer = bpy.context.view_layer
        layer.use_pass_material_index = True
        layer.use_pass_diffuse_color = True
        passes = render_layers(scene, path.with_suffix('.exr'))
        ids = passes['Material Index'][..., 0].astype(int)
        ids[passes['Diffuse Color'][..., :3].max(axis=2) < .025] = 0
        # Light groups contain noisy linear radiance, even for a denoised beauty.
        total = passes.get('Noisy Image', passes['Combined'])[..., :3].sum(2)
        shares = [passes[k][..., :3].sum(2) / np.maximum(total, 1e-5) for k in layers.values()]
        basis = np.stack(shares, axis=2).clip(0, 1) if shares else np.empty((*ids.shape, 0))
        path.with_suffix('.exr').unlink()
    else:
        bpy.ops.render.render()
    output = scene.render.image_settings
    output.media_type = 'IMAGE'
    output.file_format = 'PNG'
    output.color_mode = 'RGB'
    output.color_depth = '8'
    bpy.data.images['Render Result'].save_render(str(path), scene=scene)
    return rgb(path) if layers is None else (rgb(path), ids, basis)


def interior(ids):
    valid = ids > 0
    for axis in (0, 1):
        valid &= (ids == np.roll(ids, 1, axis)) & (ids == np.roll(ids, -1, axis))
    valid[[0, -1]] = False
    valid[:, [0, -1]] = False
    return valid


def regions(ids, valid):
    pixels = np.flatnonzero(valid)
    labels = ids.ravel()[pixels]
    order = labels.argsort()
    unique, starts, counts = np.unique(labels[order], return_index=True, return_counts=True)
    for label, start, count in zip(unique, starts, counts):
        if count >= 128:
            yield label, pixels[order[start:start+count]]


def fit(samples, names, layers):
    """Joint log-space ridge fit of lamp powers and per-material albedo.

    A pixel's log sensitivity to lamp power is its share of linear radiance.
    Shrink material intercepts and eliminate them before solving for lights.
    """
    rows = {}
    n = len(layers)
    for src, pred, ids, basis in samples:
        valid = interior(ids) & (src.min(2) > .04) & (pred.min(2) > .04) & (np.maximum(src, pred).max(2) < .97)
        for label, pixels in regions(ids, valid):
            idx = np.unravel_index(pixels, ids.shape)
            y = 2 * np.log(src[idx] / pred[idx])
            x = basis[idx].astype(float)
            # Clip outliers from small occlusions and misregistered texture edges.
            center = np.median(y, axis=0)
            y = center + (y - center).clip(-.4, .4)
            rows.setdefault(names[label], []).append((x, y, center))

    gram, rhs = np.zeros((n, n)), np.zeros(n)
    estimates = {}
    weight = 0.
    for name, views in rows.items():
        if len(views) < 2:
            continue
        shifts = np.stack([v[2] for v in views])
        median = np.median(shifts, axis=0)
        if np.median(np.abs(shifts - median)) > .20:
            continue
        x = np.concatenate([v[0] for v in views])
        y = np.concatenate([v[1] for v in views])
        w = len(x) ** -.5
        weight += w * len(x)
        # Penalize albedo changes, leaving 60 percent of the residual for color.
        centered = x - .6 * x.mean(axis=0)
        gram += w * (centered.T @ x)
        rhs += w * (centered.T @ y.mean(axis=1))
        estimates[name] = (x, y)
    delta = np.linalg.solve(gram + np.eye(n) * (.025 * weight + 1e-8), rhs).clip(-.38, .38)
    delta[np.abs(delta) < .025] = 0
    lights = {k: float(np.exp(d)) for k, d in zip(layers, delta) if d}
    gains = {}
    for name, (x, y) in estimates.items():
        shift = np.median(y - (x @ delta)[:, None], axis=0)
        if max(abs(shift)) < .08:
            continue
        shift = shift.mean() + np.clip(shift - shift.mean(), -.14, .14)
        gains[name] = np.exp(np.clip(.6 * shift, -.32, .32)).tolist()
    return dict(light_gains=lights, material_gains=gains)


def base_color(mat):
    if not mat.node_tree:
        return None
    shaders = [n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']
    if len(shaders) != 1:
        return None
    shader = shaders[0]
    for key in ('Metallic', 'Transmission Weight', 'Emission Strength'):
        socket = shader.inputs[key]
        if socket.is_linked or socket.default_value > .1:
            return None
    return shader.inputs['Base Color']


def apply(scene, proposal):
    for key, members in light_groups(scene).items():
        gain = proposal['light_gains'].get(key, 1.)
        if key == 'world':
            for node in scene.world.node_tree.nodes:
                if node.type == 'BACKGROUND':
                    node.inputs['Strength'].default_value *= gain
        else:
            for lamp in {obj.data for obj in members}:
                lamp.energy *= gain
    for name, gains in proposal['material_gains'].items():
        mat = bpy.data.materials[name]
        socket = base_color(mat)
        if socket.is_linked:
            graph = mat.node_tree
            src = socket.links[0].from_socket
            mult = graph.nodes.new('ShaderNodeMixRGB')
            mult.label = 'Selective albedo gain'
            mult.blend_type = 'MULTIPLY'
            mult.inputs[0].default_value = 1
            mult.inputs[2].default_value = (*gains, 1)
            mult.location = socket.node.location.x - 200, socket.node.location.y
            graph.links.new(src, mult.inputs[1])
            graph.links.new(mult.outputs[0], socket)
        else:
            color = socket.default_value
            socket.default_value = (*np.clip(np.array(color[:3]) * gains, 0, 1), color[3])


def surface_edits(names):
    """Probe softer highlights and weaker relief only on supported shaders."""
    edits = {'roughness': {}, 'bump': {}}
    for name in names:
        shader = base_color(bpy.data.materials[name]).node
        roughness = shader.inputs['Roughness']
        if roughness.is_linked or roughness.default_value < .6:
            edits['roughness'][name] = .14
        normal = shader.inputs['Normal']
        if normal.is_linked and normal.links[0].from_node.type == 'BUMP':
            bump = normal.links[0].from_node
            strength = bump.inputs['Strength']
            if strength.is_linked or strength.default_value > .05:
                edits['bump'][name] = .4
    return edits


def change_surface(kind, edits):
    for name, value in edits.items():
        mat = bpy.data.materials[name]
        shader = base_color(mat).node
        rough = kind == 'roughness'
        socket = (shader.inputs['Roughness'] if rough else
                  shader.inputs['Normal'].links[0].from_node.inputs['Strength'])
        if socket.is_linked:
            graph = mat.node_tree
            src = socket.links[0].from_socket
            node = graph.nodes.new('ShaderNodeMath')
            node.operation = 'ADD' if rough else 'MULTIPLY'
            node.use_clamp = True
            node.location = socket.node.location.x - 200, socket.node.location.y - 240
            node.inputs[1].default_value = value
            graph.links.new(src, node.inputs[0])
            graph.links.new(node.outputs[0], socket)
        else:
            old = socket.default_value
            socket.default_value = min(1., old + value) if rough else old * value


def response(image, kind):
    y = image.mean(axis=2)
    if kind == 'roughness':
        return y.ravel()
    # Measure local relief without comparing the phase of individual texels.
    neighbors = sum(np.roll(y, step, axis) for axis in (0, 1) for step in (-1, 1))
    return np.abs(y - neighbors * .25).ravel()


def surface_fit(views, names, render_trial):
    supported = {}
    for i, (_, _, ids) in views.items():
        for label, pixels in regions(ids, interior(ids)):
            supported.setdefault(names[label], {})[i] = pixels
    edits = surface_edits(name for name, masks in supported.items() if len(masks) >= 2)
    selected = {}
    for kind, trial in edits.items():
        if not trial:
            continue
        images = render_trial(kind, trial)
        stats = {}
        for i, (src, pred, _) in views.items():
            values = [response(img, kind) for img in (src, pred, images[i])]
            for name in trial:
                pixels = supported[name].get(i)
                if pixels is None:
                    continue
                if kind == 'roughness':
                    # Highlight tail above the median, insensitive to a constant exposure offset.
                    target, base, test = [np.percentile(v[pixels], 98) - np.median(v[pixels]) for v in values]
                else:
                    target, base, test = [v[pixels].mean() for v in values]
                stats.setdefault(name, []).append((abs(base - target), abs(test - target)))
        for name, errors in stats.items():
            before, after = np.array(errors).T
            if (after < before).sum() >= 2 and after.mean() < .9 * before.mean():
                selected.setdefault(kind, {})[name] = trial[name]
    return selected, {k: len(v) for k, v in edits.items()}


def preview(scene, spec):
    configure_render(scene, mode='preserve', engine='cycles', samples=12,
                     cycles_device='GPU' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'CPU')
    scene.render.resolution_percentage = spec['percentage']
    scene.render.use_compositing = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 63


def main(path):
    spec = read(path)
    out = path.parent
    frames = read(spec['frames'])['frames']
    original = geometry(open_scene(spec['source']), frames)
    scene = open_scene(spec['authored'])
    checks = verify(scene, frames, original)
    result = dict(scene=spec['authored'], checks=checks, applied=False, slots=spec['slots'])
    if spec['joint_fit'] == 'selective' and len(spec['slots']) >= 3:
        slots = spec['slots']
        validation = slots[2::3]
        training = [i for i in slots if i not in validation]
        preview(scene, spec)
        names = {}
        for idx, mat in enumerate(bpy.data.materials, 1):
            mat.pass_index = idx if base_color(mat) is not None else 0
            if mat.pass_index:
                names[mat.pass_index] = mat.name
        sources = {i: rgb(out / f'source_{i}.png') for i in slots}
        layers = register_passes(scene)
        samples = {i: (sources[i], *render(scene, frames[i], out / f'before_{i}.png', layers))
                   for i in training}
        proposal = fit(samples.values(), names, layers)
        result.update(proposal, fit_slots=training, validation_slots=validation, light_groups=list(layers))

        def calibrated():
            current = open_scene(spec['authored'])
            apply(current, proposal)
            return current

        def images(current, label, indices):
            preview(current, spec)
            return {i: render(current, frames[i], out / f'{label}_{i}.png') for i in indices}

        def trial(kind, edits):
            current = calibrated()
            change_surface(kind, edits)
            return images(current, kind, training)

        def errors(current, label):
            rendered = images(current, label, validation)
            return [float(np.abs(rendered[i] - sources[i]).mean()) for i in validation]

        before = errors(open_scene(spec['authored']), 'before')
        best = before
        result.update(before_mae=before, selected='authored')
        if proposal['light_gains'] or proposal['material_gains']:
            calibrated_images = images(calibrated(), 'calibrated', training)
            views = {i: (sources[i], calibrated_images[i], samples[i][2]) for i in training}
            base = errors(calibrated(), 'calibrated')
            result['calibrated_mae'] = base
            if np.mean(base) < np.mean(best):
                best = base
                result['selected'] = 'calibrated'
        else:
            views = {i: row[:3] for i, row in samples.items()}
        surfaces, tested = surface_fit(views, names, trial)
        result.update(surface_edits=surfaces, surface_tested=tested)
        if surfaces:
            current = calibrated()
            for kind, edits in surfaces.items():
                change_surface(kind, edits)
            refined = errors(current, 'surface')
            result['surface_mae'] = refined
            if np.mean(refined) < np.mean(best):
                best = refined
                result['selected'] = 'surface'

        if result['selected'] != 'authored':
            current = calibrated()
            if result['selected'] == 'surface':
                for kind, edits in surfaces.items():
                    change_surface(kind, edits)
            candidate = out / 'selective.blend'
            bpy.ops.wm.save_as_mainfile(filepath=str(candidate), copy=True)
            verify(open_scene(candidate), frames, original)
            result.update(scene=str(candidate), applied=True)
        result['after_mae'] = best
    elif spec['joint_fit'] == 'selective':
        result['reason'] = 'Fewer than three input views for separate fit and validation'
    write(out / 'review_result.json', result)


if __name__ == '__main__':
    main(Path(sys.argv[sys.argv.index('--') + 1]))
