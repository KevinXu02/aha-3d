"""GPU feature strokes for the existing X-ray diagnostic, inside a Blender worker.

The shared depth/ID raster and isolated target masks are immutable inputs.  Only
one quad per feature edge is uploaded: visibility and seven-pixel dash phase are
evaluated in the fragment shader, without CPU subpixel segment expansion.
"""
from pathlib import Path
import time

import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from aha3d.video_input.gpu_visibility import _project

AA = 3
WHITE = (255, 255, 255, 245)
DARK = (12, 18, 26, 210)


def _color(value):
    if isinstance(value, str):
        text = value.lstrip('#')
        value = tuple(int(text[i:i + 2], 16) for i in range(0, len(text), 2))
    if len(value) == 3:
        value = (*value, 255)
    return tuple(float(v) / 255 for v in value)


def _contours(mask, visible):
    """Same isolated-silhouette boundary and dash phase as group_xray.contours."""
    mask = np.asarray(mask, bool)
    height, width = mask.shape
    outside = np.zeros((height + 2, width + 2), bool)
    outside[1:-1, 1:-1] = ~mask
    hidden, front = [], []
    for (dy, dx), a, b, transpose in [
        ((-1, 0), (0, 0), (1, 0), False),
        ((1, 0), (0, 1), (1, 1), False),
        ((0, -1), (0, 0), (0, 1), True),
        ((0, 1), (1, 0), (1, 1), True),
    ]:
        found = mask & outside[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
        if transpose:
            x, y = np.nonzero(found.T)
        else:
            y, x = np.nonzero(found)
        seen = visible[y, x]
        dashed = ((x + y) // 6) % 2 == 0
        segments = np.stack((np.stack((x + a[0], y + a[1]), 1),
                             np.stack((x + b[0], y + b[1]), 1)), 1)
        hidden.append(segments[~seen & dashed])
        front.append(segments[seen])
    return (np.concatenate(hidden).reshape(-1, 2, 2),
            np.concatenate(front).reshape(-1, 2, 2))


def _mask(saved, part, box, shown, object_ids, selected):
    """Crop an isolated mask without manufacturing a boundary at the ROI edge."""
    width, height = shown
    y, x = np.mgrid[:height, :width]
    scale = np.asarray(shown) / (np.asarray(box[2:]) - box[:2])
    nx = np.floor(box[0] + (x + .5) / scale[0]).astype(int)
    ny = np.floor(box[1] + (y + .5) / scale[1]).astype(int)
    nx = np.clip(nx, 0, object_ids.shape[1] - 1)
    ny = np.clip(ny, 0, object_ids.shape[0] - 1)
    bounds = part['bbox_xyxy']
    valid = (nx >= bounds[0]) & (nx < bounds[2]) & (ny >= bounds[1]) & (ny < bounds[3])
    result = np.zeros((height, width), bool)
    result[valid] = saved[ny[valid] - bounds[1], nx[valid] - bounds[0]]
    return result, result & np.isin(object_ids[ny, nx], selected)


class XRayCompositor:
    """Keep shaders, uploaded frame depth and feature batches in one GPU context."""

    def __init__(self):
        self.frames = {}
        self.targets = {}
        self.surfaces = {}
        self.scope = None
        self.stroke = self._stroke_shader()
        self.resolve = self._resolve_shader()
        self.screen = batch_for_shader(self.resolve, 'TRIS', {
            'position': [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]},
            indices=[(0, 1, 2), (0, 2, 3)])

    @staticmethod
    def _stroke_shader():
        interface = gpu.types.GPUStageInterfaceInfo('xray_stroke_data')
        interface.flat('VEC4', 'segment')
        interface.flat('VEC2', 'inverse_z')
        interface.flat('VEC2', 'interval')
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('VEC2', 'shown_size')
        info.push_constant('VEC4', 'crop')
        info.push_constant('FLOAT', 'stroke_width')
        info.push_constant('FLOAT', 'sample_scale')
        info.push_constant('VEC4', 'stroke_color')
        info.push_constant('INT', 'hidden_pass')
        info.push_constant('INT', 'feature')
        info.sampler(0, 'FLOAT_2D', 'depth_image')
        info.vertex_in(0, 'VEC4', 'endpoints')
        info.vertex_in(1, 'VEC2', 'depths')
        info.vertex_in(2, 'VEC2', 'limits')
        info.vertex_in(3, 'VEC2', 'corner')
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', 'out_color')
        info.vertex_source('''
void main() {
    segment = endpoints;
    inverse_z = depths;
    interval = limits;
    vec2 direction = endpoints.zw / max(length(endpoints.zw), 1e-8);
    vec2 normal = vec2(-direction.y, direction.x);
    float t = mix(limits.x, limits.y, corner.x);
    vec2 p = endpoints.xy + endpoints.zw * t;
    p += normal * corner.y * (stroke_width * .5 + 1.0);
    p += direction * (corner.x * 2.0 - 1.0) * .5;
    gl_Position = vec4(2.0 * p.x / shown_size.x - 1.0,
                       1.0 - 2.0 * p.y / shown_size.y, 0.0, 1.0);
}''')
        info.fragment_source('''
void main() {
    vec2 p = vec2(gl_FragCoord.x, shown_size.y * sample_scale - gl_FragCoord.y) / sample_scale;
    float length_squared = dot(segment.zw, segment.zw);
    if (length_squared < 1e-12) discard;
    float t = dot(p - segment.xy, segment.zw) / length_squared;
    float end_pad = (0.5 / sample_scale) / sqrt(length_squared);
    if (t < interval.x - end_pad || t > interval.y + end_pad) discard;
    float along = clamp(t, interval.x, interval.y);
    vec2 center = segment.xy + along * segment.zw;
    vec2 direction = segment.zw / sqrt(length_squared);
    float distance = abs(dot(p - center, vec2(-direction.y, direction.x)));
    // Analytic screen-space stroke coverage. Bounded raster sampling and
    // the GPU Lanczos resolve supply AA while retaining RGBA replacement.
    if (distance > stroke_width * .5) discard;
    if (feature != 0) {
        float z = 1.0 / mix(inverse_z.x, inverse_z.y, along);
        vec2 native = crop.xy + center * crop.zw;
        ivec2 xy = clamp(ivec2(floor(native)), ivec2(0), textureSize(depth_image, 0) - 1);
        float observed = texelFetch(depth_image, xy, 0).r;
        bool hidden = observed > 0.0 && observed < z - max(0.0002, .002 * z);
        if (hidden != (hidden_pass != 0)) discard;
        if (hidden && (int(floor(sqrt(length_squared) * along / 7.0)) % 2 != 0)) discard;
    }
    out_color = stroke_color;
}''')
        return gpu.shader.create_from_info(info)

    @staticmethod
    def _resolve_shader():
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('VEC2', 'shown_size')
        info.sampler(0, 'FLOAT_2D', 'overlay_image')
        info.sampler(1, 'FLOAT_2D', 'source_image')
        info.vertex_in(0, 'VEC2', 'position')
        info.fragment_out(0, 'VEC4', 'out_color')
        info.vertex_source('void main(){gl_Position=vec4(position,0.0,1.0);}')
        info.fragment_source('''
float lanczos(float x) {
    x = abs(x);
    if (x < 1e-5) return 1.0;
    if (x >= 3.0) return 0.0;
    float p = 3.141592653589793 * x;
    return sin(p) * sin(p / 3.0) / (p * p / 3.0);
}
void main() {
    // Pillow's RGBA resize filters premultiplied channels. The same separable
    // Lanczos3 kernel is applied at the available supersampling factor.
    int aa = textureSize(overlay_image, 0).x / int(shown_size.x);
    ivec2 source_xy = ivec2(int(gl_FragCoord.x), int(shown_size.y - gl_FragCoord.y));
    vec3 background = texelFetch(source_image, source_xy, 0).rgb;
    if (aa == 1) {
        vec4 pixel = texelFetch(overlay_image, ivec2(gl_FragCoord.xy), 0);
        out_color = vec4(mix(background, pixel.rgb, pixel.a), 1.0);
        return;
    }
    vec2 center = gl_FragCoord.xy * float(aa);
    ivec2 start = ivec2(floor(center - vec2(3 * aa)));
    ivec2 maximum = textureSize(overlay_image, 0) - 1;
    vec4 filtered = vec4(0.0);
    float total = 0.0;
    for (int y = 0; y < 6 * aa; ++y) {
        int sy = start.y + y;
        float wy = lanczos((float(sy) + .5 - center.y) / float(aa));
        for (int x = 0; x < 6 * aa; ++x) {
            int sx = start.x + x;
            if (sx < 0 || sy < 0 || sx > maximum.x || sy > maximum.y) continue;
            float weight = wy * lanczos((float(sx) + .5 - center.x) / float(aa));
            vec4 pixel = texelFetch(overlay_image, ivec2(sx, sy), 0);
            filtered += vec4(pixel.rgb * pixel.a, pixel.a) * weight;
            total += weight;
        }
    }
    filtered /= total;
    filtered.a = clamp(filtered.a, 0.0, 1.0);
    filtered.rgb = clamp(filtered.rgb, vec3(0.0), vec3(filtered.a));
    out_color = vec4(filtered.rgb + background * (1.0 - filtered.a), 1.0);
}''')
        return gpu.shader.create_from_info(info)

    @staticmethod
    def _texture(array, format):
        array = np.ascontiguousarray(array, np.float32)
        return gpu.types.GPUTexture((array.shape[1], array.shape[0]), format=format,
                                    data=gpu.types.Buffer('FLOAT', array.size, array.ravel()))

    def _frame(self, saved):
        key = str(saved['data'])
        if key not in self.frames:
            with np.load(key) as data:
                depth, ids = data['depth'], data['object_ids']
            self.frames[key] = (self._texture(depth, 'R32F'), ids)
        return self.frames[key]

    def _batch(self, p0, delta, lo, hi, z0, z1):
        count = len(p0)
        if not count:
            return None
        # Fixed four vertices per feature, independent of projected length.
        # This is not the historical subpixel segment expansion.
        packed = np.concatenate((p0, delta), axis=1).astype(np.float32)
        inverse = np.stack((1 / z0, 1 / z1), axis=1).astype(np.float32)
        limits = np.stack((lo, hi), axis=1).astype(np.float32)
        indices = np.arange(count, dtype=np.int32)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3], np.int32)
        return batch_for_shader(self.stroke, 'TRIS', {
            'endpoints': np.repeat(packed, 4, axis=0),
            'depths': np.repeat(inverse, 4, axis=0),
            'limits': np.repeat(limits, 4, axis=0),
            'corner': np.tile(np.array([[0, -1], [1, -1], [1, 1], [0, 1]], np.float32), (count, 1)),
        }, indices=indices.reshape(-1, 3))

    def _outline_batch(self, segments):
        segments = np.asarray(segments, np.float32).reshape(-1, 2, 2)
        count = len(segments)
        return self._batch(segments[:, 0], segments[:, 1] - segments[:, 0],
                           np.zeros(count), np.ones(count), np.ones(count), np.ones(count))

    def _target(self, frame, identity, box, shown, object_ids):
        part = frame['targets'][identity]
        key = (str(frame['data']), str(part['path']), tuple(box), tuple(shown))
        if key not in self.targets:
            with np.load(part['path']) as saved:
                edges, isolated = saved['world_edges'], saved['mask']
            scale = np.asarray(shown) / (np.asarray(box[2:]) - box[:2])
            projection = _project(edges, np.asarray(frame['K']), np.asarray(frame['c2w']),
                                  frame['near'], frame['far'], shown, np.asarray(box[:2]), scale)
            mask, visible = _mask(isolated, part, box, shown, object_ids, part['object_ids'])
            hidden, front = _contours(mask, visible)
            edge_batch = self._batch(*projection)
            self.targets[key] = dict(edges=edge_batch, hidden=self._outline_batch(hidden),
                                     front=self._outline_batch(front),
                                     context=self._outline_batch(np.concatenate((hidden, front))),
                                     stats=dict(feature_edge_count=len(edges), projected_edge_count=len(projection[0]),
                                                visible_samples=int(visible.sum()), hidden_samples=int((mask & ~visible).sum()),
                                                contour_segments=len(hidden) + len(front)))
        return self.targets[key]

    def _surface(self, shown, aa):
        key = tuple(shown)
        if key not in self.surfaces:
            # A render surface belongs to the current display dimensions only.
            self.surfaces.clear()
            width, height = shown
            overlay = gpu.types.GPUTexture((width * aa, height * aa), format='RGBA16F')
            final = gpu.types.GPUTexture((width, height), format='RGBA16F')
            self.surfaces[key] = (overlay, gpu.types.GPUFrameBuffer(color_slots=overlay),
                                  final, gpu.types.GPUFrameBuffer(color_slots=final))
        return self.surfaces[key]

    def render(self, request):
        started = time.monotonic()
        frame, box, shown = request['frame'], request['box'], request['shown']
        scope = request.get('cache_scope', str(Path(frame['data']).parent))
        if scope != self.scope:
            # Atlas directories identify immutable candidate geometry. Release
            # previous-candidate GPU allocations when the worker moves on.
            self.targets.clear()
            self.frames.clear()
            self.scope = scope
        width, height = shown
        depth, ids = self._frame(frame)
        targets = {identity: self._target(frame, identity, box, shown, ids)
                   for identity in request['target_ids']}
        source = np.load(request['source'])
        if source.shape != (height, width, 3) or source.dtype != np.uint8:
            raise ValueError('GPU X-ray source must be cropped/resized uint8 RGB with shown dimensions')
        rgba = np.ones((height, width, 4), np.float32)
        rgba[..., :3] = source / 255.
        source_texture = self._texture(rgba, 'RGBA16F')
        aa = min(AA, max(1, 720 // min(shown)))
        overlay, overlay_fb, final, final_fb = self._surface(shown, aa)
        colors = request['colors']
        prepared = time.monotonic() - started
        outputs = []
        viewport = gpu.state.viewport_get()
        try:
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
            gpu.state.face_culling_set('NONE')
            # The old Pillow overlay replaces RGBA pixels before one composite.
            gpu.state.blend_set('NONE')
            for panel in request['panels']:
                panel_started = time.monotonic()
                with overlay_fb.bind():
                    gpu.state.viewport_set(0, 0, width * aa, height * aa)
                    overlay_fb.clear(color=(0, 0, 0, 0))
                    shader = self.stroke
                    shader.bind()
                    shader.uniform_float('shown_size', shown)
                    shader.uniform_float('sample_scale', aa)
                    shader.uniform_float('crop', (*box[:2], (box[2] - box[0]) / width, (box[3] - box[1]) / height))
                    shader.uniform_sampler('depth_image', depth)

                    def draw(batch, color, stroke_width, feature=False, hidden=False):
                        if batch is None:
                            return
                        shader.uniform_float('stroke_width', round(stroke_width * aa) / aa)
                        shader.uniform_float('stroke_color', _color(color))
                        shader.uniform_int('feature', int(feature))
                        shader.uniform_int('hidden_pass', int(hidden))
                        batch.draw(shader)

                    for identity in panel.get('faint_targets', []):
                        draw(targets[identity]['context'], (245, 245, 245, 155), 3.)
                        draw(targets[identity]['context'], (95, 105, 115, 105), 1.5)
                    # Across the complete selected group hidden precedes visible.
                    for hidden in (True, False):
                        edge_width, outline_width = (2.5, 4.2) if hidden else (3., 6.5)
                        for identity in panel['full_targets']:
                            target = targets[identity]
                            outline = target['hidden' if hidden else 'front']
                            for color, extra in ((DARK, 2.8), (WHITE, 1.2), (colors[identity], 0.)):
                                draw(target['edges'], color, edge_width + extra, True, hidden)
                                draw(outline, color, outline_width + extra)
                with final_fb.bind():
                    gpu.state.viewport_set(0, 0, width, height)
                    self.resolve.bind()
                    self.resolve.uniform_float('shown_size', shown)
                    self.resolve.uniform_sampler('overlay_image', overlay)
                    self.resolve.uniform_sampler('source_image', source_texture)
                    self.screen.draw(self.resolve)
                    pixels = np.asarray(final_fb.read_color(0, 0, width, height, 4, 0, 'FLOAT')).reshape(height, width, 4)
                    rgb = np.clip(np.rint(pixels[::-1, :, :3] * 255), 0, 255).astype(np.uint8)
                path = Path(panel['output'])
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, rgb)
                outputs.append(dict(path=str(path), stats=dict(
                    prepare_seconds=prepared, draw_resolve_readback_seconds=time.monotonic() - panel_started,
                    targets={identity: targets[identity]['stats'] for identity in panel['full_targets']},
                    supersampling=aa, cpu_subpixel_segments=0,
                    draw_order='faint; all hidden; all visible; per target dark/white/color edge and contour')))
        finally:
            gpu.state.viewport_set(*viewport)
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
            gpu.state.blend_set('NONE')
        return outputs


_COMPOSITOR = None


def reset():
    global _COMPOSITOR
    _COMPOSITOR = None


def run(payload):
    """Dispatch ``xray_overlay`` in a persistent GPU worker, with no lease/init.

    payload.requests[] contains frame (the shared visibility frame dictionary),
    source (cropped uint8 RGB .npy), box, shown, target_ids, colors, and panels.
    Each panel contains full_targets, faint_targets and output (RGB .npy).
    Optional cache_scope overrides the candidate atlas directory cache identity.
    frame.targets must contain the complete isolated target masks, even when the
    target is behind another object. Input files are immutable cache identities.
    """
    global _COMPOSITOR
    if _COMPOSITOR is None:
        _COMPOSITOR = XRayCompositor()
    started = time.monotonic()
    outputs = []
    for request in payload['requests']:
        outputs.extend(_COMPOSITOR.render(request))
    return dict(outputs=outputs, elapsed_seconds=time.monotonic() - started,
                renderer=dict(engine='GPU_XRAY_FEATURE_QUADS', graphics_renderer=gpu.platform.renderer_get(),
                              graphics_vendor=gpu.platform.vendor_get(),
                              graphics_backend=gpu.platform.backend_type_get(),
                              visibility='nearest optical depth; max(.0002,.002*z)',
                              strokes='RGBA replacement at 3x; GPU premultiplied Lanczos3 resolve',
                              cpu_subpixel_segments=0))
