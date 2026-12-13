"""Inline Cycles materials with metre-scale patterns and render-camera filtering."""
import math
import random
import struct

import bpy

from aha3d.procedural.schema import INLINE_DEFAULTS, INLINE_WOOD_KINDS, validate_inline_spec

INLINE_TONE_GAIN = 'aha3d_inline_tone_gain'
FULL_PIXELS, GONE_PIXELS, MIN_COS = 3.0, 1.5, 0.2

# Statistics measured in Cycles (normalised 3-D Noise Factor, detail 2, roughness 0.5; Voronoi randomness 1) or
# computed for the analytic profiles below: (mean, median absolute deviation).
NOISE_STATS = (0.5, 0.0571)
GRAIN_STATS = (0.5, 0.0442)        # Noise detail 3, roughness 0.75: grainier, for the albedo of the noise kind
UNIFORM_STATS = (0.5, 0.25)        # per-cell random value (Voronoi Color, White Noise)
WEAVE_STATS = (0.6223, 0.1567)
KNIT_STATS = (0.5124, 0.2171)
KNIT_SLOPE = 1.2                   # V leg rise (stitch heights) per half stitch width
_SOCKET_TYPES = dict(VALUE='NodeSocketFloat', VECTOR='NodeSocketVector', RGBA='NodeSocketColor')
_GREY = (0.5, 0.5, 0.5, 1.0)
_COMMON_INPUTS = (('Vector', 'VECTOR', (0.0, 0.0, 0.0)), ('Base Color', 'RGBA', _GREY),
                  ('Variation', 'VALUE', 0.0), ('Seed Offset', 'VECTOR', (0.0, 0.0, 0.0)),
                  ('Footprint', 'VALUE', 0.0))
_KIND_INPUTS = dict(
    weave=(('Secondary Color', 'RGBA', _GREY), ('Two Colour', 'VALUE', 0.0), ('Period', 'VALUE', 0.002),
           ('Contrast', 'VALUE', 0.1)),
    knit=(('Stitch Width', 'VALUE', 0.006), ('Stitch Height', 'VALUE', 0.004), ('Contrast', 'VALUE', 0.25)))


class _Graph:
    """Node-building shorthand: arguments are sockets (linked) or constants (default values)."""

    def __init__(self, tree):
        self.tree = tree

    def node(self, idname, **props):
        node = self.tree.nodes.new(idname)
        for key, value in props.items():
            setattr(node, key, value)
        return node

    def feed(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, operation, *args, clamp=False):
        node = self.node('ShaderNodeMath', operation=operation, use_clamp=clamp)
        for socket, value in zip(node.inputs, args):
            self.feed(socket, value)
        return node.outputs[0]

    def vec(self, operation, *args):
        node = self.node('ShaderNodeVectorMath', operation=operation)
        sockets = (node.inputs[0], node.inputs['Scale']) if operation == 'SCALE' else node.inputs
        for socket, value in zip(sockets, args):
            self.feed(socket, value)
        return node.outputs['Value' if operation in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else 'Vector']

    def add(self, *terms):
        total = terms[0]
        for term in terms[1:]:
            total = self.math('ADD', total, term)
        return total

    def lerp(self, a, b, t):
        return self.math('MULTIPLY_ADD', self.math('SUBTRACT', b, a), t, a)

    def colour_lerp(self, a, b, t):
        return self.vec('MULTIPLY_ADD', self.vec('SUBTRACT', b, a), t, a)

    def xyz(self, vector):
        node = self.node('ShaderNodeSeparateXYZ')
        self.feed(node.inputs[0], vector)
        return node.outputs['X'], node.outputs['Y'], node.outputs['Z']

    def combine(self, x, y, z):
        node = self.node('ShaderNodeCombineXYZ')
        for socket, value in zip(node.inputs, (x, y, z)):
            self.feed(socket, value)
        return node.outputs[0]

    def smooth(self, value, low, high, to_low=0.0, to_high=1.0):
        node = self.node('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', clamp=True)
        for name, item in (('Value', value), ('From Min', low), ('From Max', high), ('To Min', to_low),
                           ('To Max', to_high)):
            self.feed(node.inputs[name], item)
        return node.outputs['Result']

    def stretched(self, vector, sizes, offset):
        """Texture coordinates with feature sizes (metres) per aligned axis, plus a seed offset."""
        inverse = tuple(1.0 / size if isinstance(size, (int, float)) else self.math('DIVIDE', 1.0, size)
                        for size in sizes)
        if any(isinstance(value, bpy.types.NodeSocket) for value in inverse):
            inverse = self.combine(*inverse)
        return self.vec('MULTIPLY_ADD', vector, inverse, offset)

    def noise(self, vector, output='Factor', detail=2.0, roughness=0.5):
        node = self.node('ShaderNodeTexNoise', noise_dimensions='3D', noise_type='FBM', normalize=True)
        for name, value in (('Scale', 1.0), ('Detail', detail), ('Roughness', roughness), ('Lacunarity', 2.0),
                            ('Distortion', 0.0)):
            node.inputs[name].default_value = value
        self.feed(node.inputs['Vector'], vector)
        return node.outputs[output]

    def voronoi(self, vector, feature='F1', dimensions='3D'):
        node = self.node('ShaderNodeTexVoronoi', voronoi_dimensions=dimensions, feature=feature, distance='EUCLIDEAN')
        node.inputs['Scale'].default_value = 1.0
        node.inputs['Randomness'].default_value = 1.0
        self.feed(node.inputs['Vector'], vector)
        return node

    def signal(self, value, stats):
        """(value - mean) / MAD: a zero-mean signal with unit median absolute deviation."""
        mean, mad = stats
        return self.math('MULTIPLY_ADD', value, 1.0 / mad, -mean / mad)

    def noise_signal(self, vector, grain=False):
        if grain:
            return self.signal(self.noise(vector, detail=3.0, roughness=0.75), GRAIN_STATS)
        return self.signal(self.noise(vector), NOISE_STATS)

    def fade(self, footprint, size):
        """1 while `size` spans >= FULL_PIXELS pixels, 0 at <= GONE_PIXELS (smooth in between)."""
        return self.smooth(self.math('DIVIDE', footprint, size), 1 / FULL_PIXELS, 1 / GONE_PIXELS, 1.0, 0.0)

    def faded(self, signal, footprint, size, mean=0.0):
        """`signal` faded to `mean` as its structure size drops below the pixel footprint."""
        fade = self.fade(footprint, size)
        if mean == 0.0:
            return self.math('MULTIPLY', signal, fade)
        return self.math('MULTIPLY_ADD', self.math('SUBTRACT', signal, mean), fade, mean)

    def footprint(self, world_pixel, geometry, *, area=False):
        cos = self.math('ABSOLUTE', self.vec('DOT_PRODUCT', geometry.outputs['Normal'], geometry.outputs['Incoming']))
        foreshortening = self.math('MAXIMUM', cos, MIN_COS)
        if area:  # Equivalent square for a volumetric grain with no single projected direction.
            foreshortening = self.math('SQRT', foreshortening)
        return self.math('DIVIDE', world_pixel, foreshortening)

    def clip(self, value, low, high):
        return self.math('MINIMUM', self.math('MAXIMUM', value, low), high)

    def in_gamut(self, colour):
        """COLOUR with negatives at 0, divided by max(1, its largest channel): in [0, 1] with its hue kept."""
        colour = self.vec('MAXIMUM', colour, (0.0, 0.0, 0.0))
        red, green, blue = self.xyz(colour)
        top = self.math('MAXIMUM', self.math('MAXIMUM', self.math('MAXIMUM', red, green), blue), 1.0)
        return self.vec('SCALE', colour, self.math('DIVIDE', 1.0, top))

    def tone(self, colour, *terms):
        """colour x max(1 + sum(terms), 0)."""
        return self.vec('SCALE', colour, self.math('MAXIMUM', self.add(1.0, *terms), 0.0))


def _offset(g, i, k):
    """The surface's seed offset plus a fixed shift per texture use, so the textures of one group are independent."""
    return g.vec('ADD', i['Seed Offset'], (17.31 * k % 97, 29.17 * k % 89, 41.73 * k % 83))


def _weave(g, i, fp):
    vector, period = i['Vector'], i['Period']
    x, y, _ = g.xyz(vector)
    u, v = g.math('DIVIDE', x, period), g.math('DIVIDE', y, period)
    warp, weft = g.math('FLOOR', v), g.math('FLOOR', u)  # thread indices: warp threads run along x
    across_warp = g.math('SINE', g.math('MULTIPLY', g.math('FRACT', v), math.pi))
    across_weft = g.math('SINE', g.math('MULTIPLY', g.math('FRACT', u), math.pi))
    # Warp is over where (i + j) is even: elevation 0.5 + 0.5 sin(pi (u + j)), the weft opposite.
    rise_warp = g.math('SINE', g.math('MULTIPLY', g.math('ADD', u, warp), math.pi))
    rise_weft = g.math('SINE', g.math('MULTIPLY', g.math('ADD', v, weft), math.pi))
    h_warp = g.math('MULTIPLY', across_warp, g.math('MULTIPLY_ADD', rise_warp, 0.325, 0.675))
    h_weft = g.math('MULTIPLY', across_weft, g.math('MULTIPLY_ADD', rise_weft, -0.325, 0.675))
    height = g.math('MAXIMUM', h_warp, h_weft)
    weft_on_top = g.smooth(g.math('SUBTRACT', h_weft, h_warp), -0.08, 0.08)
    colour = g.colour_lerp(i['Base Color'], i['Secondary Color'],
                           g.math('MULTIPLY', i['Two Colour'], g.faded(weft_on_top, fp, period, 0.5)))
    shading = g.faded(g.signal(height, WEAVE_STATS), fp, period)
    # Slubs: each thread's own tone along its length, and coarse streaks that survive at a distance.
    def slub_noise(vector):
        return g.signal(g.noise(vector, detail=0.0), (0.5, .108))

    length = g.math('MULTIPLY', period, 25.0)
    warp_slub = slub_noise(g.vec('ADD', g.combine(g.math('DIVIDE', x, length), g.math('MULTIPLY', warp, 1.37),
                                                      0.0), _offset(g, i, 1)))
    weft_slub = slub_noise(g.vec('ADD', g.combine(g.math('DIVIDE', y, length), g.math('MULTIPLY', weft, 1.37),
                                                      0.0), _offset(g, i, 2)))
    resolved = g.fade(fp, period)
    thread = g.math('MULTIPLY', g.lerp(warp_slub, weft_slub, weft_on_top), resolved)
    coarse = g.math('MULTIPLY', period, 5.0)
    streaks = g.add(slub_noise(g.stretched(vector, (length, coarse, coarse), _offset(g, i, 3))),
                    slub_noise(g.stretched(vector, (coarse, length, coarse), _offset(g, i, 4))))
    streaks = g.math('MULTIPLY', g.faded(streaks, fp, coarse), g.math('SUBTRACT', 1.0, resolved))
    slub = g.add(thread, g.math('MULTIPLY', streaks, 0.5))
    colour = g.tone(colour, g.math('MULTIPLY', i['Contrast'], shading), g.math('MULTIPLY', i['Variation'], slub))
    relief = g.math('MULTIPLY', g.math('MULTIPLY', period, 0.3),
                    g.faded(g.math('SUBTRACT', height, WEAVE_STATS[0]), fp, period))
    return colour, relief


def _knit(g, i, fp):
    vector, width, height = i['Vector'], i['Stitch Width'], i['Stitch Height']
    x, y, _ = g.xyz(vector)
    u, v = g.math('DIVIDE', x, width), g.math('DIVIDE', y, height)
    across = g.math('ABSOLUTE', g.math('SUBTRACT', g.math('FRACT', u), 0.5))  # triangle wave, 0 at the V's spine
    chevron = g.math('MULTIPLY_ADD', across, -KNIT_SLOPE, v)  # constant along each V leg
    yarn = g.math('POWER', g.math('SINE', g.math('MULTIPLY', g.math('FRACT', chevron), math.pi)), 0.7)
    legs = g.math('MULTIPLY_ADD', g.math('SINE', g.math('MULTIPLY', across, 2 * math.pi)), 0.75, 0.25)
    shape = g.math('MULTIPLY', yarn, legs)
    size = g.math('MINIMUM', width, height)
    shading = g.faded(g.signal(shape, KNIT_STATS), fp, size)
    stitch = g.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    g.feed(stitch.inputs['Vector'], g.vec('ADD', g.combine(g.math('FLOOR', u), g.math('FLOOR', chevron), 0.0),
                                          i['Seed Offset']))
    per_stitch = g.faded(g.signal(stitch.outputs['Value'], UNIFORM_STATS), fp, size)
    heather = g.faded(g.noise_signal(g.stretched(vector, (g.math('MULTIPLY', size, 0.3),) * 3, _offset(g, i, 1))),
                      fp, g.math('MULTIPLY', size, 0.3))
    tone = g.math('MULTIPLY_ADD', per_stitch, 0.8, g.math('MULTIPLY', heather, 0.5))
    colour = g.tone(i['Base Color'], g.math('MULTIPLY', i['Contrast'], shading),
                    g.math('MULTIPLY', i['Variation'], tone))
    relief = g.math('MULTIPLY', g.math('MULTIPLY', width, 0.25),
                    g.faded(g.math('SUBTRACT', shape, KNIT_STATS[0]), fp, size))
    return colour, relief


def _new_group(name, inputs, outputs, *, version):
    """(tree, graph, {input name: socket}, output node) of a new shader node group."""
    tree = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    for socket_name, socket_type, default in inputs:
        socket = tree.interface.new_socket(socket_name, in_out='INPUT', socket_type=_SOCKET_TYPES[socket_type])
        socket.default_value = default
    for socket_name, socket_type in outputs:
        tree.interface.new_socket(socket_name, in_out='OUTPUT', socket_type=_SOCKET_TYPES[socket_type])
    g = _Graph(tree)
    tree['aha3d_node_group_version'] = version
    return tree, g, {s.name: s for s in g.node('NodeGroupInput').outputs if s.name}, g.node('NodeGroupOutput')


def frame_coordinates(tree, frame):
    """Socket with Geometry Position in `frame` ({origin, u, v, n}): metres along u, v and n from the origin."""
    g = _Graph(tree)
    offset = g.vec('SUBTRACT', g.node('ShaderNodeNewGeometry').outputs['Position'], tuple(frame['origin']))
    return g.combine(*(g.vec('DOT_PRODUCT', offset, tuple(frame[axis])) for axis in ('u', 'v', 'n')))


def _turned(frame, degrees):
    """The frame turned by `degrees` about n (u towards v): its u is the pattern axis."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    u, v = frame['u'], frame['v']
    return dict(origin=frame['origin'], n=frame['n'], u=[c * a + s * b for a, b in zip(u, v)],
                v=[c * b - s * a for a, b in zip(u, v)])


def _seed_offset(seed):
    rng = random.Random(seed)
    return tuple(rng.uniform(0.0, 100.0) for _ in range(3))


def _rgba(colour):
    return (*map(float, colour), 1.0)


def _surface_output(g, bsdf, colour, translucency, transparency):
    surface = bsdf.outputs['BSDF']
    for fac, node_type, tint in ((translucency, 'ShaderNodeBsdfTranslucent', colour),
                                 (transparency, 'ShaderNodeBsdfTransparent', (1.0,) * 4)):
        if fac > 0:
            shader = g.node(node_type)
            g.feed(shader.inputs['Color'], tint)
            mix = g.node('ShaderNodeMixShader')
            mix.inputs[0].default_value = fac
            g.feed(mix.inputs[1], surface)
            g.feed(mix.inputs[2], shader.outputs['BSDF'])
            surface = mix.outputs['Shader']
    g.feed(g.node('ShaderNodeOutputMaterial').inputs['Surface'], surface)


_FLOOR_KINDS = ('wood_plank', 'wood_herringbone')
_WOOD_KINDS = INLINE_WOOD_KINDS
_CLOTH_SHEEN = dict(fabric_weave=(.35, .60), knit=(.46, .62), velvet=(.73, .66), sheer=(.24, .65))
# Finish sets a multiplier on substrate roughness and the weight/roughness of its coating.
_FINISH = dict(matte=(1.0, .0, .42), satin=(.72, .26, .24), gloss=(.38, .52, .10))
_COATED = (*_WOOD_KINDS, 'paint_plaster', 'stone', 'ceramic', 'leather')
_AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_BUMP_DISTANCE_M = .00025


def _box_coordinates(g, geometry, obj, axis, *, wood=False, collapsed=None):
    """Local metre coordinates permuted so X is the long/warp axis."""
    axes = obj.matrix_world.to_3x3().col if obj is not None else _AXES
    scales = tuple(math.hypot(*direction) for direction in axes)
    extents = scales if obj is None else tuple(
        scale * (max(p[i] for p in obj.bound_box) - min(p[i] for p in obj.bound_box))
        for i, scale in enumerate(scales))
    along = max(range(3), key=extents.__getitem__) if axis == 'auto' else 'xyz'.index(axis)
    across = [(along + 1) % 3, (along + 2) % 3]
    if wood:
        across.sort(key=extents.__getitem__, reverse=True)
    order = (along, *across)
    if obj is None:
        position = geometry.outputs['Position']
    elif collapsed is None:
        position = g.vec('MULTIPLY', g.node('ShaderNodeTexCoord').outputs['Object'], scales)
    else:
        from mathutils import Vector

        u, v = (i for i in range(3) if i != collapsed)
        first, second = Vector(axes[u]).normalized(), Vector(axes[v]).normalized()
        perpendicular = first.cross(second)
        offset = g.vec('SUBTRACT', geometry.outputs['Position'], tuple(obj.matrix_world.translation))
        parts = [0.0, 0.0, 0.0]
        for i, dual in ((u, second.cross(perpendicular)), (v, perpendicular.cross(first))):
            parts[i] = g.vec('DOT_PRODUCT', offset, tuple(dual / perpendicular.length_squared))
        return g.combine(*(parts[i] for i in order)), order, axes, scales
    components = g.xyz(position)
    return g.combine(*(components[i] for i in order)), order, axes, scales


def _floor_frame(obj, plane, spec):
    from mathutils import Vector
    from mathutils.geometry import convex_hull_2d

    axis = spec['axis']
    frame = plane if plane is not None else dict(zip(('origin', 'u', 'v', 'n'), ((0.0,) * 3, *_AXES)))
    angle = spec.get('axis_deg', 0.0)
    if 'axis_deg' not in spec and axis != 'auto':
        direction = Vector(_AXES['xyz'.index(axis)])
        angle = math.degrees(math.atan2(direction.dot(Vector(frame['v'])), direction.dot(Vector(frame['u']))))
    elif 'axis_deg' not in spec and plane is None and obj is not None and obj.type == 'MESH':
        points = [(obj.matrix_world @ vertex.co).to_2d() for vertex in obj.data.vertices]
        if len(points) > 1:
            hull = [points[i] for i in convex_hull_2d(points)]
            edges = [b - a for a, b in zip(hull, hull[1:] + hull[:1])]
            if edges:
                edge = max(edges, key=lambda edge: edge.length_squared)
                angle = math.degrees(math.atan2(edge.y, edge.x)) % 180
    if spec['kind'] == 'wood_herringbone':
        angle += 45.0
    return _turned(frame, angle)


_PIXEL_NODE = 'Render Pixel Size'
_PIXEL_INPUTS = (
    ('width', 'render.resolution_x', 1920), ('height', 'render.resolution_y', 1080),
    ('pct', 'render.resolution_percentage', 100),
    ('ax', 'render.pixel_aspect_x', 1), ('ay', 'render.pixel_aspect_y', 1),
    ('mode', 'camera.data.type', 0), ('fit', 'camera.data.sensor_fit', 0),
    ('lens', 'camera.data.lens', 50), ('ortho', 'camera.data.ortho_scale', 1),
    ('sx', 'camera.data.sensor_width', 36), ('sy', 'camera.data.sensor_height', 24),
)
# Blender's camera enums are PERSP=0, ORTHO=1 and AUTO=0, HORIZONTAL=1, VERTICAL=2.
# The driver returns a positive perspective pixel slope or a negative orthographic pixel size.
# Use the larger dimension of a pixel in camera space for non-square pixel aspects.
_PIXEL_WIDTH = 'max(1,floor(width*pct/100))*ax'
_PIXEL_HEIGHT = 'max(1,floor(height*pct/100))*ay'
# Blender's driver expression field holds at most 255 characters.
_PIXEL_EXPRESSION = (
    f'(-ortho if mode==1 else (sy if fit==2 else sx)/lens if mode==0 else 0)'
    f'*max(ax,ay)/({_PIXEL_WIDTH} if fit==1 else {_PIXEL_HEIGHT} if fit==2'
    f' else max({_PIXEL_WIDTH},{_PIXEL_HEIGHT}))'
)


def inline_footprint_node(tree):
    """Recognize the sole render-dependent shader input allowed by the appearance lock."""
    animation = tree.animation_data
    node = tree.nodes.get(_PIXEL_NODE)
    if (animation is None or node is None or node.type != 'VALUE' or animation.action
            or len(animation.nla_tracks) or len(animation.drivers) != 1):
        return None
    curve = animation.drivers[0]
    driver = curve.driver
    path = node.outputs[0].path_from_id('default_value')
    if (curve.data_path != path or curve.array_index != 0 or curve.mute or len(curve.modifiers)
            or len(curve.keyframe_points) or len(curve.sampled_points)
            or driver.type != 'SCRIPTED' or driver.expression != _PIXEL_EXPRESSION or driver.use_self
            or len(driver.variables) != len(_PIXEL_INPUTS)):
        return None
    for variable, (name, prop, fallback) in zip(driver.variables, _PIXEL_INPUTS):
        target = variable.targets[0]
        if (variable.name != name or variable.type != 'CONTEXT_PROP' or target.context_property != 'ACTIVE_SCENE'
                or target.data_path != prop or not target.use_fallback_value or target.fallback_value != fallback):
            return None
    return node


def evaluate_inline_footprint(scene):
    """Exact Python evaluation of _PIXEL_EXPRESSION for read-only multi-render sessions."""
    r = scene.render
    c = scene.camera.data if scene.camera else None
    ax, ay = r.pixel_aspect_x, r.pixel_aspect_y
    pct = r.resolution_percentage
    width = max(1, math.floor(r.resolution_x * pct / 100)) * ax
    height = max(1, math.floor(r.resolution_y * pct / 100)) * ay
    fit = c.sensor_fit if c else 'AUTO'
    if c is None:
        scale = 36.0 / 50.0
    elif c.type == 'ORTHO':
        scale = -c.ortho_scale
    elif c.type == 'PERSP':
        scale = (c.sensor_height if fit == 'VERTICAL' else c.sensor_width) / c.lens
    else:
        scale = 0.0
    extent = width if fit == 'HORIZONTAL' else height if fit == 'VERTICAL' else max(width, height)
    return scale * max(ax, ay) / extent


class FrozenInlineFootprints:
    """Replace verified inline_footprint_node drivers with static sockets in read-only render processes.

    Blender's depsgraph treats driven shader node trees as animated and re-syncs all of them on every
    render call even with use_persistent_data=True. Never use before saving a .blend file.
    """
    def __init__(self, scene):
        self.sockets = []
        self.last_value = None
        for material in bpy.data.materials:
            tree = material.node_tree
            if tree is None:
                continue
            node = inline_footprint_node(tree)
            if node is None:
                continue
            tree.animation_data_clear()
            self.sockets.append(node.outputs[0])
        self.update(scene)

    def update(self, scene):
        if not self.sockets:
            return
        value = evaluate_inline_footprint(scene)
        # Compare in float32 (Blender socket storage precision) so unchanged intrinsics skip all writes.
        stored = struct.unpack('f', struct.pack('f', value))[0]
        if stored == self.last_value:
            return
        for socket in self.sockets:
            socket.default_value = stored
        self.last_value = stored


def _inline_footprint(g, geometry, *, area=False):
    pixel = g.node('ShaderNodeValue', name=_PIXEL_NODE, label=_PIXEL_NODE).outputs[0]
    curve = pixel.driver_add('default_value')
    curve.keyframe_points.clear()
    for modifier in list(curve.modifiers):
        curve.modifiers.remove(modifier)
    driver = curve.driver
    driver.type = 'SCRIPTED'
    for name, prop, fallback in _PIXEL_INPUTS:
        variable = driver.variables.new()
        variable.name, variable.type = name, 'CONTEXT_PROP'
        target = variable.targets[0]
        target.context_property, target.data_path = 'ACTIVE_SCENE', prop
        target.use_fallback_value, target.fallback_value = True, fallback
    driver.expression = _PIXEL_EXPRESSION
    depth = g.node('ShaderNodeCameraData').outputs['View Z Depth']
    world_pixel = g.math('MULTIPLY_ADD', g.math('MAXIMUM', pixel, 0.0), depth,
                         g.math('MAXIMUM', g.math('MULTIPLY', pixel, -1.0), 0.0))
    footprint = g.footprint(world_pixel, geometry, area=area)
    footprint.node.label = 'Surface Pixel Footprint'
    return footprint


def _board_coordinates(g, vector, width, length, herringbone):
    """Return lengthwise position, crosswise position and actual rectangular board ID."""
    x, y, _ = g.xyz(vector)
    if not herringbone:
        row = g.math('FLOOR', g.math('DIVIDE', y, width))
        # Three rows before the stagger repeats, with long joints kept off adjacent rows.
        shifted = g.math('MULTIPLY_ADD', g.math('FLOORED_MODULO', row, 3.0), length / 3, x)
        column = g.math('FLOOR', g.math('DIVIDE', shifted, length))
        return (g.math('FLOORED_MODULO', shifted, length), g.math('FLOORED_MODULO', y, width),
                g.combine(column, row, 0.0))

    # A diagonal repeat is two interlocking staircases of rectangular boards. Translating it
    # by (length, -length) gives the next repeat, including for non-integer length/width ratios.
    diagonal = g.math('SUBTRACT', x, y)
    band = g.math('FLOOR', g.math('DIVIDE', g.math('ADD', diagonal, width), 2 * length))

    def horizontal(band):
        shift = g.math('MULTIPLY', band, length)
        row_position = g.math('ADD', y, shift)
        row = g.math('FLOOR', g.math('DIVIDE', row_position, width))
        start = g.math('MULTIPLY_ADD', row, width, shift)
        return g.math('SUBTRACT', x, start), row_position, row, shift

    edge, _, _, _ = horizontal(band)
    band = g.math('SUBTRACT', band, g.math('LESS_THAN', edge, 0.0))
    h_length, row_position, row, shift = horizontal(band)
    across = g.math('SUBTRACT', x, g.math('ADD', shift, length))
    column = g.math('FLOOR', g.math('DIVIDE', across, width))
    bottom = g.math('MULTIPLY_ADD', g.math('ADD', column, 1.0), width, -length)
    v_length = g.math('SUBTRACT', row_position, bottom)
    vertical = g.math('SUBTRACT', 1.0, g.math('LESS_THAN', h_length, length))
    return (g.lerp(h_length, v_length, vertical),
            g.math('FLOORED_MODULO', g.lerp(row_position, across, vertical), width),
            g.combine(g.lerp(row, column, vertical), band, vertical))


def _wood_appearance(g, vector, fp, spec, base, secondary, seed):
    scale, variation = spec['scale_m'], spec['variation']
    # Growth-ring spacing is independent of the plank dimensions.
    figure_scale = max(scale, .004)
    is_floor = spec['kind'] in _FLOOR_KINDS
    seam, knot_frequency = 0.0, 1.0
    if is_floor:
        width, length = spec['plank_width_m'], spec['plank_length_m']
        u, v, board_id = _board_coordinates(g, vector, width, length, spec['kind'] == 'wood_herringbone')
        board = g.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
        g.feed(board.inputs['Vector'], g.vec('ADD', board_id, seed))
        red, green, blue = g.xyz(board.outputs['Color'])
        seed = g.vec('SCALE', board.outputs['Color'], 83.0)
        vector = g.combine(u, v, 0.0)
        tone = g.math('MULTIPLY_ADD', red, .76 * variation, -.38 * variation)
        warmth = g.math('MULTIPLY_ADD', green, .22 * variation, -.11 * variation)
        tint = g.combine(g.math('ADD', 1.0, warmth), 1.0, g.math('SUBTRACT', 1.0, warmth))
        base = g.vec('MULTIPLY', g.tone(base, tone), tint)
        secondary = g.vec('MULTIPLY', g.tone(secondary, tone), tint)
        edge_u = g.math('MINIMUM', u, g.math('SUBTRACT', length, u))
        edge_v = g.math('MINIMUM', v, g.math('SUBTRACT', width, v))
        edge = g.math('MAXIMUM', g.math('MINIMUM', edge_u, edge_v), 0.0)
        groove = min(.0042, .05 * min(width, length))
        filtered = g.math('MAXIMUM', groove, g.math('MULTIPLY', fp, .35))
        seam = g.math('MULTIPLY', g.math('SUBTRACT', 1.0, g.math('DIVIDE', edge, filtered), clamp=True),
                      g.math('DIVIDE', groove, filtered))
        knot_frequency = g.smooth(blue, .18, .55) if spec['kind'] == 'wood_plank' else g.smooth(blue, .35, .70)
        core_y = g.math('MULTIPLY_ADD', red, width * .75, width * .125)
        core_z = g.math('MULTIPLY_ADD', green, 8 * figure_scale, 4 * figure_scale)
    else:
        core_y = (seed[1] / 100 - .5) * 10 * figure_scale
        core_z = (seed[2] / 100 + .15) * 14 * figure_scale

    # A drifting, tapered growth axis yields cathedral arches on flat cuts and rings on end cuts.
    x, y, z = g.xyz(vector)
    lengthwise = g.combine(x, 0.0, 0.0)
    drift = g.noise(g.stretched(lengthwise, (92 * figure_scale,) * 3, seed), 'Color', detail=1.0)
    bend, taper, _ = g.xyz(drift)
    y = g.math('MULTIPLY_ADD', g.math('SUBTRACT', bend, .5), 15 * figure_scale, g.math('SUBTRACT', y, core_y))
    # Sawing through a tapered trunk at an angle brings the arches into the long-grain face.
    z = g.math('MULTIPLY_ADD', x, .13 if is_floor else .26, g.math('ADD', z, core_z))
    z = g.math('MULTIPLY_ADD', g.math('SUBTRACT', taper, .5), 22 * figure_scale, z)
    radius = g.vec('LENGTH', g.combine(0.0, y, z))
    warp = g.noise(g.stretched(vector, (37 * figure_scale, 8 * figure_scale, 8 * figure_scale), seed),
                   detail=0.0)
    knots = g.voronoi(g.stretched(vector, (30 * figure_scale, 10 * figure_scale, 10 * figure_scale), seed),
                      dimensions='2D' if is_floor else '3D')
    knot_value = g.xyz(knots.outputs['Color'])[0]
    knot_distance = knots.outputs['Distance']
    knot_thresh = (.58, .76) if spec['kind'] == 'wood_plank' else (.69, .82)
    knot_presence = g.math('MULTIPLY', g.smooth(knot_value, *knot_thresh), knot_frequency)
    core, radius_limit = (.045, .26) if spec['kind'] == 'wood_plank' else ((.028, .21) if is_floor else (.035, .26))
    knot = g.math('MULTIPLY', g.smooth(knot_distance, core, radius_limit, 1.0, 0.0), knot_presence)
    phase = g.add(radius, g.math('MULTIPLY', warp, 12 * figure_scale),
                  g.math('MULTIPLY', knot, 13 * figure_scale))
    wave = g.math('COSINE', g.math('MULTIPLY', phase, math.tau / scale))
    dense = g.math('POWER', g.math('MULTIPLY_ADD', wave, .5, .5), 4.0)
    rings = g.faded(dense, fp, scale, .2734375)

    figure = g.math('COSINE', g.math('MULTIPLY', phase, math.tau / (8 * figure_scale)))
    streak_length = 23 if is_floor else 49
    streaks = g.noise(g.stretched(vector, (streak_length * figure_scale, 5 * figure_scale, 4 * figure_scale),
                                 seed), detail=1.0)
    wave_strength, broad_strength = (.52, .44) if is_floor else (.48, .53)
    figure = g.math('MULTIPLY_ADD', figure, g.smooth(streaks, .28, .70, .04, wave_strength),
                    g.smooth(streaks, .25, .75, -.18 if is_floor else -.34, broad_strength))
    pore_scale = scale * .13
    pore_noise = g.noise(g.stretched(vector, (9 * scale, pore_scale, pore_scale), seed), detail=0.0)
    pores = g.faded(g.smooth(pore_noise, .60, .78), fp, pore_scale)
    dark = g.clip(g.add(.20, figure, g.math('MULTIPLY', rings, .28),
                        g.math('MULTIPLY', knot, 1.15), g.math('MULTIPLY', pores, .40)), 0.0, 1.0)
    colour = g.colour_lerp(base, secondary, g.math('MULTIPLY', dark, variation))
    if is_floor:
        knot_dark = g.math('MULTIPLY', g.smooth(knot_distance, core * .6, core * 2.4, 1.0, 0.0), knot_presence)
        knot_tint = g.vec('SCALE', base, .14)
        colour = g.colour_lerp(colour, knot_tint, g.math('MULTIPLY', knot_dark, min(1.0, 1.5 * variation)))
    colour = g.tone(colour, g.math('MULTIPLY', figure, -.22 * variation), g.math('MULTIPLY', seam, -.88))
    roughness = g.add(spec['roughness'], g.math('MULTIPLY', rings, .07), g.math('MULTIPLY', pores, .13),
                      g.math('MULTIPLY', seam, .18))
    height = g.add(g.math('MULTIPLY', rings, -18e-6), g.math('MULTIPLY', pores, -6e-6),
                   g.math('MULTIPLY', seam, -220e-6))
    return colour, roughness, height


def _cloth_pattern_group(kind):
    version = 2 if kind == 'weave' else 1
    name = f'aha3d_inline_{kind}_v{version}'
    tree = bpy.data.node_groups.get(name)
    if tree is None:
        tree, g, inputs, output = _new_group(name, _COMMON_INPUTS + _KIND_INPUTS[kind],
                                            (('Color', 'RGBA'), ('Height', 'VALUE')), version=version)
        if kind == 'weave':
            colour, height = _weave(g, inputs, inputs['Footprint'])
        else:
            colour, height = _knit(g, inputs, inputs['Footprint'])
        g.feed(output.inputs['Color'], colour)
        g.feed(output.inputs['Height'], height)
    return tree


def _cloth_appearance(g, vector, normal, fp, spec, base, secondary, seed):
    kind = 'knit' if spec['kind'] == 'knit' else 'weave'
    tree = _cloth_pattern_group(kind)
    scale, variation = spec['scale_m'], spec['variation']
    if kind == 'weave':
        values = {'Period': scale, 'Two Colour': min(1.0, 2.5 * variation), 'Secondary Color': secondary}
    else:
        values = {'Stitch Width': scale, 'Stitch Height': scale * .68}
    textured = spec['kind'] in ('fabric_weave', 'knit')
    values.update({'Base Color': base, 'Variation': (.16 if textured else .10) * variation,
                   'Contrast': (.42 if textured else .27) * variation,
                   'Seed Offset': seed, 'Footprint': fp})
    x, y, z = g.xyz(vector)
    projections = ((y, z), (x, z), (x, y))

    def pattern(u, v):
        layer = g.node('ShaderNodeGroup')
        layer.node_tree = tree
        g.feed(layer.inputs['Vector'], g.combine(u, v, 0.0))
        for name, value in values.items():
            g.feed(layer.inputs[name], value)
        return layer.outputs['Color'], layer.outputs['Height']

    if isinstance(normal, tuple):
        # Axis-aligned planar cloth has exactly one active projection.
        colour, height = pattern(*projections[normal.index(1.0)])
    else:
        sharpness = 6.0 if kind == 'knit' else 8.0
        weights = [g.math('POWER', g.math('ABSOLUTE', n), sharpness) for n in g.xyz(g.vec('NORMALIZE', normal))]
        total = g.add(*weights)
        colours, heights = [], []
        for (u, v), weight in zip(projections, weights):
            colour, height = pattern(u, v)
            weight = g.math('DIVIDE', weight, total)
            colours.append(g.vec('SCALE', colour, weight))
            heights.append(g.math('MULTIPLY', height, weight))
        colour = g.vec('ADD', g.vec('ADD', colours[0], colours[1]), colours[2])
        height = g.add(*heights)
    roughness = g.math('MULTIPLY_ADD', height, -.13 / scale, spec['roughness'])
    return colour, roughness, g.math('MULTIPLY', height, .75 if textured else .33)


def _stone_warp(g, position, frequency, displacement, detail):
    noise = g.noise(g.vec('SCALE', position, frequency), 'Color', detail=detail)
    offset = g.vec('SUBTRACT', noise, (.5, .5, .5))
    return g.vec('MULTIPLY_ADD', offset, (displacement,) * 3, position)


def _marble(g, p, fp):
    # Signed, non-periodic mineral contacts. A daughter contact separates from the
    # parent where the second field opens up, and rejoins it where that field dies.
    folded = _stone_warp(g, p, 1.35, .78, 2.5)
    folded = _stone_warp(g, folded, 6.8, .105, 3.2)
    tilted = g.combine(g.vec('DOT_PRODUCT', folded, (1.7, -.6, .7)),
                       g.vec('DOT_PRODUCT', folded, (.35, .8, -.32)),
                       g.vec('DOT_PRODUCT', folded, (.22, .3, 1.25)))
    contact = g.math('SUBTRACT', g.noise(tilted, detail=.55), .49)
    cloud = g.noise(g.vec('SCALE', folded, 3.7), detail=2.5)
    width = g.smooth(cloud, .36, .66, .005, .036)
    ribbon = g.noise(g.vec('MULTIPLY', folded, (27., 13., 19.)), detail=2.8)
    lace = g.math('MULTIPLY_ADD', ribbon, .032, -.016)
    contact = g.add(contact, lace)
    distance = g.math('ABSOLUTE', contact)
    core = g.smooth(distance, g.math('MULTIPLY', width, .14), width, 1., 0.)
    core = g.faded(core, fp, g.math('MULTIPLY', width, .9), .065)
    # Diffuse mineral diffusion extends farther into one side of the matrix.
    skirt = g.math('ABSOLUTE', g.math('MULTIPLY_ADD', width, .70, contact))
    halo = g.faded(g.smooth(skirt, width, g.math('MULTIPLY', width, 3.8), 1., 0.),
                   fp, g.math('MULTIPLY', width, 3.), .20)
    opening = g.smooth(g.noise(g.vec('SCALE', folded, 2.4)), .37, .68, 0., .14)
    daughter = g.math('ABSOLUTE', g.math('SUBTRACT', contact, opening))
    branch = g.faded(g.smooth(daughter, .0015, .009, 1., 0.), fp, .008, .035)
    # Broken cross-cutting hairlines use a separate direction and deposition mask.
    cross = g.noise(g.vec('MULTIPLY', folded, (2.1, 6.3, 4.2)), detail=1.2)
    trace = g.smooth(g.math('ABSOLUTE', g.math('SUBTRACT', cross, .53)), .002, .012, 1., 0.)
    trace = g.math('MULTIPLY', trace, g.smooth(cloud, .45, .61))
    trace = g.faded(trace, fp, .003, .020)
    # Graphite concentrates in discontinuous hairline seams within the softer calcite plume.
    splinter = g.noise(g.vec('MULTIPLY', folded, (42., 18., 27.)), detail=2.)
    seam = g.math('ABSOLUTE', g.add(contact, g.math('MULTIPLY_ADD', splinter, .027, -.015)))
    seam = g.math('MULTIPLY', g.smooth(seam, .001, .0075, 1., 0.), g.smooth(ribbon, .41, .59))
    seam = g.faded(seam, fp, .0055, .026)
    ink = g.add(g.math('MULTIPLY', halo, .32), g.math('MULTIPLY', seam, .61),
                g.math('MULTIPLY', core, g.smooth(ribbon, .30, .69, .10, .60)),
                g.math('MULTIPLY', branch, .21), g.math('MULTIPLY', trace, .42))
    cloud = g.math('SUBTRACT', cloud, .5)
    return g.clip(ink, 0., 1.), g.math('MULTIPLY', cloud, .50), g.math('MULTIPLY', core, -22e-6), halo


def _granite(g, p, fp):
    # Angular fractured crystal fills in a milky binder. The mineral identity is
    # constant inside each crystal, while an independent field eats into its edge.
    chips = _stone_warp(g, p, 12., .065, 2.8)
    chips = _stone_warp(g, chips, 58., .009, 2.)
    chips = g.vec('MULTIPLY', chips, (28., 47., 41.))
    coarse = g.voronoi(chips)
    mineral = g.xyz(coarse.outputs['Color'])[0]
    intrusion = g.noise(g.vec('SCALE', chips, 1.35), detail=2.)
    crystal = g.math('MULTIPLY', g.smooth(mineral, .53, .87), g.smooth(intrusion, .44, .59))
    matrix = g.noise(g.vec('MULTIPLY', chips, (3.3, 1.8, 2.8)), detail=2.5)
    crystal = g.math('MULTIPLY', crystal, g.smooth(matrix, .33, .67, .40, 1.))
    crystal = g.faded(crystal, fp, .025, .11)
    grit = g.voronoi(g.vec('MULTIPLY', chips, (3.0, 2.1, 2.7)))
    grain = g.xyz(grit.outputs['Color'])[1]
    mica = g.math('MULTIPLY', g.smooth(grain, .64, .89),
                  g.smooth(matrix, .43, .59))
    mica = g.faded(mica, fp, .011, .071)
    cloud = g.noise(g.vec('MULTIPLY', chips, (.38, .53, .41)), detail=3.2)
    crystal = g.math('MAXIMUM', crystal, g.math('MULTIPLY', mica, .90))
    tone = g.add(g.math('MULTIPLY', g.math('SUBTRACT', cloud, .50), 1.0),
                 g.math('MULTIPLY', g.faded(g.math('SUBTRACT', intrusion, .5), fp, .019), .90))
    sand = g.faded(g.math('SUBTRACT', matrix, .5), fp, .008)
    return crystal, g.add(tone, g.math('MULTIPLY', sand, .56)), g.math('MULTIPLY', crystal, -30e-6)


def _stone_joint(g, coord, cell, salt):
    # Exactly one jittered boundary per nominal interval. The ID is constant
    # from that boundary to the next, even across nominal interval boundaries.
    index = g.math('FLOOR', coord)
    noise = g.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    g.feed(noise.inputs['Vector'], g.combine(index, cell, salt))
    boundary = g.math('MULTIPLY_ADD', noise.outputs['Value'], .70, .15)
    delta = g.math('SUBTRACT', g.math('FRACT', coord), boundary)
    return g.math('ABSOLUTE', delta), g.math('SUBTRACT', index, g.math('LESS_THAN', delta, 0.))


def _ashlar(g, p, fp, base, secondary, variation):
    surface = _stone_warp(g, p, 9., .019, 2.5)
    x, y, z = g.xyz(surface)
    course, row = _stone_joint(g, g.math('MULTIPLY', z, 7.3), 0., 2.)
    across, col = _stone_joint(g, g.math('MULTIPLY', x, 2.24), row, 5.)
    depth, leaf = _stone_joint(g, g.math('MULTIPLY', y, 2.05), row, 9.)
    joint = g.math('MINIMUM', g.math('MULTIPLY', course, 1/7.3),
                   g.math('MINIMUM', g.math('MULTIPLY', across, 1/2.24), g.math('MULTIPLY', depth, 1/2.05)))
    mortar = g.faded(g.smooth(joint, .0009, .0036, 1., 0.), fp, .005, .052)
    shoulder = g.faded(g.smooth(joint, .001, .010, 1., 0.), fp, .015, .12)
    block = g.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    g.feed(block.inputs['Vector'], g.combine(col, leaf, row))
    tint, bedding, _ = g.xyz(block.outputs['Color'])
    # Fresh grain phase per stone stops feathered deposits running through mortar.
    grain = g.vec('ADD', surface, block.outputs['Color'])
    gx, gy, gz = g.xyz(grain)
    tilt = g.math('MULTIPLY_ADD', tint, .9, -.45)
    grain = g.combine(gx, gy, g.math('MULTIPLY_ADD', tilt, g.add(gx, gy), gz))
    split = g.noise(g.vec('MULTIPLY', grain, (7., 8., 24.)), detail=3.0, roughness=.57)
    lamina = g.noise(g.vec('MULTIPLY', grain, (23., 21., 78.)), detail=2.0)
    fines = g.faded(g.math('SUBTRACT', lamina, .5), fp, .015)
    bed = g.faded(g.smooth(split, .33, .67, -.5, .5), fp, .052)
    stain = g.smooth(bed, -.40, .40, .32, .03)
    mix = g.add(stain, g.math('MULTIPLY', tint, .60), g.math('MULTIPLY', mortar, .36))
    colour = g.colour_lerp(base, secondary, g.math('MULTIPLY', g.clip(mix, 0., 1.), variation))
    # Iron-rich and chalkier beds shift in hue as well as value.
    tint = g.math('MULTIPLY_ADD', bedding, variation, -.5 * variation)
    colour = g.vec('MULTIPLY', colour, g.vec('MULTIPLY_ADD', (.105, .012, -.12), tint, (1., 1., 1.)))
    tone = g.add(g.math('MULTIPLY', bed, .21), g.math('MULTIPLY', fines, .83))
    height = g.add(g.math('MULTIPLY', bed, .0032), g.math('MULTIPLY', fines, .0018),
                   g.math('MULTIPLY', shoulder, -.0035))
    return g.tone(colour, g.math('MULTIPLY', tone, variation)), height


def _stone_appearance(g, vector, footprint, spec, base, secondary, seed):
    style = spec['stone_style']
    variation = spec['variation']
    # Build the fields in nominal metres. Scale their filter widths and relief with the stone.
    size = spec['scale_m'] / INLINE_DEFAULTS['stone']['scale_m']
    p = g.vec('MULTIPLY_ADD', vector, (1 / size,) * 3, seed)
    fp = g.math('DIVIDE', footprint, size)
    grain = g.noise(g.vec('SCALE', p, 160.), detail=1.5)
    grain = g.faded(g.math('SUBTRACT', grain, .5), fp, .0055)
    calcite = None
    if style == 'ashlar':
        colour, height = _ashlar(g, p, fp, base, secondary, variation)
    else:
        if style == 'marble':
            ink, tone, height, halo = _marble(g, p, fp)
            calcite = g.math('MULTIPLY_ADD', halo, .20, .035)
        elif style == 'granite':
            ink, tone, height = _granite(g, p, fp)
        elif style == 'travertine':
            bed = _stone_warp(g, p, 2.5, .067, 2.)
            strata = g.noise(g.vec('MULTIPLY', bed, (2.9, 23., 48.)), detail=2.)
            deposit = g.faded(g.smooth(strata, .43, .66), fp, .026, .34)
            voids = g.noise(g.vec('MULTIPLY', bed, (76., 109., 150.)), detail=1.)
            pores = g.faded(g.smooth(voids, .63, .72), fp, .004, .034)
            ink = g.math('MAXIMUM', g.math('MULTIPLY', deposit, .66), pores)
            tone = g.math('MULTIPLY', g.math('SUBTRACT', deposit, .34), -.23)
            height = g.math('MULTIPLY', pores, -.0008)
        else:  # Honed fine-grained limestone
            silt = g.noise(g.vec('MULTIPLY', p, (19., 23., 31.)), detail=3.)
            ink = g.faded(g.smooth(silt, .48, .68, .02, .51), fp, .025, .12)
            tone = g.math('MULTIPLY', grain, .48)
            height = g.math('MULTIPLY', grain, .00032)
        colour = g.colour_lerp(base, secondary, g.math('MULTIPLY', ink, variation))
        colour = g.tone(colour, g.math('MULTIPLY', tone, variation))
    relief = g.math('MULTIPLY', g.add(height, g.math('MULTIPLY', grain, 45e-6)), size)
    roughness = g.math('MULTIPLY_ADD', grain, .14, spec['roughness'])
    return colour, roughness, relief, calcite


def _micro_appearance(g, vector, fp, spec, base, secondary, seed, brush):
    kind, scale, variation = spec['kind'], spec['scale_m'], spec['variation']
    if kind == 'paint_plaster':
        macro = g.faded(g.noise_signal(g.stretched(vector, (scale,) * 3, seed), grain=True), fp, scale)
        relief_size = max(.002, scale * .2)
        offset = tuple(a + b for a, b in zip(seed, (17.31, 29.17, 41.73)))
        micro = g.faded(g.noise_signal(g.stretched(vector, (relief_size,) * 3, offset)), fp, relief_size)
        colour = g.tone(base, g.math('MULTIPLY', macro, min(variation, .015)))
        height = g.math('MULTIPLY', g.lerp(macro, micro, .65), 24e-6)
        return colour, spec['roughness'], height
    sizes = (scale,) * 3
    if brush is not None:
        sizes = (scale * 150, scale, scale)
    coords = g.stretched(vector, sizes, seed)
    micro = g.noise(coords, roughness=.65)
    if kind == 'leather':
        cell = g.voronoi(coords, 'DISTANCE_TO_EDGE').outputs['Distance']
        pebble = g.smooth(cell, .0, .24, -1.0, .5)
        grain = g.math('MULTIPLY_ADD', pebble, .85, g.math('MULTIPLY', micro, .15))
    else:
        grain = g.math('MULTIPLY_ADD', micro, 2.0, -1.0)
    signal = g.faded(grain, fp, scale)
    if brush is not None:
        broad = g.noise(g.vec('MULTIPLY', coords, (.50, .22, .22)), detail=1.0)
        broad = g.faded(g.math('MULTIPLY_ADD', broad, 2.0, -1.0), fp, scale / .22)
        signal = g.math('MULTIPLY', g.math('MULTIPLY_ADD', broad, 1.65, signal), brush)
    tone = variation * .55
    colour = g.tone(base, g.math('MULTIPLY', signal, tone))
    if kind == 'velvet':
        nap = g.faded(g.noise_signal(g.vec('MULTIPLY', coords, (.07, .20, .20))), fp, scale * 5)
        nap = g.clip(nap, -2.0, 2.0)
        colour = g.tone(colour, g.math('MULTIPLY', nap, variation * .27))
        signal = g.math('MULTIPLY_ADD', nap, .44, signal)
    depth = dict(velvet=90e-6, metal=.9e-6, leather=65e-6,
                 ceramic=18e-6, glass=1.0e-6)[kind]
    roughness_span = dict(glass=.012, leather=.10).get(kind, .14)
    roughness = spec['roughness']
    # Photo crop rays recognize clear glass by its constant Principled roughness.
    if kind != 'glass' or variation or roughness > .15:
        roughness = g.math('MULTIPLY_ADD', signal, roughness_span, roughness)
    return colour, roughness, g.math('MULTIPLY', signal, depth)


def build_inline_material(name, spec, *, obj=None, plane=None):
    """Build a Cycles material from an appearance proposal with linear RGB in [0, 1].

    Dimensions are in metres. `obj` supplies object-local axes for 3D patterns and the
    dominant floor edge for floor patterns. Floors can take a world `plane` frame with
    `origin`, `u`, `v`, `n`. `axis_deg` rotates from the frame's u or world X, and the
    herringbone blocks sit at ±45° to the selected floor direction.
    `roughness` sets the substrate roughness before microstructure. Texture
    filtering uses the active scene's camera and resolution at render time.

    Adjust `material.node_tree.nodes['Tone Gain'].inputs[1].default_value` with an RGB
    gain, or use the same gain in each component for a scalar brightness adjustment.
    """
    validate_inline_spec(spec)
    kind = spec['kind']
    defaults = INLINE_DEFAULTS[kind]
    explicit_roughness = 'roughness' in spec
    spec = {'axis': 'auto', 'bump_strength': 1.0, 'metallic': 0.0, 'seed': 0, **defaults, **spec}
    finish, coat, coat_roughness = _FINISH[spec['finish']]
    if not explicit_roughness:
        spec['roughness'] = max(.02, spec['roughness'] * finish / _FINISH[defaults['finish']][0])
    if spec['finish'] == 'satin' and kind == 'leather':
        coat, coat_roughness = .075, .37
    base = tuple(map(float, spec['color']))
    darker = .36 if kind in _FLOOR_KINDS else .46 if kind in _WOOD_KINDS else .65 if kind == 'stone' else .80
    secondary = tuple(spec.get('secondary_color', tuple(channel * darker for channel in base)))
    seed = _seed_offset(spec['seed'])

    material = bpy.data.materials.new(name)
    material.diffuse_color = _rgba(base)
    tree = material.node_tree
    tree.nodes.clear()
    g = _Graph(tree)
    geometry = g.node('ShaderNodeNewGeometry')
    fp = _inline_footprint(g, geometry, area=kind == 'stone')
    cloth = kind in ('fabric_weave', 'knit', 'sheer')
    collapsed = planar_axis = None
    if cloth and obj is not None:
        zero_axes = [i for i, axis in enumerate(obj.matrix_world.to_3x3().col) if axis.length_squared == 0]
        if len(zero_axes) == 1:
            collapsed = planar_axis = zero_axes[0]
        elif (obj.type == 'MESH' and not obj.modifiers and obj.data.shape_keys is None
              and not obj.data.has_custom_normals and len(obj.data.polygons)):
            low, high = obj.bound_box[0], obj.bound_box[6]
            zero_axes = [i for i in range(3) if low[i] == high[i]]
            if len(zero_axes) == 1:
                planar_axis = zero_axes[0]
    if kind == 'stone' and spec['stone_style'] == 'ashlar':
        # A shared world datum keeps courses aligned across headers, piers and reveals.
        frame = dict(zip(('origin', 'u', 'v', 'n'), ((0.,) * 3, *_AXES)))
        coords = frame_coordinates(tree, _turned(frame, spec.get('axis_deg', 0.)))
    elif kind in _FLOOR_KINDS:
        coords = frame_coordinates(tree, _floor_frame(obj, plane, spec))
    else:
        coords, order, axes, scales = _box_coordinates(
            g, geometry, obj, spec['axis'], wood=kind == 'wood_grain', collapsed=collapsed)

    brush = None
    if kind == 'metal' and spec['finish'] == 'satin':
        direction = g.vec('NORMALIZE', tuple(axes[order[0]]))
        across = g.vec('CROSS_PRODUCT', geometry.outputs['Normal'], direction)
        brush = g.math('POWER', g.vec('LENGTH', across), 4.0)

    if kind in _WOOD_KINDS:
        colour, roughness, height = _wood_appearance(g, coords, fp, spec, base, secondary, seed)
    elif kind == 'stone':
        colour, roughness, height, calcite = _stone_appearance(g, coords, fp, spec, base, secondary, seed)
    elif cloth:
        if planar_axis is not None:
            aligned_normal = tuple(_AXES[planar_axis][i] for i in order)
        else:
            normal = geometry.outputs['Normal']
            if obj is not None:
                transform = g.node('ShaderNodeVectorTransform', vector_type='NORMAL',
                                   convert_from='WORLD', convert_to='OBJECT')
                g.feed(transform.inputs['Vector'], normal)
                normal = g.vec('DIVIDE', transform.outputs['Vector'], scales)
            components = g.xyz(normal)
            aligned_normal = g.combine(*(components[i] for i in order))
        colour, roughness, height = _cloth_appearance(g, coords, aligned_normal, fp,
                                                      spec, _rgba(base), _rgba(secondary), seed)
    else:
        colour, roughness, height = _micro_appearance(g, coords, fp, spec, base, secondary, seed, brush)

    gain = g.vec('MULTIPLY', colour, (1.0, 1.0, 1.0))
    gain.node.name = gain.node.label = 'Tone Gain'
    gain.node[INLINE_TONE_GAIN] = True
    colour = g.in_gamut(gain)
    bsdf = g.node('ShaderNodeBsdfPrincipled')
    g.feed(bsdf.inputs['Base Color'], colour)
    g.feed(bsdf.inputs['Roughness'], g.clip(roughness, .02, 1.0) if isinstance(roughness, bpy.types.NodeSocket) else roughness)
    if kind == 'stone' and calcite is not None:
        g.feed(bsdf.inputs['Subsurface Weight'], calcite)
        bsdf.inputs['Subsurface Scale'].default_value = .0015 * spec['scale_m'] / INLINE_DEFAULTS['stone']['scale_m']
        bsdf.inputs['Subsurface Radius'].default_value = (1., .96, .91)
    bsdf.inputs['Metallic'].default_value = spec['metallic']
    bsdf.inputs['IOR'].default_value = dict(glass=1.46, leather=1.47, ceramic=1.52, stone=1.55).get(kind, 1.5)
    if kind in _COATED:
        bsdf.inputs['Coat Weight'].default_value = coat
        bsdf.inputs['Coat Roughness'].default_value = coat_roughness
    if kind in _CLOTH_SHEEN:
        weight, sheen_roughness = _CLOTH_SHEEN[kind]
        bsdf.inputs['Specular IOR Level'].default_value = .12 if kind == 'velvet' else .30
        bsdf.inputs['Sheen Weight'].default_value = weight
        bsdf.inputs['Sheen Roughness'].default_value = sheen_roughness
        g.feed(bsdf.inputs['Sheen Tint'], colour)
    if kind == 'glass':
        bsdf.inputs['Transmission Weight'].default_value = 1.0
    if brush is not None:
        g.feed(bsdf.inputs['Anisotropic'], g.math('MULTIPLY', .66, brush))
        g.feed(bsdf.inputs['Tangent'], g.vec('NORMALIZE', across))
    bump = g.node('ShaderNodeBump')
    bump.inputs['Strength'].default_value = spec['bump_strength']
    bump.inputs['Distance'].default_value = _BUMP_DISTANCE_M
    g.feed(bump.inputs['Height'], g.math('DIVIDE', height, _BUMP_DISTANCE_M))
    g.feed(bsdf.inputs['Normal'], bump.outputs['Normal'])
    if kind in _COATED and kind not in _WOOD_KINDS and coat > 0:
        g.feed(bsdf.inputs['Coat Normal'], bump.outputs['Normal'])
    translucent = spec.get('translucency', 0.0) if kind in ('sheer', 'fabric_weave') else 0.0
    transparent = .78 * translucent if kind == 'sheer' else 0.0
    _surface_output(g, bsdf, colour, translucent, transparent)
    return material
