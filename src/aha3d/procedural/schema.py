"""Inline material specifications accepted by appearance proposals."""
import math

INLINE_WOOD_KINDS = ('wood_grain', 'wood_plank', 'wood_herringbone')
STONE_STYLES = ('limestone', 'marble', 'granite', 'travertine', 'ashlar')
WOOD_RING_SPACING = .005
# Appearance proposals supply linear RGB and dimensions in metres. Defaults describe the untreated
# material or its usual finish. A proposal can override any of these values.
INLINE_DEFAULTS = dict(
    paint_plaster=dict(roughness=.88, scale_m=.010, variation=.012, finish='matte'),
    wood_grain=dict(roughness=.42, scale_m=WOOD_RING_SPACING, variation=.36, finish='satin'),
    wood_plank=dict(roughness=.43, scale_m=WOOD_RING_SPACING, variation=.52, finish='satin',
                    plank_width_m=.14, plank_length_m=1.2),
    wood_herringbone=dict(roughness=.43, scale_m=WOOD_RING_SPACING, variation=.52, finish='satin',
                          plank_width_m=.07, plank_length_m=.35),
    fabric_weave=dict(roughness=.81, scale_m=.0045, variation=.33, finish='matte', translucency=0.0),
    knit=dict(roughness=.86, scale_m=.005, variation=.38, finish='matte'),
    velvet=dict(roughness=.72, scale_m=.0015, variation=.30, finish='matte'),
    sheer=dict(roughness=.77, scale_m=.0018, variation=.25, finish='matte', translucency=.55),
    metal=dict(roughness=.32, scale_m=.0006, variation=.22, finish='satin', metallic=1.0),
    stone=dict(stone_style='limestone', roughness=.63, scale_m=.014, variation=.40, finish='matte'),
    ceramic=dict(roughness=.24, scale_m=.004, variation=.10, finish='gloss'),
    leather=dict(roughness=.57, scale_m=.002, variation=.24, finish='satin'),
    glass=dict(roughness=.025, scale_m=.006, variation=.0, finish='gloss'),
)
INLINE_KINDS = tuple(INLINE_DEFAULTS)
INLINE_FINISHES = ('matte', 'satin', 'gloss')
INLINE_OPTIONAL_FIELDS = ('secondary_color', 'stone_style', 'roughness', 'scale_m', 'plank_width_m', 'plank_length_m',
                          'variation', 'axis', 'axis_deg', 'finish', 'bump_strength', 'metallic', 'translucency', 'seed')


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require(ok, key, problem):
    if not ok:
        raise ValueError(f'{key}: {problem}')


def _color(value, key):
    ok = isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(x) for x in value)
    _require(ok, key, 'must be three finite numbers')
    _require(all(0 <= x <= 1 for x in value), key, 'values must lie in [0, 1]')


def validate_inline_spec(spec):
    """Validate an appearance proposal's inline material specification."""
    _require(isinstance(spec, dict), 'spec', 'must be an object')
    _require(not set(spec) - {'kind', 'color', *INLINE_OPTIONAL_FIELDS}, 'spec', 'contains unknown fields')
    kind = spec.get('kind')
    _require(kind in INLINE_KINDS, 'kind', f'must be one of {INLINE_KINDS}')
    _color(spec.get('color'), 'color')
    if 'stone_style' in spec:
        _require(kind == 'stone' and spec['stone_style'] in STONE_STYLES, 'stone_style',
                 f'must be one of {STONE_STYLES} on kind stone')
    if 'secondary_color' in spec:
        _color(spec['secondary_color'], 'secondary_color')
    for key in ('roughness', 'variation', 'bump_strength', 'metallic', 'translucency'):
        if key in spec:
            low = .02 if key == 'roughness' else 0.0
            high = .25 if key == 'translucency' and kind == 'fabric_weave' else 1.0
            value = spec[key]
            _require(_number(value) and low <= value <= high, key, f'must lie in [{low}, {high:g}]')
    for key in ('scale_m', 'plank_width_m', 'plank_length_m'):
        if key in spec:
            value = spec[key]
            if key == 'scale_m' and kind in INLINE_WOOD_KINDS:
                _require(_number(value) and .001 <= value <= .03, key,
                         'For wood_grain/wood_plank/wood_herringbone, scale_m is millimetre-scale growth-ring spacing '
                         '(0.001–0.03 m, default 0.005 m); use plank_width_m/plank_length_m for board size or omit scale_m')
            else:
                _require(_number(value) and value > 0, key, 'must be positive and finite')
    for key in ('seed', 'axis_deg'):
        if key in spec:
            _require(_number(spec[key]), key, 'must be finite')
    _require(spec.get('axis', 'auto') in ('auto', 'x', 'y', 'z'), 'axis', 'must be auto, x, y or z')
    _require(spec.get('finish', 'matte') in INLINE_FINISHES, 'finish',
             f'must be one of {INLINE_FINISHES}')
    if kind == 'wood_herringbone':
        defaults = INLINE_DEFAULTS[kind]
        length = spec.get('plank_length_m', defaults['plank_length_m'])
        width = spec.get('plank_width_m', defaults['plank_width_m'])
        _require(length >= width, 'plank_length_m', 'must be at least the herringbone block width')
