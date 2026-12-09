"""One page of appearance-proposal format and checks, generated from the program's own code.

The decision agent used to read src/ to learn proposal fields and check messages. This page is built from
the code that enforces them, so it cannot drift silently:

- source_texture fields per mapping are probed on the live validator (validate_source_texture): the smallest
  accepted spec gives the required fields, and adding each other field shows whether that mapping accepts it;
- operation, parameter and light-group vocabularies are the validators' own sets and ranges;
- check messages are read (AST) from the functions that raise them, grouped by when they run.

FIXES gives each extracted message its fix (None: internal, not caused by a proposal; '': a wrapper whose
inner message carries the fix). tests/test_appearance_decisions.py fails when a checked function gains a
message without a FIXES entry or an entry matches nothing, so the table changes together with the checks.
"""
import ast
import copy
import itertools
import json
from pathlib import Path
import re
import tempfile

ROOT = Path(__file__).resolve().parents[3]

MATERIAL_ROUTING = '''Use procedural for essentially solid, uniform surfaces (walls, ceilings, painted doors/trim,
solid unpatterned upholstery/curtains/drapes, plants/foliage, glazed ceramic, metal, glass, smooth leather, or
plain wood when no clean photo crop is available). Match continuous walls' paint_plaster linear RGB exactly.
For plants/foliage, use procedural (satin or matte; fabric_weave with low translucency 0.05..0.15 for backlit
leaves) rather than camera-projecting source_texture onto thin leaves. Use gloss or satin for glossy ceramic,
varnished wood, enamel, reflective metal and screens.
Default natural stone slabs and dressed stone walls to procedural kind="stone". Match the ground and mineral
linear RGB, scale_m, variation and finish to an evenly lit area of the photo. Use stone_style="marble" for
continuous veins, "granite" for angular quartz and mottled mineral fragments, "travertine" for porous bedding,
"ashlar" for dressed courses on an unjointed wall, and "limestone" for honed stone or individual modeled blocks.
Use planar_complete for a distinctive vein only when a clean photo covers its continuous extent. For modeled
staggered backsplash tiles use glazed ceramic on the faces and retain the existing grout.
Use source_texture (planar_complete, box_repeat or camera) for visible authored patterns and motifs: visible art, framed photos (holder_photo_*), posters, books, patterned rugs, swirled veneer,
textured wood floors with clean crops, checkered/striped/plaid bedsheets and pillows, chunky knit or ribbed seats,
poufs and throws, and woven baskets/rattan. Never replace visible checks, stripes, prints or chunky knit/weave
patterns with procedural. Use procedural wood_plank, wood_herringbone or wood_grain for wood floors or plain wood
when crops are occluded, blurry or glared.'''

PROCEDURAL_GUIDANCE = '''For procedural, choose the semantic kind, finish (matte/satin/gloss) and a coarse linear RGB color
fallback. Default scale_m is 5 mm for wood rings, 10 mm for plaster, 4.5 mm for weave and 5 mm for knit.
Fabric_weave accepts translucency from 0 to 0.25 (default 0). For wood boards, optionally specify plank_width_m and plank_length_m.
Typical sizes in metres are 0.14 by 1.8 for wood_plank and 0.07 by 0.35 for wood_herringbone.'''

# (when the check runs and what a failure costs, [(source file, function), ...])
CHECKS = (
    ('ANSWER CHECKS: invalid material entries are recorded and skipped.', (
        ('src/aha3d/engine/appearance.py', 'proposal_validator'),
        ('src/aha3d/engine/appearance.py', 'decision_validator'),
        ('src/aha3d/workflow/appearance_agent.py', 'validate_proposal'),
        ('src/aha3d/appearance/appearance.py', 'validate_color_lock'),
        ('src/aha3d/appearance/appearance.py', 'validate_procedural_operation'),
        ('src/aha3d/video_input/fixed_appearance.py', 'video_validator'),
        ('src/aha3d/video_input/appearance.py', 'prepare_texture_proposal'),
        ('src/aha3d/engine/texture_check.py', 'check'))),
    ('APPLY CHECKS: per material operation. Valid siblings still apply.', (
        ('src/aha3d/video_input/appearance.py', 'apply'),
        ('src/aha3d/video_input/appearance.py', '_sequential_groups'),  # its keyframe groups (also _parallel_groups)
        ('src/aha3d/workflow/appearance_refinement.py', '_apply'),
        ('src/aha3d/workflow/appearance_refinement.py', 'pixel_regions_to_bounds'),
        ('src/aha3d/workflow/appearance_refinement.py', 'normalize_masks'),
        ('src/aha3d/appearance/source_texture.py', 'validate_source_texture'),
        ('src/aha3d/appearance/texture_completion.py', 'validate_completion_polygons'),
        ('src/aha3d/appearance/texture_completion.py', 'validate_completion_spec'),
        ('src/aha3d/appearance/appearance.py', 'validate_recipe'),
        ('src/aha3d/appearance/appearance.py', 'validate_material_operation'),
        ('src/aha3d/appearance/appearance.py', 'validate_parameters'))),
    ('GEOMETRY PREFLIGHT: Blender on the stage input scene, per operation, before any group runs. A failing '
     'operation is LEFT OUT of the apply. The self-check runs exactly this preflight.', (
        ('src/aha3d/appearance/source_texture.py', 'resolve_material_names'),
        ('src/aha3d/appearance/source_texture.py', 'check_material_owners'),
        ('src/aha3d/appearance/texture_completion.py', 'choose_planar_faces'),
        ('src/aha3d/appearance/source_texture_blender.py', 'planar_faces'))),
    ('BLENDER APPLY: failures are listed per operation in the review.', (
        ('src/aha3d/appearance/source_texture.py', 'validate_raster_aspect'),
        ('src/aha3d/appearance/source_texture_blender.py', 'apply_source_texture'),
        ('src/aha3d/appearance/source_texture_blender.py', 'apply_planar_complete'),
        ('src/aha3d/appearance/source_texture_blender.py', 'box_repeat_swatch'),
        ('src/aha3d/appearance/source_texture_blender.py', '_check_primary_repeat'),
        ('src/aha3d/appearance/source_texture_blender.py', 'auto_fill_bounds'),
        ('src/aha3d/appearance/appearance_blender.py', 'material_op'),
        ('src/aha3d/appearance/appearance_blender.py', 'material_ops'))),
)

LIGHT_PREFIXES = ('Light', 'light', 'A light', 'Unknown light', 'Unsupported light', 'Unknown or unexplained light',
                  'Invalid light', 'Invalid fixture', 'Unsafe light', 'World', 'Invalid world', 'Emission', 'Binding',
                  'Duplicate emission', 'Invalid emission', 'Nonfinite light', 'Unknown diagnostic')

# Format errors: the message names the field; the page's field list is the fix (one summary line on the page).
SEE_FIELDS = 'Follow the field list of the proposal reference for the field the message names.'
FIX_SHARED_DEFINITION = 'Name every owning root or name the shared definition object itself.'

# Message prefix (the literal text before its first variable part) -> fix. The longest matching prefix wins.
FIXES = {
    # answer checks
    'proposal_json is not valid JSON': 'The proposal file must hold one JSON object; the self-check shows the position.',
    'select_id must be one of': 'Choose one of the allowed candidates named in the request.',
    'No … correction is left': 'No apply is left for this stage: select a candidate.',
    'Per-root choices apply to the texture stage only': 'Leave choices_json "" in lighting reviews.',
    'choices_json must map': 'Map reviewed roots to allowed candidates. Omitted roots keep their incumbents.',
    'Proposal needs concrete source observations': SEE_FIELDS,
    'Texture proposal requires materials only': SEE_FIELDS,
    'Lighting proposal requires light groups only': SEE_FIELDS,
    'Main root material coverage missing': 'Add a material_coverage entry (root, action, reason) for each listed root.',
    '… must be an array of objects': SEE_FIELDS,
    'source_texture takes crop_px (box_repeat), mask_px': SEE_FIELDS,
    'Choose procedural OR another material operation': SEE_FIELDS,
    'lock_color must be boolean': SEE_FIELDS,
    'source_texture needs an available integer frame slot': 'Put "frame": a keyframe SLOT index (not a source frame ID) on the operation.',
    'source_texture image differs from its frame identity': 'Omit source_texture.image; the program uses the photo of the frame slot.',
    'Conflicting or invalid source_texture frame': 'Give one integer frame on the material operation, not inside source_texture.',
    'source_material … does not exist on': 'Use a slot material the named roots carry now (the message lists them).',
    'materials[…]: unknown objects': 'Name exact root or object IDs from the inventory.',
    'materials[…]: … carry no material': 'source_material is the CURRENT slot name on those objects (listed in the message).',
    'Shared definition in materials[…]': FIX_SHARED_DEFINITION,
    'Cyclic ownership in materials[…]': 'Leave the affected material operation out and report the cyclic instance graph.',
    'materials[…] changes "…" on …, but materials…': 'Merge both operations into one, or name disjoint objects.',
    'materials[…]: planar_complete needs mesh surfaces': 'Use camera or box_repeat for non-mesh objects.',
    'materials[…]: … already get … planar_complete': 'At most 8 planar_complete per mesh: use box_repeat or parameters for the rest.',
    # apply checks
    'Correction of an unknown texture candidate': None,
    'materials must be an array': SEE_FIELDS,
    'Material operation must be an object': SEE_FIELDS,
    'Material parameters must be an object': SEE_FIELDS,
    'No valid material operations to apply': '',
    'Every material operation failed validation': '',
    'Every material operation failed its geometry preflight': '',
    'Every keyframe group failed': '',
    'Appearance pass allowance exhausted': None,
    'Immutable recipe changed': None,
    'Saved stage did not prove': None,
    'Missing local appearance input': None,
    'Material operations must be objects in an array': SEE_FIELDS,
    'source_texture must be an object': SEE_FIELDS,
    'Lighting stage changed unbound surface materials': 'Lighting changes only lights, World and emitter strengths.',
    'source_texture gives both': 'Give only the pixel field (crop_px, mask_px or fill_crop_px).',
    'source_texture … must be [x0,y0,x1,y1]': SEE_FIELDS,
    'source_texture … must cover at least 2x2': 'The region must lie inside the photo with x0<x1 and y0<y1 (at least 2x2 px).',
    'Mask coordinates must be finite 2D pixel points': SEE_FIELDS,
    'source_texture takes no scale': SEE_FIELDS,
    'Unknown source_texture field': SEE_FIELDS,
    'source_texture delight must be boolean': SEE_FIELDS,
    'source_texture whole_object must be boolean': SEE_FIELDS,
    'source_texture auto_region must be boolean': SEE_FIELDS,
    'source_texture fill_delight must be boolean': SEE_FIELDS,
    'source_texture image must be the recorded source_image': SEE_FIELDS,
    'source_texture strength must be finite in [0,1]': SEE_FIELDS,
    'Unknown source_texture mapping': SEE_FIELDS,
    'box_repeat requires explicit source crop bounds': SEE_FIELDS,
    'source_texture bounds must be ordered normalized': SEE_FIELDS,
    'source_texture fill_bounds requires mapping=camera': SEE_FIELDS,
    'source_texture fill_bounds must be ordered normalized': SEE_FIELDS,
    'source_texture requires …': None,
    'planar_complete uses source pixel polygons and sample_patch': SEE_FIELDS,
    'Planar completion fields require mapping=planar_complete': SEE_FIELDS,
    'source_surface_polygon requires source pixel vertices': SEE_FIELDS,
    'occluder_polygons must contain source pixel polygons': SEE_FIELDS,
    'sample_patch requires ordered source pixel rectangle': SEE_FIELDS,
    'atlas_resolution must be an integer in [128,2048]': SEE_FIELDS,
    'Appearance recipe must be an object': None,
    'enabled must be boolean': None,
    'Unknown appearance recipe field or schema': None,
    'skip_failed_operations must be boolean': None,
    'Appearance work requires explicit budget': None,
    'Appearance pass exceeds its recorded allowance': None,
    'preserve_lighting must be boolean': None,
    'preserve_lighting requires empty light_groups': None,
    'Missing texture guard segmentation': None,
    'Missing appearance input': None,
    'Invalid appearance budget': None,
    'Unknown material operation': SEE_FIELDS,
    'Material operations require explicit objects': SEE_FIELDS,
    'Material operations require a named slot and source discrepancy': SEE_FIELDS,
    'Choose a PBR bundle, parameter overrides, source_texture': SEE_FIELDS,
    'A source_texture operation sets only surface parameters': SEE_FIELDS,
    'Missing PBR bundle': SEE_FIELDS,
    'Light groups require unique IDs': 'Unique group ids; lighting needs at least one group.',
    'World Background cannot belong to two groups': 'Bind the World Background in one group only.',
    'Unsafe light group ID': SEE_FIELDS,
    'Unknown or unexplained light group': SEE_FIELDS,
    'Invalid light group kind': SEE_FIELDS,
    'Invalid fixture ID': SEE_FIELDS,
    'Unknown diagnostic light state': None,
    'Unknown light parameter': SEE_FIELDS,
    'Light create must be boolean': SEE_FIELDS,
    'Light creation requires source evidence': 'A new light needs create, evidence, type, position and energy.',
    'Light selector must be explicit': SEE_FIELDS,
    'A light cannot belong to two groups': 'Bind every light exactly once.',
    'Unsupported light type': SEE_FIELDS,
    'size applies only to AREA lights': 'Omit size for POINT, SPOT and SUN lights.',
    'Invalid world Background': SEE_FIELDS,
    'Invalid world color': SEE_FIELDS,
    'Emission must name an explicit material/node socket': SEE_FIELDS,
    'Binding must name an emission power socket': SEE_FIELDS,
    'Duplicate emission binding': 'Bind each emitter socket once.',
    'Invalid emission strength': SEE_FIELDS,
    'Nonfinite light parameter': SEE_FIELDS,
    'Light vectors must have three components': SEE_FIELDS,
    'Light power/size/angles cannot be negative': SEE_FIELDS,
    'Light color/blend must be in [0,1]': SEE_FIELDS,
    'Unknown material parameter': SEE_FIELDS,
    'color must be three linear RGB values': SEE_FIELDS,
    'Material parameter … must be finite in': SEE_FIELDS,
    '… must be boolean': SEE_FIELDS,
    # geometry preflight
    'Unknown or empty material roots': 'Name exact root or object IDs of the scene.',
    'No named material slots matched': 'source_material must be a slot the named objects (or their children) carry now.',
    'Material slot definition also occurs under unselected roots': FIX_SHARED_DEFINITION,
    'Cyclic instance graph': None,
    'No camera-facing planar material surface': 'From the operation\'s keyframe the surface faces away or is not planar: use another frame, box_repeat or camera.',
    'Multiple ambiguous dominant planes': 'The material spans two similar planes (two walls, a box\'s faces): one surface per operation (name only that plane\'s objects) or use box_repeat.',
    'No planar source material polygons matched': 'No face of the named objects carries source_material (or an earlier operation replaced it).',
    'planar_complete needs one more UV layer': 'At most 8 UV layers per mesh: use box_repeat or parameters for the remaining materials.',
    'planar_complete requires mesh surfaces': 'Use camera or box_repeat for non-mesh objects.',
    'planar_complete requires explicit mesh surfaces without instancing': 'Use camera or box_repeat for instanced objects.',
    'planar_complete cannot infer a plane through deforming modifiers': 'Use camera or box_repeat for this object.',
    # Blender apply
    'Source raster aspect does not match calibrated render raster': 'Internal frame/camera mismatch: use another frame for this operation.',
    'Source texture requires an existing node material': 'Use parameters for this material (no node tree).',
    'Cropped source render requires explicit full-raster source mapping': None,
    'Source texture requires exactly one existing Principled surface': 'Use parameters, or a material with one Principled BSDF.',
    'planar_complete requires full source raster': None,
    'planar_complete currently requires sRGB source photographs': None,
    'Selected planar polygons have no atlas coverage': 'The chosen plane is not visible in the polygon: redraw source_surface_polygon or use another frame.',
    'planar_complete requires an existing node material': 'Use parameters for this material (no node tree).',
    'planar_complete requires one Principled surface': 'Use parameters, or a material with one Principled BSDF.',
    'box_repeat crop does not land on one modeled surface': 'Move crop_px wholly onto one face of the target (or the same material).',
    'box_repeat quality': 'Choose a larger, sharper square-on crop; use photo-calibrated procedural stone for a nonperiodic finish.',
    'box_repeat crop is only': 'Draw a larger crop_px (the edge margin shrinks it).',
    'no clean evenly lit visible patch of the target': 'Give fill_crop_px: a clean evenly lit patch of this surface.',
    'PBR bundle UV projection requires mesh slots': 'Use parameters or source_texture for non-mesh surfaces.',
    'Parameter overrides need a Principled surface': 'This material has no Principled BSDF: use source_texture or leave it.',
    'Procedural replacement does not support emitting material': 'Keep the emitter or use parameter overrides that preserve its emission.',
    'Surface parameters need a Principled surface': 'Drop the parameters from this source_texture operation.',
    'Every material operation failed its checks': '',
}

# Agent-facing field notes. Probed backend fields are renamed: bounds/fill_bounds are given in pixels.
FIELD_NOTES = {
    'strength': 'strength 0..1 (1 = photo only)',
    'bounds': '{pixel} [x0,y0,x1,y1] top-left px',
    'fill_bounds': 'fill_crop_px [x0,y0,x1,y1] (clean patch tiled on faces the photo does not show)',
    'fill_delight': 'fill_delight bool',
    'source_surface_polygon': 'source_surface_polygon [[x,y],...] (the one surface)',
    'occluder_polygons': 'occluder_polygons [[[x,y],...],...] (may be [])',
    'sample_patch': 'sample_patch [x0,y0,x1,y1] (clean, inside the surface)',
    'atlas_resolution': 'atlas_resolution 128..2048 (default 1024)',
    'whole_object': 'whole_object true (all meshes/slots of the named roots on that plane)',
    'auto_region': 'auto_region true (program may enlarge the patch on uniform flat surfaces)',
    'delight': 'delight bool (normally omit)',
}
PROGRAM_FIELDS = ('image', 'authorization', 'baked_lighting')   # filled by the program; omit
REQUIRED_SAMPLES = dict(bounds=[0, 0, 1, 1], source_surface_polygon=[[0, 0], [8, 0], [8, 8]], occluder_polygons=[],
                        sample_patch=[0, 0, 4, 4])
OPTIONAL_SAMPLES = dict(atlas_resolution=1024, delight=True, auto_region=True, whole_object=True,
                        fill_bounds=[0, 0, 1, 1], fill_delight=True)


# ---------- AST helpers ----------

def _tree(root, path):
    return ast.parse((Path(root) / path).read_text())


def _function(tree, name):
    found = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    if not found:
        raise LookupError('Check function not found: ' + name)
    return found[0]


def _text(node):
    """Literal text of a message expression; variable parts become '…'."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return ''.join(v.value if isinstance(v, ast.Constant) else '…' for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        left = _text(node.left)
        return None if left is None else re.sub(r'%[-#0-9.]*[sdrgfi]', '…', left)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _text(node.left), _text(node.right)
        return None if a is None and b is None else (a if a is not None else '…') + (b if b is not None else '…')
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'format':
        base = _text(node.func.value)
        return None if base is None else re.sub(r'\{[^}]*\}', '…', base)
    return None


def function_messages(root, path, name):
    """Messages raised (or returned as message=...) by one function, in source order, deduplicated."""
    function = _function(_tree(root, path), name)
    rows = []
    for node in ast.walk(function):
        value = None
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
            value = _text(node.exc.args[0])
        elif isinstance(node, ast.Call):
            value = next((_text(k.value) for k in node.keywords if k.arg == 'message'), None)
        if value and value.strip('…'):
            rows.append((node.lineno, node.col_offset, value))
    return list(dict.fromkeys(value for _, _, value in sorted(rows)))


def messages(root=ROOT):
    """[(stage index, file, function, message)] for every registered check."""
    return [(index, path, name, message) for index, (_, functions) in enumerate(CHECKS)
            for path, name in functions for message in function_messages(root, path, name)]


def fix_key(message):
    """The FIXES key of an extracted message: the longest key it starts with, or None."""
    keys = [k for k in FIXES if _template_match(k, message)]
    return max(keys, key=len) if keys else None


def _template_match(key, message):
    pattern = '.*?'.join(re.escape(part) for part in key.split('…'))
    return re.match(pattern, message, re.S) is not None


def fix_for(error):
    """Fixes for a runtime error text (any check message inside it), most specific first; wrappers skipped."""
    rows = []
    for key, fix in FIXES.items():
        if not fix:
            continue
        pattern = '.*?'.join(re.escape(part) for part in key.split('…') if part)
        if pattern and re.search(pattern, error or '', re.S):
            rows.append((len(key), key, fix))
    seen, result = set(), []
    for _, key, fix in sorted(rows, reverse=True):
        if fix not in seen:
            seen.add(fix)
            result.append(fix)
    return result


# ---------- vocabularies ----------

def _sets(function):
    return [n for n in ast.walk(function) if isinstance(n, ast.Set)
            and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in n.elts)]


def _set_with(root, path, name, member):
    for node in _sets(_function(_tree(root, path), name)):
        values = {e.value for e in node.elts}
        if member in values:
            return values
    raise LookupError('No literal set with %r in %s' % (member, name))


def mapping_fields(root=ROOT):
    """{mapping: dict(required=[...], optional=[...])} of backend source_texture fields, probed on the validator."""
    from aha3d.appearance.source_texture import validate_source_texture
    path = 'src/aha3d/appearance/source_texture.py'
    allowed = _set_with(root, path, 'validate_source_texture', 'mapping')
    mappings = sorted(_set_with(root, path, 'validate_source_texture', 'box_repeat'))
    probed = set(REQUIRED_SAMPLES) | set(OPTIONAL_SAMPLES)
    unknown = allowed - probed - set(PROGRAM_FIELDS) - {'mapping', 'strength'}
    if unknown:
        raise LookupError('source_texture fields without a probe sample: %s' % sorted(unknown))
    result = {}
    with tempfile.TemporaryDirectory() as folder:
        image = Path(folder) / 'photo.png'
        image.write_bytes(b'probe')
        base = dict(image=str(image), strength=1.0, authorization='probe', baked_lighting='probe')

        def accepted(spec):
            try:
                validate_source_texture(spec, image)
                return True
            except ValueError:
                return False
        for mapping in mappings:
            minimal = None
            for size in range(len(REQUIRED_SAMPLES) + 1):
                for keys in itertools.combinations(sorted(REQUIRED_SAMPLES), size):
                    spec = dict(base, mapping=mapping, **{k: copy.deepcopy(REQUIRED_SAMPLES[k]) for k in keys})
                    if accepted(spec):
                        minimal = keys
                        break
                if minimal is not None:
                    break
            if minimal is None:
                raise LookupError('No accepted probe spec for mapping ' + mapping)
            spec = dict(base, mapping=mapping, **{k: copy.deepcopy(REQUIRED_SAMPLES[k]) for k in minimal})
            optional = [k for k in sorted(probed - set(minimal))
                        if accepted(dict(spec, **{k: copy.deepcopy({**REQUIRED_SAMPLES, **OPTIONAL_SAMPLES}[k])}))]
            result[mapping] = dict(required=list(minimal), optional=['strength', *optional])
    return result


def vocabulary(root=ROOT):
    from aha3d.appearance import appearance as recipe
    from aha3d.procedural.schema import INLINE_FINISHES, INLINE_KINDS, INLINE_OPTIONAL_FIELDS, STONE_STYLES
    from aha3d.workflow.appearance_refinement import PIXEL_EXTRA_REGIONS, PIXEL_REGIONS
    from aha3d.engine.texture_check import MAX_PLANAR
    path = 'src/aha3d/appearance/appearance.py'
    return dict(
        operation=sorted(_set_with(root, path, 'validate_material_operation', 'source_material')),
        group=sorted(_set_with(root, path, 'validate_recipe', 'fixture_id')),
        light=sorted(_set_with(root, path, 'validate_recipe', 'spot_size')),
        parameters={k: list(v) for k, v in recipe.PARAMETERS.items()}, flags=list(recipe.FLAGS),
        texture_surface=list(recipe.TEXTURE_SURFACE), box_repeat_surface=list(recipe.BOX_REPEAT_SURFACE),
        procedural=dict(kinds=INLINE_KINDS, optional=INLINE_OPTIONAL_FIELDS, finishes=INLINE_FINISHES, stone_styles=STONE_STYLES),
        pixel_regions=dict(PIXEL_REGIONS),
        pixel_extra={m: [list(p) for p in pairs] for m, pairs in PIXEL_EXTRA_REGIONS.items()},
        mappings=mapping_fields(root), max_planar=MAX_PLANAR)


# ---------- the page ----------

def _short(message, limit=64):
    text = message.replace('\n', ' ')
    for stop in (' (', '. ', '; ', ': '):
        if stop in text[16:]:
            text = text[:16 + text[16:].index(stop)]
    return text if len(text) <= limit else text[:limit - 1] + '…'


def _field(mapping, name, extra):
    note = FIELD_NOTES.get(name, name)
    if name == 'bounds':
        return note.format(pixel=next(iter(extra), 'crop_px'))
    return note


def text(root=ROOT):

    vocab = vocabulary(root)
    procedural = vocab['procedural']
    lines = ['PROPOSAL REFERENCE (generated from the program\'s checks; complete, no need to read src/).',
             'File: {"observations": text, "materials": [operation], "light_groups": [group], "material_responses": [],'
             ' "material_coverage": [{"root","action","reason"}]}. Texture: materials only; lighting: light_groups only.',
             'Operation fields: %s, plus frame (keyframe slot; required with source_texture). objects = exact roots/objects; '
             'source_material = the slot name they carry NOW; exactly one of parameters | source_texture (+ parameters %s) | '
             'procedural | bundle | exterior_view. Optional lock_color is a boolean that preserves the authored material '
             'during automatic fitting. An operation changes that material on every named object and its children.'
             % (', '.join(vocab['operation']), '/'.join(vocab['texture_surface'])),
             'parameters: color [r,g,b] linear 0..1; %s; flags %s.' % (
                 ', '.join('%s %g..%g' % (k, *v) for k, v in vocab['parameters'].items()), ', '.join(vocab['flags'])),
             'procedural: no frame. Required kind (%s) and color (linear RGB 0..1).' % ', '.join(procedural['kinds']),
             PROCEDURAL_GUIDANCE,
             'For kind=stone, stone_style accepts %s. The default is limestone. Scale_m scales all feature sizes '
             'together from a nominal 0.014 m.' % ', '.join(procedural['stone_styles']),
             'For box_repeat use an evenly lit crop free of glare and occlusion. Its tile adds subtle bump '
             'and roughness. Allowed surface parameters are %s; bump_strength:0 disables the derived detail.'
             % '/'.join(vocab['box_repeat_surface']),
             'Choose the material operation using the routing guidance in the texture proposal instructions.']
    for mapping, fields in vocab['mappings'].items():
        pixel = [vocab['pixel_regions'][mapping]] if mapping in vocab['pixel_regions'] else []
        required = [_field(mapping, f, pixel) for f in fields['required']]
        optional = [_field(mapping, f, pixel) for f in fields['optional']]
        if 'bounds' in fields['optional'] and pixel:
            optional[fields['optional'].index('bounds')] += ' (omit for the whole photo)'
        lines.append('source_texture mapping=%s: required %s; optional %s.' % (
            mapping, '; '.join(required) or 'nothing', '; '.join(optional)))
    lines.append('Omit image, authorization, baked_lighting (program-filled), bounds/fill_bounds and scale. Coordinates are '
                 'TOP-LEFT source pixels of the operation\'s frame; every region shrinks by ~0.3%% of the photo side. One '
                 'planar_complete = ONE plane; at most %d planar_complete per mesh (8 UV layers).' % vocab['max_planar'])
    lines.append('Light group fields: %s; light fields: %s.' % (', '.join(vocab['group']), ', '.join(vocab['light'])))
    lines.append('CHECKS ("message start" -> fix), by when they run:')
    rows = messages(root)
    for index, (header, _) in enumerate(CHECKS):
        lines.append(header)
        entries, light, formats = {}, [], 0
        for stage, path, name, message in rows:
            key = fix_key(message) if stage == index else None
            fix = FIXES.get(key) if key else None
            if not fix:
                continue
            if fix == SEE_FIELDS:
                formats += 1
                continue
            if message.startswith(LIGHT_PREFIXES):
                light.append(fix.rstrip('.'))
                continue
            shown = entries.setdefault(fix, [])
            if _short(message) not in shown:
                shown.append(_short(message))
        for fix, shown in entries.items():
            lines.append('- %s -> %s' % (' / '.join('"%s"' % s for s in shown), fix))
        if light:
            lines.append('- lighting: ' + '; '.join(dict.fromkeys(light)) + '.')
        if formats:
            lines.append('- %d format checks (unknown or misplaced field, wrong type, range or shape): the message names '
                         'the field; follow the field list above.' % formats)
    return '\n'.join(lines) + '\n'


def write_reference(path, root=ROOT):
    """Write the page atomically; returns (path, text)."""
    import os
    content = text(root)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.%d.tmp' % os.getpid())
    temporary.write_text(content)
    temporary.replace(path)
    return str(path.resolve()), content


def unmatched(root=ROOT):
    """(messages without a FIXES key, FIXES keys matching no message): both must be empty."""
    rows = messages(root)
    missing = sorted({m for _, _, _, m in rows if fix_key(m) is None})
    used = {fix_key(m) for _, _, _, m in rows}
    return missing, sorted(set(FIXES) - used)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--json':
        print(json.dumps(vocabulary(), indent=1))
    else:
        sys.stdout.write(text())
