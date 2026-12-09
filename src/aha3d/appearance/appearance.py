"""Opt-in, static appearance variants. Disabled recipes never launch Blender."""
import copy
import math
from pathlib import Path

from aha3d.procedural.schema import validate_inline_spec


# Material parameter overrides: name -> allowed range. Transparency parameters: transmission
# (Principled Transmission Weight), ior, thin_wall (pane without refraction offset), coverage
# (fraction of the surface that blocks the view; 1 = opaque, sheer fabric below 1), translucency
# (share of diffuse light passing through, Translucent BSDF mix); hide_emission_from_camera keeps
# the material's emission as room light but not in camera rays (a lit window made see-through);
# view_only applies every change to view paths only (camera rays and what they pass through), so
# the room's light transport stays as fitted (transparency presets). specular is the Principled Specular IOR
# Level (0.5 = the default dielectric reflectance; material presets, aha3d.engine.material_presets).
PARAMETERS = dict(roughness=(0, 1), metallic=(0, 1), bump_strength=(0, 1), transmission=(0, 1), ior=(1, 3),
                  coverage=(0, 1), translucency=(0, 1), specular=(0, 1))
FLAGS = ('thin_wall', 'hide_emission_from_camera', 'view_only')
# Parameters a source_texture operation may also set on its textured material (the photo gives the colour).
TEXTURE_SURFACE = ('roughness', 'metallic', 'specular')
BOX_REPEAT_SURFACE = (*TEXTURE_SURFACE, 'bump_strength')


def validate_color_lock(op):
    if type(op.get('lock_color', False)) is not bool:
        raise ValueError('lock_color must be boolean')


def validate_procedural_operation(op):
    if any(key in op for key in ('parameters', 'source_texture', 'bundle', 'exterior_view', 'polyhaven')):
        raise ValueError('Choose procedural OR another material operation')
    validate_inline_spec(op['procedural'])


def validate_parameters(params):
    if not isinstance(params, dict):
        raise ValueError('Material parameters must be an object')
    if set(params) - set(PARAMETERS) - set(FLAGS) - {'color'}:
        raise ValueError('Unknown material parameter')
    for key, value in params.items():
        if key in FLAGS:
            if type(value) is not bool:
                raise ValueError(key + ' must be boolean')
            continue
        values = value if key == 'color' else [value]
        if key == 'color' and (not isinstance(value, list) or len(value) != 3):
            raise ValueError('color must be three linear RGB values')
        low, high = PARAMETERS.get(key, (0, 1))
        if any(type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high for v in values):
            raise ValueError('Material parameter %s must be finite in [%g,%g]' % (key, low, high))


def validate_exterior_view(value, source_image):
    """`surface`: the named surfaces show the photo (camera projection, unlit); `behind`: a plane
    behind the named glass shows the photo's view through it (other objects' pixels filled)."""
    if not isinstance(value, dict) or set(value) - {'mode', 'image'} or value.get('mode') not in ('surface', 'behind'):
        raise ValueError('exterior_view needs mode surface|behind and the source image')
    if not isinstance(value.get('image'), str) or Path(value['image']).resolve() != Path(source_image).resolve():
        raise ValueError('exterior_view image must be the recorded source_image')


def validate_material_operation(op, source_image):
    if set(op) - {'objects', 'source_material', 'bundle', 'parameters', 'source_texture', 'procedural',
                   'exterior_view', 'reason', 'lock_color'}:
        raise ValueError('Unknown material operation')
    validate_color_lock(op)
    if not op.get('objects') or not all(isinstance(x, str) and x for x in op['objects']):
        raise ValueError('Material operations require explicit objects')
    if not op.get('source_material') or not op.get('reason'):
        raise ValueError('Material operations require a named slot and source discrepancy')
    kinds = {k for k in ('bundle','parameters','source_texture','procedural','exterior_view') if k in op}
    if 'procedural' in kinds:
        validate_procedural_operation(op)
    elif len(kinds) != 1 and kinds != {'source_texture', 'parameters'}:
        raise ValueError('Choose a PBR bundle, parameter overrides, source_texture (optionally with surface parameters), '
                         'procedural or exterior_view')
    if 'source_texture' in op:
        from aha3d.appearance.source_texture import validate_source_texture
        validate_source_texture(op['source_texture'], source_image)
        surface = BOX_REPEAT_SURFACE if op['source_texture'].get('mapping') == 'box_repeat' else TEXTURE_SURFACE
        if set(op.get('parameters', {})) - set(surface):
            raise ValueError('A source_texture operation sets only surface parameters: %s' % ', '.join(surface))
    if 'exterior_view' in op:
        validate_exterior_view(op['exterior_view'], source_image)
    if 'bundle' in op and not Path(op['bundle']).is_file():
        raise ValueError('Missing PBR bundle')
    validate_parameters(op.get('parameters', {}))


def validate_recipe(value):
    if not isinstance(value, dict):
        raise ValueError('Appearance recipe must be an object')
    recipe = copy.deepcopy(value)
    if type(recipe.get('enabled', False)) is not bool:
        raise ValueError('enabled must be boolean')
    if not recipe.get('enabled', False):
        return dict(enabled=False)
    allowed = {'schema_version', 'enabled', 'source_scene', 'source_image',
               'observations', 'budget', 'materials', 'light_groups', 'diagnostics', 'preserve_lighting',
               'texture_guards', 'skip_failed_operations'}
    if set(recipe) - allowed or recipe.get('schema_version') != 1:
        raise ValueError('Unknown appearance recipe field or schema')
    # skip_failed_operations: a material operation that fails in Blender is skipped and reported instead of failing the
    # whole apply (the texture guards' skip without their other checks; fixed-stage default, opt-out `notexskip`).
    if type(recipe.get('skip_failed_operations', False)) is not bool:
        raise ValueError('skip_failed_operations must be boolean')
    if 'texture_guards' in recipe:
        from aha3d.appearance.texture_guards import validate as validate_guards
        recipe['texture_guards'] = validate_guards(recipe['texture_guards'])
        if recipe['texture_guards']['class_masks'] and not Path(recipe['texture_guards']['class_masks']).is_file():
            raise ValueError('Missing texture guard segmentation: ' + recipe['texture_guards']['class_masks'])
    for key in ('source_scene', 'source_image', 'observations'):
        if not isinstance(recipe.get(key), str) or not Path(recipe[key]).is_file():
            raise ValueError('Missing appearance input: '+key)
    budget = recipe.get('budget', {})
    if not budget.get('authorization') or not budget.get('history'):
        raise ValueError('Appearance work requires explicit budget authorization and history')
    for key in ('prior_attempts', 'pass_index', 'additional_passes'):
        if type(budget.get(key)) is not int or budget[key] < 0:
            raise ValueError('Invalid appearance budget: '+key)
    if not 1 <= budget['pass_index'] <= budget['additional_passes'] <= 20:
        raise ValueError('Appearance pass exceeds its recorded allowance')
    if type(recipe.get('preserve_lighting',False)) is not bool:
        raise ValueError('preserve_lighting must be boolean')
    if recipe.get('preserve_lighting') and recipe.get('light_groups'):
        raise ValueError('preserve_lighting requires empty light_groups')
    for op in recipe.get('materials', []):
        validate_material_operation(op, recipe['source_image'])
    groups = recipe.get('light_groups', [])
    ids = [g['id'] for g in groups]
    if len(set(ids)) != len(ids) or (not ids and not recipe.get('preserve_lighting')):
        raise ValueError('Light groups require unique IDs')
    for name in ids:
        if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
            raise ValueError('Unsafe light group ID')
    bound_lights = set()
    bound_emissions = set()
    worlds = 0
    for g in groups:
        if set(g) - {'id', 'kind', 'fixture_id', 'lights', 'world', 'emissions', 'reason'} or not g.get('reason'):
            raise ValueError('Unknown or unexplained light group')
        if g.get('kind', 'fixture') not in ('window', 'environment', 'fixture'):
            raise ValueError('Invalid light group kind')
        if 'fixture_id' in g and (not isinstance(g['fixture_id'],str) or not g['fixture_id']):
            raise ValueError('Invalid fixture ID')
        for light in g.get('lights', []):
            if set(light) - {'object', 'energy', 'color', 'position', 'target', 'size', 'type', 'spot_size', 'spot_blend', 'spread', 'create', 'evidence'}:
                raise ValueError('Unknown light parameter')
            if type(light.get('create',False)) is not bool:
                raise ValueError('Light create must be boolean')
            if light.get('create') and (not isinstance(light.get('evidence'),str) or not light['evidence'].strip() or not all(k in light for k in ('type','position','energy'))):
                raise ValueError('Light creation requires source evidence, type, position and energy')
            if not light.get('object'):
                raise ValueError('Light selector must be explicit')
            if light['object'] in bound_lights:
                raise ValueError('A light cannot belong to two groups')
            bound_lights.add(light['object'])
            if light.get('type', 'AREA') not in ('AREA','POINT','SPOT','SUN'):
                raise ValueError('Unsupported light type')
            if 'size' in light and light.get('type', 'AREA') != 'AREA':
                raise ValueError('size applies only to AREA lights')
            for k, v in light.items():
                if k in ('object', 'type', 'create', 'evidence'):
                    continue
                numbers = v if isinstance(v, list) else [v]
                if any(type(x) not in (int, float) or not math.isfinite(x) for x in numbers):
                    raise ValueError('Nonfinite light parameter')
                if k in ('color','position','target') and (not isinstance(v,list) or len(v)!=3):
                    raise ValueError('Light vectors must have three components')
                if k in ('energy','size','spread','spot_size') and v<0:
                    raise ValueError('Light power/size/angles cannot be negative')
                if k in ('color','spot_blend') and any(not 0<=x<=1 for x in numbers):
                    raise ValueError('Light color/blend must be in [0,1]')
        if 'world' in g:
            worlds += 1
            world=g['world']
            if set(world)-{'node','color','strength'} or type(world.get('strength')) not in (int,float) or not math.isfinite(world['strength']) or world['strength']<0:
                raise ValueError('Invalid world Background')
            if 'color' in world and (not isinstance(world['color'],list) or len(world['color'])!=3 or any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1 for x in world['color'])):
                raise ValueError('Invalid world color')
        for emission in g.get('emissions',[]):
            if set(emission)-{'material','node','socket','strength','color'} or not emission.get('material') or not emission.get('node'):
                raise ValueError('Emission must name an explicit material/node socket')
            if emission.get('socket','Strength') not in ('Strength','Emission Strength'):
                raise ValueError('Binding must name an emission power socket')
            binding=(emission['material'],emission['node'],emission.get('socket','Strength'))
            if binding in bound_emissions:raise ValueError('Duplicate emission binding')
            bound_emissions.add(binding)
            if 'strength' in emission and (type(emission['strength']) not in (int,float) or not math.isfinite(emission['strength']) or emission['strength']<0):
                raise ValueError('Invalid emission strength')
            if 'color' in emission and (not isinstance(emission['color'],list) or len(emission['color'])!=3 or any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1 for x in emission['color'])):
                raise ValueError('Light color/blend must be in [0,1]')
    if worlds>1:raise ValueError('World Background cannot belong to two groups')
    for state in recipe.get('diagnostics', []):
        if not isinstance(state, str) or state not in ids + ['combined', 'neutral', 'window_only']:
            raise ValueError('Unknown diagnostic light state')
    return recipe


def validate_joint_response(op):
    required = {'root', 'source_material', 'material_family', 'brightness_gain',
                'roughness_delta', 'metallic_delta', 'reason'}
    if not isinstance(op, dict) or not required <= set(op) <= (required | {'color_gain', 'slots'}):
        raise ValueError('Joint response requires exact target, family, scalar deltas and reason')
    if any(not isinstance(op[k], str) or not op[k].strip() for k in ('root', 'source_material', 'reason')):
        raise ValueError('Joint response requires explicit root, material and source discrepancy')
    if op['material_family'] not in ('dielectric', 'metal'):
        raise ValueError('Invalid joint material family')
    from aha3d.workflow.appearance_fit import CHROMA_BOUNDS, GAIN_BOUNDS
    for key, lower, upper in (('brightness_gain', *GAIN_BOUNDS),
                              ('roughness_delta', -.15, .15), ('metallic_delta', -.15, .15)):
        number = op[key]
        if type(number) not in (int, float) or not math.isfinite(number) or not lower <= number <= upper:
            raise ValueError('Joint response out of bounds: ' + key)
    if 'color_gain' in op:
        cg = op['color_gain']
        if (not isinstance(cg, list) or len(cg) != 3
                or any(type(x) not in (int, float) or not GAIN_BOUNDS[0] <= x <= GAIN_BOUNDS[1]
                       or not math.isfinite(x) for x in cg)
                or max(cg) / min(cg) > CHROMA_BOUNDS[1] / CHROMA_BOUNDS[0] + 1e-3):
            raise ValueError('Joint response out of bounds: color_gain')
    if op['material_family'] == 'dielectric' and op['metallic_delta'] != 0:
        raise ValueError('Dielectric metallic must remain zero')
    if 'slots' in op:
        slots = op['slots']
        if not isinstance(slots, list) or not slots or any(
                not isinstance(slot, list) or len(slot) != 2 or not isinstance(slot[0], str)
                or not slot[0] or type(slot[1]) is not int or slot[1] < 0 for slot in slots):
            raise ValueError('Joint response slots must name object and slot index pairs')
        if len({tuple(slot) for slot in slots}) != len(slots):
            raise ValueError('Duplicate joint response slot')


def validate_joint_recipe(value, *, skipped=None):
    """Validate v3 joint permissions without widening the legacy lighting schema."""
    if not isinstance(value, dict):
        raise ValueError('Joint appearance recipe must be an object')
    recipe = copy.deepcopy(value)
    allowed = {'schema_version', 'phase', 'enabled', 'source_scene', 'source_image',
               'observations', 'budget', 'material_responses', 'light_groups', 'diagnostics'}
    if set(recipe) - allowed or recipe.get('schema_version') != 3 or recipe.get('phase') != 'joint':
        raise ValueError('Unknown joint appearance field, schema or phase')
    if recipe.get('enabled') is not True:
        raise ValueError('Joint appearance requires enabled=true')
    groups = recipe.setdefault('light_groups', [])
    if not isinstance(groups, list):
        raise ValueError('Joint light_groups must be a list')
    reserved = {'render', 'combined', 'neutral', 'window_only'}
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError('Joint light groups must be objects')
        if group.get('id') in reserved:
            raise ValueError('Joint light group ID is reserved for render artifacts or diagnostics')
    if not groups and any(state not in ('combined', 'neutral') for state in recipe.get('diagnostics', [])):
        raise ValueError('Response-only joint diagnostics require combined or neutral with preserved lighting')
    responses = recipe.get('material_responses')
    if not isinstance(responses, list):
        raise ValueError('Joint material_responses must be a list')
    seen, valid = set(), []
    for index, op in enumerate(responses):
        try:
            validate_joint_response(op)
            target = op['root'], op['source_material']
            if target in seen:
                raise ValueError('Duplicate joint material target')
        except ValueError as exc:
            if skipped is None:
                raise
            skipped.append(dict(index=index, operation=op, error=str(exc)))
            continue
        seen.add(target)
        valid.append(op)
    recipe['material_responses'] = valid
    # Reuse only the existing light/input/budget validator. Its public schema and
    # lighting-only material lock stay strict and unchanged.
    legacy = {k: v for k, v in recipe.items() if k not in {'phase', 'material_responses'}}
    legacy.update(schema_version=1, materials=[])
    if not groups:
        legacy['preserve_lighting'] = True
    validate_recipe(legacy)
    return recipe


