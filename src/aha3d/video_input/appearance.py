"""Video appearance refinement: one closed-loop agent over keyframe views.

The image agent (aha3d.workflow.appearance_agent) refines one photo. Here every keyframe
is a view: the master scene (animated source camera) with the camera baked static at
that frame (views_blender.py). Each image backend runs unchanged on (view, keyframe
photo); its saved output gets the master camera back (restore, checked against every
Pi3X key). Every view keeps its own image-style state, so v3 apply, compose, joint and
metric packets are reused as they are. Texture operations name one keyframe each; per-
root evidence and CLIP/LPIPS use the root's texture keyframes plus a held-out keyframe
(keyframes.py); lighting fits stack the lighting keyframes with a per-keyframe exposure
term; whole-frame scores use the lighting keyframes, with held-out frames separate.
Stage order follows the image agent: lighting, texture on the lighting winner, then the
program joint fit on the texture winner. Each applied
texture candidate gets program-fitted brightness gains on authored roots. Each accepted gain
is applied to its own root before texture review. Lighting is judged only on
program-fitted intensities (lighting_fit_0, lighting_N_fit).

"""
import asyncio
from collections import Counter, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import lru_cache
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from uuid import uuid4

from aha3d import jobs, owned_process
from aha3d.oss_config import DEFAULT_APPEARANCE_MODEL
from aha3d.io import file_record, now, read, signature, write
from aha3d.core import process as shared
from aha3d.appearance.inventory_store import read_inventory, write_inventory
from aha3d.procedural.classify import tokens
from aha3d.workflow import (appearance_agent as image_agent, appearance_fit as fit, appearance_refinement as base,
                            appearance_selection as selection, appearance_v3 as v3)
from aha3d.workflow.appearance_metrics import crop_regions, image_binding, validate_packet

JOINT_HELD_OUT_TOLERANCE = .002
JOINT_HELD_OUT_MIN_PIXELS = 5000
JOINT_PAINT_MIN_PIXELS = 1500
JOINT_RULE = ('Each root keeps a full-fit gain or damped paint gain only when its paired crop LPIPS falls, '
              'its paired crop CLIP cosine holds or improves, and neither genuinely held-out metric '
              'regresses by more than 0.002. Otherwise the root keeps its pre-fit material.')
FAST_JOINT_RULE = 'Fast modes apply every full-fit albedo gain; no render scoring.'
PROFILE = dict(image_agent.PROFILE, id='video_appearance_agent', model=DEFAULT_APPEARANCE_MODEL,
               views='keyframe views over the unchanged image backends; texture keyframes per root, lighting keyframes',
               joint_selection=JOINT_RULE)
STAGES = image_agent.STAGES
# Video lighting may be proposed twice (the second proposal corrects the first after seeing the
# program-fitted result); texture keeps the shared allowance. The single-photo agent is unchanged.
BUDGET = dict(image_agent.BUDGET, lighting=2)
MAX_APPLIES = BUDGET['lighting'] + BUDGET['texture']
# Material copies made by source_texture operations (source_texture_blender): the photo-textured materials.
PHOTO_TEXTURE_MARKS = (' | source photo', ' | completed source plane')
TEXTURE_RGB_MIN_PIXELS = 2000
PAINT_MIN_PIXELS = 2000
PAINT_TRIM_TOKENS = frozenset(('trim', 'sill', 'sills', 'skirting', 'frame', 'frames', 'molding', 'moldings',
                              'moulding', 'mouldings', 'door', 'doors', 'baseboard', 'baseboards'))


def group_workers(config):
    """Keyframe groups applied at the same time: the GPU job places (`gpu_job_places`, default 3) of every GPU of the
    runtime, which their Blender jobs take; on a CPU-only runtime its CPU job places."""
    from aha3d.runtime import cpu_job_places, gpu_choices
    gpus = gpu_choices(config['runtime'])
    places = int(config.get('gpu_job_places', config['runtime'].get('gpu_job_places', 3)))
    return max(1, places) * len(gpus) if gpus else cpu_job_places()


def photo_textured(material):
    return any(mark in material for mark in PHOTO_TEXTURE_MARKS)


def texture_review(state):
    """The reviewed versions of the raw authored texture candidates."""
    raw = sorted(n for n in state['candidates'] if n.startswith('texture_') and n[len('texture_'):].isdigit())
    return list(dict.fromkeys(reviewed_texture(state, n) for n in raw))


def reviewed_texture(state, name):
    """The candidate reviewed for applied texture NAME."""
    combined = name + '_combined'
    return (combined if combined in state['candidates']
            else state['candidates'][name]['provenance'].get('reviewed_as', name))


def redone(state, names):
    """Candidates among NAMES that come from a partial correction: the partial ones and their combined forms.
    Only their redone roots are new; the others were reviewed before."""
    return [n for n in names if {'correction_of', 'redone_roots'} & set((state['candidates'].get(n) or {}).get('provenance', {}))]


def redone_roots(state, name):
    provenance = state['candidates'][name]['provenance']
    return provenance.get('redone_roots', provenance.get('changed_roots', []))


def was_reviewed(state, candidate, root):
    return any(r['stage'] == 'texture' and candidate in r['options'] and root in r.get('roots', ())
               for r in state['agent'].get('reports', ()))


def reviewed_texture_choices(state, base, roots, start):
    prior = state['candidates'][base]['provenance'].get('choices', {})
    return {r: base if was_reviewed(state, base, r) else prior.get(r, start) for r in roots}


def texture_choices(state, allowed, roots, start, choices=None):
    """An omitted root inherits the preceding review's material, or the stage input."""
    choices = choices or {}
    if not set(choices) <= set(roots) or not set(choices.values()) <= allowed:
        raise AgentError('Texture choices must name known roots and reviewable candidates')
    previous = state['agent'].get('texture_incumbents', {})
    for candidate in sorted(allowed - {start}):
        provenance = state['candidates'][candidate]['provenance']
        if 'partial' in provenance:
            previous = {r: n for r, n in provenance['choices'].items() if r not in provenance['redone_roots']}
            previous.update(reviewed_texture_choices(state, provenance['corrects'], provenance['redone_roots'], start))
            break
    return {r: choices[r] if r in choices and (choices[r] == start or was_reviewed(state, choices[r], r))
            else previous.get(r, start) for r in roots}


def compose_texture_roots(root, config, state, slot, choices, name, start):
    """Pass the donor change sets to the composition without changing other view receipts."""
    donors = set(choices.values())
    for candidate in sorted(donors | {start}):
        ensure(root, config, state, slot, candidate)
    view, st = view_state(root, config, state, slot)
    for donor in (donors - {start}) & st['candidates'].keys():
        provenance = state['candidates'][donor]['provenance']
        st['candidates'][donor]['material_changes'] = dict(start=provenance['start'], roots=provenance['changed_roots'])
    return v3.compose(root, view, st, choices, name, onto=start), view, st


def combine_correction(root, config, state, partial, number):
    """The complete candidate of a partial texture correction: the candidate it corrects, with the roots it redid
    taken from PARTIAL, composed onto the stage input as a per-root selection is. The correction review shows it, so
    whole-frame scores and images describe the corrected result."""
    name = 'texture_%d_combined' % number
    if name in state['candidates']:
        return name
    plan = _plan(config)
    provenance = state['candidates'][partial]['provenance']
    start, base = provenance['start'], reviewed_texture(state, provenance['correction_of'])
    redone = set(provenance['changed_roots'])
    choices = reviewed_texture_choices(state, base, visible_roots(plan), start)
    choices.update(dict.fromkeys(redone & choices.keys(), partial))
    slot = plan['lighting']['frames'][0]
    composed, view, st = compose_texture_roots(root, config, state, slot, choices, name, start)
    if composed == name:
        v3.save(view, st)
        scene = restore(config, st['candidates'][name]['item']['scene'], _work(config) / 'candidates' / (name + '.blend'))
    else:
        scene = state['candidates'][composed]['scene']
    changed = {r for r, donor in choices.items() if donor != start and r in state['candidates'][donor]['provenance']['changed_roots']}
    register(state, name, scene, name, state['candidates'][start]['lighting_id'],
             dict(start=start, changed_roots=sorted(changed), redone_roots=sorted(provenance['changed_roots']), corrects=base,
                  partial=partial, choices=choices, composed_in=slot, onto=start))
    _save(config, state)
    return name


def fitted_lighting(state):
    return sorted(n for n in state['candidates'] if n == 'lighting_fit_0' or (n.startswith('lighting_') and n.endswith('_fit')))


def lighting_incumbent(state):
    """Reference for fitted-only lighting comparisons: the refitted stage input when it exists."""
    return 'lighting_fit_0' if 'lighting_fit_0' in state['candidates'] else image_agent.stage_input(state, 'lighting')


def check_apply_budget(state, kind):
    """image_agent.check_apply_budget with the video allowance."""
    if kind not in BUDGET:
        return image_agent.check_apply_budget(state, kind)
    applied = state['agent']['applied']
    if applied[kind] >= BUDGET[kind] or sum(applied.values()) >= MAX_APPLIES:
        raise AgentError('%s proposal allowance exhausted (%d per stage, %d total)' % (kind, BUDGET[kind], MAX_APPLIES))
VIDEO_KEYS = ('frames', 'cameras', 'keyframes', 'publish_dir', 'result_path')
WORKERS = 8  # minimum concurrent keyframe view jobs
BATCH_VIEWS = 8  # keyframe views rendered per Blender process (prerender); fewer than 2 renders each alone
MIN_REGION_PX = 8
AgentError = image_agent.AgentError


# ---------- identity, state, files

def _identity(root):
    identity = base.method_identity(root)
    identity['profile'] = dict(PROFILE)
    identity['method_signature'] = signature(dict(profile=identity['profile'], code=identity['code']))
    return identity


def _save(config, state):
    write(Path(config['work_dir']) / 'state.json', state)


def _load(work):
    work = Path(work).resolve()
    config, state = read(work / 'agent_config.json'), read(work / 'state.json')
    root = Path(config['code_root'])
    if _identity(root) != state['identity']:
        raise AgentError('Frozen appearance code changed since init')
    base._assert_claim(config, work)
    return root, config, state


def _frames(config):
    return read(config['frames'])


def _plan(config):
    return read(config['keyframes'])


FIT_BASE_PERCENT = 50
FIT_MAX_SHORT_SIDE = 512


def fit_percentage(config):
    """resolution_percentage of the linear light/albedo fit renders (basis_blender).

    50% of the raster, and a short side of at most FIT_MAX_SHORT_SIDE px. The cap never raises the resolution,
    so a 640x480 source stays at 50% (240 px short side). Only these fit renders change: candidate comparison
    renders and sheets keep the authored source raster."""
    width, height = _frames(config)['size_wh']
    # Blender renders int(size * percentage / 100); the floor keeps the short side at or below the cap.
    return max(1, min(FIT_BASE_PERCENT, FIT_MAX_SHORT_SIDE * 100 // min(width, height)))


def _work(config):
    return Path(config['work_dir'])


def visible_roots(plan):
    return sorted(r for r, p in plan['texture'].items() if p['frames'])


def root_views(plan, root):
    p = plan['texture'][root]
    return p['frames'] + ([p['held_out']] if p['held_out'] is not None else [])


def texture_views(plan):
    return sorted({s for r in visible_roots(plan) for s in root_views(plan, r)})


def lighting_views(plan):
    return sorted(set(plan['lighting']['frames']) | set(plan['lighting']['held_out']))


def register(state, name, scene, texture_id, lighting_id, provenance=None):
    entry = dict(scene=str(scene), scene_file=file_record(scene), texture_id=texture_id, lighting_id=lighting_id,
                 provenance=provenance or {})
    old = state['candidates'].get(name)
    if old and {k: old[k] for k in ('scene', 'scene_file')} != {k: entry[k] for k in ('scene', 'scene_file')}:
        raise AgentError('Immutable candidate cannot be overwritten: ' + name)
    state['candidates'].setdefault(name, entry)


# ---------- views

def _blender(config, scene, args, log):
    command = [config['runtime']['blender'], '-b', str(scene), '-t', '8', '--python-exit-code', '1', '--python',
               str(Path(config['code_root']) / 'src/aha3d/video_input/views_blender.py'), '--', *map(str, args)]
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    from aha3d.owned_process import capped
    with open(log, 'w') as stream:
        # No time limit, except the per-process limit a background prefetch task sets (prefetch.py).
        code = subprocess.run(command, cwd=config['code_root'], stdout=stream, stderr=subprocess.STDOUT, timeout=capped(None),
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(Path(config['code_root']) / 'src'))).returncode
    if code:
        lines = [x for x in Path(log).read_text(errors='replace').splitlines() if 'Error' in x]
        raise ValueError('View job failed (%s): %s' % (log, lines[-2:]))


def make_view(config, master_scene, slot, out):
    out = Path(out)
    receipt = Path(str(out) + '.json')
    if out.exists() and receipt.exists():
        saved = read(receipt)
        if (Path(saved['source']).resolve() == Path(master_scene).resolve() and saved['source_file'] == file_record(master_scene)
                and saved['out_file'] == file_record(out)):
            return out
        raise ValueError('Stale keyframe view: ' + str(out))
    if out.exists():
        # views_blender writes the receipt after the saved view: a bake stopped in between is made again.
        out.unlink()
    frame = _frames(config)['frames'][slot]['timeline_frame']
    _blender(config, master_scene, ['view', '--frame', frame, '--out', out], str(out) + '.log')
    return out


def restore(config, view_scene, out):
    out = Path(out)
    if out.exists():
        receipt = read(Path(str(out) + '.json'))
        if (Path(receipt['source']).resolve() != Path(view_scene).resolve() or receipt['source_file'] != file_record(view_scene)
                or receipt['out_file'] != file_record(out)):
            raise ValueError('Restored scene exists for different view output: ' + str(out))
        return out
    _blender(config, view_scene, ['restore', '--cameras', config['cameras'], '--frames', config['frames'], '--out', out],
             str(out) + '.log')
    return out


def view_config(config, slot, work, source_scene):
    frame = _frames(config)['frames'][slot]
    value = {k: v for k, v in config.items() if k not in VIDEO_KEYS}
    value.update(source_image=frame['path'], source_scene=str(source_scene), work_dir=str(work), view_slot=slot)
    value['skip_lighting_diagnostics'] = True
    # Every view's inventory keeps its scene-wide sections once per content in the run's store (inventory_store).
    value['inventory_store'] = str(_work(config) / 'inventory_store')
    if (_work(config) / 'renderer.json').exists():
        value['renderer_hint'] = str(_work(config) / 'renderer.json')
    return value


def metric_inventory(inventory, size):
    """The inventory whose regions metric packets and sheets use: a root seen only as a sliver at
    the frame border is left out (a 1 px tall crop breaks the CLIP preprocessor)."""
    regions = crop_regions(inventory, size)
    slivers = sorted(r for r, b in regions.items() if r != '__full__' and b and min(b[2] - b[0], b[3] - b[1]) < MIN_REGION_PX)
    metric = dict(inventory, objects=copy.deepcopy(inventory['objects']))  # the other sections are not changed
    for name, obj in metric['objects'].items():
        if (obj.get('root') or name) in slivers:
            obj['projected_bounds'] = None
    metric['video_metric_regions'] = dict(min_px=MIN_REGION_PX, excluded_slivers=slivers)
    return metric


def _baseline_inventory(root, view, state, render):
    """Reuse the selected baseline in its original mode. Fresh inventory-only jobs take a CPU place."""
    selected = Path(view['work_dir']) / 'backend' / 'baseline' / 'selected.json'
    if selected.exists():
        identity = read(selected)['identity']
        render = '--render-baseline' in identity['arguments']
        cpu_inventory = not render and identity['runtime'].get('device') == 'cpu'
    else:
        cpu_inventory = not render
    config = dict(view, runtime=dict(view['runtime'], device='cpu')) if cpu_inventory else view
    return base._inventory(root, config, state, 'baseline', view['source_scene'], render=render)


def _new_view_state(root, view, identity, render=True, baseline_render=None):
    from PIL import Image
    work = Path(view['work_dir'])
    work.mkdir(parents=True, exist_ok=True)
    write(work / 'view_config.json', view)
    state = dict(schema_version=3, identity=identity, inputs=v3._bindings([view['source_scene'], view['source_image']]),
                 config={k: v for k, v in view.items() if k != 'work_dir'}, calls=[], corrections=0, prior_provenance={},
                 created_at=now())
    hint = read(view['renderer_hint'])['renderer'] if view.get('renderer_hint') else None
    if hint:
        # The image backend treats a state without a baseline as a GPU job; a CPU Cycles scene,
        # verified on this run's first view, renders its keyframe views without a GPU slot.
        state['baseline'] = dict(inventory=view['renderer_hint'])
    inventory, compact, out = _baseline_inventory(root, view, state, render and baseline_render is None)
    if hint and {k: inventory['renderer'].get(k) for k in ('engine', 'device')} != {k: hint.get(k) for k in ('engine', 'device')}:
        raise ValueError('Keyframe view renderer differs from the verified CPU renderer')
    with Image.open(view['source_image']) as image:
        size = image.size
        base.validate_baseline(inventory, size)
    write_inventory(work / 'baseline_metric_inventory.json', metric_inventory(inventory, size), view.get('inventory_store'))
    state['baseline'] = dict(scene=view['source_scene'], inventory=str(work / 'baseline_metric_inventory.json'),
                             inventory_full=str(out / 'inventory.json'), compact=str(compact),
                             **(dict(render=baseline_render or str(out / 'render.png')) if baseline_render or (out / 'render.png').is_file() else {}))
    selection.remember(state, 'original', state['baseline'], 'original', 'original')
    roots = sorted(read(compact)['roots'])
    state.update(selected_texture_id='original', object_material_choices={r: 'original' for r in roots})
    v3.save(view, state)
    return state


def view_state(root, config, state, slot, render=True):
    work = _work(config) / 'views' / ('s%02d' % slot)
    if (work / 'state.json').exists():
        view, st = read(work / 'view_config.json'), read(work / 'state.json')
    else:
        from aha3d.video_input import prefetch
        prefetch.claim(work)
        scene = make_view(config, state['candidates']['original']['scene'], slot, work / 'scenes' / 'original.blend')
        view = view_config(config, slot, work, scene)
        st = _new_view_state(root, view, state['identity'], render=render)
    if render and not st.get('baseline', {}).get('render'):
        # The selected inventory-only job has immutable arguments. Keep its receipt when adding a render.
        _, _, out = base._inventory(root, view, st, 'baseline_render', view['source_scene'], render=True)
        st['baseline']['render'] = str(out / 'render.png')
        st['candidates']['original'] = selection.remember({}, 'original', st['baseline'], 'original', 'original')
        v3.save(view, st)
    return view, st


def ensure(root, config, state, slot, name):
    """The view-form of master candidate NAME at keyframe SLOT, rendered and registered."""
    view, st = view_state(root, config, state, slot, render=(name == 'original'))
    if not st['candidates'].get(name, {}).get('item', {}).get('render'):
        candidate = state['candidates'][name]
        authored = candidate['provenance'].get('authored_view')
        if authored and slot == authored['slot'] and authored['candidate']['item'].get('render'):
            entry = authored['candidate']
            selection.verify(entry)
            st['candidates'][name] = dict(entry, texture_id=candidate['texture_id'], lighting_id=candidate['lighting_id'])
        else:
            scene = make_view(config, candidate['scene'], slot, Path(view['work_dir']) / 'scenes' / (name + '.blend'))
            # The job prerender() records for batched views (VIEW_INVENTORY).
            _, _, out = base._inventory(root, view, st, 'candidate_' + name, str(scene), render=True)
            item = dict(scene=str(scene), render=str(out / 'render.png'), inventory=str(out / 'inventory.json'))
            st['candidates'][name] = selection.remember({}, name, item, candidate['texture_id'], candidate['lighting_id'])
        v3.save(view, st)
    return view, st


def prefetch_view(root, config, state, slot, render=False):
    """Bake a keyframe view and produce its baseline without registering view state."""
    work = _work(config) / 'views' / ('s%02d' % slot)
    scene = make_view(config, state['candidates']['original']['scene'], slot, work / 'scenes' / 'original.blend')
    view = view_config(config, slot, work, scene)
    _, _, out = _baseline_inventory(root, view, state, render)
    if render and not (out / 'render.png').is_file():
        _, _, out = base._inventory(root, view, state, 'baseline_render', view['source_scene'], render=True)
    return out


def _parallel(function, items):
    """[FUNCTION(item) for item in ITEMS], up to WORKERS at a time on the job loop (aha3d.jobs.each)."""
    return jobs.run(jobs.each(function, items, WORKERS))


def _parallel_views(config, function, items):
    """Use the room's job places for view work when multiple GPUs are configured."""
    gpus = config.get('runtime', {}).get('gpus') or ()
    if len(gpus) > 1:
        return jobs.run(jobs.each(function, items, max(WORKERS, group_workers(config))))
    return _parallel(function, items)


# The inventory job ensure() runs for a candidate view (base._inventory with render): operation and base
# arguments; a view config's inventory store adds its own (base.inventory_args).
VIEW_INVENTORY = ('source_texture_blender', ['--inventory', '--render-baseline'])


def _split_prerender_slots(pending, *, candidate_count, gpu_count, max_batch=BATCH_VIEWS):
    """Split one candidate's pending slots into contiguous multi-view jobs."""
    n = len(pending)
    if n < 2 or max_batch < 2:
        return []
    if gpu_count > 1:
        per_candidate_gpus = max(1, (gpu_count + candidate_count - 1) // candidate_count)
        k = max(min(per_candidate_gpus, n // 2), (n + max_batch - 1) // max_batch)
        size, extra = divmod(n, k)
        if size >= 2 and (n + k - 1) // k <= max_batch:
            chunks = []
            start = 0
            for i in range(k):
                end = start + size + (i < extra)
                chunks.append(pending[start:end])
                start = end
            return chunks
    # Leave a trailing singleton for ensure().
    return [pending[i:i + max_batch] for i in range(0, n - 1, max_batch)]


_producer_failure = ContextVar('aha3d_producer_failure', default=None)


def _producer_step(function, *args):
    """Signal failure before jobs.each waits for sibling renders or GPU admissions."""
    try:
        return function(*args)
    except BaseException as exc:
        fail = _producer_failure.get()
        if fail is not None:
            fail(exc)
        raise


def _render_chunks(config, slots, names, chunks, render, on_slot_done):
    """Publish skipped artifacts immediately and dispatched ones only after all chunk receipts."""
    if on_slot_done:
        dispatched = {(slot, name) for name, chunk in chunks for slot in chunk}
        for slot in slots:
            for name in names:
                if (slot, name) not in dispatched:
                    on_slot_done(slot, name)

    def run(job):
        name, chunk = job
        try:
            _producer_step(render, name, chunk)
        finally:
            if on_slot_done:
                for slot in chunk:
                    on_slot_done(slot, name)

    if chunks:
        _parallel_views(config, run, chunks)


def prerender(root, config, state, slots, names, *, prepare_missing=True, on_slot_done=None):
    """Make and render, up to `batch_views` per Blender process, the keyframe views of master candidates NAMES
    that no step has started at SLOTS (batch_views_blender: the same view scenes, receipts, inventories and
    renders as one make_view and one inventory job per view). They are recorded where make_view and the
    inventory job keep their outputs, so ensure() finds them; a view a batch did not finish is left to ensure().
    Batches are submitted in chunk order first, then candidate order.
    A batch registers its views in their keyframes' view states, so the missing view states of SLOTS are made
    first, as the callers' ensure() would make them."""
    import itertools
    from aha3d.runtime import gpu_choices

    def render(name, chunk):
        _batch_views(root, config, state, name, chunk)

    names = list(dict.fromkeys(names))
    if BATCH_VIEWS < 2:
        return _render_chunks(config, slots, names, [], render, on_slot_done)
    if prepare_missing and any(name != 'original' and name in state['candidates'] for name in names):
        missing = [slot for slot in dict.fromkeys(slots)
                   if not (_work(config) / 'views' / ('s%02d' % slot) / 'state.json').exists()]
        if missing:
            _parallel_views(config, lambda slot: _producer_step(view_state, root, config, state, slot, False), missing)
    pending_by_candidate = {}
    for name in names:
        candidate = state['candidates'].get(name)
        if name == 'original' or candidate is None:
            continue
        authored = candidate['provenance'].get('authored_view')
        pending = []
        for slot in slots:
            work = _work(config) / 'views' / ('s%02d' % slot)
            if (authored and slot == authored['slot']) or not (work / 'state.json').exists():
                continue
            scene = work / 'scenes' / (name + '.blend')
            if name in read(work / 'state.json')['candidates'] or Path(str(scene) + '.log').exists() or \
                    any(p.exists() for p in (scene, Path(str(scene) + '.json'), work / 'backend' / ('candidate_' + name))):
                continue
            pending.append(slot)
        if len(pending) >= 2:
            pending_by_candidate[name] = pending
    active_candidates = len(pending_by_candidate)
    lock = config.get('gpu_lock')
    gpu_count = 1
    if active_candidates and (not lock or '{gpu}' in str(lock)):
        gpu_count = max(1, len(gpu_choices(config['runtime'])))
    chunks = [
        [(name, chunk) for chunk in _split_prerender_slots(
            pending, candidate_count=active_candidates, gpu_count=gpu_count, max_batch=BATCH_VIEWS)]
        for name, pending in pending_by_candidate.items()
    ]
    jobs = [job for row in itertools.zip_longest(*chunks) for job in row if job is not None]
    _render_chunks(config, slots, names, jobs, render, on_slot_done)


def _batch_views(root, config, state, name, slots):
    master = state['candidates'][name]['scene']
    frames = _frames(config)['frames']
    folder = _work(config) / 'batch_views' / name / ('s' + '-'.join('%02d' % s for s in slots))
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder / ('attempt_%02d' % (len(list(folder.glob('attempt_*'))) + 1))
    attempt.mkdir()
    views = []
    for slot in slots:
        work = _work(config) / 'views' / ('s%02d' % slot)
        store = read(work / 'view_config.json').get('inventory_store')  # as the view's own inventory job keeps it
        views.append(dict(slot=slot, frame=frames[slot]['timeline_frame'], scene=str(work / 'scenes' / (name + '.blend')),
                          result=str(work / 'backend' / ('candidate_' + name) / 'attempt_01' / 'result'),
                          **(dict(store=store) if store else {})))
    spec = dict(source_file=file_record(master), report=str(attempt / 'report.json'), views=views)
    write(attempt / 'spec.json', spec)
    command = [config['runtime']['blender'], '-b', str(master), '-t', '8', '--python-exit-code', '1', '--python',
               str(Path(root) / 'src/aha3d/video_input/batch_views_blender.py'), '--', str(attempt / 'spec.json')]
    try:
        base.run_gpu_blender(root, config, command, attempt / 'process.log', attempt / 'gpu_execution.json')
    except shared.StageFailure:
        pass  # the views it did not finish are made by ensure(), one process each
    done = read(attempt / 'report.json')['views'] if (attempt / 'report.json').exists() else {}
    for view in views:
        steps = done.get(str(view['slot']), {})
        out = Path(view['result'])
        if not {'scene', 'inventory', 'render'} <= set(steps) or not (out / 'render.png').is_file():
            continue
        view_cfg, st = view_state(root, config, state, view['slot'], render=False)
        scene = str(Path(view_cfg['work_dir']) / 'scenes' / (name + '.blend'))  # the source ensure() passes
        if scene != view['scene']:
            continue
        directory, identity = base.backend_identity(view_cfg, st, 'candidate_' + name, VIEW_INVENTORY[0], scene,
                                                    base.inventory_args(view_cfg, render=True))
        write(out.parent / 'batch.json', dict(batch=str(attempt), slots=slots, seconds=steps))
        write(directory / 'selected.json', dict(out=str(out), identity=identity,
                                                files=shared.backend_files(p for p in out.rglob('*') if p.is_file())))


# ---------- comparison renders of planned regions

REGION_MARGIN = 32  # px around a crop at least: the renderer's neighbourhood of its pixels
# Estimated setup and per-pixel render times used to decide when to merge regions.
REGION_SECONDS, PIXEL_SECONDS = 0.06, 11.7 / 9.12e6
SMALL_FRAME_SHORT_SIDE = 1080  # px: the short side of a view's smaller frame
SMALL_FRAME_MIN_CROP = 224  # px: a crop keeping this short side in the smaller frame (CLIP's input size) is scored there


def small_frame(size):
    """(resolution_percentage, size) of the smaller frame of a view whose photo has SIZE (Blender rounds the size down),
    or None for a photo whose short side is at most SMALL_FRAME_SHORT_SIDE.

    A compare renders a lighting view whole. At its other keyframes a candidate that no step has rendered whole gets
    only what the view's plan needs (region_plan): its big roots in this smaller whole frame, scored against the photo
    resized to it with a box filter (every option of the view gets the frame from the same kind of render, also one
    rendered whole, so the options are compared at one scale), and its other planned roots in regions of the full
    raster, composed onto that frame (render_regions). Metrics and sheets read only the planned roots there."""
    percentage = SMALL_FRAME_SHORT_SIDE * 100 // min(size)
    return (percentage, (size[0] * percentage // 100, size[1] * percentage // 100)) if percentage < 100 else None


def small_box(box, size, small_size):
    """BOX of a frame of SIZE in a frame of SMALL_SIZE: every pixel it covers there."""
    import math
    sx, sy = small_size[0] / size[0], small_size[1] / size[1]
    return [int(box[0] * sx), int(box[1] * sy), min(small_size[0], math.ceil(box[2] * sx)), min(small_size[1], math.ceil(box[3] * sy))]


def sheet_pad(box):
    """The context texture_sheets shows around a root's crop BOX."""
    return max(8, round(.08 * max(box[2] - box[0], box[3] - box[1])))


def roots_for_view(plan, slot, roots):
    """Resolve a root filter or the explicit slot-to-roots mapping used for gain scoring."""
    if isinstance(roots, dict):
        return roots.get(slot, ())
    allowed = None if roots is None else set(roots)
    return [r for r in visible_roots(plan) if (allowed is None or r in allowed) and slot in root_views(plan, r)]


def region_plan(plan, slot, regions, size, small=None, roots=None):
    """(rects, roots, big) of keyframe SLOT: the pixel regions [x0, y0, x1, y1] a compare renders there, the roots
    they hold, and the roots scored in the smaller frame SMALL (small_frame) instead. Eligible roots come from
    roots_for_view and need a box in REGIONS (the view's crop regions); with
    SMALL, one whose crop keeps a short side of SMALL_FRAME_MIN_CROP px there is big. Each other root's box is grown
    by the sheets' context (at least REGION_MARGIN); two regions are merged while one render of their bounding box
    costs less than two."""
    width, height = size
    roots = [r for r in roots_for_view(plan, slot, roots) if regions.get(r)]
    short = lambda b: min(b[2] - b[0], b[3] - b[1])
    big = [r for r in roots if small and short(small_box(regions[r], size, small[1])) >= SMALL_FRAME_MIN_CROP]
    roots = [r for r in roots if r not in big]
    rects = []
    for r in roots:
        box = regions[r]
        margin = max(REGION_MARGIN, sheet_pad(box))
        rects.append([max(0, box[0] - margin), max(0, box[1] - margin), min(width, box[2] + margin), min(height, box[3] + margin)])
    cost = lambda b: REGION_SECONDS + PIXEL_SECONDS * (b[2] - b[0]) * (b[3] - b[1])
    while True:
        best = None
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                union = [min(rects[i][0], rects[j][0]), min(rects[i][1], rects[j][1]),
                         max(rects[i][2], rects[j][2]), max(rects[i][3], rects[j][3])]
                saving = cost(rects[i]) + cost(rects[j]) - cost(union)
                if saving > 0 and (best is None or saving > best[0]):
                    best = (saving, i, j, union)
        if best is None:
            return rects, roots, big
        _, i, j, union = best
        del rects[j]
        rects[i] = union


@lru_cache(maxsize=64)
def _cached_regions(inventory, size, file_size, mtime_ns, inode, device):
    # Several candidates and comparisons use the same view. Cache only its projected boxes.
    return crop_regions(read_inventory(inventory, ('objects',)), size)


def _inventory_regions(inventory, size):
    stat = Path(inventory).stat()
    return _cached_regions(str(inventory), size, stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev)


def _view_regions(config, slot, st):
    """The crop regions and photo size of keyframe SLOT (view state ST), as its metric packets use them."""
    from PIL import Image
    with Image.open(_frames(config)['frames'][slot]['path']) as photo:
        size = photo.size
    return _inventory_regions(st['baseline']['inventory'], size), size


def _region_dir(config, slot, name):
    return _work(config) / 'views' / ('s%02d' % slot) / 'regions' / name


def _full_render(config, state, st, slot, name):
    """Whether master candidate NAME's whole view at keyframe SLOT (view state ST) is registered or ensure() can register
    it without a job: its authored view, or a view and render another step finished (prefetch, a batch)."""
    if st['candidates'].get(name, {}).get('item', {}).get('render'):
        return True
    authored = state['candidates'][name]['provenance'].get('authored_view')
    if authored and authored['slot'] == slot and authored['candidate']['item'].get('render'):
        return True
    work = _work(config) / 'views' / ('s%02d' % slot)
    return Path(str(work / 'scenes' / (name + '.blend')) + '.json').exists() and \
        (work / 'backend' / ('candidate_' + name) / 'selected.json').exists()


def _planned_need(config, slot, regions, size, full, roots=None):
    small = small_frame(size)
    rects, _, big = region_plan(_plan(config), slot, regions, size, small, roots=roots)
    return dict(regions=[] if full else rects, small=small[0] if big else None)


def _region_need(config, state, st, slot, name, roots=None):
    regions, size = _view_regions(config, slot, st)
    return _planned_need(config, slot, regions, size, _full_render(config, state, st, slot, name), roots)


def _covered_receipt(path, master_file, need):
    if not path.is_file():
        return None
    receipt = read(path)
    if receipt.get('master_file') != master_file:
        return None
    if need['small'] and (receipt.get('small') != need['small'] or not receipt.get('small_render')
                          or not Path(receipt['small_render']).is_file()):
        return None
    if need['regions']:
        if not receipt.get('render') or not Path(receipt['render']).is_file():
            return None
        for x0, y0, x1, y1 in need['regions']:
            if not any(rx0 <= x0 and ry0 <= y0 and rx1 >= x1 and ry1 >= y1
                       for rx0, ry0, rx1, ry1 in receipt.get('regions', [])):
                return None
    return receipt


def _region_receipt(config, state, st, slot, name, roots=None):
    path = _region_dir(config, slot, name) / 'regions.json'
    need = _region_need(config, state, st, slot, name, roots=roots)
    return _covered_receipt(path, state['candidates'][name]['scene_file'], need)


def prefetch_regions(root, config, state, slot, name):
    """Render the planned regions from a prefetched inventory without creating view state."""
    from PIL import Image
    path = _region_dir(config, slot, name) / 'regions.json'
    selected = read(path.parents[2] / 'backend' / 'baseline' / 'selected.json')
    inventory = read_inventory(Path(selected['out']) / 'inventory.json', ('objects',))
    with Image.open(_frames(config)['frames'][slot]['path']) as photo:
        size = photo.size
    regions = crop_regions(metric_inventory(inventory, size), size)
    need = _planned_need(config, slot, regions, size, full=False)
    if not (need['regions'] or need['small']) or _covered_receipt(path, state['candidates'][name]['scene_file'], need):
        return None
    _region_job(root, config, state, name, [(slot, need)], raise_on_failure=True)
    return str(path)


def comparison_render(config, state, st, slot, name, roots=None):
    """The registered full render, regional canvas, or smaller frame used for the sheet."""
    entry = st['candidates'].get(name)
    if entry and entry['item'].get('render'):
        return entry['item']['render']
    receipt = _region_receipt(config, state, st, slot, name, roots=roots)
    if receipt.get('render') and Path(receipt['render']).is_file():
        return receipt['render']
    return receipt['small_render']


def render_regions(root, config, state, slots, names, roots=None, *, on_slot_done=None):
    """Render what the plans of keyframe SLOTS need of master candidates NAMES (_region_need) and no current receipt
    holds: per candidate one Blender process per GPU of the runtime (on a CPU-only runtime per CPU job place;
    regions_blender), run with _parallel. A view a process did not finish is left to ensure()."""
    from aha3d.runtime import cpu_job_places, gpu_choices
    from aha3d.video_input import prefetch
    gpus = len(gpu_choices(config['runtime'])) if '{gpu}' in str(config.get('gpu_lock') or '') else 1
    gpus = gpus or cpu_job_places()
    jobs, needs = [], {}
    names = list(dict.fromkeys(names))
    for name in names:
        pending = []
        for slot in slots:
            st = read(_work(config) / 'views' / ('s%02d' % slot) / 'state.json')
            need = _region_need(config, state, st, slot, name, roots=roots)
            if need['regions'] or need['small']:
                path = _region_dir(config, slot, name) / 'regions.json'
                receipt = _covered_receipt(path, state['candidates'][name]['scene_file'], need)
                prefetch.note_region_use(path, slot, name, bool(receipt))
                if receipt is None:
                    needs[slot, name] = need
                    pending.append(slot)
        parts = min(gpus, len(pending))
        jobs += [(name, pending[k::parts]) for k in range(parts)]

    def render(name, chunk):
        _region_job(root, config, state, name, [(slot, needs[slot, name]) for slot in chunk])

    _render_chunks(config, slots, names, jobs, render, on_slot_done)


def _region_job(root, config, state, name, pending, raise_on_failure=False):
    from PIL import Image
    master = state['candidates'][name]
    frames = _frames(config)['frames']
    folder = _work(config) / 'region_views' / name / ('s' + '-'.join('%02d' % s for s, _ in pending))
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder / ('attempt_%02d' % (len(list(folder.glob('attempt_*'))) + 1))
    attempt.mkdir()
    tmp = '/tmp' if Path('/tmp').is_dir() and os.access('/tmp', os.W_OK) else None
    with tempfile.TemporaryDirectory(prefix='aha3d-regions-', dir=tmp) as directory:
        staging = Path(directory)
        views = []
        for slot, need in pending:
            with Image.open(frames[slot]['path']) as photo:
                size = photo.size
            crops = [str(staging / f's{slot:02d}_r{k}.png') for k in range(len(need['regions']))]
            small = None
            if need['small']:
                small = dict(percentage=need['small'], out=str(staging / f's{slot:02d}_small.png'))
            views.append(dict(slot=slot, frame=frames[slot]['timeline_frame'], size=list(size), regions=need['regions'],
                              out=crops, small=small))
        report = attempt / 'report.json'
        write(attempt / 'spec.json', dict(report=str(report), views=views))
        command = [config['runtime']['blender'], '-b', master['scene'], '-t', '8', '--python-exit-code', '1', '--python',
                   str(Path(root) / 'src/aha3d/video_input/regions_blender.py'), '--', str(attempt / 'spec.json')]
        failure = None
        try:
            base.run_gpu_blender(root, config, command, attempt / 'process.log', attempt / 'gpu_execution.json')
        except shared.StageFailure as error:
            failure = error
        # Blender checkpoints the report after each slot, even if a later render fails.
        done = read(report)['views'] if report.exists() else {}
        for view in views:
            slot = view['slot']
            if str(slot) in done:
                _publish_region_view(_region_dir(config, slot, name), master, view)
            elif raise_on_failure and failure is None:
                failure = ValueError('Region job did not finish view %d: %s' % (slot, attempt))
        if raise_on_failure and failure is not None:
            raise failure


@contextmanager
def _region_png(path):
    temporary = path.with_name(f'.{path.stem}.{uuid4().hex}.tmp.png')
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _publish_region_view(out, master, view):
    import shutil
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(master=master['scene'], master_file=master['scene_file'], frame=view['frame'], regions=view['regions'],
                   small=None, small_render=None, render=None)
    # Retire the old coverage before replacing its images. Timings stay with the job report.
    (out / 'regions.json').unlink(missing_ok=True)
    if view['small']:
        with _region_png(out / 'small.png') as path:
            shutil.copyfile(view['small']['out'], path)
        receipt.update(small=view['small']['percentage'], small_render=str(out / 'small.png'))
    if view['regions']:
        # Black outside the regions; with a smaller frame, that frame enlarged (only the sheets show it there).
        if view['small']:
            with Image.open(view['small']['out']) as image:
                canvas = image.convert('RGB').resize(tuple(view['size']), Image.BICUBIC)
        else:
            canvas = Image.new('RGB', tuple(view['size']))
        for (x0, y0, x1, y1), path in zip(view['regions'], view['out']):
            with Image.open(path) as image:
                if image.size != (x1 - x0, y1 - y0):
                    raise ValueError('Region render size mismatch: ' + path)
                canvas.paste(image.convert('RGB'), (x0, y0))
        with _region_png(out / 'render.png') as path:
            canvas.save(path)
        receipt['render'] = str(out / 'render.png')
    write(out / 'regions.json', receipt)


def _small_photo(config, slot, small):
    """The photo of keyframe SLOT resized to the smaller frame SMALL with a box filter (made once)."""
    from PIL import Image
    path = _work(config) / 'views' / ('s%02d' % slot) / 'regions' / ('photo_%d.png' % small[0])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(_frames(config)['frames'][slot]['path']) as photo:
            photo.convert('RGB').resize(small[1], Image.BOX).save(path)
    return str(path)


# ---------- evidence: metrics and sheets

def _packet(view, st, phase, options, incumbent, runtime, renders=None, regions=None, source=None):
    """The image-harness metric packet of one keyframe view (as v3.metric_packet builds it). RENDERS: an image per
    option in place of its registered render; REGIONS: the regions scored in place of the view's crop regions;
    SOURCE: the photo in place of the view's (the photo in the smaller frame, small_frame)."""
    if regions is None:
        from PIL import Image
        with Image.open(view['source_image']) as image:
            size = image.size
        regions = _inventory_regions(st['baseline']['inventory'], size)
    packet = dict(source=image_binding(source or view['source_image']),
                  candidates={name: image_binding((renders or {}).get(name) or st['candidates'][name]['item']['render'])
                              for name in options},
                  regions=regions, incumbent=incumbent, incumbents={}, preprocessing={'policy': 'rgb_native_crop_no_mask'})
    validate_packet(packet)
    from aha3d.workflow.metric_cache import packet_paths
    return packet_paths(view['work_dir'],packet,runtime)


METRICS_TIMEOUT = 3600  # seconds one scorer process may take
METRICS_IDLE_SECONDS = 15.0
METRICS_SPLIT = 12  # target packets per scorer once rendering finishes


def _metric_env(root, runtime):
    # Few CPU threads: the GPU does the model math, and a full-machine thread pool per scorer stalls
    # on every small tensor operation while other rooms' jobs share the CPU (scores are unchanged).
    env = {'PYTHONPATH': str(Path(root) / 'src'),
           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}
    from aha3d.workflow.appearance_metrics import cache_environment
    env.update(cache_environment(runtime))
    return env


def _stream_metrics(root, config, phase, allow_missing_views, produce, prepare):
    """Producers publish complete slots. Only the coordinator launches scorers and reserves first packets."""
    from aha3d.runtime import cuda_admission_modes, gpu_choices, gpu_env, metrics_slot, producer_scope
    from aha3d.workflow.appearance_metrics import MetricsWorker

    runtime = config['appearance_metrics']
    folder = _work(config) / 'metrics'
    lock = config.get('gpu_lock')
    gpus = gpu_choices(config['runtime'])
    parent_cancel = owned_process.cancel_event.get()
    stop = threading.Event()
    changed = threading.Condition()
    prepared, ready = {}, deque()
    producers_active = True
    failure = None
    remaining = running = launched = 0

    def fail(exc):
        nonlocal failure
        with changed:
            if failure is None:
                failure = exc
                stop.set()
                changed.notify_all()

    def publish(slot):
        nonlocal remaining
        if stop.is_set():
            return
        try:
            item = prepare(slot)
            if item is None:
                return
            packets = [p for p in item[2] if not Path(p['out']).exists()]
            with changed:
                prepared[slot] = item
                ready.extend(packets)
                remaining += len(packets)
                changed.notify_all()
        except BaseException as exc:
            fail(exc)

    def render():
        nonlocal producers_active
        owned_process.cancel_event.set(stop)
        _producer_failure.set(fail)
        try:
            # Join preparation (including fallback ensure calls) before dropping render demand.
            with producer_scope(), ThreadPoolExecutor(max_workers=max(WORKERS, group_workers(config))) as preparers:
                _producer_step(produce, lambda slot: preparers.submit(copy_context().run, publish, slot))
        except BaseException as exc:
            fail(exc)
        finally:
            with changed:
                producers_active = False
                changed.notify_all()

    def score(index, packet):
        nonlocal remaining, running
        retire = threading.Event()

        def on_yield():
            with changed:
                retire.set()
                changed.notify_all()

        started = False
        try:
            with metrics_slot(lock, gpus, cancel=stop, yieldable=True, on_yield=on_yield) as gpu:
                if stop.is_set() or retire.is_set():
                    return
                with MetricsWorker(runtime['python'], folder / f'{phase}_{index}.log', cwd=root,
                                   env=_metric_env(root, runtime) | gpu_env(gpu),
                                   skip_failed_packets=allow_missing_views) as worker:
                    if stop.is_set() or retire.is_set():
                        return
                    started = True
                    while True:
                        worker.evaluate(packet['path'], packet['runtime'], packet['out'],
                                        timeout=METRICS_TIMEOUT, cancel=stop)
                        with changed:
                            remaining -= 1
                            changed.wait_for(lambda: ready or not producers_active or retire.is_set() or stop.is_set(),
                                             timeout=METRICS_IDLE_SECONDS)
                            if retire.is_set() or stop.is_set() or not ready:
                                return
                            packet = ready.popleft()
        except BaseException as exc:
            fail(exc)
        finally:
            if not started:
                # Back off outside the lease and queue lock if the broker retires us on grant.
                stop.wait(.1)
            with changed:
                if not started and not stop.is_set():
                    ready.appendleft(packet)
                running -= 1
                changed.notify_all()

    capacity = None
    with ThreadPoolExecutor(max_workers=1 + max(1, len(gpus))) as pool:
        try:
            pool.submit(copy_context().run, render)
            while True:
                with changed:
                    if stop.is_set() or not (producers_active or ready or running):
                        break
                    if parent_cancel is not None and parent_cancel.is_set():
                        raise CancelledError()
                    if ready and capacity is not None:
                        target = (int(capacity >= 2) if producers_active else
                                  min(capacity, math.ceil(remaining / METRICS_SPLIT)))
                        while ready and running < target:
                            running += 1
                            pool.submit(copy_context().run, score, launched, ready.popleft())
                            launched += 1
                    if not ready or capacity is not None:
                        changed.wait(timeout=.1 if parent_cancel is not None else None)
                        continue
                # Query modes only on first demand, without holding up completion callbacks.
                capacity = max(1, len(cuda_admission_modes(gpus))) if '{gpu}' in str(lock) else 1
        except BaseException as exc:
            fail(exc)
    if failure is not None:
        raise failure
    return prepared


def view_metrics(root, config, state, slots, options, incumbent, roots=None, *, gains=False, allow_missing_views=False):
    """Stream complete keyframe packets to persistent scorers, then aggregate in request order."""
    state['agent']['compares'] = state['agent'].get('compares', 0) + 1
    phase = 'agent_compare_%02d' % state['agent']['compares']
    _save(config, state)
    options = list(dict.fromkeys([incumbent, *options]))
    runtime = config['appearance_metrics']
    plan = _plan(config)
    regional = set(slots).difference(lighting_views(plan))

    def prepare(slot):
        """The packets of keyframe SLOT: one, or at a region view one of its planned roots and one of its big roots in
        the smaller frame. Without every option's smaller frame there, the view is rendered and scored whole."""
        if slot not in regional:
            for name in options:
                ensure(root, config, state, slot, name)
            view, st = view_state(root, config, state, slot)
            if roots is None:
                return slot, view, [_packet(view, st, phase, options, incumbent, runtime)]
            regions, _ = _view_regions(config, slot, st)
            boxes = {r: regions[r] for r in roots_for_view(plan, slot, roots) if regions.get(r)}
            if not gains:
                boxes['__full__'] = regions['__full__']
            return slot, view, [_packet(view, st, phase, options, incumbent, runtime, regions=boxes)] if boxes else []
        view, st = view_state(root, config, state, slot, render=False)
        regions, size = _view_regions(config, slot, st)
        small = small_frame(size)
        _, roots_here, big = region_plan(plan, slot, regions, size, small, roots=roots)
        if not roots_here and not big:
            return slot, view, []
        receipts = {name: _region_receipt(config, state, st, slot, name, roots=roots) for name in options}
        if big and not all(receipts.values()):
            roots_here, big, receipts = roots_here + big, [], {}
        packets = []
        if roots_here:
            renders = {}
            for name in options:
                if receipts.get(name) and receipts[name]['render'] and not _full_render(config, state, st, slot, name):
                    renders[name] = receipts[name]['render']
                else:
                    _, st = ensure(root, config, state, slot, name)
            packets.append(_packet(view, st, phase, options, incumbent, runtime, renders, {r: regions[r] for r in roots_here}))
        if big:
            packets.append(_packet(view, st, phase, options, incumbent, runtime, {n: receipts[n]['small_render'] for n in options},
                                   {r: small_box(regions[r], size, small[1]) for r in big}, _small_photo(config, slot, small)))
        return slot, view, packets

    view_errors = []
    allow_missing_views |= gains
    pending = {slot: set(options) for slot in slots}
    guard = threading.Lock()

    def local_view(function, slot):
        try:
            return function(slot)
        except (ValueError, shared.StageFailure) as exc:
            if not allow_missing_views or not _local_fit_view_failure(exc):
                raise
            with guard:
                view_errors.append(dict(slot=slot, error=str(exc)))
            return None

    def produce(submit):
        def settled(slot, name):
            with guard:
                pending[slot].remove(name)
                complete = not pending[slot]
            if complete:
                submit(slot)

        def inventory(slot):
            return local_view(lambda s: view_state(root, config, state, s, render=False), slot)

        def render(is_regional):
            batch = [s for s in pending if (s in regional) == is_regional]
            if not batch:
                return
            if is_regional or allow_missing_views:
                states = _parallel_views(config, lambda s: _producer_step(inventory, s), batch)
                batch = [s for s, item in zip(batch, states) if item]
            if is_regional:
                render_regions(root, config, state, batch, options, roots=roots, on_slot_done=settled)
            else:
                prerender(root, config, state, batch, options, prepare_missing=not allow_missing_views,
                          on_slot_done=settled)

        _parallel(lambda regional: _producer_step(render, regional), [False, True])

    prepared = _stream_metrics(root, config, phase, allow_missing_views, produce, lambda s: local_view(prepare, s))
    values = {}
    for slot in slots:
        if slot not in prepared:
            continue
        _, _, packets = prepared[slot]
        values[slot] = {name: {} for name in options}
        for p in packets:
            if allow_missing_views and not Path(p['out']).is_file():
                with guard:
                    view_errors.append(dict(slot=slot, packet=str(p['path']), error='Metric packet did not score'))
                continue
            value = read(p['out'])
            if value['packet'] != p['packet']:
                raise ValueError('Cached score input mismatch')
            for name, rows in value['values'].items():
                values[slot].setdefault(name, {}).update(rows)
    if view_errors:
        write(_work(config) / 'metrics' / (phase + '_view_errors.json'), sorted(view_errors, key=lambda row: row['slot']))
    return phase, values


def _pair(row):
    if not row or not row.get('available'):
        return None
    return [row.get('clip_cosine'), row.get('lpips')]


def _mean(pairs):
    pairs = [p for p in pairs if p and None not in p]
    return [round(sum(p[0] for p in pairs) / len(pairs), 4), round(sum(p[1] for p in pairs) / len(pairs), 4)] if pairs else None


def texture_summary(plan, values, options, roots=None):
    out = {}
    for root in visible_roots(plan) if roots is None else roots:
        p = plan['texture'][root]
        out[root] = {name: dict(keyframes=_mean([_pair(values[s][name].get(root)) for s in p['frames'] if s in values]),
                                held_out=_pair(values[p['held_out']][name].get(root)) if p['held_out'] in values else None)
                     for name in options}
    return out


def full_summary(plan, values, options):
    fitting, held = plan['lighting']['frames'], plan['lighting']['held_out']
    return {name: dict(lighting_keyframes=_mean([_pair(values[s][name].get('__full__')) for s in fitting if s in values]),
                       held_out=_mean([_pair(values[s][name].get('__full__')) for s in held if s in values])) for name in options}


def _tile(image, box, height, label):
    from PIL import Image, ImageDraw
    box = tuple(round(v) for v in box)
    crop = image if box == (0, 0, image.width, image.height) else image.crop(box)
    scale = min(height / crop.height, 2 * height / crop.width)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    crop = crop.resize(size, Image.Resampling.LANCZOS, reducing_gap=2)
    tile = Image.new('RGB', (max(crop.width, 90), height + 16), (30, 32, 36))
    tile.paste(crop, (0, 16))
    ImageDraw.Draw(tile).text((2, 2), label[:24], fill='white')
    return tile


def _rows_to_sheet(rows, out, width=1800):
    from PIL import Image, ImageDraw
    rendered = []
    for label, tiles in rows:
        w = sum(t.width + 4 for t in tiles)
        h = max(t.height for t in tiles) + 18
        row = Image.new('RGB', (max(w, 200), h), (18, 18, 20))
        ImageDraw.Draw(row).text((2, 2), label[:120], fill=(255, 220, 120))
        x = 0
        for t in tiles:
            row.paste(t, (x, 18))
            x += t.width + 4
        rendered.append(row)
    total_height = sum(r.height + 6 for r in rendered)
    row_width = max(r.width for r in rendered)
    columns = [rendered]
    count = min(len(rendered), (width + 8) // (row_width + 8))
    if count > 1 and (total_height > 2048 or (len(rendered) >= 4 and total_height > row_width * 1.4)):
        # Reflow whole rows within the width limit at their existing resolution.
        per_column = (len(rendered) + count - 1) // count
        columns = [rendered[i:i + per_column] for i in range(0, len(rendered), per_column)]
    sheet_width = sum(max(r.width for r in column) for column in columns) + 8 * (len(columns) - 1)
    sheet_height = max(sum(r.height + 6 for r in column) for column in columns)
    sheet = Image.new('RGB', (sheet_width, sheet_height), (18, 18, 20))
    x = 0
    for column in columns:
        y = 0
        for r in column:
            sheet.paste(r, (x, y))
            y += r.height + 6
        x += max(r.width for r in column) + 8
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=86)
    return str(out)


def texture_sheets(root, config, state, options, out, roots=None, per_sheet=None, height=130, shown_roots=None, available_slots=None):
    """Per root: for each texture keyframe (and the held-out one) the photo crop and each option's render crop.

    Each keyframe's view state, crop regions, photograph and renders are read once for all roots.
    Defaults to eight roots per comparison sheet and twelve per photo-only sheet.
    """
    from PIL import Image
    if per_sheet is None:
        per_sheet = 8 if options else 12
    plan = _plan(config)
    roots = visible_roots(plan) if roots is None else roots
    frames = _frames(config)['frames']
    inventory = read(_work(config) / 'compact_inventory.json') if not options else None
    by_slot = {}
    for r in roots:
        for slot in root_views(plan, r):
            if available_slots is None or slot in available_slots:
                by_slot.setdefault(slot, []).append(r)

    def crop_slot(slot):
        st = view_state(root, config, state, slot, render=False)[1] if options else None
        with Image.open(frames[slot]['path']) as photo:
            size = photo.size
            width, height_px = size
            regions = _inventory_regions(st['baseline']['inventory'], size) if options else {}
            boxes = {}
            for r in by_slot[slot]:
                box = regions.get(r) if options else inventory['roots'][r]['projected_boxes'].get(str(slot))
                if box:
                    pad = sheet_pad(box)
                    boxes[r] = [max(0, box[0] - pad), max(0, box[1] - pad),
                                min(width, box[2] + pad), min(height_px, box[3] + pad)]
            if not boxes:
                return {}
            tiles = {}
            for r, box in boxes.items():
                held = ' held-out' if slot == plan['texture'][r]['held_out'] else ''
                tiles[r, slot] = [_tile(photo, box, height, 'photo s%d%s' % (slot, held))]
        for name in options:
            path = comparison_render(config, state, st, slot, name, roots=roots)
            with Image.open(path) as rgb:
                for r, box in boxes.items():
                    area = box if rgb.size == size else small_box(box, size, rgb.size)
                    tiles[r, slot].append(_tile(rgb, area, height, '%s s%d' % (name, slot)))
        return tiles

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(by_slot)))) as pool:
        tiles = {key: value for group in pool.map(crop_slot, by_slot) for key, value in group.items()}
    rows = []
    for r in roots:
        row = [tile for slot in root_views(plan, r) for tile in tiles.get((r, slot), [])]
        if row:
            if shown_roots is not None:
                shown_roots.append(r)
            rows.append(('%s: keyframes %s held-out %s' % (r, plan['texture'][r]['frames'], plan['texture'][r]['held_out']), row))
    sheets = []
    for i in range(0, len(rows), per_sheet):
        sheets.append(_rows_to_sheet(rows[i:i + per_sheet], Path(out) / ('texture_%02d.jpg' % (i // per_sheet + 1))))
    return sheets


def lighting_sheet(root, config, state, options, out, height=240, *, available_slots=None):
    from PIL import Image
    plan = _plan(config)
    rows = []
    for slot in lighting_views(plan):
        if available_slots is not None and slot not in available_slots:
            continue
        view, st = view_state(root, config, state, slot)
        held = ' (held-out)' if slot in plan['lighting']['held_out'] else ''
        with Image.open(view['source_image']) as photo:
            photo.draft('RGB', (2 * height, height))
            tiles = [_tile(photo, [0, 0, photo.width, photo.height], height, 'photo s%d' % slot)]
        for name in options:
            with Image.open(st['candidates'][name]['item']['render']) as render:
                render.draft('RGB', (2 * height, height))
                tiles.append(_tile(render, [0, 0, render.width, render.height], height, name))
        rows.append(('keyframe %d%s' % (slot, held), tiles))
    return _rows_to_sheet(rows, Path(out) / 'lighting.jpg') if rows else None


def report_stage(state, options):
    """'texture' (per-root keyframe sheets) when every option is a texture candidate or the texture
    stage input, else 'lighting' (whole lighting keyframes)."""
    start = state['agent']['winners'].get('lighting')
    return 'texture' if all(n == start or n.startswith('texture') for n in options) else 'lighting'


def review_roots(plan, state, options, incumbent):
    visible = set(visible_roots(plan))
    names = set(options) | {incumbent}
    if len(names) == 1:
        return []
    provenance = [state['candidates'][n].get('provenance', {}) for n in names]
    starts = {p['start'] for p in provenance if 'changed_roots' in p}
    if len(starts) != 1:
        return sorted(visible)
    start = starts.pop()
    roots = set()
    for n in names - {start}:
        p = state['candidates'][n].get('provenance', {})
        if p.get('start') != start or 'changed_roots' not in p:
            return sorted(visible)
        roots.update(p['changed_roots'])
    partial = redone(state, names - {start})
    if partial:
        # After a partial correction only its redone roots are new; the rest were reviewed before.
        roots = set().union(*(redone_roots(state, n) for n in partial))
    return sorted(visible & roots)


def report(root, config, state, options, incumbent, label, stage=None, requested_roots=None):
    """Metrics and sheets for a texture-stage or whole-frame comparison; images recorded for selection."""
    options = list(dict.fromkeys([incumbent, *options]))
    plan = _plan(config)
    texture = (stage or report_stage(state, options)) == 'texture'
    roots = review_roots(plan, state, options, incumbent) if texture else []
    if requested_roots:
        unknown = set(requested_roots) - set(visible_roots(plan))
        if unknown:
            raise AgentError('Unknown texture roots: ' + str(sorted(unknown)))
        roots = sorted(set(roots) | set(requested_roots))
    slots = sorted(set(lighting_views(plan)).union(*(root_views(plan, r) for r in roots)))
    # The same immutable candidates, incumbent, stage, roots and views give the same scores and sheets (e.g. the
    # controller's compare right after an apply reported exactly those): record the earlier report again.
    key = signature(dict(options=options, incumbent=incumbent, texture=texture, roots=roots, slots=slots,
                         candidates={n: [state['candidates'][n].get(k) for k in ('scene', 'scene_file', 'texture_id', 'lighting_id')]
                                     for n in options}))
    earlier = state['agent'].get('report_memo', {}).get(key)
    if earlier and Path(earlier['result']).is_file():
        result = read(earlier['result'])
        if all(Path(p).is_file() for p in result['sheets'] + [earlier['metrics']]):
            state['agent'].setdefault('reports', []).append(dict(phase=earlier['phase'], label=label, options=options,
                sheets=result['sheets'], roots=result.get('reviewed_roots', []),
                stage='texture' if texture else 'lighting', reused=earlier['label']))
            state['agent']['last_metrics'] = dict(phase=earlier['phase'], path=earlier['metrics'])
            _save(config, state)
            return result
    phase, values = view_metrics(root, config, state, slots, options, incumbent, roots if texture else None,
                                 allow_missing_views=True)
    out = _work(config) / 'agent' / ('%s_%s' % (phase, label))
    reviewed_roots, sheets = [], []
    summary = dict(whole_frame=full_summary(plan, values, options))
    if texture:
        sheets = texture_sheets(root, config, state, options, out, roots,
                                shown_roots=reviewed_roots, available_slots=values)
        summary['per_root'] = texture_summary(plan, values, options, roots)
    if not sheets:
        sheet = lighting_sheet(root, config, state, options, out, available_slots=values)
        if sheet:
            sheets = [sheet]
    write(out / 'metrics.json', dict(phase=phase, options=options, incumbent=incumbent, slots=slots, values=values, summary=summary))
    for name in options:
        state['agent'].setdefault('sheets', {}).setdefault(name, [])
        state['agent']['sheets'][name] = list(dict.fromkeys(state['agent']['sheets'][name] + sheets))
    state['agent'].setdefault('reports', []).append(dict(phase=phase, label=label, options=options, sheets=sheets, roots=reviewed_roots,
                                                         stage='texture' if texture else 'lighting'))
    state['agent']['last_metrics'] = dict(phase=phase, path=str(out / 'metrics.json'))
    result = dict(incumbent=incumbent, options=options, sheets=sheets, reviewed_roots=reviewed_roots, metrics_clip_lpips=summary,
                  note='[clip_cosine higher better, lpips lower better]; per_root means over its texture keyframes, held_out '
                       'separately; whole_frame means over lighting keyframes. Open each sheet once.')
    write(out / 'report.json', result)
    state['agent'].setdefault('report_memo', {})[key] = dict(label=label, phase=phase, metrics=str(out / 'metrics.json'),
                                                             result=str(out / 'report.json'))
    _save(config, state)
    return read(out / 'report.json')


def _evidence(state, images):
    """Optional delivery telemetry; selection never requires image-tool receipts."""
    from aha3d.engine.decision import attached_evidence
    images = list(dict.fromkeys(map(str, images)))
    return attached_evidence(state['agent'].get('thread'), images, state['agent'].get('started_at'))


# ---------- applies and fits

def texture_preflight(config, scene, materials, number):
    """{index: error} of the texture operations of proposal MATERIALS that fail, on stage input SCENE, the
    geometry checks their apply runs first (texture_preflight_blender: target lookup, planar_complete's plane
    from its keyframe); seconds in one CPU Blender process. If the preflight itself cannot run, every
    operation is left in (each group's own checks still apply) and the reason is returned second. The same
    process records what each passing operation changes (preflight_targets.json, read by texture_group_roots)."""
    if not materials:
        return {}, None
    try:
        return _texture_preflight(config, scene, materials, number), None
    except Exception as exc:  # advisory: never the reason an apply fails
        return {}, '%s: %s' % (type(exc).__name__, str(exc)[:500])


def _texture_preflight(config, scene, materials, number):
    frames = _frames(config)['frames']
    folder = _work(config) / 'apply' / ('texture_%d' % number)
    spec = dict(out=str(folder / 'preflight.json'), operations=[
        dict(index=i, frame=frames[op['frame']]['timeline_frame'] if 'frame' in op else None,
             op={k: v for k, v in op.items() if k != 'frame'}) for i, op in enumerate(materials)])
    spec['targets_out'] = str(folder / 'preflight_targets.json')  # what each operation changes (group_lanes)
    write(folder / 'preflight_spec.json', spec)
    command = [config['runtime']['blender'], '-b', str(scene), '-t', '8', '--python-exit-code', '1', '--python',
               str(Path(config['code_root']) / 'src/aha3d/video_input/texture_preflight_blender.py'), '--',
               str(folder / 'preflight_spec.json')]
    with open(folder / 'preflight.log', 'w') as stream:
        code = subprocess.run(command, cwd=config['code_root'], stdout=stream, stderr=subprocess.STDOUT, timeout=1800,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(Path(config['code_root']) / 'src'))).returncode
    if code or not (folder / 'preflight.json').is_file():
        raise ValueError('preflight exited %d; see %s' % (code, folder / 'preflight.log'))
    return read(folder / 'preflight.json')


def _group_job(root, config, folder, scene, mode, spec):
    """Bake a view on CPU or render a packed group in a GPU job place. SPEC(attempt) gives the job's spec."""
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder / ('attempt_%02d' % (len(list(folder.glob('attempt_*'))) + 1))
    attempt.mkdir()
    spec = dict(spec(attempt), report=str(attempt / 'report.json'))
    write(attempt / 'spec.json', spec)
    command = [config['runtime']['blender'], '-b', str(scene), '-t', '8', '--python-exit-code', '1', '--python',
               str(Path(root) / 'src/aha3d/video_input/texture_apply_blender.py'), '--', mode, str(attempt / 'spec.json')]
    if mode == 'view':
        shared.execute_process(command, attempt / 'process.log', cwd=root, timeout=3600,
                               env=dict(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(Path(root) / 'src')))
    else:
        base.run_gpu_blender(root, config, command, attempt / 'process.log', attempt / 'gpu_execution.json')
    return attempt, spec


def _group_view(root, config, state, master_scene, slot, work, view):
    """The group's keyframe view of MASTER_SCENE and its baseline inventory in one Blender process
    (texture_apply_blender view), recorded where make_view and the baseline inventory job keep them, so both find
    them. When the job does not finish, make_view and the inventory job make what is missing."""
    scene, result = work / 'input_view.blend', Path(view['work_dir']) / 'backend' / 'baseline' / 'attempt_01' / 'result'
    if scene.exists() or result.parent.exists():
        return
    frame, store = _frames(config)['frames'][slot]['timeline_frame'], view.get('inventory_store')
    try:
        _group_job(root, config, work / 'view_job', master_scene, 'view', lambda attempt: dict(
            frame=frame, view=str(scene), result=str(result), **(dict(store=store) if store else {})))
    except shared.StageFailure:
        return
    if not (result / 'inventory.json').is_file():
        return
    # The arguments of the view's own baseline inventory job (base._inventory), so that job finds this output.
    args = ['--inventory'] + (['--store', str(store)] if store else [])
    directory, identity = base.backend_identity(view, dict(identity=state['identity']), 'baseline', VIEW_INVENTORY[0], str(scene), args)
    write(directory / 'selected.json', dict(out=str(result), identity=identity,
                                            files=shared.backend_files(p for p in result.rglob('*') if p.is_file())))


def _group_folder(config, kind, number, folder):
    """The apply's group folder and the name prefix of its registered masters: apply/<kind>_N and <kind>_N, or for
    another FOLDER (a sequential apply after a parallel one could not be composed) that folder and <kind>_N_<name>."""
    default = _work(config) / 'apply' / ('%s_%d' % (kind, number))
    if folder is None or Path(folder) == default:
        return default, '%s_%d' % (kind, number)
    return Path(folder), '%s_%d_%s' % (kind, number, Path(folder).name)


def apply_group(root, config, state, kind, number, index, slot, scene, proposal, final=True, folder=None, reference=None):
    """Apply PROPOSAL's operations of keyframe SLOT to master SCENE in its keyframe view; returns the restored
    master and the view's candidate, whose report holds successful and skipped operations.
    FINAL: the apply's last group, whose scene is packed and rendered
    unless only fitted lighting is reviewed. Intermediate texture groups keep images as files and skip rendering.
    FOLDER: the apply's group folder (_group_folder). REFERENCE: the candidate whose render of SLOT a gated group's
    de-lighting gate (gate_renders) judges: the apply's stage input, the same for every group."""
    folder, prefix = _group_folder(config, kind, number, folder)
    work = folder / ('g%d_s%02d' % (index, slot))
    master_out = _work(config) / 'candidates' / ('%s_g%d.blend' % (prefix, index))
    gated = gate_renders(proposal.get('materials', []))
    baseline_render = None
    if gated:
        _, prior = ensure(root, config, state, slot, reference)
        baseline_render = prior['candidates'][reference]['item']['render']
    _group_view(root, config, state, scene, slot, work, view_config(config, slot, work / 'control', work / 'input_view.blend'))
    view_scene = make_view(config, scene, slot, work / 'input_view.blend')
    view = view_config(config, slot, work / 'control', view_scene)
    if not final:
        master_out = work / 'master.blend'
    args = []
    if kind == 'lighting':
        args.append('--no-render')
    elif not final:
        args.extend(['--image-store', str(folder / 'images'), '--no-render'])
    view['isolate_material_operations'] = kind == 'texture'
    view['apply_backend_args'] = [*args, '--restore-out', str(master_out),
                                  '--cameras', str(config['cameras']), '--frames', str(config['frames'])]
    st = _new_view_state(root, view, state['identity'], render=gated, baseline_render=baseline_render)
    try:
        item = v3.apply(root, view, st, kind, proposal, str(view_scene), number)
    except (ValueError, shared.StageFailure) as exc:
        if 'still running' in str(exc):
            raise
        raise ValueError('keyframe %d: %s' % (slot, v3.failure_text(exc, view, kind, number))) from exc
    v3.save(view, st)
    master = restore(config, item['scene'], master_out)
    return master, st['candidates']['%s_%d' % (kind, number)]


def pack_group(root, config, state, kind, number, index, slot, authored, folder=None):
    """The registered scene and view candidate when the apply's last group failed: group INDEX's intermediate
    scene with every image packed and rendered (texture_apply_blender pack: the saved-scene checks of an apply,
    then the restore to the master camera and its check). Returns the master and the view candidate."""
    folder, prefix = _group_folder(config, kind, number, folder)
    work = folder / ('g%d_s%02d' % (index, slot))
    master_out = _work(config) / 'candidates' / ('%s_g%d.blend' % (prefix, index))
    view_scene = authored['item']['scene']
    selection.verify(authored)
    for retry in range(2):
        try:
            attempt, spec = _group_job(root, config, work / 'packed', view_scene, 'pack', lambda attempt: dict(
                out=str(attempt / 'result'), restore_out=str(master_out), cameras=str(config['cameras']), frames=str(config['frames'])))
            break
        except shared.StageFailure as exc:
            if retry or 'still running' in str(exc):
                raise ValueError('Packing the scene of keyframe %d failed; see %s' % (slot, work / 'packed')) from exc
    out = Path(spec['out'])
    item = dict(authored['item'], scene=str(out / 'scene.blend'), render=str(out / 'render.png'))
    candidate = selection.remember({}, authored['id'], item, authored['texture_id'], authored['lighting_id'])
    return restore(config, item['scene'], master_out), candidate


# ---------- keyframe groups applied at the same time

# Object types whose surfaces the object mix transfers (appearance_mix_blender.transfer_surface).
MIXABLE_TYPES = frozenset({'MESH', 'CURVE', 'SURFACE', 'FONT'})
GROUP_BASE_SECONDS = 30  # the scheduling estimate of a group: this plus one second per source texture operation
GROUP_MERGE_SECONDS = 75  # the estimated extra time of merge_groups over a sequential apply's last group


class GroupMergeError(Exception):
    """The roots of a parallel apply's lanes could not be composed into the registered scene."""


def texture_group_roots(config, number, groups, preflight_error=None):
    """The roots each group changes and the last group that can change visibility."""
    path = _work(config) / 'apply' / ('texture_%d' % number) / 'preflight_targets.json'
    if preflight_error or not path.is_file():
        return None, None, 'no preflight target report' + (' (%s)' % preflight_error[:200] if preflight_error else '')
    report = read(path)
    if report.get('collection_instances'):
        return None, None, 'the scene instances collections, whose materials the object mix cannot transfer'
    roots = []
    barrier = None
    for index, _, members, _ in groups:
        found = set()
        for i in members:
            record = report['operations'].get(str(i))
            if record is None:
                return None, None, 'operation %d has no target report' % i
            if record.get('visibility'):
                barrier = index
            if set(record['types']) - MIXABLE_TYPES:
                return None, None, 'operation %d targets %s objects, which the object mix cannot transfer' % (
                    i, sorted(set(record['types']) - MIXABLE_TYPES))
            found.update(record['roots'])
        roots.append(sorted(found))
    return roots, barrier, None


def gate_renders(operations):
    """True when a keyframe group's de-lighting gate judges its photo regions on a render (planar_complete,
    box_repeat; the stage input's render). The gate of any other group finds no render and decides the same in every
    scene."""
    return any((op.get('source_texture') or {}).get('mapping') in ('planar_complete', 'box_repeat') for op in operations)


def group_lanes(roots, costs, workers):
    """Lanes that apply keyframe groups 0..n-1 (proposal order; ROOTS[g] the roots group g changes, COSTS[g] its
    estimated seconds) with up to WORKERS at a time, and results equal to applying them in sequence.

    A group changes only its roots and reads the rest of the scene only through what camera rays pass through
    (the caller supplies groups after the last visibility change); its de-lighting gate judges the stage input's
    render (the stage input's). So a group needs a start scene holding every earlier change
    to its roots: the output of its predecessor, the latest earlier group that changes one of them (none: the
    stage input). A group whose roots were last changed by two different groups has no single such scene; then
    all groups connected to it through shared roots are chained, each after the previous one.
    A lane is a chain of groups that starts from the stage input or from the output of one group of another
    lane (its origin), and each group's predecessor is in the lane or before its origin. The lanes come from a
    list schedule over the estimated costs (deterministic: each worker continues its lane with the first ready
    group whose predecessor it holds, else starts a lane from the first ready group's predecessor), so each root
    ends in the lane of its last group (`head`).
    Returns dict(lanes=[dict(origin=None|g, groups=[g, ...])], pred={g: p}, head={root: g}, seconds=estimated
    duration of the schedule)."""
    n = len(roots)
    head, pred, joined = {}, {}, set()
    parent = list(range(n))

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    owner = {}
    for g in range(n):
        heads = {head[r] for r in roots[g] if r in head}
        pred[g] = max(heads) if heads else None
        if len(heads) > 1:
            joined.add(g)
        for r in roots[g]:
            head[r] = g
            if r in owner:
                parent[find(g)] = find(owner[r])
            else:
                owner[r] = g
    chained, last = {find(g) for g in joined}, {}
    for g in range(n):
        component = find(g)
        if component in chained:
            pred[g] = last.get(component)
        last[component] = g
    lanes, lane_of, done = [], {}, {}
    free, current, left = [0.0] * workers, [None] * workers, list(range(n))
    while left:
        w = min(range(workers), key=lambda k: (free[k], k))
        t = free[w]
        ready = [g for g in left if pred[g] is None or done.get(pred[g], float('inf')) <= t]
        own = current[w]
        fit = [g for g in ready if pred[g] is None or (own is not None and pred[g] in lanes[own]['ancestry'])]
        if fit:
            g = fit[0]
            if own is None:
                lanes.append(dict(origin=None, groups=[], ancestry=set(), at={}))
                own = current[w] = len(lanes) - 1
        elif ready:
            g = ready[0]
            origin = lanes[lane_of[pred[g]]]
            lanes.append(dict(origin=pred[g], groups=[], ancestry=set(origin['at'][pred[g]]), at={}))
            own = current[w] = len(lanes) - 1
        else:
            free[w] = min(d for d in done.values() if d > t)
            continue
        lane = lanes[own]
        lane['groups'].append(g); lane['ancestry'].add(g); lane['at'][g] = set(lane['ancestry'])
        lane_of[g] = own
        done[g] = free[w] = t + costs[g]
        left.remove(g)
    return dict(lanes=[dict(origin=lane['origin'], groups=lane['groups']) for lane in lanes], pred=pred, head=head,
                seconds=max(done.values(), default=0.))


def texture_group_lanes(config, number, groups, preflight_error=None):
    """The lanes of a texture apply's keyframe GROUPS ([(index, slot, members, operations)]), with what group_lanes
    needs recorded beside the preflight report (apply/texture_N/lanes.json), or None and why they run in sequence:
    also when the estimated schedule plus the merge (GROUP_MERGE_SECONDS) is not shorter than the sequence."""
    roots, barrier, reason = texture_group_roots(config, number, groups, preflight_error)
    if roots is None:
        return None, reason
    costs = [GROUP_BASE_SECONDS + sum(1 for op in ops if isinstance(op.get('source_texture'), dict)) for _, _, _, ops in groups]
    workers = group_workers(config)
    # Earlier groups must see the original visibility in proposal order. Downstream lanes all start
    # from the result of the last visibility change, including any earlier edits to their roots.
    first = 0 if barrier is None else barrier + 1
    lanes = group_lanes(roots[first:], costs[first:], workers)
    estimate = dict(sequential=sum(costs), parallel=lanes['seconds'] + GROUP_MERGE_SECONDS)
    if barrier is not None:
        def index(group):
            return barrier if group is None else first + group

        lanes['lanes'] = [dict(origin=None, groups=list(range(first))), *[
            dict(origin=index(lane['origin']), groups=[index(g) for g in lane['groups']]) for lane in lanes['lanes']]]
        lanes['pred'] = {**{g: g - 1 if g else None for g in range(first)},
                         **{index(g): index(p) for g, p in lanes['pred'].items()}}
        lanes['head'] = {**{root: g for g in range(first) for root in roots[g]},
                         **{root: index(g) for root, g in lanes['head'].items()}}
        lanes['seconds'] += sum(costs[:first])
        lanes['visibility_barrier'] = barrier
        estimate['parallel'] += sum(costs[:first])
    write(_work(config) / 'apply' / ('texture_%d' % number) / 'lanes.json', dict(
        workers=workers, slots=[g[1] for g in groups], roots=roots, costs=costs, estimate=estimate, **lanes))
    if len(lanes['lanes']) - (barrier is not None) < 2:
        if barrier is not None:
            return None, 'fewer than two independent lanes after the visibility change'
        return None, 'every group is in one lane (shared roots)'
    if estimate['parallel'] >= estimate['sequential']:
        return None, 'no estimated saving: %(parallel).0f s with the merge, %(sequential).0f s in sequence' % estimate
    return lanes, None


def _applied_group(scene, authored, slot, members):
    """Read the backend's changed roots and translate skipped indices to proposal indices."""
    item = authored['item']
    report = read(item['report'])
    changed = {root for material in report['materials'] for root in material['changed_roots']}
    indices = item.get('operation_indices', range(len(members)))
    skipped = [dict(entry, index=members[indices[entry['index']]]) for entry in report['skipped_operations']]
    skipped.extend(dict(entry, index=members[entry['index']]) for entry in item.get('proposal_skips', []))
    return dict(slot=slot, operations=len(report['materials']), scene=str(scene), changed_roots=sorted(changed),
                skipped_operations=skipped)


def _sequential_groups(root, config, state, kind, number, scene, groups, proposal, reference, folder=None):
    """Apply keyframe GROUPS ([(index, slot, members, operations)]) one after another from master SCENE (a failed
    group changes nothing; the next one starts from the previous one's scene); only the last group packs and
    renders the registered scene, or pack_group when it failed. Returns the registered master, its view candidate
    and keyframe, the applied groups and the failed ones."""
    applied, failed_groups, extra = [], [], ({} if folder is None else dict(folder=folder))
    for index, slot, members, ops in groups:
        try:
            result, authored_now = apply_group(root, config, state, kind, number, index, slot, scene, dict(proposal, materials=ops),
                                               final=index == len(groups) - 1, reference=reference, **extra)
        except (ValueError, shared.StageFailure) as exc:
            if 'still running' in str(exc):
                raise
            # A failed group changes nothing; the next group starts from the previous one's scene.
            failed_groups.append(dict(slot=slot, operations=members, objects=sorted({o for op in ops for o in op['objects']}),
                                      error=str(exc)[:1000]))
            continue
        scene, authored, authored_slot, authored_index = result, authored_now, slot, index
        applied.append(_applied_group(scene, authored, slot, members))
    if not applied:
        raise ValueError('Every keyframe group failed: ' + '; '.join('keyframe %d: %s' % (g['slot'], g['error']) for g in failed_groups))
    if authored_index != len(groups) - 1:
        # The group that would have packed the registered scene failed: pack the latest applied one.
        scene, authored = pack_group(root, config, state, kind, number, authored_index, authored_slot, authored, **extra)
        applied[-1]['scene'] = str(scene)
    return scene, authored, authored_slot, applied, failed_groups


def _run_lanes(root, config, state, kind, number, scene, groups, lanes, proposal, workers, reference):
    """Apply keyframe GROUPS along LANES (group_lanes) from master SCENE, up to WORKERS groups at a time, every group
    an intermediate scene. A lane waits for its origin; a failed group changes nothing, so the lane's next group
    (and a lane starting from it) starts from its input. With REFERENCE (the stage input) a
    gated group waits only for that candidate's render of its own keyframe, made once per keyframe and started
    while the lane's previous group runs. Returns {index: dict(input, output, result, authored) or
    dict(input, output, error)}; an error that is not a group failure stops every lane and is raised."""
    return jobs.run(_lanes(root, config, state, kind, number, scene, groups, lanes, proposal, workers, reference))


async def _lanes(root, config, state, kind, number, scene, groups, lanes, proposal, workers, reference):
    by_index = {g[0]: g for g in groups}
    finished = {index: asyncio.get_running_loop().create_future() for index in by_index}
    record, places, renders, stopped = {}, asyncio.Semaphore(workers), {}, []

    def reference_render(index):
        """The task rendering REFERENCE at group INDEX's keyframe (ensure), started on first use; None ungated."""
        _, slot, _, ops = by_index[index]
        if reference and gate_renders(ops) and slot not in renders:
            renders[slot] = asyncio.ensure_future(jobs.blocking(ensure, root, config, state, slot, reference))
        return renders.get(slot) if reference and gate_renders(ops) else None

    async def lane(spec):
        current = scene if spec['origin'] is None else await finished[spec['origin']]
        for position, index in enumerate(spec['groups']):
            _, slot, members, ops = by_index[index]
            own = reference_render(index)
            if position + 1 < len(spec['groups']):
                reference_render(spec['groups'][position + 1])
            if own is not None:
                # A failed render is the group's: apply_group's own ensure() raises it again as a group failure.
                await asyncio.wait([own])
            entry = dict(input=str(current))
            async with places:
                # A failed lane frees its place before the task group cancels the waiting lanes.
                if stopped:
                    return
                try:
                    result, authored = await jobs.blocking(apply_group, root, config, state, kind, number, index, slot,
                                                           current, dict(proposal, materials=ops), False, None, reference)
                except (ValueError, shared.StageFailure) as exc:
                    if 'still running' in str(exc):
                        stopped.append(index)
                        raise
                    entry['error'] = str(exc)[:1000]
                except BaseException:
                    stopped.append(index)
                    raise
                else:
                    entry.update(result=str(result), authored=authored)
                    current = result
            entry['output'] = str(current)
            record[index] = entry
            finished[index].set_result(current)
    try:
        await jobs.all_of(*map(lane, lanes))
    finally:
        # Renders started ahead for groups that never ran end before the apply goes on.
        for task in renders.values():
            task.cancel()
        await asyncio.gather(*renders.values(), return_exceptions=True)
    return record


def _parallel_groups(root, config, state, kind, number, start, groups, plan, proposal):
    """Apply keyframe GROUPS ([(index, slot, members, operations)]) along PLAN's lanes (texture_group_lanes) from stage
    input START, then compose every root from the lane of its last group onto START (merge_groups; pack_group
    when one lane scene holds every change). Failures are those of the sequential apply: a failed group is
    reported and changes nothing, and only when every group failed does the apply fail. Returns what
    _sequential_groups returns and the parallel record; GroupMergeError when the composition failed."""
    workers = group_workers(config)
    start_scene = state['candidates'][start]['scene']
    record = _run_lanes(root, config, state, kind, number, start_scene, groups, plan['lanes'], proposal, workers, start)
    slots = {g[0]: g[1] for g in groups}
    lane_of = {g: k for k, lane in enumerate(plan['lanes']) for g in lane['groups']}
    failed_groups = [dict(slot=slot, operations=members, objects=sorted({o for op in ops for o in op['objects']}),
                          error=record[index]['error']) for index, slot, members, ops in groups if 'error' in record[index]]
    applied = [index for index, *_ in groups if 'result' in record[index]]
    if not applied:
        raise ValueError('Every keyframe group failed: ' + '; '.join('keyframe %d: %s' % (g['slot'], g['error']) for g in failed_groups))
    finals = {k: record[lane['groups'][-1]]['output'] for k, lane in enumerate(plan['lanes'])}
    applied_groups = [dict(_applied_group(record[i]['result'], record[i]['authored'], slots[i], groups[i][2]),
                           lane=lane_of[i]) for i in applied]
    # Take each root from the last scene of the lane that last changed it successfully.
    barrier = plan.get('visibility_barrier', -1)
    onto_scene = record[barrier]['output'] if barrier >= 0 else start_scene
    chosen = {r: finals[lane_of[i]] for i, g in zip(applied, applied_groups) if i > barrier for r in g['changed_roots']}
    names = {}
    for k in sorted({g['lane'] for g in applied_groups}):
        names.setdefault(finals[k], 'lane_%02d' % k)
    parallel = dict(workers=workers, lanes=[dict(origin=None if lane['origin'] is None else slots[lane['origin']],
                                                 slots=[slots[g] for g in lane['groups']], scene=finals[k])
                                            for k, lane in enumerate(plan['lanes'])])
    if barrier >= 0:
        parallel['visibility_barrier'] = slots[barrier]
    try:
        if applied[-1] <= barrier or len(set(chosen.values())) == 1:
            # One lane scene holds every change: pack it as when the last group of a sequential apply fails.
            index = applied[-1] if applied[-1] <= barrier else next(
                i for i in applied if record[i]['result'] == next(iter(chosen.values())))
            slot = slots[index]
            scene, authored = pack_group(root, config, state, kind, number, index, slot, record[index]['authored'])
            parallel['packed'] = dict(slot=slot, scene=str(scene))
        else:
            # The keyframe the sequential apply registers: that of its last applied group.
            slot = slots[applied[-1]]
            scene, authored = merge_groups(root, config, state, kind, number, slot, start,
                                           {r: names[s] for r, s in chosen.items()}, {names[s]: s for s in set(chosen.values())},
                                           **(dict(onto_scene=onto_scene) if onto_scene != start_scene else {}))
            parallel['merged'] = dict(slot=slot, scene=str(scene), recipe=authored['item']['recipe'])
    except (ValueError, shared.StageFailure) as exc:
        if 'still running' in str(exc):
            raise
        raise GroupMergeError('%s: %s' % (type(exc).__name__, str(exc)[:900])) from exc
    return scene, authored, slot, applied_groups, failed_groups, parallel


def merge_groups(root, config, state, kind, number, slot, start, choices, scenes, *, onto_scene=None):
    """The registered scene of a parallel apply: stage input START with each root of CHOICES ({root: lane name})
    taken from its lane's master in SCENES ({lane name: master scene}), composed by the object mix in keyframe
    SLOT's view as a per-root selection is (v3.compose, appearance_mix_blender: per root the saved materials and
    their images, material slots, UV layers and material indices; every image packed; saved, reopened, checked
    and rendered), then restored to the master camera. An appended image equal to one of the stage input's is
    that image (reuse_source_images), as a sequential apply's material copy shares it. Returns the master and
    the composed view candidate, which is the candidate's authored view at SLOT."""
    work = _work(config) / 'apply' / ('%s_%d' % (kind, number)) / ('merge_s%02d' % slot)
    if onto_scene is None:
        _, prior = ensure(root, config, state, slot, start)
        source = prior['candidates'][start]['item']['scene']
    else:
        source = str(make_view(config, onto_scene, slot, work / 'visibility_base.blend'))
    names = sorted(scenes)
    views = _parallel_views(config, lambda name: make_view(config, scenes[name], slot, work / (name + '.blend')), names)
    view = view_config(config, slot, work / 'control', source)
    write(work / 'control' / 'view_config.json', view)
    path = work / 'control' / 'state.json'
    st = read(path) if path.is_file() else dict(identity=state['identity'], candidates=dict(original=dict(item=dict(scene=source))))
    for name, scene in zip(names, views):
        st['candidates'].setdefault(name, dict(item=dict(scene=str(scene))))
    name = '%s_%d' % (kind, number)
    for attempt in range(2):
        try:
            if name not in st['candidates']:
                v3.compose(root, view, st, choices, name, onto='original', options=dict(reuse_source_images=True))
            break
        except shared.StageFailure:
            if attempt:
                raise  # a second process failure (a first one can be GPU contention) ends the merge
    candidate = st['candidates'][name]
    master = restore(config, candidate['item']['scene'], _work(config) / 'candidates' / ('%s_%d_merged.blend' % (kind, number)))
    return master, candidate


def prepare_texture_proposal(proposal, frames, check_target=None):
    """Keep valid frame-bound operations and receipt the rejected entries."""
    from aha3d.appearance.appearance import validate_color_lock, validate_parameters, validate_procedural_operation

    proposal = copy.deepcopy(proposal)
    materials = proposal.get('materials', [])
    if not isinstance(materials, list):
        raise AgentError('materials must be an array')
    kept, skipped = [], list(proposal.get('invalid_material_operations', []))
    for index, op in enumerate(materials):
        try:
            if not isinstance(op, dict):
                raise ValueError('Material operation must be an object')
            json.dumps(op, allow_nan=False)
            names = op.get('objects')
            if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
                raise ValueError('Material operations require explicit objects')
            if any(not isinstance(op.get(k), str) or not op[k].strip() for k in ('source_material', 'reason')):
                raise ValueError('Material operations require a named slot and source discrepancy')
            validate_color_lock(op)
            if 'procedural' in op:
                validate_procedural_operation(op)
            validate_parameters(op.get('parameters', {}))
            if 'source_texture' not in op:
                op.pop('frame', None)
            else:
                source = op['source_texture']
                if not isinstance(source, dict):
                    raise ValueError('source_texture must be an object')
                if 'frame' in source:
                    nested = source.pop('frame')
                    if type(nested) is not int or ('frame' in op and op['frame'] != nested):
                        raise ValueError('Conflicting or invalid source_texture frame')
                    op.setdefault('frame', nested)
                slot = op.get('frame')
                if type(slot) is not int or not 0 <= slot < len(frames):
                    raise ValueError('source_texture needs an available integer frame slot')
                if source.get('image') not in (None, frames[slot]['path']):
                    raise ValueError('source_texture image differs from its frame identity')
                if any(k in source for k in ('bounds', 'fill_bounds')):
                    raise ValueError('source_texture takes crop_px (box_repeat), mask_px and fill_crop_px (camera) as '
                                     '[x0,y0,x1,y1] top-left source pixels, not bounds')
            if check_target:
                check_target(op)
        except (ValueError, TypeError) as exc:
            fields = op if isinstance(op, dict) else {}
            names = fields.get('objects')
            material, frame = fields.get('source_material'), fields.get('frame')
            skipped.append(dict(index=index, objects=[name for name in names if isinstance(name, str)] if isinstance(names, list) else [],
                                source_material=material if isinstance(material, str) else None,
                                frame=frame if type(frame) is int else None, error=str(exc)))
            continue
        kept.append(op)
    proposal['materials'] = kept
    if skipped:
        proposal['invalid_material_operations'] = skipped
    return proposal


def apply(work, kind, proposal_path):
    root, config, state = _load(work)
    check_apply_budget(state, kind)
    start = image_agent.stage_input(state, kind)
    plan = _plan(config)
    proposal = read(proposal_path)
    # A partial texture correction lists only the roots it redoes (material_coverage only for those).
    correction_of = proposal.get('correction_of') if kind == 'texture' else None
    if correction_of and correction_of not in state['candidates']:
        raise AgentError('Correction of an unknown texture candidate: ' + str(correction_of))
    if kind == 'texture':
        frames = _frames(config)['frames']
        proposal = prepare_texture_proposal(proposal, frames)
        for op in proposal['materials']:
            if 'source_texture' in op:
                op['source_texture']['image'] = frames[op['frame']]['path']
    proposal = image_agent.validate_proposal(proposal, kind, [] if correction_of else visible_roots(plan),
                                             allow_texture_skips=True)
    problems = {k: proposal[k] for k in ('invalid_material_operations', 'invalid_material_coverage', 'missing_material_coverage',
                                        'texture_check_findings') if k in proposal}
    number = state['agent']['applied'][kind] + 1
    state['agent']['applied'][kind] = number
    if correction_of:
        base_texture = reviewed_texture(state, correction_of)
        state['agent']['texture_incumbents'] = reviewed_texture_choices(state, base_texture, visible_roots(plan), start)
    write(_work(config) / 'agent' / ('%s_%d_proposal.json' % (kind, number)), proposal)
    _save(config, state)
    scene, groups, failed_groups, skipped, preflight_error = state['candidates'][start]['scene'], [], [], {}, None
    parallel = None
    try:
        if kind == 'texture':
            if not proposal['materials']:
                raise ValueError('No valid material operations to apply')
            # Operations failing their geometry checks on the stage input are left out before any group runs.
            skipped, preflight_error = texture_preflight(config, scene, proposal['materials'], number)
            kept = [(i, op) for i, op in enumerate(proposal['materials']) if str(i) not in skipped]
            if not kept:
                raise ValueError('Every material operation failed its geometry preflight: ' + '; '.join(
                    '%s: %s' % (i, e) for i, e in sorted(skipped.items(), key=lambda x: int(x[0]))))
            # Operations without photo pixels join the first keyframe group, except auto-oriented
            # procedural wood floors, which join their root's best keyframe so Blender can measure
            # the photographed floor direction on that calibrated view.
            op_slots = {}
            plan_objects = plan.get('objects', {})
            for i, op in kept:
                if 'frame' in op:
                    op_slots[i] = op['frame']
                else:
                    proc = op.get('procedural')
                    if (isinstance(proc, dict) and proc.get('kind') in ('wood_plank', 'wood_herringbone')
                            and 'axis_deg' not in proc and proc.get('axis', 'auto') == 'auto'):
                        for obj_root in op.get('objects', ()):
                            kfs = (plan_objects.get(obj_root) or {}).get('keyframes') or []
                            if kfs:
                                op_slots[i] = kfs[0]
                                break
            order = list(dict.fromkeys(op_slots[i] for i, _ in kept if i in op_slots)) or [plan['lighting']['frames'][0]]
            keyframe_groups = []
            for index, slot in enumerate(order):
                members = [i for i, _ in kept if op_slots.get(i, order[0]) == slot]
                keyframe_groups.append((index, slot, members, [{k: v for k, v in proposal['materials'][i].items() if k != 'frame'}
                                                               for i in members]))
            lanes, reason = None, None
            if len(keyframe_groups) > 1:
                lanes, reason = texture_group_lanes(config, number, keyframe_groups, preflight_error)
            if lanes:
                try:
                    scene, authored, slot, groups, failed_groups, parallel = _parallel_groups(
                        root, config, state, kind, number, start, keyframe_groups, lanes, proposal)
                except GroupMergeError as exc:
                    # The lanes' roots could not be composed: apply every group again in sequence, in a folder of its own.
                    parallel = dict(lanes=len(lanes['lanes']), fallback=str(exc)[:1000])
                    scene, authored, slot, groups, failed_groups = _sequential_groups(
                        root, config, state, kind, number, scene, keyframe_groups, proposal, start,
                        folder=_work(config) / 'apply' / ('%s_%d' % (kind, number)) / 'sequential')
            else:
                parallel = dict(sequential=reason) if reason else None
                # Every gated group judges the stage input's render of its keyframe: render missing ones in batches
                # (lanes instead render each group's own while the previous group runs).
                prerender(root, config, state, [slot for _, slot, _, ops in keyframe_groups if gate_renders(ops)], [start])
                scene, authored, slot, groups, failed_groups = _sequential_groups(root, config, state, kind, number, scene,
                                                                                  keyframe_groups, proposal, start)
        else:
            slot = plan['lighting']['frames'][0]
            scene, authored = apply_group(root, config, state, kind, number, 0, slot, scene, proposal)
            groups.append(dict(slot=slot, scene=str(scene)))
    except (ValueError, shared.StageFailure) as exc:
        if 'still running' in str(exc):
            raise
        state['agent']['failures']['%s_%d' % (kind, number)] = str(exc)[:2000]
        _save(config, state)
        return dict(status='failed', kind=kind, number=number, error=str(exc)[:2000], remaining=BUDGET[kind] - number, **problems)
    skipped_operations = [dict(index=int(i), objects=proposal['materials'][int(i)]['objects'],
                               source_material=proposal['materials'][int(i)]['source_material'], error=e)
                          for i, e in skipped.items()]
    skipped_operations.extend(entry for group in groups for entry in group.get('skipped_operations', []))
    if skipped_operations:
        problems['skipped_operations'] = sorted(skipped_operations, key=lambda entry: entry['index'])
    if failed_groups:
        problems['failed_groups'] = failed_groups
    if preflight_error:
        problems['preflight_error'] = preflight_error
    name = '%s_%d' % (kind, number)
    # Texture keeps its input's lights (the lighting winner when lighting runs first); lighting keeps its input's textures.
    texture_id, lighting_id = ((name, state['candidates'][start]['lighting_id']) if kind == 'texture'
                               else (state['candidates'][start]['texture_id'], name))
    # Earlier group renders are intermediate scenes, even when a slot is repeated.
    provenance = dict(groups=groups, start=start, authored_view=dict(slot=slot, candidate=authored))
    if kind == 'texture' and parallel:
        provenance['parallel_groups'] = parallel
    if kind == 'texture':
        provenance['changed_roots'] = sorted({r for group in groups for r in group['changed_roots']})
        if correction_of:
            provenance['correction_of'] = correction_of
    provenance.update(problems)
    register(state, name, scene, texture_id, lighting_id, provenance)
    _save(config, state)
    created = [name]
    if kind == 'texture':
        # Fit authored materials before comparing their color, pattern and finish.
        fitted = fit_albedo(root, config, state, name, name + '_fit', stage='texture')
        fit_path = (Path(state['candidates'][fitted]['provenance']['albedo_fit']) if fitted else
                    _work(config) / 'fits' / (name + '_fit') / 'fit.json')
        albedo = read(fit_path) if fit_path.is_file() else {}
        notable = [dict(root=row['root'], material=row['source_material'], pixels=row['pixels'],
                        requested_gain=row['requested_gain'], applied_gain=row['applied_gain'], reason=row['gain_reason'])
                   for row in albedo.get('gains', []) if row.get('gain_reason') and row.get('requested_gain') is not None
                   and (not fit.PROCEDURAL_GAIN_BOUNDS[0] <= row['requested_gain'] <= fit.PROCEDURAL_GAIN_BOUNDS[1]
                        or (row['applied_gain'] == 1. and abs(math.log(row['requested_gain'])) >= fit.GAIN_TOLERANCE))]
        if notable:
            problems['procedural_gain_notes'] = sorted(notable, key=lambda row: -row['pixels'])
        chosen = fitted or name
        if fitted:
            created.append(fitted)
            state['candidates'][name]['provenance']['reviewed_as'] = fitted
            _save(config, state)
        shown = combine_correction(root, config, state, chosen, number) if correction_of else chosen
        if shown not in created:
            created.append(shown)
        return dict(status='applied', **problems, created=created,
                    review_policy='%s uses the authored textures with any fitted material responses' % shown,
                    **report(root, config, state, [shown], start, name))
    # Lighting: only program-fitted intensities are rendered for review and selectable.
    fitted = fit_lighting(root, config, state, name, name + '_fit')
    if fitted:
        created.append(fitted)
    incumbent = lighting_incumbent(state)
    shown = [fitted] if fitted else [incumbent]
    return dict(status='applied', **problems, created=created, review_policy='fitted-only: %s is not rendered or selectable' % name,
                **({} if fitted else dict(fit_failed=state.get('fit_failures', {}).get(name + '_fit', 'unknown'))),
                **report(root, config, state, shown, incumbent, name))


def _views_from(root, config, state, slots, start):
    candidate = state['candidates'][start]
    authored = candidate['provenance'].get('authored_view')
    def one(slot):
        view, st = view_state(root, config, state, slot, render=False)
        scene = st['candidates'].get(start, {}).get('item', {}).get('scene')
        if not scene:
            if authored and slot == authored['slot']:
                selection.verify(authored['candidate'])
                scene = authored['candidate']['item']['scene']
            else:
                scene = make_view(config, candidate['scene'], slot, Path(view['work_dir']) / 'scenes' / (start + '.blend'))
        return slot, view, st, str(scene)
    return _parallel_views(config, one, list(slots))


def fit_lighting(root, config, state, start, name, *, fit_color=False):
    """One intensity (and optional color-temperature/tint) per light group fitted over lighting keyframes."""
    import numpy as np
    from aha3d.appearance.appearance import validate_recipe
    from aha3d.video_input import appearance_fit as vfit
    if name in state['candidates']:
        return name
    if name in state.get('fit_failures', {}):
        return None
    plan = _plan(config)
    slots = list(plan['lighting']['frames'])
    if fit_color:
        held = set(plan['lighting'].get('held_out', ()))
        slots = [s for s in slots if s not in held] or slots
    work = _work(config) / 'fits' / name
    percent = fit_percentage(config)  # a bad config value must fail loudly, not become a recorded fit failure
    try:
        work.mkdir(parents=True, exist_ok=True)
        spec = work / 'basis_spec.json'
        settings = dict(mode='lights', resolution_percentage=percent)
        if config.get('mode') == 'fast_analytical':
            settings['fit_emissions'] = False
        write(spec, settings)
        def basis(entry):
            slot, view, st, scene = entry
            out = base._backend(root, view, st, name + '_basis', 'appearance_basis_blender', scene, ['--spec', spec])
            manifest = read(out / 'manifest.json')
            fixed = np.load(out / manifest['fixed'])
            bases = [np.load(out / e['file']) if e['file'] else np.zeros_like(fixed) for e in manifest['elements']]
            srgb, linear, clipped = fit.load_source(view['source_image'], fixed.shape[:2])
            return dict(slot=slot, manifest=manifest, out=str(out),
                        data=dict(bases=bases, fixed=fixed, source_srgb=srgb, source_linear=linear, valid=~clipped))
        entries = _views_from(root, config, state, slots, start)
        views = _parallel_views(config, basis, entries)
        keys = {json.dumps([e['key'] for e in v['manifest']['elements']]) for v in views}
        if len(keys) != 1:
            raise ValueError('Light groups differ between keyframes')
        # A post-texture/post-joint lighting refit must not unlock an ambient world that was inactive in the lighting fit.
        prior_fit = light_fit(state, start) if name.startswith('joint_light_') else None
        if prior_fit and Path(prior_fit).is_file():
            prior = read(prior_fit)
            inactive_worlds = {e['key'] for e, act in zip(prior.get('elements', ()), prior.get('active', ()))
                               if e.get('kind') == 'world' and not act}
            if inactive_worlds:
                for idx, elem in enumerate(views[0]['manifest']['elements']):
                    if elem.get('kind') == 'world' and elem.get('key') in inactive_worlds:
                        for v in views:
                            v['data']['fixed'] = v['data']['fixed'] + v['data']['bases'][idx]
                            v['data']['bases'][idx] = np.zeros_like(v['data']['bases'][idx])
        elements = views[0]['manifest']['elements']
        color_editable = [all('color' in member for member in e['members']) for e in elements]
        weights, fitted = vfit.stacked_light_fit([v['data'] for v in views], fit_color=fit_color,
                                                color_editable=color_editable)
        color_mults = fitted.get('color_mults')
        fitted.update(start=start, slots=slots, basis=[v['out'] for v in views], resolution_percentage=percent,
                      fit_color=fit_color,
                      elements=[dict(key=e['key'], kind=e['kind'], emitting=e['active'], weight=float(w),
                                     **({'color_mult': m} if color_mults is not None else {}))
                                for e, w, m in zip(elements, weights,
                                                   color_mults if color_mults is not None else [None] * len(weights))])
        write(work / 'fit.json', fitted)
        threshold = 1. if fit_color else .995
        if fitted['after']['srgb_rmse'] >= threshold * fitted['before']['srgb_rmse']:
            raise ValueError('Light fit does not reduce display error over the lighting keyframes')
        _, view, st, source = entries[0]
        recipe = validate_recipe(dict(schema_version=1, enabled=True, source_scene=source, source_image=view['source_image'],
            observations=str(work / 'fit.json'), preserve_lighting=False, materials=[], diagnostics=[],
            light_groups=fit.lighting_recipe_groups(views[0]['manifest'], weights, color_mults=color_mults),
            budget=dict(authorization='Deterministic multi-keyframe light-intensity fit; no model call', prior_attempts=0,
                        pass_index=1, additional_passes=1,
                        history='Program-fitted group intensities%s of saved lights in %s over keyframes %s' % (
                            ' and colors' if fit_color else '', start, slots))))
        v3.validate_diagnostic_names(recipe['light_groups'])
        path = Path(view['work_dir']) / 'recipes' / (name + '.json')
        if path.exists() and read(path) != recipe:
            raise ValueError('Fitted lighting recipe changed')
        write(path, recipe)
        out = base._backend(root, view, st, name, 'appearance_blender', source, ['--spec', path])
        result = read(out / 'appearance.json')
        material, geometry = result.get('lighting_material_invariance') or {}, result.get('geometry_camera_invariance') or {}
        if not material.get('verified') or material.get('before_sha256') != material.get('reopened_sha256'):
            raise ValueError('Fitted lighting changed surface materials')
        if not geometry.get('verified') or len({geometry.get(k) for k in ('before_sha256', 'after_sha256', 'reopened_sha256')}) != 1:
            raise ValueError('Fitted lighting changed geometry or camera')
        item = dict(scene=str(out / 'scene.blend'), render=str(out / 'render.png'), report=str(out / 'appearance.json'), recipe=str(path))
        texture_id = state['candidates'][start]['texture_id']
        selection.remember(st, name, item, texture_id, name)
        v3.save(view, st)
        scene = restore(config, item['scene'], _work(config) / 'candidates' / (name + '.blend'))
        register(state, name, scene, texture_id, name, dict(fit=str(work / 'fit.json'), start=start))
    except (ValueError, shared.StageFailure) as exc:
        if 'still running' in str(exc):
            raise
        state.setdefault('fit_failures', {})[name] = str(exc)[:2000]
        _save(config, state)
        return None
    _save(config, state)
    return name


def light_fit(state, start):
    """The stacked light fit behind START's lights; its per-keyframe exposure carries over to texture changes."""
    owner = state['candidates'].get(state['candidates'][start]['lighting_id']) or {}
    return (owner.get('provenance') or {}).get('fit')


def _paint_role(target):
    if target.get('procedural_kind') != 'paint_plaster' or target['family'] != 'dielectric':
        return 'other'
    roles = set()
    for surface in target.get('surfaces') or [{}]:
        names = (surface.get('object', ''), surface.get('slot', ''), target['material'], target['root'])
        words = [token for name in names for token in tokens(name)]
        if PAINT_TRIM_TOKENS.intersection(words):
            return 'trim'
        roles.add(next((token for token in words if token in ('ceiling', 'wall')), 'other'))
    # A joint response changes the material across the root, so skip mixed surface roles.
    return roles.pop() if len(roles) == 1 else 'other'


def _wall_fit_slot(plan, slots, targets, counts):
    """Choose a planned fit view with the most coverage of under-observed major painted walls."""
    pixels = Counter()
    for root, label in {(t['root'], t['label']) for t in targets if _paint_role(t) == 'wall'}:
        pixels[root] += counts.get(label, 0)
    rows = plan.get('texture', {})
    reserved = set(slots) | set(plan['lighting'].get('held_out', ()))
    available = {slot for row in rows.values() for slot in row['frames']} - reserved
    coverage = Counter()
    for root, count in pixels.items():
        row = rows.get(root, {})
        if count < 500 and row.get('large'):
            for view in row.get('rows', ()):
                if view['slot'] in available:
                    coverage[view['slot']] += view['area_fraction']
    return max(coverage, key=lambda slot: (coverage[slot], -slot), default=None)


def _albedo_coverage(views):
    import numpy as np
    counts = Counter()
    masks = []
    for view in views:
        passes = view['passes']
        diffuse = passes['diffuse_color'] * (passes['diffuse_direct'] + passes['diffuse_indirect'])
        mask = fit.reliable_albedo_pixels(view['labels'], view['valid'], view['exposure'] * diffuse)
        counts.update({label: int(n) for label, n in enumerate(np.bincount(view['labels'][mask])) if label and n})
        masks.append(mask)
    return counts, masks


def _shared_paint_key(target):
    role = _paint_role(target)
    if role in ('wall', 'ceiling'):
        return role, tuple(target['paint_color'])
    return None


def _paint_families(targets, counts, *, paint_only):
    """Share a gain across identical paint within walls or within ceilings."""
    families = {}
    for target in targets:
        key = _shared_paint_key(target)
        if key is None:
            key = target['label']
        families.setdefault(key, []).append(target)
    fits, members, labels = [], [], {}
    for family in families.values():
        evidence = {target['label'] for target in family}
        if paint_only and sum(counts[label] for label in evidence) < PAINT_MIN_PIXELS:
            continue
        label = len(fits) + 1
        first = family[0]
        material = first['material'] if first.get('procedural_kind') == 'paint_plaster' else fit.family_key(first['material'])
        fits.append(dict(label=label, root=first['root'], material=material))
        for target in family:
            original = target['label']
            labels[original] = label
            members.append(dict(target, label=label, pixels=counts[original]))
    return fits, members, labels


def _fitted_albedo_responses(gains, targets, *, stage):
    adjusted, handled = dict(gains), set()
    for target in targets:
        label, kind = target['label'], target.get('procedural_kind')
        if kind and label not in handled:
            adjusted[label] = fit.bounded_procedural_gain(gains[label], kind)
            handled.add(label)
    responses = fit.joint_responses(adjusted, targets, filter_extreme=stage == 'joint')
    by_target = {(target['root'], target['material']): target['label'] for target in targets}
    for response in responses:
        if stage == 'paint' or (stage == 'texture' and 'color_gain' in response):
            # Damp the complete correction toward identity while preserving its hue direction.
            response['brightness_gain'] = round(response['brightness_gain'] ** .5, 4)
            if 'color_gain' in response:
                response['color_gain'] = [round(gain ** .5, 4) for gain in response['color_gain']]
            response['reason'] += ' (damped %s response)' % ('paint' if stage == 'paint' else 'texture RGB')
        record = gains[by_target[response['root'], response['source_material']]]
        if 'requested_gain' in record:
            record['applied_gain'] = response['brightness_gain']
            if 'color_gain' in response:
                record['applied_color_gain'] = response['color_gain']
    for record in gains.values():
        if record.get('requested_gain') is not None and record['applied_gain'] == 1. and 'applied_color_gain' not in record:
            record.setdefault('gain_reason', 'no gain beyond the fit tolerance and error threshold')
    return responses


def _local_fit_view_failure(exc):
    """Distinguish a failed view render from a changed input or saved-scene proof failure."""
    message = str(exc)
    if any(marker in message.lower() for marker in (*map(str.lower, v3.REVIEW_INTEGRITY), 'invariance', 'proof', 'content lock')):
        return False
    return isinstance(exc, shared.StageFailure) or message.startswith('View job failed')


def fit_albedo(root, config, state, start, name, *, stage='joint', reuse_passes=None, roots=None):
    """Per-material gains fitted over all lighting keyframes, applied by the joint backend.

    stage='texture' fits photo-textured and procedural
    materials on authored roots, with damped RGB on well-observed opaque surfaces.
    stage='paint' reuses the joint fit's rendered passes,
    pooling identical paint separately across wall and ceiling roots."""
    import numpy as np
    from aha3d.video_input import appearance_fit as vfit
    is_joint = stage != 'texture'
    paint_only = stage == 'paint'
    if not is_joint:
        roots = set(state['candidates'][start]['provenance']['changed_roots'])
    if name in state['candidates']:
        return name
    if name in state.get('fit_failures', {}):
        return None
    plan = _plan(config)
    slots = list(plan['lighting']['frames'])
    work = _work(config) / 'fits' / name
    exposure = dict(zip(slots, [1.] * len(slots)))
    source_fit = light_fit(state, start)
    if source_fit and Path(source_fit).is_file():
        light_record = read(source_fit)
        if light_record.get('slots') == slots:
            exposure = dict(zip(slots, light_record['exposure']))
    if reuse_passes is not None:
        path = _work(config) / 'fits' / reuse_passes / 'fit.json'
        if not path.is_file():
            return None
        previous = read(path)
        slots, exposure = previous['slots'], dict(zip(previous['slots'], previous['exposure']))
    percent = fit_percentage(config)
    search = None
    try:
        from aha3d.runtime import gpu_choices
        if config.get('gpu_lock') and config.get('runtime') and gpu_choices(config['runtime']):
            from aha3d.workflow.gain_search import GpuSearch
            # Started now, its child imports torch while the passes render; it takes the GPU lock only to compute.
            search = GpuSearch(config['gpu_lock'], gpu_choices(config['runtime']), root)
        work.mkdir(parents=True, exist_ok=True)
        spec = work / 'passes_spec.json'
        write(spec, dict(mode='passes', resolution_percentage=percent, samples=64))
        families, views, targets, results = {}, [], {}, []
        locked = set()
        view_errors = []

        def fit_view(slot):
            try:
                entry = _views_from(root, config, state, [slot], start)[0]
                _, view, st, scene = entry
                out = base._backend(root, view, st, name + '_passes', 'appearance_basis_blender', scene, ['--spec', spec])
                return entry, (slot, view, out, read(out / 'manifest.json'))
            except (ValueError, shared.StageFailure) as exc:
                if not _local_fit_view_failure(exc):
                    raise
                view_errors.append(dict(slot=slot, error=str(exc)))
                return None

        def read_passes(entry, out):
            slot, view, _, _ = entry
            return slot, view, out, read(out / 'manifest.json')
        def collect(result, supplemental=False):
            slot, view, out, manifest = result
            data = {k: np.load(out / f) for k, f in manifest['files'].items()}
            objects, materials = np.rint(data['object_index']), np.rint(data['material_index'])
            labels = np.zeros(objects.shape, dtype=np.int32)
            for target in manifest['targets']:
                if roots is not None and target['root'] not in roots:
                    continue
                material = target['material']
                procedural = target.get('procedural_kind')
                if (paint_only or supplemental) and _paint_role(target) not in ('wall', 'ceiling'):
                    continue
                if target.get('locked_color'):
                    locked.add((target['root'], material))
                    continue
                if not is_joint and (procedural == 'glass' or not (procedural or photo_textured(material))):
                    continue
                key = (target['root'], material if paint_only or procedural == 'paint_plaster' else fit.family_key(material))
                label = families.setdefault(key, len(families) + 1)
                labels[(objects == target['root_index']) & (materials == target['material_index'])] = label
                targets[(target['root'], material)] = dict(target, label=label)
            srgb, _, clipped = fit.load_source(view['source_image'], labels.shape)
            views.append(dict(passes=data, labels=labels, source_srgb=srgb, valid=~clipped, exposure=exposure[slot]))
            results.append(result)

        if reuse_passes is None:
            rendered = [row for row in _parallel_views(config, fit_view, slots) if row is not None]
        else:
            entries = _views_from(root, config, state, slots, start)
            rendered = [(entry, read_passes(entry, Path(out)))
                        for entry, out in zip(entries, previous['passes'], strict=True)]
        attempted = list(slots)
        for _, result in rendered:
            collect(result)
        if stage == 'joint':
            for _ in range(2):
                counts, _ = _albedo_coverage(views)
                extra = _wall_fit_slot(plan, attempted, targets.values(), counts)
                if extra is None:
                    break
                attempted.append(extra)
                exposure[extra] = 1.
                fitted_view = fit_view(extra)
                if fitted_view is not None:
                    rendered.append(fitted_view)
                    collect(fitted_view[1], supplemental=True)
        if not rendered:
            raise ValueError('No usable albedo fit views: ' + str(view_errors))
        slots = [r[0] for r in results]
        response_targets = list(targets.values())
        roots_by_label = {t['label']: t['root'] for t in response_targets}
        counts, reliable = _albedo_coverage(views)
        deferred = []
        if stage == 'joint':
            paint = {}
            for target in response_targets:
                key = _shared_paint_key(target)
                if key is not None:
                    paint.setdefault(key, set()).add(target['root'])
            shared_paint = {key for key, members in paint.items() if len(members) > 1}
            # Use the paint fit for shared finishes so their roots get the same gain.
            response_targets = [target for target in response_targets if _shared_paint_key(target) not in shared_paint]
            labels = {target['label']: target['label'] for target in response_targets}
            fit_targets = [dict(label=l, root=k[0], material=k[1]) for k, l in families.items() if l in labels]
            deferred = [dict(root=r, source_material=m, pixels=counts[label], status='deferred to shared paint fit')
                        for (r, m), label in families.items() if label not in labels]
        else:
            fit_targets, response_targets, labels = _paint_families(response_targets, counts, paint_only=paint_only)
        if not is_joint:
            interior = {label for view, mask in zip(views, reliable)
                        for label in np.unique(view['labels'][fit.erode(mask)])}
            # Every member of a shared gain must qualify for RGB. Thin silhouettes lack an eroded interior.
            scalar_labels = {labels[t['label']] for t in targets.values()
                             if (not t.get('opaque') or t.get('procedural_kind') == 'sheer'
                                 or counts[t['label']] < TEXTURE_RGB_MIN_PIXELS or t['label'] not in interior)}
            for target in fit_targets:
                target['allow_color_gain'] = target['label'] not in scalar_labels
        fit_slots_by_root = {}
        remap = np.zeros(len(families) + 1, dtype=np.int32)
        for original, label in labels.items():
            remap[original] = label
        for slot, view, mask in zip(slots, views, reliable):
            for target in {roots_by_label[label] for label in np.unique(view['labels'][mask]) if label in labels}:
                fit_slots_by_root.setdefault(target, []).append(slot)
            if stage != 'joint':
                view['labels'] = remap[view['labels']]
                view['valid'] = mask
        gains = vfit.stacked_albedo(views, fit_targets, search)
        responses = _fitted_albedo_responses(gains, response_targets, stage=stage)
        if paint_only:
            pixels_by_label = {label: Counter() for label in gains}
            for original, label in labels.items():
                pixels_by_label[label][roots_by_label[original]] += counts[original]
            for label, record in gains.items():
                record['pixels_by_root'] = dict(pixels_by_label[label])
        write(work / 'fit.json', dict(start=start, slots=slots, exposure=[exposure[s] for s in slots],
                                      passes=[str(r[2]) for r in results], gains=[*gains.values(), *deferred], responses=responses,
                                      skipped_targets=[dict(root=r, material=m, reason='locked color') for r, m in sorted(locked)],
                                      fit_slots_by_root=fit_slots_by_root, view_errors=sorted(view_errors, key=lambda row: row['slot']),
                                      target_roots=sorted({t['root'] for t in targets.values()}),
                                      paint_roots=sorted({t['root'] for t in targets.values() if _paint_role(t) in ('wall', 'ceiling')}),
                                      **(dict(paint_members=response_targets, reused_passes_from=reuse_passes) if paint_only else {}),
                                      gain_search=getattr(search, 'used', None) or dict(device='cpu')))
        if not responses:
            raise ValueError('No visible %smaterial needs a fitted response beyond tolerance' % (
                '' if is_joint else 'photo-textured or procedural '))
        return apply_gain_candidate(root, config, state, start, name, work / 'fit.json', responses,
                                    texture=not is_joint, entry=rendered[0][0])
    except (ValueError, shared.StageFailure) as exc:
        if 'still running' in str(exc):
            raise
        state.setdefault('fit_failures', {})[name] = str(exc)[:2000]
        _save(config, state)
        return None
    finally:
        if search is not None:
            search.close()


# ---------- agent commands

def analytical_seed(root, config, state):
    """Add a fit basis for scenes whose original inventory has no Blender lights."""
    name = 'analytical_fill'
    if name in state['candidates']:
        return name
    slot = _plan(config)['lighting']['frames'][0]
    view, st = view_state(root, config, state, slot, render=False)
    inventory = st['baseline']['inventory']
    if read_inventory(inventory, ('lighting_inventory',))['lighting_inventory']['lights']:
        return 'original'
    source = st['baseline']['scene']
    spec = _work(config) / 'fits' / name / 'recipe.json'
    write(spec, dict(schema_version=1, enabled=True, source_scene=source, source_image=view['source_image'],
        observations=inventory, materials=[], light_groups=[], diagnostics=[],
        budget=dict(authorization='Deterministic light basis', prior_attempts=0, pass_index=1, additional_passes=1,
                    history='The original scene has no Blender light objects')))
    out = base._backend(root, view, st, name, 'appearance_blender', source, ['--spec', spec, '--no-render', '--ceiling-fill'])
    scene = restore(config, out / 'scene.blend', _work(config) / 'candidates' / (name + '.blend'))
    register(state, name, scene, state['candidates']['original']['texture_id'], name,
             dict(start='original', report=str(out / 'appearance.json')))
    _save(config, state)
    return name


def fit_candidate(work, kind, start):
    root, config, state = _load(work)
    if kind != 'lighting':
        raise AgentError('Only lighting is fitted on request; texture candidates are brightness-fitted when applied '
                         'and all materials after the second selection')
    incumbent = image_agent.stage_input(state, 'lighting')
    if start not in state['candidates']:
        raise AgentError('Unknown candidate: ' + start)
    name = fit_lighting(root, config, state, start, 'lighting_fit_0' if start == incumbent else start + '_fit')
    if not name:
        return dict(status='fit_failed', reason=state.get('fit_failures', {}))
    return dict(status='fitted', **report(root, config, state, [name], name, name))


def compare(work, options, incumbent, roots=None):
    root, config, state = _load(work)
    unknown = [o for o in [incumbent, *options] if o not in state['candidates']]
    if unknown:
        raise AgentError('Unknown candidates: ' + ', '.join(unknown))
    return report(root, config, state, options, incumbent, 'compare',
                  stage='texture' if roots else None, requested_roots=roots)


def apply_gain_candidate(root, config, state, start, name, fit_path, responses, *, texture=False, entry=None):
    """Apply gain responses on one keyframe view, then register the verified master and bindings."""
    if name in state['candidates']:
        return name
    if entry is None:
        slot = _plan(config)['lighting']['frames'][0]
        entry = _views_from(root, config, state, [slot], start)[0]
    slot, view, st, source = entry
    incumbent = state['candidates'][start]
    st['selected_texture_id'] = incumbent['texture_id']
    item = v3._run_joint(root, view, st, name, source, fit_path, responses, [], [],
                         dict(authorization='Deterministic multi-keyframe albedo gain fit',
                              prior_attempts=0, pass_index=1, additional_passes=1,
                              history='Program-fitted albedo gains on ' + start))
    saved = read(item['report'])
    bindings = saved['material_responses']
    fitted_roots = sorted({binding['root'] for binding in bindings})
    receipt = dict(report=item['report'], fit=str(fit_path), fitted_roots=fitted_roots,
                   skipped_responses=item.get('skipped_responses', []) + saved['skipped_operations'])
    if not fitted_roots:
        state.setdefault('fit_failures', {})[name] = dict(reason='No gain response was applied', **receipt)
        _save(config, state)
        return None
    v3.save(view, st)
    scene = restore(config, item['scene'], _work(config) / 'candidates' / (name + '.blend'))
    if texture:
        authored = incumbent['provenance']
        provenance = {k: authored[k] for k in ('start', 'changed_roots', 'groups', 'correction_of') if k in authored}
        provenance.update(albedo_fit=str(fit_path), fitted_from=start)
    else:
        provenance = dict(start=start, changed_roots=fitted_roots)
    register(state, name, scene, name if texture else incumbent['texture_id'], incumbent['lighting_id'],
             dict(provenance, authored_view=dict(slot=slot, candidate=st['candidates'][name]), **receipt))
    _save(config, state)
    return name


def gain_scores(plan, values, start, candidate, target, fit_slots, scored_slots):
    """Use unrounded paired rows, with a separate check for a scored view held out of the fit."""
    held = plan['texture'].get(target, {}).get('held_out')
    if held not in scored_slots or held in fit_slots:
        held = None

    def pair(slot):
        scores = values.get(slot, {})
        pairs = [_pair(scores.get(name, {}).get(target)) for name in (start, candidate)]
        if all(p and all(x is not None and math.isfinite(x) for x in p) for p in pairs):
            return dict(zip((start, candidate), pairs))
        return None

    paired = {slot: scores for slot in sorted(scored_slots) if slot != held and (scores := pair(slot))}
    means = ({name: [sum(scores[name][i] for scores in paired.values()) / len(paired) for i in range(2)]
              for name in (start, candidate)} if paired else {})
    holdout = pair(held) if held is not None else None
    won = False
    if not means:
        reason = 'No paired crop scores on fitting views'
    elif means[candidate][1] >= means[start][1] or means[candidate][0] < means[start][0]:
        reason = 'Mean crop LPIPS must fall and mean crop CLIP must hold or improve'
    elif held is not None and holdout is None:
        reason = 'Planned held-out crop pair unavailable'
    elif holdout and (holdout[candidate][1] > holdout[start][1] + JOINT_HELD_OUT_TOLERANCE
                      or holdout[candidate][0] < holdout[start][0] - JOINT_HELD_OUT_TOLERANCE):
        reason = 'Held-out crop regression exceeds tolerance'
    else:
        won, reason = True, 'Passed paired crop quality rule'
    return dict(candidate=candidate, won=won, reason=reason, paired_crops=paired, mean_crops=means,
                held_out_slot=held, held_out_crops=holdout)


def gain_pixels_by_root(receipt):
    """Total reliable fit pixels per root, including each root's share of a pooled paint gain."""
    pixels = Counter()
    for gain in receipt['gains']:
        if 'pixels_by_root' in gain:
            pixels.update(gain['pixels_by_root'])
        else:
            pixels[gain['root']] += gain['pixels']
    return pixels


def score_gain_candidate(root, config, state, start, candidate):
    plan = _plan(config)
    provenance = state['candidates'][candidate]['provenance']
    roots = provenance['fitted_roots']
    receipt = read(provenance['fit'])
    fit_slots = receipt['fit_slots_by_root']
    pixels = gain_pixels_by_root(receipt)
    lighting = set(lighting_views(plan))
    scored_slots, roots_by_slot = {}, {}
    for target in roots:
        row = plan['texture'].get(target, {})
        slots = set(fit_slots.get(target, ())) | lighting.intersection(row.get('frames', ()))
        held = row.get('held_out')
        if held is not None and (held in lighting or pixels[target] >= JOINT_HELD_OUT_MIN_PIXELS):
            slots.add(held)
        scored_slots[target] = slots
        for slot in slots:
            roots_by_slot.setdefault(slot, []).append(target)
    evidence, phase = {}, None
    if roots_by_slot:
        phase, evidence = view_metrics(root, config, state, sorted(roots_by_slot), [candidate], start,
                                       roots=roots_by_slot, gains=True)
    return {target: dict(gain_scores(plan, evidence, start, candidate, target,
                                     fit_slots.get(target, ()), scored_slots[target]),
                         metric_phase=phase) for target in roots}


def assemble_gains(root, config, state, start, name, winners, *, texture=False):
    if not winners:
        return start
    donors = set(winners.values())
    if len(donors) == 1:
        donor = next(iter(donors))
        if set(state['candidates'][donor]['provenance']['fitted_roots']) == set(winners):
            return donor
    responses = {}
    work = _work(config) / 'fits' / name
    for donor in sorted(donors):
        provenance = state['candidates'][donor]['provenance']
        for binding in read(provenance['report'])['material_responses']:
            target = binding['root']
            if winners.get(target) == donor:
                key = target, binding['source_material']
                response = responses.setdefault(key, dict(binding['operation'], slots=[]))
                response['slots'].append([binding['object'], binding['slot']])
    receipt = work / 'fit.json'
    write(receipt, dict(start=start, sources=winners, responses=list(responses.values())))
    return apply_gain_candidate(root, config, state, start, name, receipt, list(responses.values()),
                                texture=texture) or start


def gain_verdicts(start, chosen, state, targets, scores, winners):
    """Record each attempted alternative and the root's source in the verified assembly."""
    fitted = set(state['candidates'][chosen]['provenance'].get('fitted_roots', ())) if chosen != start else set()
    return {target: dict(source=winners[target] if target in fitted else start,
                         verdict='promoted' if target in fitted else 'retained',
                         reason=('Passed paired crop quality rule' if target in fitted else
                                 'Winning response unavailable in assembly' if target in winners else
                                 scores[target][-1]['reason'] if scores.get(target) else 'No successful gain binding'),
                         comparisons=scores.get(target, []))
            for target in sorted(targets)}


def program_joint(root, config, state):
    """Refit light intensities, then fit and score albedo gains against the resulting incumbent."""
    start = image_agent.stage_input(state, 'joint')
    lighting_fit = None
    light_name = 'joint_light_fit_0'
    try:
        lighting_fit = fit_lighting(root, config, state, start, light_name)
    except (ValueError, shared.StageFailure) as exc:
        if 'still running' in str(exc):
            raise
        state.setdefault('fit_failures', {})[light_name] = str(exc)[:2000]
    if lighting_fit is not None:
        start = lighting_fit
    full = 'joint_fit_0'
    full_name = fit_albedo(root, config, state, start, full)
    if config.get('mode', 'full') == 'full':
        chosen, verdicts = score_joint_gains(root, config, state, start, full, full_name)
        kept = sum(row['verdict'] == 'promoted' for row in verdicts.values())
        reason, rule = 'Accepted fitted gains for %d of %d roots' % (kept, len(verdicts)), JOINT_RULE
    else:
        chosen = full_name or start
        fitted = state['candidates'][full_name]['provenance']['fitted_roots'] if full_name else []
        verdicts = {target: dict(source=full_name, verdict='applied') for target in fitted}
        reason, rule = 'Applied fitted gains for %d roots' % len(fitted), FAST_JOINT_RULE
    cct_fit = None
    cct_name = 'joint_light_cct_0'
    try:
        cct_fit = fit_lighting(root, config, state, chosen, cct_name, fit_color=True)
    except (ValueError, shared.StageFailure) as exc:
        if 'still running' in str(exc):
            raise
        state.setdefault('fit_failures', {})[cct_name] = str(exc)[:2000]
    if cct_fit is not None:
        chosen = cct_fit
        reason += '; applied post-joint 3D light color-temperature fit'
    state['agent']['winners']['joint'] = chosen
    details = dict(selected=chosen, reason=reason, rule=rule, roots=verdicts,
                   post_texture_lighting_fit=lighting_fit is not None,
                   post_joint_light_cct=cct_fit is not None)
    if rule == JOINT_RULE:
        details['metric_limitation'] = 'Projected rectangular crops can include neighboring surfaces.'
    state['agent']['selections']['joint'] = dict(details, at=now())
    _save(config, state)
    return details


def score_joint_gains(root, config, state, start, full, full_name):
    """Keep each root's full-fit or paint gain only when its paired crop scores pass JOINT_RULE."""
    scores, winners = {}, {}
    full_fit = _work(config) / 'fits' / full / 'fit.json'
    painted = set()
    if full_fit.is_file():
        full_record = read(full_fit)
        pixels = gain_pixels_by_root(full_record)
        painted = {r for r in full_record['paint_roots'] if pixels[r] >= JOINT_PAINT_MIN_PIXELS}
        scores.update({r: [] for r in full_record.get('target_roots', ())})
    if full_name:
        for target, verdict in score_gain_candidate(root, config, state, start, full_name).items():
            scores.setdefault(target, []).append(verdict)
            if verdict['won']:
                winners[target] = full_name
    unresolved = painted - winners.keys()
    if unresolved:
        paint = fit_albedo(root, config, state, start, 'joint_paint_fit_0', stage='paint', reuse_passes=full, roots=unresolved)
        if paint:
            for target, verdict in score_gain_candidate(root, config, state, start, paint).items():
                scores[target].append(verdict)
                if verdict['won']:
                    winners[target] = paint
    chosen = assemble_gains(root, config, state, start, 'joint_selected', winners)
    return chosen, gain_verdicts(start, chosen, state, scores, scores, winners)


def select(work, kind, chosen, reason, choices=None):
    if kind not in BUDGET:
        raise AgentError('The program selects the joint stage itself once texture and lighting are selected')
    root, config, state = _load(work)
    start = image_agent.stage_input(state, kind)
    # A texture stage after lighting cannot pick 'original': that would drop the selected lights.
    allowed = {n for n in state['candidates'] if n == start or n.startswith(kind + '_')}
    if kind == 'texture':
        allowed = {start, *texture_review(state)}
        choices = texture_choices(state, allowed, visible_roots(_plan(config)), start, choices)
        allowed |= set(choices.values())  # Prior per-root incumbents may also be part of a correction.
    targets = (set(choices.values()) or {start}) if kind == 'texture' else {chosen}
    if not targets <= allowed:
        raise AgentError('Choose among %s candidates: %s' % (kind, sorted(allowed)))
    # Evidence: for each chosen candidate, the sheets of the latest same-stage comparison that showed it.
    sheets = []
    for target in sorted(targets):
        shown = [r for r in state['agent'].get('reports', []) if r['stage'] == kind and target in r['options']]
        if not shown:
            raise AgentError('Compare %s at the %s keyframes first (no evidence sheet shows it yet)' % (target, kind))
        sheets += shown[-1]['sheets']
    evidence = _evidence(state, sheets)
    if kind == 'texture':
        chosen = start
        if targets != {start}:
            slot = _plan(config)['lighting']['frames'][0]
            mix = 'texture_agent_mix'
            chosen, view, st = compose_texture_roots(root, config, state, slot, choices, mix, start)
            if chosen == mix:
                v3.save(view, st)
                scene = restore(config, st['candidates'][mix]['item']['scene'],
                                _work(config) / 'candidates' / (mix + '.blend'))
                changed = sorted(r for r, donor in choices.items()
                                 if r in state['candidates'][donor]['provenance'].get('changed_roots', ()))
                register(state, mix, scene, mix, state['candidates'][start]['lighting_id'],
                         dict(choices=choices, composed_in=slot, onto=start, start=start, changed_roots=changed))
        state['object_material_choices'] = choices
    state['agent']['winners'][kind] = chosen
    state['agent']['selections'][kind] = dict(selected=chosen, choices=choices, reason=reason,
                                              metrics=state['agent'].get('last_metrics'), evidence=evidence, at=now())
    _save(config, state)
    result = dict(status='selected', kind=kind, selected=chosen, next='texture' if kind == 'lighting' else 'finalize')
    if kind == 'texture':
        try:
            result['joint'] = program_joint(root, config, state)
        except (ValueError, shared.StageFailure) as exc:
            if 'still running' in str(exc):
                raise
            result['joint'] = dict(error=str(exc)[:2000], note='finalize retries the program joint fit')
    return result


def finalize(work, reason, limitations):
    root, config, state = _load(work)
    winners = state['agent']['winners']
    if 'texture' in winners and 'joint' not in winners:
        program_joint(root, config, state)
    if set(winners) != set(STAGES):
        raise AgentError('Select texture, lighting and joint winners first')
    chosen = winners['joint']
    fast = config.get('mode', 'full') != 'full'
    # Fast modes publish without final keyframe renders; the scene's evaluation renders its own frames.
    if not fast and 'final_report' not in state['agent']:
        state['agent']['final_report'] = report(root, config, state, [chosen], chosen, 'final', stage='lighting')
        _save(config, state)
    final = state['agent'].get('final_report', dict(sheets=[], metrics_clip_lpips=None))
    evidence = _evidence(state, final['sheets'])
    publish = Path(config['publish_dir'])
    publish.mkdir(parents=True, exist_ok=True)
    target = publish / 'scene.blend'
    source = state['candidates'][chosen]['scene']
    from aha3d.blender.portable_paths import publish_scene
    publish_scene(config['runtime']['blender'], source, target)
    profile = dict(PROFILE, model=state['agent'].get('model') or PROFILE['model'],
                   reasoning_effort=state['agent'].get('reasoning_effort') or PROFILE['reasoning_effort'],
                   joint_selection=FAST_JOINT_RULE if fast else JOINT_RULE)
    result = dict(status='finalized', mode=config.get('mode', 'full'), profile=profile, selected=chosen,
                  scene=str(target), scene_file=file_record(target),
                  reason=reason, limitations=limitations, stage_order=list(STAGES), stage_winners=winners,
                  final_metrics=final['metrics_clip_lpips'], final_sheets=final['sheets'], evidence=evidence,
                  selections=state['agent']['selections'], failures=state['agent']['failures'],
                  fit_failures=state.get('fit_failures', {}), object_material_choices=state.get('object_material_choices'),
                  candidates=state['candidates'], keyframes=dict(path=config['keyframes'], file=file_record(config['keyframes'])),
                  finalized_at=now(), usage=dict(note='run() adds measured usage after the thread ends'))
    write(config['result_path'], result)
    state['agent']['finalized'] = chosen
    _save(config, state)
    if result['fit_failures']:
        import sys
        print('WARNING: Appearance fits skipped: ' + ', '.join(sorted(result['fit_failures'])), file=sys.stderr)
    return dict(status='finalized', selected=chosen, result=config['result_path'])


# ---------- setup, prompt and run

def compact_inventory(root, config, state):
    """One model-facing inventory: per root its objects/materials and bbox_px in each of its keyframes."""
    plan = _plan(config)
    first = plan['lighting']['frames'][0]
    _, st = view_state(root, config, state, first)
    catalog = read(st['baseline']['compact'])
    materials, lighting = catalog['materials'], catalog.get('lighting_inventory')
    projected = _work(config) / 'texture_projections.json'
    if not projected.exists():
        _blender(config, config['source_scene'], ['inventory', '--plan', config['keyframes'],
                 '--frames', config['frames'], '--out', projected], str(projected) + '.log')
    views = read(projected)
    roots = {}
    for name in visible_roots(plan):
        slots = [str(s) for s in root_views(plan, name)]
        roots[name] = dict(keyframes=plan['texture'][name]['frames'], held_out=plan['texture'][name]['held_out'],
            views={s: views[s]['parts'][name] for s in slots if name in views[s]['parts']},
            projected_boxes={s: views[s]['boxes'].get(name) for s in slots})
    path = _work(config) / 'compact_inventory.json'
    write(path, dict(roots=roots, materials=materials, lighting_inventory=lighting,
                     lighting_keyframes=plan['lighting']['frames'], lighting_held_out=plan['lighting']['held_out'],
                     coordinate_conventions=base.PIXEL_CONVENTION + ' of the keyframe named by "frame"/slot'))
    return path


def init(config, out, root):
    config, out, root = copy.deepcopy(config), Path(out).resolve(), Path(root).resolve()
    work = Path(config.get('work_dir') or out / 'appearance_control').resolve()
    config.update(work_dir=str(work), code_root=str(root), source_scene=str(Path(config['source_scene']).resolve()),
                  publish_dir=str(Path(config.get('publish_dir') or out / 'stages' / 'material_lighting').resolve()),
                  result_path=str(out / 'appearance_result.json'))
    base._assert_claim(config, work)
    base._assert_claim(config, config['publish_dir'])
    from aha3d.workflow.appearance_metrics import metrics_runtime
    config['appearance_metrics'] = metrics_runtime(config)
    plan = _plan(config)
    if Path(plan['scene']).resolve() != Path(config['source_scene']) or plan['scene_file'] != file_record(config['source_scene']):
        raise AgentError('Keyframe plan was made for a different scene')
    if (work / 'state.json').exists() and read(work / 'state.json')['agent'].get('started_at'):
        raise AgentError('Agent session already started in %s; continue it with run' % work)
    if (work / 'agent_config.json').exists() and read(work / 'agent_config.json') != config:
        raise AgentError('Agent work exists with a different configuration; use a new output')
    mode = config.get('mode', 'full')
    (work / 'agent').mkdir(parents=True, exist_ok=True)
    write(work / 'agent_config.json', config)
    state = dict(schema_version=1, identity=_identity(root), plan=dict(path=config['keyframes'], file=file_record(config['keyframes'])),
                 created_at=now(), candidates={}, fit_failures={}, object_material_choices={},
                 agent=dict(applied={k: 0 for k in BUDGET}, winners={}, selections={}, failures={}, compares=0, sheets={}))
    register(state, 'original', config['source_scene'], 'original', 'original')
    _save(config, state)
    slots = lighting_views(plan)
    analytical = mode == 'fast_analytical'
    if analytical:
        _, first = view_state(root, config, state, slots[0], render=False)
    else:
        _, first = ensure(root, config, state, slots[0], 'original')
    renderer = read_inventory(first['baseline']['inventory'], ('renderer',))['renderer']
    if renderer.get('engine') == 'CYCLES' and renderer.get('device') == 'CPU':
        write(work / 'renderer.json', dict(renderer=renderer, verified_on_slot=slots[0]))
    summary = dict(work=str(work), roots=visible_roots(plan), frames=config['frames'])
    if analytical:
        return summary
    _parallel_views(config, lambda slot: ensure(root, config, state, slot, 'original'), slots[1:])
    compact = compact_inventory(root, config, state)
    baseline = report(root, config, state, [], 'original', 'baseline_lighting', stage='lighting')
    photos = []
    if mode == 'full':
        photos = texture_sheets(root, config, state, [], _work(config) / 'agent' / 'texture_photos')
        state['agent']['reports'].append(dict(options=['original'], stage='texture',
            label='original_source_crops_and_lighting_views', sheets=photos + baseline['sheets']))
        _save(config, state)
    return dict(summary, compact_inventory=str(compact), baseline_sheets=baseline['sheets'] + photos,
                baseline_metrics=baseline['metrics_clip_lpips'])
