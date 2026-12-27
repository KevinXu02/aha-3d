"""Revisable source observations, independent of the authored root registry.

Coverage is an ID correspondence diagnostic, never visual acceptance or an edit gate.
No SAM, model construction, or new model conversation is started here.
"""
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re

from aha3d.engine.decision import DecisionError, STRING, array, ask_payload, strict_object
from aha3d.oss_config import geometry_feedback
from aha3d.io import read, write
from aha3d.engine.budget import BudgetStop

OBJECT = strict_object(dict(id=STRING, name=STRING, semantic_class=STRING,
    region=STRING, source_slots=array(dict(type='integer')), observation=STRING,
    status=dict(type='string', enum=['observed', 'uncertain', 'excluded'])))
SCHEMA = strict_object(dict(objects=array(OBJECT), uncertainties=array(STRING)))
OBJECT_COVERAGE_LEVELS = ('all', 'main')

_PROMPT_HEAD = '''Before building the room, inventory objects visible in the source overview/photos.
Stop at the target room's shell and the planes of doorways, archways and windows, including openings, frames, glazing and room-side fixtures but excluding objects and architecture in adjoining rooms or outdoors unless explicitly requested.
Use one stable ID per independently placeable physical object and structural component.
'''

_PROMPT_SCOPE = {
    'all': '''Object coverage is ALL (full detail): enumerate room structure, major furniture, AND every visible small object across all source views — including tabletop/desk items, furniture-top decor/figurines/bottles, shelf items, wall art/switches/outlets, bags, baskets, electronics, cords/accessories and floor items. Small objects can initially have short entries while retaining distinct IDs so no visible object is omitted.
''',
    'main': '''Object coverage is MAIN: focus on room structure, architectural openings, major/obvious furniture, large appliances and prominent fixtures/decor. Skip tiny incidental clutter and minor tabletop/floor accessories unless structurally or visually prominent.
''',
}

_PROMPT_TAIL = '''Explicit user detail requirements take priority. No object/view quantity limit applies.
Match instances across views only with evidence; explicitly record uncertain identities,
occlusions and unseen regions. Do not invent objects or infer absence from missing views.
Use a short region tag (1-3 words), 1-2 representative prepared source_slots, and a terse observation
(3-8 words for small props; one short phrase for major furniture) so entries stay compact without omitting items.
You may inspect source files with your native tools; when checking extra frames or close-up crops,
crop before display and use aha3d.engine.evidence.pages for labelled previews.
Empty/uncertain observations are valid.
This is a revisable starting list, not a frozen exhaustive specification. No mandatory boxes,
segmentation or geometry fitting. The host provides geometry_agent_mode: separate means this
preparation conversation hands its observations/shell to a new modeling conversation; shared means
one conversation continues into modeling. The host has configured task scope and runtime; this observation step does not need
modeling tutorial/script setup. Read authoring examples later if useful. Use the supplied source-view
index to locate native photos directly. Previously supplied images remain available in this same
conversation; reuse them when sufficient and inspect/revisit any native view whenever useful.
Return the source inventory now; modeling operations follow next.
'''


def prompt(object_coverage='all'):
    if object_coverage not in OBJECT_COVERAGE_LEVELS:
        raise ValueError('object_coverage must be one of: ' + ', '.join(OBJECT_COVERAGE_LEVELS))
    return _PROMPT_HEAD + _PROMPT_SCOPE[object_coverage] + _PROMPT_TAIL


PROMPT = prompt('all')


def valid_slots(slots):
    return isinstance(slots, list) and all(type(slot) is int for slot in slots)


def update(state, request):
    """Upsert partial rows/remove mistaken IDs atomically; no naming/category gates."""
    old = state.get('source_inventory', {})
    entries = copy.deepcopy(old.get('objects', {}))
    upsert, remove = request.get('upsert', []), request.get('remove', [])
    if not isinstance(upsert, list) or not isinstance(remove, list):
        raise ValueError('Inventory upsert and remove must be lists')
    if any(not isinstance(i, str) for i in remove):
        raise ValueError('Inventory remove contains source IDs')
    for identity in remove:
        entries.pop(identity, None)
    for row in upsert:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id'].strip():
            raise ValueError('An inventory observation needs a nonempty source id')
        identity = row['id']
        entry = dict(entries.get(identity, dict(id=identity, status='observed', model_root_ids=[identity])), **row)
        if entry['status'] not in ('observed', 'uncertain', 'excluded'):
            raise ValueError('Inventory status is observed, uncertain or excluded')
        roots = entry.get('model_root_ids')
        if not isinstance(roots, list) or any(not isinstance(i, str) for i in roots):
            raise ValueError('model_root_ids must list authored root IDs; [] means unmodeled')
        slots = entry.get('source_slots', [])
        if not valid_slots(slots):
            raise ValueError(f'{identity}: source_slots must be a list of integer frame slots')
        if not isinstance(entry.get('region', ''), str):
            raise ValueError(f'{identity}: region must be a string')
        entries[identity] = entry
    value = dict(old, status='recorded', revision=old.get('revision', 0)+1, objects=entries,
                 uncertainties=request.get('uncertainties', old.get('uncertainties', [])))
    state['source_inventory'] = value
    return value


def persist(state, out):
    value = state['source_inventory']
    folder = Path(out)/'source_inventory'
    write(folder/'revisions'/('%04d.json' % value.get('revision', 0)), value)
    write(folder/'inventory.json', value)


def reconcile_aliases(state, record, aliases=None):
    """Apply explicit correspondences before matching unused roots to default IDs."""
    from .shell_fit import kind

    if aliases is not None and not isinstance(aliases, dict):
        raise ValueError('shell_aliases must map source IDs to lists of shell root IDs')

    def tokens(identity, row):
        if not any(c.isdigit() for c in identity):
            cls = structural(identity, row) or row.get('semantic_class', '')
            return cls, tuple(sorted(re.findall(r'[a-z0-9]+', identity.lower())))

    def structural(identity, row):
        return kind(row.get('semantic_class', ''))

    def shell_tokens(identity, row):
        surface = structural(identity, row)
        if surface:
            parts = re.findall(r'[a-z0-9]+', identity.lower())
            return surface, frozenset(p for p in parts if kind(p) != surface)

    roots = {r['id']: r for r in record['objects']}
    entries = state.get('source_inventory', {}).get('objects', {})
    changed = False
    for key, ids in (aliases or {}).items():
        entry = entries.get(key)
        if (not entry or entry.get('status') == 'excluded' or key in roots
                or entry.get('model_root_ids', [key]) != [key]):
            continue
        surface = structural(key, entry)
        if (surface and isinstance(ids, list) and ids
                and all(isinstance(i, str) and i in roots and structural(i, roots[i]) == surface for i in ids)):
            entry['model_root_ids'] = list(ids)
            changed = True
    used = {root for key, row in entries.items() for root in row.get('model_root_ids', [key])}
    for match in (tokens, shell_tokens, structural):
        available, pending = defaultdict(list), defaultdict(list)
        for root in roots.keys() - used:
            available[match(root, roots[root])].append(root)
        for key, row in entries.items():
            if row.get('status') != 'excluded' and row.get('model_root_ids', [key]) == [key] and key not in roots:
                pending[match(key, row)].append(row)
        for key, rows in pending.items():
            if key and len(rows) == len(available[key]) == 1:
                rows[0]['model_root_ids'] = available[key]
                used.update(available[key])
                changed = True
    return changed


def prepare(reviewer, state, out, payload, images, model, *, object_coverage=None, effort=None):
    """Inventory source observations using existing authored IDs when available."""
    if 'source_inventory' in state:
        return
    record = None
    if state.get('candidates'):
        record = read(state.get('active_candidate') or state['candidates'][-1])
        roots = [{k: r[k] for k in ('id', 'semantic_class', 'name')} for r in record['objects']]
        payload = dict(payload, authored_roots=roots,
                       instruction='Reuse existing authored root IDs directly for already-modeled objects.')
    scope = payload.get('object_coverage', 'all') if object_coverage is None else object_coverage
    transport = getattr(reviewer, 'state', {}).get('transport')
    effective_effort = effort if effort is not None else ('medium' if transport == 'app-server' else None)
    extra = dict(effort=effective_effort) if effective_effort is not None else {}
    try:
        answer = ask_payload(reviewer, state['decision_prefix']+'_source_inventory',
            prompt(scope)+'\nSOURCE: '+json.dumps(payload, separators=(',', ':')), SCHEMA,
            images=images, corrections=0, model=model, **extra)
        update(state, dict(upsert=answer['objects'], uncertainties=answer['uncertainties']))
        if record is not None:
            reconcile_aliases(state, record)
        identity = getattr(reviewer, 'state', {}).get('thread')
        state['source_inventory']['conversation_id'] = identity if isinstance(identity, str) else None
        state['source_inventory']['source_views'] = payload.get('source_views', {})
        state['source_inventory']['supplied_slots'] = sorted(
            {v['slot'] for v in payload.get('initial_views', []) if v.get('path') in images} | set(payload.get('previously_supplied_slots', [])))
    except (DecisionError, ValueError, KeyError, TypeError) as error:
        state['source_inventory'] = dict(status='unavailable', revision=0, objects={},
            uncertainties=[str(error)], instruction='Continue modeling; use update_inventory to add/correct observations when useful.')
    persist(state, out)



def shell_hints(state, out):
    """Observations from this conversation, never segmentation or fitted-plane evidence."""
    from aha3d.video_input.shell_fit import kind
    inventory = state.get('source_inventory', {})
    if inventory.get('status') != 'recorded':
        return None
    fields = ('id', 'name', 'semantic_class', 'region', 'source_slots', 'observation', 'status')
    return dict(inventory_path=str(Path(out)/'source_inventory/inventory.json'),
        structure=[{k:row[k] for k in fields if k in row} for row in inventory.get('objects', {}).values()
                   if row.get('status')!='excluded' and kind(row.get('semantic_class',''))],
        source_views=inventory.get('source_views', {}), supplied_slots=inventory.get('supplied_slots', []),
        conversation_id=inventory.get('conversation_id'),
        interpretation='Previously observed IDs/regions only; no source-pixel boxes, SAM masks or fitted planes implied.')

def refresh_views(config, data, state, record, out, *, retry=False, aliases=None):
    """Rank fallback roots for a coverage child, or the whole candidate for host remaps."""
    from . import adaptive_tools, agent_tools, refinement_views
    from tempfile import mkdtemp

    identity = record['candidate_id']
    reconciled = reconcile_aliases(state, record, aliases)
    if reconciled:
        inventory = state['source_inventory']
        inventory['revision'] = inventory.get('revision', 0) + 1
        persist(state, out)
    cache = state.setdefault('inventory_views', {})
    settings = geometry_feedback(config)
    candidates = settings['view_candidates_per_object']
    views = settings['diagnostic_views_per_object']
    folder = Path(out)/'source_inventory'/'projections'/identity/f'{candidates}_choose_{views}'
    path = folder/'selected.json'
    cached = cache.get(identity, {})
    ids = [r['id'] for r in record['objects']]
    entries = state.get('source_inventory', {}).get('objects', {}).values()
    mapped, missing_slots = set(), set()
    for entry in entries:
        roots = entry.get('model_root_ids', [entry['id']])
        mapped.update(roots)
        if not entry.get('source_slots') and entry.get('status') != 'excluded':
            missing_slots.update(roots)
    assignment = state.get('coverage_assignment')
    assigned = set(assignment) if assignment is not None else None
    required = [i for i in ids if (assigned is None or i in assigned)
                and (i not in mapped or i in missing_slots)]
    saved = Path(cached.get('path', path))
    eligible = folder in saved.parents or (assignment is not None and folder.name in saved.parts)
    if not required:
        if eligible and cached.get('status') == 'available' and saved.is_file():
            return reconciled
        cache.pop(identity, None)
        return reconciled or bool(cached)
    if assignment is not None or config.get('runtime', {}).get('blender'):
        ids = required

    needed = set(ids)
    try:
        if eligible and needed.issubset(cached.get('covered_ids', ())):
            if cached.get('status') == 'available' and saved.is_file():
                return reconciled
            if cached.get('status') == 'unavailable' and not retry:
                return reconciled
        for selection in dict.fromkeys([saved, path] if eligible else [path]):
            if selection.is_file():
                covered = list(read(selection)['views'])
                if needed.issubset(covered):
                    binding = dict(status='available', path=str(selection), covered_ids=covered)
                    cache[identity] = binding
                    return reconciled or binding != cached

        work = folder/'ranking'
        if path.exists() or work.exists() or cached.get('status') == 'unavailable':
            folder.mkdir(parents=True, exist_ok=True)
            attempt = Path(mkdtemp(prefix='attempt-', dir=folder))
            path, work = attempt/'selected.json', attempt/'ranking'
        review = adaptive_tools.room_review(config, data, record, work)
        selected, unavailable = {}, {}
        if review and review.current.meta['static']:
            review._measure(range(len(data.frames)), 2)
            counts = dict((review.names[k],v) for k,v in review.rank.items())
            for root in ids:
                bounds = review._bounds([root])
                hits = counts.get(root, {})
                slots = sorted(hits, key=lambda i: (-hits[i],i))[:views]
                if not slots and bounds is not None:
                    slots = [r['slot'] for r in review.s.best_views(bounds, k=views)]
                if not slots:
                    unavailable[root] = 'No visible or projected sample'
                selected[root] = [dict(slot=i, source_frame=data.frames[i]['source_frame'],
                    path=data.frames[i]['path'], bbox_xyxy=review._box(i,bounds), visible_samples=hits.get(i,0))
                    for i in slots]
        else:
            result = adaptive_tools.suggest_views(config, data, agent_tools._legacy(record),
                dict(object_ids=ids, count=candidates), work/'animated')
            for root in ids:
                proposals = refinement_views.proposal_order(result, root, candidates)[:candidates]
                visible = [r for r in proposals if r['visible_samples'] > 0][:views]
                selected[root] = [dict(slot=r['slot'], source_frame=data.frames[r['slot']]['source_frame'],
                    path=data.frames[r['slot']]['path'], bbox_xyxy=r['bbox_xyxy'],
                    visible_samples=r['visible_samples']) for r in visible]
            unavailable.update(result.get('unavailable', {}))
        write(path, dict(views=selected, covered_ids=ids, unavailable=unavailable))
        cache[identity] = dict(status='available', path=str(path), covered_ids=ids)
    except BudgetStop:
        raise
    except Exception as error:
        cache[identity] = dict(status='unavailable', path=str(path), covered_ids=ids, reason=str(error)[:180])
    return True


def coverage(inventory, record, support=None, projection=None):
    projection = projection or {}
    projected = projection.get('views', {})
    support = support or {}
    gaps = support.get('gaps', {})
    roots = {r['id'] for r in record['objects']} if record is not None else None
    rows, used = [], set()
    for identity, entry in inventory.get('objects', {}).items():
        mapped = entry.get('model_root_ids', [identity])
        used.update(mapped)
        missing = [i for i in mapped if roots is not None and i not in roots]
        status = ('excluded' if entry.get('status') == 'excluded' else
                  'not_checked' if roots is None else
                  'possibly_missing' if not mapped or missing else 'root_present')
        rows.append(dict(id=identity, name=entry.get('name', identity), region=entry.get('region'),
                         source_status=entry.get('status'), source_slots=entry.get('source_slots', []),
                         status=status, model_root_ids=mapped, missing_root_ids=missing))
        if any(i in gaps for i in mapped):
            rows[-1]['support_gaps'] = [dict(root=i, **gaps[i]) for i in mapped if i in gaps]
    source_ids = set(inventory.get('objects', {}))
    occupied = source_ids | (roots or set())
    for identity in sorted((roots or set()) - used):
        row_id = identity
        if identity in source_ids:
            row_id = 'model:' + identity
            while row_id in occupied:
                row_id = 'model:' + row_id
            occupied.add(row_id)
        row = dict(id=row_id, status='unlisted_model_root', source_status=None, source_slots=[],
                   model_root_ids=[identity])
        if identity in gaps:
            row['support_gaps'] = [dict(root=identity, **gaps[identity])]
        rows.append(row)
    for row in rows:
        if row['source_slots'] or row['status'] == 'excluded':
            continue
        matched = {i: projected[i] for i in row['model_root_ids'] if i in projected}
        if matched:
            row['projected_views'] = matched
            row['source_slots'] = list(dict.fromkeys(v['slot'] for views in matched.values() for v in views))
            row['source_slots_origin'] = 'model_visibility'
            missing = {i: projection['unavailable'][i] for i in matched if i in projection.get('unavailable', {})}
            if missing:
                row['projection_unavailable'] = missing
    return dict(support_check={k:v for k,v in support.items() if k != 'gaps'},
        candidate_id=record.get('candidate_id') if record else None,
        inventory_revision=inventory.get('revision', 0), inventory_status=inventory.get('status', 'not_recorded'),
        counts={k:sum(r['status']==k for r in rows) for k in ('possibly_missing', 'root_present', 'excluded', 'not_checked')},
        objects=rows, unlisted_model_roots=sorted(roots-used) if roots is not None else [],
        advisory_only=True, interpretation='Root IDs indicate correspondence only, not geometry existence/shape or visual fidelity. Missing IDs may be renames. Uncertain source identity remains uncertain. Inspect source/render to confirm.')


def candidate_coverage(state, record):
    support = state.get('inventory_support', {}).get(record.get('candidate_id')) if record else None
    binding = state.get('inventory_views', {}).get(record.get('candidate_id'), {}) if record else {}
    projection = None
    if binding.get('status') == 'available':
        try:
            projection = read(binding['path'])
        except FileNotFoundError:
            binding = dict(status='unavailable', reason='Saved projection rows are missing')
    report = coverage(state.get('source_inventory', {}), record, support, projection)
    if binding:
        report['view_projection'] = binding
    return report


def summarize(state, out, record=None):
    """Persist full coverage, expose only counts and five possible omissions by default."""
    report = candidate_coverage(state, record)
    folder = Path(out)/'source_inventory'
    path = folder/'coverage.json'
    write(path, report)
    brief = {k:report[k] for k in ('candidate_id', 'inventory_revision', 'inventory_status', 'counts', 'advisory_only')}
    brief.update(possible_omissions=[preview(r) for r in report['objects'] if r['status']=='possibly_missing'][:5],
        unlisted_model_root_count=len(report['unlisted_model_roots']),
        inventory_path=str(folder/'inventory.json'), details_path=str(path), interpretation=report['interpretation'])
    if report['inventory_status'] == 'unavailable':
        brief['inventory_error'] = 'Source inventory unavailable; details in inventory_path.'
    return brief


def preview(row):
    """Bound unsolicited display only; full IDs, observations and lists stay on disk."""
    item = dict(id=str(row['id'])[:96], name=str(row.get('name', row['id']))[:80],
                status=row['status'], source_status=row.get('source_status'))
    if row.get('support_gaps'):
        gap = max(row['support_gaps'], key=lambda g: g['gap_mm'])
        item = dict(id=row['id'][:64], target=gap['target'][:64], gap_mm=gap['gap_mm'],
                    priority=gap['priority'], source_slots=row.get('source_slots', [])[:2])
        if row.get('source_slots_origin') == 'model_visibility':
            item['projected_slots'] = [v['slot'] for v in row['projected_views'].get(gap['root'], [])]
            item.pop('source_slots')
        if gap['root'] != row['id']:
            item['root'] = gap['root'][:64]
    return item


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def notification(state, out, record=None):
    """Return an undelivered delta and its checkpoint; unchanged coverage is silent.

    Delivery is acknowledged only after a successful author turn. Neither report
    generation nor a failed request consumes the pending notification. Candidate
    IDs and inventory revision counters alone do not constitute semantic change.
    """
    inventory = state.get('source_inventory', {})
    report = candidate_coverage(state, record)
    folder = Path(out)/'source_inventory'
    write(folder/'coverage.json', report)
    rows = {r['id']:r for r in report['objects'] if r['status'] != 'unlisted_model_root'}
    unmapped = {r['model_root_ids'][0]: preview(r) for r in report['objects']
                if r['status'] == 'unlisted_model_root' and r.get('support_gaps')}
    snapshot = dict(inventory_status=report['inventory_status'],
        uncertainties=_fingerprint(inventory.get('uncertainties', [])),
        objects={i:_fingerprint(dict(source=inventory['objects'][i],
            coverage={k:v for k,v in row.items() if k not in ('projected_views', 'projection_unavailable')},
            projected_slots={root:[v['slot'] for v in views] for root, views in row.get('projected_views', {}).items()}))
            for i,row in rows.items()},
        support_status=report['support_check'].get('status'),
        unlisted_support_gaps=unmapped,
        unlisted_model_roots=report['unlisted_model_roots'])
    previous = state.get('source_inventory_delivered')
    if previous == snapshot:
        return '', None
    old = previous or {}
    old_objects = old.get('objects', {})
    added = sorted(rows.keys()-old_objects.keys())
    removed = sorted(old_objects.keys()-rows.keys())
    updated = sorted(i for i in rows.keys() & old_objects.keys() if snapshot['objects'][i] != old_objects[i])
    unlisted_added = sorted(set(snapshot['unlisted_model_roots'])-set(old.get('unlisted_model_roots', [])))
    unlisted_removed = sorted(set(old.get('unlisted_model_roots', []))-set(snapshot['unlisted_model_roots']))
    delta = dict(candidate_id=report['candidate_id'], inventory_revision=report['inventory_revision'],
        inventory_status=report['inventory_status'],
        added=[dict(source=inventory['objects'][i], coverage=rows[i]) for i in added],
        updated=[dict(source=inventory['objects'][i], coverage=rows[i]) for i in updated], removed=removed,
        unlisted_model_roots=dict(added=unlisted_added, removed=unlisted_removed),
        uncertainties_changed=old.get('uncertainties') != snapshot['uncertainties'])
    path = folder/'changes'/(_fingerprint([previous, snapshot])+'.json')
    changed = [(kind, i) for kind, ids in (('added', added), ('updated', updated)) for i in ids]
    old_gaps = old.get('unlisted_support_gaps', {})
    changes = [(kind, preview(rows[i])) for kind, i in changed]
    changes += [('unmapped', g)
                for i,g in unmapped.items() if old_gaps.get(i) != g]
    changes.sort(key=lambda entry: -entry[1].get('gap_mm', 0))
    examples = []
    seen = set()
    for kind, item in changes:
        key = (item.get('root', item['id']), item.get('target'))
        if key in seen:
            continue
        seen.add(key)
        examples.append(dict(change=kind, **item))
        if len(examples) == 3:
            break
    examples.extend(dict(change='removed', id=i[:64]) for i in removed[:3-len(examples)])
    packet = dict(inventory_status=report['inventory_status'],
        changes=dict(added=len(added), updated=len(updated), removed=len(removed),
                     unlisted_roots_added=len(unlisted_added), unlisted_roots_removed=len(unlisted_removed),
                     uncertainties_changed=delta['uncertainties_changed']),
        examples=examples, delta_path=str(path), inventory_path=str(folder/'inventory.json'),
        coverage_path=str(folder/'coverage.json'))
    check = report['support_check']
    if check.get('status') == 'unavailable':
        packet['support_check'] = dict(status='unavailable', reason=check.get('reason', '')[:120])
    if unmapped != old_gaps:
        delta['unlisted_support_gaps'] = unmapped
    if check.get('status') == 'available':
        packet['gap_count'] = len({g['root'] for row in rows.values() for g in row.get('support_gaps', [])}) + len(unmapped)
    if previous is None:
        packet['note'] = 'Full rows and source slots in coverage_path.'
    write(path, delta)
    return '\nSOURCE INVENTORY CHANGES: '+json.dumps(packet, separators=(',', ':')), snapshot


def delivered(state, snapshot):
    if snapshot is not None:
        state['source_inventory_delivered'] = snapshot
