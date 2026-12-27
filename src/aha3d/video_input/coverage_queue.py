"""Revision-local scheduling for geometry coverage."""
from collections import Counter, defaultdict
from heapq import heappop, heappush
from itertools import combinations
from math import ceil, hypot
from pathlib import Path

from aha3d.io import read
from aha3d.oss_config import DEFAULT_PARALLEL_WORKERS
from . import diagnostic_schedule, refinement_session as session, shell_fit


def _issues(objects):
    pairs = {}
    for root, row in objects.items():
        placement = row.get('placement', {})
        for contact in placement.get('contacts', []):
            a, b = sorted((root, contact['partner']))
            pairs[contact['code'], a, b] = contact.get('depth_m')
        support = placement.get('support') or {}
        if support.get('target') and support['status'] not in ('not_applicable', 'contact_observed'):
            pairs['support_' + support['status'], root, support['target']] = support.get('gap_m')
    return pairs


def _support_state(row):
    placement = row.get('placement', {})
    support = placement.get('support') or {}
    return [placement.get('availability'), support.get('status'), support.get('target'), support.get('gap_m')]


REOPEN_TOLERANCE_M = 0.003
MAJOR = diagnostic_schedule.FURNITURE | diagnostic_schedule.EQUIPMENT | {
    'cabinet_module', 'drying_rack', 'window', 'door', 'instrument', 'guitar',
}
LIGHTWEIGHT = diagnostic_schedule.REPEATED | {
    'clothing', 'laundry', 'garment', 'textile', 'paper', 'photo', 'figurine',
}
SHARED_SURFACES = (
    'baseboard', 'baseboards', 'trim', 'molding',
    'door', 'doorframe', 'door_frame', 'door_casing', 'doorway', 'door_assembly',
    'window', 'window_frame', 'window_assembly', 'sill', 'beam', 'soffit',
    'floor', 'wall', 'ceiling', 'wall_surface', 'floor_surface',
    'wall_finish', 'ceiling_finish', 'floor_finish', 'floor_covering', 'flooring',
    'rug', 'carpet', 'parquet', 'parquet_finish',
)
SURFACE_SUFFIXES = tuple('_' + s for s in SHARED_SURFACES)


def _shared_surface(kind, box, floors):
    if shell_fit.kind(kind) or kind in SHARED_SURFACES or kind.endswith(SURFACE_SUFFIXES):
        return True
    if not box:
        return False
    lo, hi = box
    area = (hi[0] - lo[0]) * (hi[1] - lo[1])
    return area >= 1 and hi[2] - lo[2] <= 0.05 and any(abs(lo[2] - z) <= 0.05 for z in floors or [0])


def _pair_owners(key, before, after, schedulable, shell, changed):
    """A current issue has two witnesses, but a residual needs only one decision."""
    if key not in after:
        return None
    code, a, b = key
    endpoints = schedulable & ({a} if code.startswith('support_') else {a, b})
    editable = endpoints - shell
    if key not in before:
        if code == 'surface_overlap' and (moved := editable & changed):
            return moved
        return endpoints
    old, new = before[key], after[key]
    if old == new:
        return None
    if new is None:
        return endpoints
    if old is not None:
        delta = round(abs(new) - abs(old), 9)
        if abs(delta) < REOPEN_TOLERANCE_M:
            return None
        if delta > 0:
            return endpoints
    if not editable:
        return set()
    moved = editable & changed
    return moved if len(moved) == 1 else {min(editable)}


def _support_trigger(before, after):
    availability = {'available': 2, 'partial': 1}
    return (availability.get(before[0], 0) > availability.get(after[0], 0)
            or before[1] in ('contact_observed', 'overlap') and after[1] in ('unknown', 'missing'))


def _bounds(record, revision):
    """Use the latest world bounds for floor-plan grouping."""
    boxes = {i: b['after'] for i, b in revision.get('change_report', {}).get('world_aabbs', {}).items() if b.get('after')}
    summary = Path(record['scene']).with_name('scene_summary.json')
    if len(boxes) < len(record['objects']) and summary.is_file():
        for view in read(summary)['views']:
            for row in view['roots']:
                boxes.setdefault(row['id'], [row['bbox_min'], row['bbox_max']])
    return boxes


def _components(ids, links):
    """Join support chains, contacts and any unfinished assignments transitively."""
    neighbors = defaultdict(set)
    for link in links:
        members = [i for i in link if i in ids]
        for a, b in zip(members, members[1:]):
            neighbors[a].add(b)
            neighbors[b].add(a)

    unseen = set(ids)
    for i in sorted(ids):
        if i not in unseen:
            continue
        unit, stack = [], [i]
        unseen.remove(i)
        while stack:
            root = stack.pop()
            unit.append(root)
            adjacent = neighbors[root] & unseen
            unseen.difference_update(adjacent)
            stack.extend(adjacent)
        yield sorted(unit)


def _clusters(ids, kinds, rows, boxes):
    floors = [boxes[i][1][2] for i, kind in kinds.items() if i in boxes and shell_fit.kind(kind) == 'floor']
    local = {i for i in ids if not _shared_surface(kinds[i], boxes.get(i), floors)}
    links, supports = [], []
    for i in ids:
        placement = rows.get(i, {}).get('placement', {})
        support = placement.get('support') or {}
        if i in local and support.get('status') in ('contact_observed', 'overlap') and support.get('target') in local:
            supports.append((i, support['target']))
        for contact in placement.get('contacts', []):
            if contact['code'] == 'penetration':
                links.append((i, contact['partner']))
    # Penetrations are indivisible. Join low-fan-out assemblies before their shared hubs.
    units = {i: unit for unit in _components(ids, links) for i in unit}
    fanout = Counter(b for a, b in supports)
    for a, b in sorted(supports, key=lambda pair: (fanout[pair[1]], pair)):
        left, right = units[a], units[b]
        if left is right or len(left) + len(right) > 18:
            continue
        merged = sorted(left + right)
        for i in merged:
            units[i] = merged
    return [units[i] for i in sorted(ids) if i == units[i][0]]


def expand_units(ids, clusters):
    """Reopen a local assembly together when a repair touches a member."""
    for unit in clusters:
        if not ids.isdisjoint(unit):
            ids.update(unit)


def _efforts(ids, kinds, measurements, support):
    frequency = Counter(kinds[i] for i in ids)
    fanout = Counter(target for _, status, target, _ in support.values() if status == 'contact_observed')
    findings = Counter()
    for code, a, b, _ in measurements:
        weight = 1 if code == 'penetration' else .25
        findings[a] += weight
        if not code.startswith('support_'):
            findings[b] += weight
    effort = {}
    for i in ids:
        kind = kinds[i]
        base = 4 if kind in MAJOR else .75 if kind in LIGHTWEIGHT else 1
        effort[i] = base + 1 / frequency[kind] + min(2, findings[i]) + min(2, .25 * fanout[i])
    return effort


def _zones(units, boxes, q):
    """Merge nearby units by effort-weighted average linkage, penalizing overload."""
    effort = q['effort']
    loads = {tuple(unit): sum(effort[i] for i in unit) for unit in units}
    total = sum(loads.values())
    count = min(q['max_zones'], len(units))
    if not q.get('parallel_reaudit'):
        count = min(count, max(ceil(sum(map(len, units)) / 18), ceil(total / 45)))
    if count == len(units):
        return units
    if count == 1:
        return [sorted(i for unit in units for i in unit)]
    target = total / count
    regions = q['regions']
    overlaps = {(a, b) for code, a, b, _ in q['measurements'] if code == 'surface_overlap'}
    centers = {i: tuple((a + b) / 2 for a, b in zip(lo, hi)) for i, (lo, hi) in boxes.items()}

    def distance(i, j):
        x, y, z = centers.get(i, (0, 0, 0))
        u, v, w = centers.get(j, (0, 0, 0))
        affinity = 1
        if regions.get(i) and regions[i] == regions.get(j):
            affinity = 0.25
        elif (i, j) in overlaps or (j, i) in overlaps:
            affinity = 0.5
        return (0.15 + hypot(x - u, y - v, 0.25 * (z - w))) * affinity

    distances = defaultdict(dict)
    heap = []

    def link(a, b, d):
        distances[a][b] = distances[b][a] = d
        cost = d * (1 + ((loads[a] + loads[b]) / target) ** 6)
        # Ignore rotation roundoff and break ties by stable member IDs.
        heappush(heap, (round(cost, 12), min(a, b), max(a, b)))

    for a, b in combinations(loads, 2):
        link(a, b, min(distance(i, j) for i in a for j in b))
    while len(loads) > count:
        _, a, b = heappop(heap)
        if a not in loads or b not in loads:
            continue
        ea, eb = loads.pop(a), loads.pop(b)
        merged = tuple(sorted(a + b))
        loads[merged] = ea + eb
        for other in loads:
            if other != merged:
                d = (ea * distances[other].pop(a) + eb * distances[other].pop(b)) / (ea + eb)
                link(merged, other, d)
        del distances[a], distances[b]
    # Move whole nearby assemblies until the lightest zone cannot take more
    # from the heaviest without overshooting the load difference.
    groups = [set(group) for group in sorted(loads)]
    weights = [loads[group] for group in sorted(loads)]
    while max(weights) > 1.1 * target or min(weights) < .9 * target:
        src, dst = weights.index(max(weights)), weights.index(min(weights))
        delta = weights[src] - weights[dst]
        choices = []
        for unit in units:
            if unit[0] in groups[src]:
                load = sum(effort[i] for i in unit)
                if load < delta - 1e-9:
                    d = min(distance(i, j) for i in unit for j in groups[dst])
                    choices.append((d, unit, load))
        if not choices:
            break
        _, unit, load = min(choices)
        groups[src].difference_update(unit)
        groups[dst].update(unit)
        weights[src] -= load
        weights[dst] += load
    return sorted(sorted(group) for group in groups)


def priorities(state, q, depths):
    """Advisory routing only. A depth residual may belong to a different surface."""
    tags = defaultdict(list)
    for i in q['audit']:
        tags[i].append('unresolved')
    for key, finding in state.get('concerns', {}).items():
        if finding.get('status') != 'resolved' or finding.get('resolved_on') != q['candidate']:
            for i in finding.get('object_ids') or [key]:
                tags[i].append('concern')
    for i, decisions in q['dispositions'].items():
        if any(d['status'] == 'deferred' for d in decisions.values()):
            tags[i].append('deferred')
    for code, a, b, _ in q['measurements']:
        for i in ([a] if code.startswith('support_') else [a, b]):
            tags[i].append('placement')
    for i in depths:
        tags[i].append('depth')
    for i in q.get('unreviewed', []):
        tags[i].append('missing coverage')
    return {i: ', '.join(dict.fromkeys(values)) for i, values in tags.items() if i in q['effort']}


def order_groups(groups, q, depths):
    from .repair_priorities import rank_key
    furniture = {i for unit in q['furniture_units'] for i in unit}
    penetrating = {i for code, a, b, _ in q['measurements'] if code == 'penetration' for i in (a, b)}

    flagged = q.get('priorities', {})

    def priority(group):
        members = furniture.intersection(group)
        tier = 0 if not penetrating.isdisjoint(members) else 1 if members else 2
        depth = min((rank_key(depths[i]) for i in group if i in depths), default=(float('inf'),))
        return not any(i in flagged for i in group), depth, tier

    return [sorted(g, key=lambda i: (i not in flagged, i not in depths, rank_key(depths[i]) if i in depths else ()))
            for g in sorted(groups, key=priority)]


def draft(ids, q, boxes, *, depths, open_groups=()):
    q.pop('repartitioned', None)
    units = list(_components(ids, [*q['clusters'], *open_groups]))
    return order_groups(_zones(units, boxes, q), q, depths)


def preview(q):
    effort, regions = q['effort'], q['regions']
    tail = q['groups'][q['cursor']:]
    lines = [f"PROPOSED COVERAGE — {sum(map(len, tail))} editable roots, {sum(map(bool, tail))} zones "
             f"(limit {q['max_zones']}, coordinator owns shell)"]
    for index, group in enumerate(tail, q['cursor']):
        if not group:
            continue
        counts = Counter(regions[i] for i in group if regions.get(i))
        labels = ', '.join(region[:30] for region, _ in counts.most_common(2))
        anchors = {}
        for i in sorted(group, key=lambda i: (-effort[i], len(i), i)):
            anchors.setdefault(regions.get(i) or i, i)
            if len(anchors) == 3:
                break
        load = sum(effort[i] for i in group)
        lines.append(f"{index}  {labels}  {len(group)} roots  effort {load:g}  {', '.join(anchors.values())}")
        tags = q.get('priorities', {})
        focus = [f'{i} ({tags[i]})' for i in group if i in tags]
        if focus:
            lines.append(f"   Priority ({len(focus)})  " + ', '.join(focus[:5]))
    if q.get('omissions'):
        lines.append('Possibly missing from the scene  ' + ', '.join(q['omissions'][:8]))
    lines.append(f"Choose 1..{q['max_zones']} zones. Dispatch up to {q['max_zones']} with dispatch_coverage "
                 "or merge/repartition with update_coverage(groups=...). Keep coupled targets together. "
                 "For a small room or light tail, handle one group directly without workers. "
                 "See coverage_queues[candidate] in agent_state.json.")
    return '\n' + '\n'.join(lines)


def cluster_context(q, ids):
    active = set(ids)
    return sorted(i for unit in q['clusters'] if not active.isdisjoint(unit) for i in unit if i not in active)


def _split_clusters(groups, clusters, *, include_new=False):
    location = {i: n for n, group in enumerate(groups) for i in group}
    return [unit for unit in clusters if len({location.get(i) for i in unit if include_new or i in location}) > 1]


def refresh(state, candidate, record):
    q, _ = refresh_with_owners(state, candidate, record)
    return q


def refresh_with_owners(state, candidate, record, *, dispatch_basis=None, owner_baselines=None):
    """Return the current queue and the roots that owe a decision on this refresh."""
    from .refinement_workflow import shell_ids
    revision = session.require_valid(state, candidate)
    queues = state.setdefault('coverage_queues', {})
    if episode := session.reaudit_episode(state):
        session.snapshot_queue(episode, candidate, queues.get(candidate))
    parent = revision['parent']
    existing = queues.get(candidate) if dispatch_basis is None else None
    previous = existing or queues.get(parent, {})
    basis = dispatch_basis or previous
    shell = set(shell_ids(record))
    kinds = {o['id']: diagnostic_schedule.kind(o) for o in record['objects']}
    assignment = state.get('coverage_assignment')
    if assignment and previous:
        # Follow the selected worker revision, including its additions and any rollback.
        assignment = list(previous['groups'][0])
        if not existing:
            assignment.extend(revision.get('change_report', {}).get('added_ids', []))
        state['coverage_assignment'] = assignment
    parallel = 'parallel_workers' in state
    # The single controller reviews shell roots directly. Parallel workers leave them to the coordinator.
    ids = kinds.keys() - shell if parallel or assignment else set(kinds)
    rows = state.get('object_audit', {}).get(candidate, {}).get('objects', {})
    boxes = _bounds(record, revision)
    clusters = _clusters(ids, kinds, rows, boxes)
    inventory = state.get('source_inventory', {}).get('objects', {})
    regions = {i: (entry.get('region') or '').strip() for key, entry in inventory.items()
               if entry.get('status') != 'excluded'
               for i in entry.get('model_root_ids', [key]) if i in ids}
    pairs = _issues(rows)
    before = {(code, a, b): v for code, a, b, v in basis.get('measurements', [])}
    measurements = [[*key, value] for key, value in sorted(pairs.items())]
    support = {i: _support_state(rows.get(i, {})) for i in kinds}
    audit = {i: [row['status'], row.get('reason'), row.get('checks')] for i, row in rows.items()
             if row.get('status') in ('issue', 'uncertain')}
    concerns = {key: row for key, row in state.get('concerns', {}).items()
                if row.get('origin') == 'user' and (row.get('status') != 'resolved'
                                                    or row.get('resolved_on') != candidate)}
    # Snapshot targeted concerns so an identical refresh does not undo their review.
    targets = {key: [row.get('reason'), row.get('text'), sorted(set(row.get('object_ids') or [key]) & kinds.keys())]
               for key, row in concerns.items()}
    fresh = {i for i in audit if audit[i] != basis.get('audit', {}).get(i) and i in kinds}
    fresh.update(i for key, value in targets.items() if value != basis.get('concerns', {}).get(key)
                 for i in value[2])
    prior_support = dict(basis.get('support', {}))
    prior_pairs = {}
    pair_keys = before.keys() | pairs.keys()
    for i, baseline in (owner_baselines or {}).items():
        prior_pairs[i] = baseline['measurements']
        pair_keys.update(prior_pairs[i])
        if i in baseline['support']:
            prior_support[i] = baseline['support'][i]
    fresh.update(i for i, value in support.items() if i in prior_support and _support_trigger(prior_support[i], value))
    changed = set(revision.get('change_report', {}).get('changed_ids', []))
    if not existing and dispatch_basis is None:
        for i in changed:
            decisions = previous.get('dispositions', {}).get(i, {})
            if any(d['status'] == 'deferred' for d in decisions.values()):
                fresh.add(i)
    events = set()
    residuals = {tuple(key) for key in previous.get('protected_residuals', []) if tuple(key) in pairs}
    # Compare once per distinct endpoint baseline and keep only its decisions.
    for key in pair_keys if basis else ():
        code, a, b = key
        left, right = prior_pairs.get(a, before), prior_pairs.get(b, before)
        comparisons = [(left, {a, b})] if left is right else [(left, {a}), (right, {b})]
        for baseline, endpoints in comparisons:
            # A newly detected surface below an unchanged root with no prior observed support
            # is evidence of a gap, but does not establish a loss of support.
            if (code == 'support_gap' and key not in baseline and a not in changed
                    and prior_support.get(a, [None, None])[1] in ('unknown', 'missing')):
                continue
            owners = _pair_owners(key, baseline, pairs, ids, shell, changed)
            if owners == set():
                residuals.add(key)
                events.add(key)
            elif owners and (retained := owners & endpoints):
                fresh.update(retained)
                events.add(key)
    cursor = previous.get('cursor', 0)
    prior_groups = previous.get('groups', [])
    if parallel and (cursor or dispatch_basis is not None):
        if not existing and dispatch_basis is None:
            fresh.update(changed)
        # A new support link affects its endpoints, not the other objects on that support.
        for unit in [ids] if dispatch_basis is not None else clusters:
            for i in unit:
                status, target = support[i][1:3]
                if status == 'contact_observed' and target in unit:
                    for endpoint in (i, target):
                        baseline = (owner_baselines or {}).get(endpoint, basis)
                        if baseline['support'].get(i, [])[1:3] != [status, target]:
                            fresh.add(endpoint)
    fresh.intersection_update(assignment or ids)
    splits = []
    # After a merge, already reviewed siblings can stay closed as context.
    whole_units = parallel and dispatch_basis is None and cursor == 0 and len(session.initialize(state)['episodes']) <= 1
    if previous.get('clusters') != clusters:
        splits = _split_clusters(prior_groups if whole_units else prior_groups[cursor:], clusters, include_new=whole_units)
    if whole_units:
        # Observed support can join previously separate zones without creating an audit issue.
        for unit in splits:
            fresh.update(unit)
        expand_units(fresh, clusters)
    closed = {i for group in prior_groups[:cursor] for i in group}
    groups = [[i for i in group if i in ids and (n >= cursor or i not in fresh)]
              for n, group in enumerate(prior_groups)]
    dispositions = {i: decisions if existing else {
        issue: dict(d, candidate=candidate, inherited_from=parent) for issue, d in decisions.items()}
        for i, decisions in previous.get('dispositions', {}).items() if i in ids}
    q = dict(candidate=candidate, max_zones=state.get('parallel_workers', DEFAULT_PARALLEL_WORKERS),
             excluded_shell_ids=sorted(shell - ids),
             clusters=clusters, regions=regions, effort=_efforts(ids, kinds, measurements, support),
             working_parent=previous.get('working_parent', candidate),
             reopened_episode=previous.get('reopened_episode'),
             required_roots=previous.get('required_roots', []),
             last_closed_episode=previous.get('last_closed_episode'),
             closed_episodes={i: ep for i, ep in previous.get('closed_episodes', {}).items() if i in ids},
             groups=groups, cursor=cursor, dispositions=dispositions, measurements=measurements,
             support=support, audit=audit, concerns=targets, protected_residuals=sorted(map(list, residuals)),
             needs_decision=sorted((set(previous.get('needs_decision', [])) & ids) | fresh),
             reopened=sorted((set(previous.get('reopened', [])) & ids) | (closed & fresh)))
    major = {i for i in ids if kinds[i] in diagnostic_schedule.FURNITURE}
    q['furniture_units'] = [unit for unit in q['clusters'] if not major.isdisjoint(unit)]
    assigned = {i for group in groups for i in group}
    new = ids - assigned
    if assignment:
        q['groups'] = [list(assignment)]
        q['cursor'] = int(bool(cursor) and all(
            i in dispositions and i not in q['needs_decision'] for i in assignment))
    else:
        from .repair_priorities import routed
        depths = routed(state, candidate)
        q['parallel_reaudit'] = previous.get('parallel_reaudit', False)
        q['unreviewed'] = sorted(set(previous.get('unreviewed', [])) & (ids - closed))
        q['priorities'] = priorities(state, q, depths)
        tail = groups[cursor:]
        changed_draft = parallel and (previous.get('regions') != regions or previous.get('max_zones') != q['max_zones'])
        if new or changed_draft or splits:
            groups[cursor:] = draft(new.union(*tail), q, boxes, depths=depths)
        elif previous.get('repartitioned'):
            q['repartitioned'] = True
        elif depths or q['priorities'] != previous.get('priorities'):
            groups[cursor:] = order_groups(tail, q, depths)
    # Keep the displayed seams across identical refreshes, including after a repartition.
    if existing and before == pairs:
        q['seams'] = existing['seams']
    else:
        q['seams'] = []
        old_groups = basis.get('groups', [])
        old_locations = {i: n for n, group in enumerate(old_groups) for i in group}
        use_current_indices = existing is not None or old_groups != previous.get('groups', [])
        locations = {i: n for n, group in enumerate(groups) for i in group}
        for code, a, b in sorted(events):
            if code.startswith('support_'):
                continue
            known = a in old_locations and b in old_locations
            indices = old_locations if known else locations
            if a not in indices or b not in indices or indices[a] == indices[b]:
                continue
            q['seams'].append(dict(code=code, endpoints=[a, b], groups=[indices[a], indices[b]],
                                   group_revision=candidate if use_current_indices or not known else parent,
                                   before_m=before.get((code, a, b)), after_m=pairs[code, a, b]))
    if not assignment:
        remap_seams(q)
    _skip_empty(q)
    q['omissions'] = [identity for identity, entry in sorted(inventory.items())
                      if entry.get('status') != 'excluded' and kinds.keys().isdisjoint(entry.get('model_root_ids', [identity]))]
    queues[candidate] = q
    session.ensure_reopened(state, candidate)
    return q, fresh


def remap_seams(q):
    locations = {i: n for n, group in enumerate(q['groups']) for i in group}
    for seam in q['seams']:
        if seam['group_revision'] == q['candidate']:
            seam['groups'] = [locations[i] for i in seam['endpoints']]


def _skip_empty(q):
    while q['cursor'] < len(q['groups']) and not q['groups'][q['cursor']]:
        q['cursor'] += 1


def current(q):
    return q['groups'][q['cursor']] if q['cursor'] < len(q['groups']) else []


def remaining(q):
    needs_decision = set(q['needs_decision'])
    return {i for group in q['groups'][q['cursor']:] for i in group
            if i not in q['dispositions'] or i in needs_decision}


def single_group(groups):
    return sum(bool(group) for group in groups) <= 1


def update(state, q, request, *, parallel=False):
    session.ensure_reopened(state, q['candidate'])
    groups = request.get('groups')
    if groups is not None:
        tail = [i for group in q['groups'][q['cursor']:] for i in group]
        if (not isinstance(groups, list) or any(not isinstance(g, list) or not g for g in groups)
                or sorted(i for g in groups for i in g) != sorted(tail)):
            raise ValueError('Repartition all remaining assigned IDs exactly once')
        max_zones = q['max_zones']
        if parallel and (len(groups) > max_zones or _split_clusters(groups, q['clusters'])):
            raise ValueError(f'Use at most {max_zones} zones and keep coupled objects together')
    proposed = groups if groups is not None else q['groups'][q['cursor']:]
    if parallel and request.get('close') and not single_group(proposed):
        raise ValueError('Merge remaining zones into one group for direct closure or dispatch coverage')
    assigned = proposed[0] if proposed else []
    pending = {}
    for row in request.get('dispositions', []):
        i = row['id']
        if i not in assigned or row['status'] not in ('fixed', 'accepted', 'deferred'):
            raise ValueError('Use an assigned ID and fixed, accepted or deferred')
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ('reason', 'issue')):
            raise ValueError('Identify the specific issue or pair and explain the disposition')
        pending.setdefault(i, {})[row['issue']] = dict(
            id=i, status=row['status'], issue=row['issue'], reason=row['reason'],
            candidate=q['candidate'], recorded_on=q['candidate'])
    if groups is not None:
        q['groups'][q['cursor']:] = groups
        if parallel:
            q['repartitioned'] = True
        if not state.get('coverage_assignment'):
            remap_seams(q)
    for i, decisions in pending.items():
        q['dispositions'].setdefault(i, {}).update(decisions)
    q['needs_decision'] = [i for i in q['needs_decision'] if i not in pending]
    if request.get('close') and current(q):
        missing = [i for i in current(q) if i not in q['dispositions'] or i in q['needs_decision']]
        if missing:
            return dict(status='missing_dispositions', missing_ids=missing)
        session.select(state, q['candidate'], 'Retain verified revision at coverage group boundary')
        q['working_parent'] = q['candidate']
        q['last_closed_episode'] = session.initialize(state)['active_episode']
        q['closed_episodes'].update(dict.fromkeys(current(q), q['last_closed_episode']))
        q['cursor'] += 1
        _skip_empty(q)
    return dict(status='coverage_updated', cursor=q['cursor'], assigned=current(q))


def findings(q):
    rows = []
    for i, decisions in q.get('dispositions', {}).items():
        deferred = [d for d in decisions.values() if d['status'] == 'deferred']
        if deferred:
            rows.append(dict(kind='coverage', id=i, status='deferred', issues=deferred))
    rows.extend(dict(kind='coverage', id=a, status='protected_residual', code=code, endpoints=[a, b])
                for code, a, b in q.get('protected_residuals', []))
    return rows + [dict(kind='omission', id=i, status='possibly_missing', reason='No mapped modeled root')
                   for i in q.get('omissions', [])]


def report(q):
    return dict(candidate=q.get('candidate'), working_parent=q.get('working_parent'), cursor=q.get('cursor', 0), groups=q.get('groups', []),
                dispositions=q.get('dispositions', {}), cross_group_pairs=q.get('seams', []),
                unprocessed=[i for g in q.get('groups', []) for i in g if i not in q['dispositions'] or i in q['needs_decision']])


def packet(q, rows, *, parallel=False):
    ids = current(q)
    if parallel:
        remaining_ids = remaining(q)
        return dict(cursor=q['cursor'], group_count=len(q['groups']), assigned=ids,
                    remaining_root_count=len(remaining_ids), direct_close=single_group(q['groups'][q['cursor']:]),
                    read_only_cluster_ids=cluster_context(q, ids),
                    working_parent=q['working_parent'], cross_group_pairs=q['seams'],
                    reopened_ids=sorted(remaining_ids.intersection(q.get('reopened', []))))
    details = {}
    for i in ids:
        row = rows.get(i, {})
        placement = row.get('placement', {})
        details[i] = dict(status=row.get('status', 'pending'), reason=row.get('reason'),
                          placement=placement, disposition=q['dispositions'].get(i))
        if i in q['needs_decision']:
            details[i]['needs_decision'] = True
        if i in q.get('priorities', {}):
            details[i]['priority'] = q['priorities'][i]
    return dict(cursor=q['cursor'], group_count=len(q['groups']), assigned=details,
                working_parent=q['working_parent'], cross_group_pairs=q['seams'])
