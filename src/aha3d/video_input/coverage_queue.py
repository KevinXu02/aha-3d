"""Revision-local scheduling for geometry coverage."""
from collections import defaultdict
from itertools import combinations
from math import dist
from pathlib import Path

from aha3d.io import read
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


def _is_shelf(obj):
    return obj.get('semantic_class', '').lower().split('/')[-1] in ('shelf', 'shelving')


def _fixed_support(obj):
    label = obj.get('semantic_class', '')
    return shell_fit.kind(label) in ('wall', 'floor') or _is_shelf(obj)


def _needs_attention(obj, row):
    placement = row.get('placement', {})
    return (row.get('status') != 'supported' or (placement.get('contacts') and not _fixed_support(obj))
            or placement.get('availability') != 'available'
            or (placement.get('support') or {}).get('status') not in ('contact_observed', 'not_applicable'))


def _editable_pair(objects, rows, a, b):
    return not any(_fixed_support(objects[i]) and rows.get(i, {}).get('status') != 'issue' for i in (a, b))


GROUP_SIZE = 30
SMALL_FURNITURE_MAX = 3
FURNITURE_GROUP_SIZE = 6
MAX_FURNITURE_MERGE_DIST_M = 2.5
REOPEN_TOLERANCE_M = 0.003
SEAT_KINDS = frozenset(('chair', 'armchair', 'sofa', 'couch', 'bench', 'stool'))
SEAT_SOFT_SUFFIXES = frozenset(('pad', 'cushion', 'pillow', 'throw', 'blanket', 'bolster'))
ARCHITECTURAL_HUB_KINDS = frozenset((
    'baseboard', 'baseboards',
    'trim', 'architectural_trim',
    'molding', 'crown_molding',
    'doorframe', 'door_frame', 'door_casing', 'doorway',
    'window', 'window_trim', 'window_frame',
    'beam', 'soffit',
))


def _is_structural_hub(obj):
    label = obj.get('semantic_class') or ''
    kind = label.strip('/').split('/')[-1].lower().replace(' ', '_')
    return shell_fit.kind(label) is not None or kind in ARCHITECTURAL_HUB_KINDS


def _pair_owners(key, before, after, objects, changed):
    """A current issue has two witnesses, but a residual needs only one decision."""
    if key not in after:
        return None
    code, a, b = key
    endpoints = objects.keys() & ({a} if code.startswith('support_') else {a, b})
    if key not in before:
        if code == 'surface_overlap':
            editable = {i for i in endpoints if not shell_fit.kind(objects[i].get('semantic_class', ''))}
            if moved := editable & changed:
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
    editable = {i for i in endpoints if not shell_fit.kind(objects[i].get('semantic_class', ''))}
    if not editable:
        return set()
    moved = editable & changed
    return moved if len(moved) == 1 else {min(editable)}


def _support_trigger(before, after):
    availability = {'available': 2, 'partial': 1}
    return (availability.get(before[0], 0) > availability.get(after[0], 0)
            or before[1] in ('contact_observed', 'overlap') and after[1] in ('unknown', 'missing'))


def _centers(record, revision):
    """World centers for spatial grouping and ordering within a container."""
    boxes = {i: b['after'] for i, b in revision.get('change_report', {}).get('world_aabbs', {}).items() if b.get('after')}
    summary = Path(record['scene']).with_name('scene_summary.json')
    if not boxes and summary.is_file():
        for view in read(summary)['views']:
            for row in view['roots']:
                boxes.setdefault(row['id'], [row['bbox_min'], row['bbox_max']])
    return {i: tuple((a + b) / 2 for a, b in zip(lo, hi)) for i, (lo, hi) in boxes.items()}


def connected_components(ids, neighbors, *, key):
    """Return connected units in deterministic root order."""
    units = []
    unseen = set(ids)
    for i in sorted(ids, key=key):
        if i not in unseen:
            continue
        unit, stack = [], [i]
        unseen.remove(i)
        while stack:
            root = stack.pop()
            unit.append(root)
            adjacent = neighbors[root] & unseen
            unseen.difference_update(adjacent)
            stack.extend(sorted(adjacent))
        units.append(sorted(unit, key=key))
    return units


def _longest_floor_axis(points):
    return max((0, 1), key=lambda k: max(p[k] for p in points) - min(p[k] for p in points))


def split_large(unit, centers=None):
    """Balanced floor-axis slices of a component larger than GROUP_SIZE."""
    if len(unit) <= GROUP_SIZE:
        return [list(unit)]
    known = [centers[i] for i in unit if centers and i in centers]
    if len(known) > 1:
        axis = _longest_floor_axis(known)
        unit = sorted(unit, key=lambda i: (i not in centers, centers.get(i, (0, 0))[axis], i))
    count = -(-len(unit) // GROUP_SIZE)
    size = -(-len(unit) // count)
    return [list(unit[k:k + size]) for k in range(0, len(unit), size)]


def _penetrations(ids, objects, rows, pairs):
    neighbors = defaultdict(set)
    for code, a, b in pairs:
        if code == 'penetration' and a in ids and b in ids and _editable_pair(objects, rows, a, b):
            neighbors[a].add(b)
            neighbors[b].add(a)
    return neighbors


def penetration_roots(objects, rows, pairs):
    editable = {i for i in objects if not shell_fit.kind(objects[i].get('semantic_class', ''))}
    return set(_penetrations(editable, objects, rows, pairs))


def furniture_units(objects, rows, pairs):
    kinds = {i: diagnostic_schedule.kind(obj) for i, obj in objects.items()
             if not _is_structural_hub(obj)}
    major = {i for i, kind in kinds.items() if kind in diagnostic_schedule.FURNITURE}
    if not major:
        return []
    neighbors = _penetrations(kinds, objects, rows, pairs)
    seats = {i for i in major if kinds[i] in SEAT_KINDS}
    soft = {i for i, kind in kinds.items() if kind.split('_')[-1] in SEAT_SOFT_SUFFIXES}
    seat_furnishings = seats | soft
    soft_links = defaultdict(set)
    seat_supports = {}
    for i in seat_furnishings:
        placement = rows.get(i, {}).get('placement', {})
        support = (placement.get('support') or {}).get('target')
        if i in soft and support in seats:
            seat_supports[i] = support
        partners = {c['partner'] for c in placement.get('contacts', [])}
        partners.add(support)
        partners.discard(i)
        for partner in partners & (soft if i in seats else seat_furnishings):
            soft_links[i].add(partner)
            soft_links[partner].add(i)

    frontier = sorted(seats)
    owner = {seat: seat for seat in seats}
    while frontier:
        next_frontier = []
        for node in frontier:
            for partner in sorted(soft_links[node] & soft):
                # Reserve directly supported items for their seat in the first wave.
                if partner in owner or seat_supports.get(partner, node) != node:
                    continue
                owner[partner] = owner[node]
                neighbors[node].add(partner)
                neighbors[partner].add(node)
                next_frontier.append(partner)
        frontier = sorted(next_frontier, key=lambda node: (node, owner[node]))

    return [unit for unit in connected_components(major | neighbors.keys(), neighbors, key=str)
            if not major.isdisjoint(unit)]


def _floor_center(unit, centers):
    known = [center for i in unit if (center := centers.get(i)) is not None]
    return tuple(sum(c[k] for c in known) / len(known) for k in (0, 1)) if known else None


def _pack_furniture(units, centers, penetrations, full_units, kinds=None):
    """Pack small same-tier non-seat furniture units with bounded floor distances."""
    seats = {i for i, kind in (kinds or {}).items() if kind in SEAT_KINDS}
    sizes = {i: len(unit) for unit in full_units for i in unit}
    original_units = {i: index for index, unit in enumerate(full_units) for i in unit}
    focused, packed, positions, cluster_centers, owners = [], {}, {}, {}, {}
    tiers = defaultdict(list)
    for unit in sorted(map(sorted, units)):
        # Keep seats, fragments of large units and mixed repair assignments focused.
        if (not seats.isdisjoint(unit) or len(unit) > SMALL_FURNITURE_MAX
                or any(i not in sizes or sizes[i] > SMALL_FURNITURE_MAX for i in unit)
                or len({original_units[i] for i in unit}) > 1
                or (center := _floor_center(unit, centers)) is None):
            focused.append(unit)
            continue
        anchor = unit[0]
        tiers[not penetrations.isdisjoint(unit)].append(anchor)
        packed[anchor] = unit
        positions[anchor] = center
        cluster_centers[anchor] = [center]
        owners.update(dict.fromkeys(unit, anchor))

    # Try nearest pairs first, breaking ties by root IDs.
    for anchors in tiers.values():
        for distance, a, b in sorted((dist(positions[a], positions[b]), a, b) for a, b in combinations(anchors, 2)):
            if distance > MAX_FURNITURE_MERGE_DIST_M:
                break
            left, right = owners[a], owners[b]
            if (left != right and len(packed[left]) + len(packed[right]) <= FURNITURE_GROUP_SIZE
                    and all(dist(p, q) <= MAX_FURNITURE_MERGE_DIST_M
                            for p in cluster_centers[left] for q in cluster_centers[right])):
                merged = packed.pop(right)
                packed[left].extend(merged)
                cluster_centers[left].extend(cluster_centers.pop(right))
                owners.update(dict.fromkeys(merged, left))
    return sorted([*focused, *packed.values()], key=min)


def order_groups(groups, units, penetrations, depths):
    from .repair_priorities import rank_key
    furniture = {i for unit in units for i in unit}

    def priority(group):
        members = furniture.intersection(group)
        tier = 0 if not penetrations.isdisjoint(members) else 1 if members else 2
        return tier, min((rank_key(depths[i]) for i in group if i in depths), default=(float('inf'),))

    return sorted(groups, key=priority)


def _draft(ids, objects, rows, centers, pairs, prior_groups, *, furniture=None, depths=None):
    """Split editable units into focused furniture groups and compact clutter regions."""
    if furniture is None:
        furniture = furniture_units(objects, rows, pairs)
    penetrating = penetration_roots(objects, rows, pairs)
    pending_units = [members for unit in furniture if (members := [i for i in unit if i in ids])]
    kinds = {i: diagnostic_schedule.kind(objects[i]) for unit in pending_units for i in unit}
    focused = [piece for unit in _pack_furniture(pending_units, centers, penetrating, furniture, kinds)
               for piece in split_large(unit, centers)]
    ids = set(ids).difference(i for group in focused for i in group)
    neighbors = _penetrations(ids, objects, rows, pairs)
    last = max(prior_groups.values(), default=-1) + 1

    clutter_penetrations = set(neighbors)

    def priority(i):
        return (prior_groups.get(i, last), i not in clutter_penetrations, rows.get(i, {}).get('status') != 'issue',
                objects[i].get('semantic_class', ''), i)

    supports = {i: (row.get('placement', {}).get('support') or {}).get('target') for i, row in rows.items()}

    def container(i):
        seen = {i}
        root = i
        while (target := supports.get(root)) in objects and not shell_fit.kind(objects[target].get('semantic_class', '')):
            if target in seen:
                return None
            seen.add(target)
            root = target
            if _is_shelf(objects[root]):
                break
        return root if root != i else None

    roots = {i: container(i) for i in ids}

    # Keep editable penetration components atomic (only splitting if a component itself exceeds GROUP_SIZE).
    units = [piece for unit in connected_components(ids, neighbors, key=priority)
             for piece in split_large(unit, centers)]

    # Couple editable clutter across containers without treating fixed supports as shared links.
    unit_of = {i: idx for idx, unit in enumerate(units) for i in unit}
    coupled = defaultdict(set)
    for i, idx in unit_of.items():
        if _fixed_support(objects[i]):
            continue
        sup = supports.get(i)
        if sup in unit_of and unit_of[sup] != idx and not _fixed_support(objects[sup]):
            coupled[idx].add(unit_of[sup])
            coupled[unit_of[sup]].add(idx)
        for contact in rows.get(i, {}).get('placement', {}).get('contacts', ()):
            partner = contact.get('partner')
            if partner in unit_of and unit_of[partner] != idx and not _fixed_support(objects[partner]):
                coupled[idx].add(unit_of[partner])
                coupled[unit_of[partner]].add(idx)
    coupled_units = []
    for idxs in connected_components(range(len(units)), coupled, key=lambda idx: priority(units[idx][0])):
        if len(idxs) > 1 and sum(len(units[idx]) for idx in idxs) <= GROUP_SIZE:
            coupled_units.append(sorted((i for idx in idxs for i in units[idx]), key=priority))
        else:
            coupled_units.extend(units[idx] for idx in idxs)

    # Keep cross-container units in the spatial draft.
    containers = defaultdict(list)
    spatial = []
    for unit in coupled_units:
        targets = {roots[i] for i in unit}
        target = next(iter(targets)) if len(targets) == 1 else None
        if target is not None:
            containers[target].append(unit)
        else:
            spatial.append(unit)
    container_groups = []
    for target, components in containers.items():
        if sum(map(len, components)) <= GROUP_SIZE:
            spatial.append([i for unit in components for i in unit])
            continue
        # Keep small multi-hop sub-stacks together, while unpacking oversized stacks back to atomic penetration units.
        unit_of = {i: idx for idx, unit in enumerate(components) for i in unit}
        stack_neighbors = defaultdict(set)
        for i, idx in unit_of.items():
            sup = supports.get(i)
            if sup != target and sup in unit_of and unit_of[sup] != idx:
                stack_neighbors[idx].add(unit_of[sup])
                stack_neighbors[unit_of[sup]].add(idx)
        packable = []
        for idxs in connected_components(range(len(components)), stack_neighbors, key=lambda idx: priority(components[idx][0])):
            merged = sorted((i for idx in idxs for i in components[idx]), key=priority)
            if len(merged) <= GROUP_SIZE:
                packable.append(merged)
            else:
                packable.extend(components[idx] for idx in idxs)
        group = []
        positions = [(unit, _floor_center(unit, centers)) for unit in packable]
        known = [p for _, p in positions if p is not None]
        axis = _longest_floor_axis(known) if known else 0
        positions.sort(key=lambda row: (row[1][axis] if row[1] is not None else float('inf'), row[0]))
        for unit, _ in positions:
            if group and len(group) + len(unit) > GROUP_SIZE:
                container_groups.append(group)
                group = []
            group.extend(unit)
        container_groups.append(group)
    units = spatial

    def split(part):
        # Recursive proportional cut along the longer floor axis into ceil(n/GROUP_SIZE) regions.
        total = sum(len(u) for u, _ in part)
        if len(part) == 1 or total <= GROUP_SIZE:
            return [part]
        regions = -(-total // GROUP_SIZE)
        axis = _longest_floor_axis([p for _, p in part])
        part = sorted(part, key=lambda row: (row[1][axis], row[0]))
        half, count, cut = total * (regions // 2) / regions, 0, 1
        for n, (unit, _) in enumerate(part[:-1], 1):
            count += len(unit)
            cut = n
            if count >= half:
                break
        return split(part[:cut]) + split(part[cut:])

    positions = [(unit, _floor_center(unit, centers)) for unit in units]
    located = [(u, p) for u, p in positions if p is not None]
    regions = split(located) if located else []
    groups = [[i for u, _ in region for i in u] for region in regions]
    loose = []
    for unit in (u for u, p in positions if p is None):
        if not loose or len(loose[-1]) + len(unit) > GROUP_SIZE:
            loose.append([])
        loose[-1].extend(unit)
    groups += loose + container_groups
    focused.sort(key=lambda g: min(map(priority, g)))
    drafted = focused + sorted((sorted(g, key=priority) for g in groups if g), key=lambda g: min(map(priority, g)))
    return order_groups(drafted, furniture, penetrating, depths or {})


def refresh(state, candidate, record):
    q, _ = refresh_with_owners(state, candidate, record)
    return q


def refresh_with_owners(state, candidate, record, *, dispatch_basis=None, owner_baselines=None):
    """Return the current queue and the roots that owe a decision on this refresh."""
    revision = session.require_valid(state, candidate)
    queues = state.setdefault('coverage_queues', {})
    parent = revision['parent']
    existing = queues.get(candidate) if dispatch_basis is None else None
    previous = existing or queues.get(parent, {})
    basis = dispatch_basis or previous
    objects = {o['id']: o for o in record['objects']}
    rows = state.get('object_audit', {}).get(candidate, {}).get('objects', {})
    pairs = _issues(rows)
    before = {(code, a, b): v for code, a, b, v in basis.get('measurements', [])}
    measurements = [[*key, value] for key, value in sorted(pairs.items())]
    support = {i: _support_state(rows.get(i, {})) for i in objects}
    audit = {i: [row['status'], row.get('reason'), row.get('checks')] for i, row in rows.items()
             if row.get('status') in ('issue', 'uncertain')}
    concerns = {key: row for key, row in state.get('concerns', {}).items()
                if row.get('origin') == 'user' and (row.get('status') != 'resolved'
                                                    or row.get('resolved_on') != candidate)}
    # Snapshot targeted concerns so an identical refresh does not undo their review.
    targets = {key: [row.get('reason'), row.get('text'), sorted(set(row.get('object_ids') or [key]) & objects.keys())]
               for key, row in concerns.items()}
    fresh = {i for i in audit if audit[i] != basis.get('audit', {}).get(i) and i in objects}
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
            owners = _pair_owners(key, baseline, pairs, objects, changed)
            if owners == set():
                residuals.add(key)
                events.add(key)
            elif owners and (retained := owners & endpoints):
                fresh.update(retained)
                events.add(key)
    assignment = state.get('coverage_assignment')
    if assignment:
        fresh.intersection_update(assignment)
    cursor = previous.get('cursor', 0)
    closed = {i for group in previous.get('groups', [])[:cursor] for i in group}
    groups = [[i for i in group if i in objects and (n >= cursor or i not in fresh)]
              for n, group in enumerate(previous.get('groups', []))]
    dispositions = {i: decisions if existing else {
        issue: dict(d, candidate=candidate, inherited_from=parent) for issue, d in decisions.items()}
        for i, decisions in previous.get('dispositions', {}).items() if i in objects}
    q = dict(candidate=candidate, working_parent=previous.get('working_parent', candidate),
             last_closed_episode=previous.get('last_closed_episode'),
             closed_episodes={i: ep for i, ep in previous.get('closed_episodes', {}).items() if i in objects},
             groups=groups, cursor=cursor, dispositions=dispositions, measurements=measurements,
             support=support, audit=audit, concerns=targets, protected_residuals=sorted(map(list, residuals)),
             needs_decision=sorted((set(previous.get('needs_decision', [])) & objects.keys()) | fresh),
             reopened=sorted((set(previous.get('reopened', [])) & objects.keys()) | (closed & fresh)))
    q['furniture_units'] = furniture_units(objects, rows, pairs)
    furniture = {i for unit in q['furniture_units'] for i in unit}
    furniture_changed = previous.get('furniture_units', []) != q['furniture_units']
    assigned = {i for group in groups for i in group}
    new = {i for i in objects.keys() - assigned if i in fresh or i in furniture or _needs_attention(objects[i], rows.get(i, {}))}
    if assignment:
        q['groups'] = [list(assignment)]
        q['cursor'] = int(bool(cursor) and all(
            i in dispositions and i not in q['needs_decision'] for i in assignment))
    elif new or fresh or furniture_changed:
        preferred = {i: n for n, group in enumerate(groups[cursor:]) for i in group}
        split = any(code == 'penetration' and a in preferred and b in preferred
                    and preferred[a] != preferred[b] and _editable_pair(objects, rows, a, b)
                    for code, a, b in pairs)
        if new or split or furniture_changed:
            groups[cursor:] = _draft(set(preferred) | new, objects, rows, _centers(record, revision), pairs, preferred,
                                     furniture=q['furniture_units'])

    if not assignment:
        from .repair_priorities import routed
        depths = routed(state, candidate)
        if depths:
            tail = groups[cursor:]
            groups[cursor:] = order_groups(tail, q['furniture_units'], penetration_roots(objects, rows, pairs), depths)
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
    q['omissions'] = [identity for identity, entry in sorted(state.get('source_inventory', {}).get('objects', {}).items())
                      if entry.get('status') != 'excluded' and objects.keys().isdisjoint(entry.get('model_root_ids', [identity]))]
    queues[candidate] = q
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


def small_tail(q):
    return sum(bool(group) for group in q['groups'][q['cursor']:]) <= 1 or len(remaining(q)) <= 15


def update(state, q, request, *, parallel=False):
    assigned = current(q)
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
    groups = request.get('groups')
    if groups is not None:
        tail = [i for group in q['groups'][q['cursor']:] for i in group]
        if (not isinstance(groups, list) or any(not isinstance(g, list) or not g for g in groups)
                or sorted(i for g in groups for i in g) != sorted(tail)):
            raise ValueError('Repartition all remaining assigned IDs exactly once')
        if parallel and any(len(g) > GROUP_SIZE for g in groups):
            raise ValueError(f'Parallel coverage groups may contain at most {GROUP_SIZE} roots')
    proposed = dict(q, groups=q['groups'][:q['cursor']] + groups) if groups is not None else q
    if parallel and request.get('close') and not small_tail(proposed):
        raise ValueError('Dispatch coverage until one open group or at most 15 unprocessed roots remain')
    if groups is not None:
        q['groups'][q['cursor']:] = groups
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
                    remaining_root_count=len(remaining_ids), direct_close=small_tail(q),
                    working_parent=q['working_parent'], cross_group_pairs=q['seams'],
                    reopened_ids=sorted(remaining_ids.intersection(q.get('reopened', []))))
    details = {}
    for i in ids:
        row = rows.get(i, {})
        placement = row.get('placement', {})
        details[i] = dict(status=row.get('status', 'pending'), reason=row.get('reason'),
                          placement=placement, disposition=q['dispositions'].get(i))
    return dict(cursor=q['cursor'], group_count=len(q['groups']), assigned=details,
                working_parent=q['working_parent'], cross_group_pairs=q['seams'])
