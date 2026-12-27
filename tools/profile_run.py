#!/usr/bin/env python3
"""Build deterministic, aggregate-only reports from an offline AHA-3D run."""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from statistics import median, quantiles
import tempfile


ALLOWLISTED_BASENAMES = {
    'thread.json', 'gpu_broker_events.jsonl', 'all_result.json',
    'geometry_result.json', 'appearance_result.json', 'materials_result.json', 'minimum_result.json',
}
TOKEN_KEYS = ('total_tokens', 'input_tokens', 'cached_input_tokens', 'output_tokens',
              'reasoning_output_tokens', 'uncached_input_tokens')
LATENCIES = ('total_s', 'non_tool_wall_s', 'tool_wall_s', 'first_output_s', 'first_text_delta_s')
_MODEL_RE = re.compile(r'^[A-Za-z0-9._:/-]{1,160}$')
_SHORT_ENUM_RE = re.compile(r'^[A-Za-z0-9_.-]{1,48}$')
_BOOT_ID_RE = re.compile(r'^[0-9a-fA-F-]{8,64}$')
_WAVE_RE = re.compile(r'^\d{3}_dispatch_coverage$', re.ASCII)


def _raise_walk_error(err):
    raise err


def _inventory(root, out_json, out_md, diagnostics):
    # Only the two literal root paths are replaceable. Never resolve these exemptions.
    OWN_DEFAULT_EXACT_PATHS = {root / 'profile_summary.json', root / 'PROFILE.md'}
    protected_reals, protected_identities, forbidden_identities = set(), set(), set()
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_raise_walk_error):
        directory = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if not (directory / d).is_symlink())
        for name in sorted(filenames):
            path = directory / name
            if path.is_symlink():
                continue
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode):
                continue
            ident = st.st_dev, st.st_ino
            if path not in OWN_DEFAULT_EXACT_PATHS:
                protected_reals.add(str(path))
                protected_identities.add(ident)
            is_excluded = name not in ALLOWLISTED_BASENAMES or 'rollouts' in path.relative_to(root).parts
            if is_excluded:
                forbidden_identities.add(ident)
            else:
                candidates.append((path, ident, name))

    if out_json.is_symlink() or out_md.is_symlink():
        raise ValueError('output paths must not be symlinks')
    if os.path.realpath(out_json) == os.path.realpath(out_md) or (
            out_json.exists() and out_md.exists() and os.path.samefile(out_json, out_md)):
        raise ValueError('JSON and Markdown outputs must be distinct')
    for path in (out_json, out_md):
        if os.path.realpath(path) in protected_reals:
            raise ValueError('output would overwrite a run input')
        if path.exists():
            st = os.lstat(path)
            if (st.st_dev, st.st_ino) in protected_identities or not stat.S_ISREG(st.st_mode):
                raise ValueError('output aliases a run input or is not a regular file')

    inputs = []
    for path, ident, name in candidates:
        if ident in forbidden_identities:
            diagnostics['skipped_hardlink_inputs'] += 1
        else:
            inputs.append((path, name))
    return sorted(inputs)


def _finite(x):
    return type(x) in (int, float) and abs(x) <= sys.float_info.max


def _number(x):
    return _finite(x) and x >= 0


def _integer(x):
    return type(x) is int


def _count(x):
    return _integer(x) and x >= 0


def _boolean(x):
    return type(x) is bool


def _enum(*values):
    return lambda x: isinstance(x, str) and x in values


def _matches(pattern):
    return lambda x: isinstance(x, str) and pattern.fullmatch(x) is not None


_short = _matches(_SHORT_ENUM_RE)
_model = _matches(_MODEL_RE)
_boot = _matches(_BOOT_ID_RE)
_THREAD = dict(harness=_short, model=_model, effort=_short,
               transport=_enum('acp', 'app-server', 'tool', 'exec'))
_ATTEMPT = dict(completed=_boolean, usage_incomplete=_boolean, usage_status=_short, images=_count, model=_model)
_TIMING = {
    **dict.fromkeys((*LATENCIES, 'first_event_s', 'first_activity_s', 'command_duration_s',
                     'started_mono', 'ended_mono', 'started_unix', 'ended_unix'), _number),
    **dict.fromkeys(('command_count', 'image_view_count', 'other_tool_count', 'error_event_count',
                     'unfinished_tool_count', 'pid'), _count),
    'boot_id': _boot, 'tool_intervals_truncated': _boolean,
}
_HEALTH = dict(provider_transport=_enum('https_fallback_observed', 'unknown'), fallback_signature_count=_count,
               fallback_observed_in_interval=_boolean, fallback_previously_observed=_boolean,
               stderr_scan_complete=_boolean, attribution=_enum('attempt_interval'))
_BROKER = dict(ts_mono=_number, ts_wall=_number,
               event=_enum('grant', 'release', 'busy', 'error', 'wait', 'timeout', 'acquire'),
               seq=_integer, kind=_short, priority=_integer, gpu=_count, mode=_short,
               wait_s=_number, hold_s=_number, boot_id=_boot)
# Only known status values may be displayed. Even short strings can contain private identifiers.
_RESULT_STATUS = dict(status=_enum('ok', 'completed_G', 'partial_G', 'no_candidate', 'finalized'))
_RESULT_ACCOUNTING = dict(accounting_status=_enum('measured', 'reported', 'partial', 'unavailable'),
                          accounting_available=_boolean)


def _project(row, schema):
    if not isinstance(row, dict):
        return {}
    return {k: row[k] for k, valid in schema.items() if k in row and valid(row[k])}


def _objects(rows):
    if isinstance(rows, list):
        yield from (row for row in rows if isinstance(row, dict))


def _usage(raw):
    if not isinstance(raw, dict):
        return {}
    # Only omitted uncached counts can be derived. Keep invalid counts explicitly unknown.
    return {k: raw[k] if _count(raw[k]) else None for k in TOKEN_KEYS if k in raw}


def _thread(row):
    thread = _project(row, _THREAD)
    thread['calls'] = []
    for raw_call in _objects(row.get('calls')):
        call = _project(raw_call, {'status': _short})
        call['attempts'] = []
        for raw in _objects(raw_call.get('attempts')):
            attempt = _project(raw, _ATTEMPT)
            attempt.update(_project(raw.get('settings'), {'model': _model}))
            attempt['usage'] = _usage(raw.get('usage'))
            if isinstance(raw.get('transport_health'), dict):
                attempt['transport_health'] = _project(raw['transport_health'], _HEALTH)
            timing = raw.get('timing')
            if isinstance(timing, dict):
                clean = _project(timing, _TIMING)
                # Preserve the entire list until validation. Filtering elements would
                # incorrectly turn a partially corrupt list into complete coverage.
                if isinstance(timing.get('tool_intervals'), list):
                    clean['tool_intervals'] = timing['tool_intervals']
                if (any(k in timing and k not in clean for k in ('tool_intervals', 'tool_intervals_truncated'))
                        or (timing.get('unfinished_tool_count') is not None and 'unfinished_tool_count' not in clean)):
                    attempt['invalid_tool_metadata'] = True
                if clean:
                    attempt['timing'] = clean
            call['attempts'].append(attempt)
        thread['calls'].append(call)
    return thread


def _role(parts):
    wave = next((part for part in parts if _WAVE_RE.fullmatch(part)), None)
    if any(p.endswith('_dispatch_coverage') for p in parts) or any(
            p.startswith('group_') and ('coverage' in parts[:i] or 'coverage_decisions' in parts[:i])
            for i, p in enumerate(parts)):
        return 'coverage_worker', wave
    if 'coverage_decisions' in parts and any(p.startswith('merge_') for p in parts):
        return 'merge', None
    for role in ('appearance', 'preparation', 'shell'):
        if role in parts:
            return role, None
    if 'geometry' in parts and ('decisions' in parts or 'coverage_decisions' in parts):
        return 'controller', None
    return 'other', None


def _decode(data):
    try:
        row = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return row if isinstance(row, dict) else None


def _broker_event(data):
    event = _project(_decode(data), _BROKER)
    if 'event' not in event or ('ts_mono' not in event and 'ts_wall' not in event):
        return None
    if event['event'] in ('grant', 'release') and 'seq' not in event:
        return None
    if event['event'] == 'grant' and 'gpu' not in event:
        return None
    return event


def _result(row):
    usage = row.get('usage')
    metadata = {**_project(row, _RESULT_STATUS), **_project(usage, _RESULT_ACCOUNTING)}
    counts = _usage(usage)
    if row.get('usage_incomplete') is True or (isinstance(usage, dict) and usage.get('usage_incomplete') is True):
        counts['usage_incomplete'] = True
    return metadata, counts


def _read_inputs(root, inputs, diagnostics):
    threads, streams = [], []
    results = {'geometry_result': {}, 'appearance_result': {}, 'materials_result': {}, 'minimum_result': {}}
    for path, name in inputs:
        if name == 'all_result.json' and path.parent != root:
            continue
        with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as source:
            if name == 'gpu_broker_events.jsonl':
                stream = []
                for line in source:
                    event = _broker_event(line)
                    if event is None:
                        diagnostics['invalid_broker_events'] += 1
                    else:
                        stream.append(event)
                streams.append(stream)
                continue
            row = _decode(source.read())
        if row is None:
            diagnostics['invalid_json_files'] += 1
        elif name == 'thread.json':
            thread = _thread(row)
            thread['role'], thread['wave_key'] = _role(path.parent.relative_to(root).parts)
            threads.append(thread)
        elif name == 'all_result.json':
            for stage in ('geometry', 'appearance', 'materials'):
                section = row.get(stage)
                if isinstance(section, dict):
                    results[stage + '_result'][0, path] = _result(section)
        else:
            section = row.get(path.stem.removesuffix('_result'))
            if isinstance(section, dict) and 'usage' in section:
                row = section
            results[path.stem][len(path.parts), path] = _result(row)

    # Prefer the combined result, then the shallowest stage file, breaking ties by path.
    selected = {scope: rows[min(rows)] if rows else ({}, {}) for scope, rows in results.items()}
    return threads, streams, selected


def _union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def _clip(interval, window):
    return max(interval[0], window[0]), min(interval[1], window[1])


def _subtract(intervals, cuts):
    """Subtract two sorted unions in one pass, retaining cuts spanning multiple gaps."""
    j = 0
    for a, b in intervals:
        while j < len(cuts) and cuts[j][1] <= a:
            j += 1
        while j < len(cuts) and cuts[j][0] < b:
            start, end = cuts[j]
            if start > a:
                yield a, start
            a = max(a, end)
            if a >= b:
                break
            j += 1
        if a < b:
            yield a, b


def _measure(intervals):
    return math.fsum(b - a for a, b in intervals)


def _span(timing, clock):
    start, end = timing.get('started_' + clock), timing.get('ended_' + clock)
    if start is not None and end is not None and start <= end:
        return float(start), float(end)
    return None


def _alignment(timings, events):
    if not timings and not events:
        return 'unavailable'
    boots = {t.get('boot_id') for t in timings} | {e.get('boot_id') for e in events}
    if (len(boots) == 1 and None not in boots and all(_span(t, 'mono') for t in timings)
            and all('ts_mono' in e for e in events)):
        return 'monotonic_exact'
    if all(_span(t, 'unix') for t in timings) and all('ts_wall' in e for e in events):
        return 'wall_fallback'
    return 'partial'


def _pair_leases(streams, timestamp, diagnostics):
    paired, unfinished = [], []
    for stream in streams:
        # A fresh map per file namespaces sequence numbers by stream index.
        active = {}
        boot = last_ts = None
        for event in stream:
            current = event.get('boot_id')
            if current and boot and current != boot:
                diagnostics['boot_change_detected'] = True
                diagnostics['unclosed_lease_count'] += len(active)
                for gpu, start in active.values():
                    if last_ts is not None and start <= last_ts:
                        paired.append((gpu, start, last_ts, None))
                active.clear()
            boot = current or boot
            last_ts = event.get(timestamp)
            seq = event.get('seq')
            if event['event'] == 'grant':
                if seq in active:
                    diagnostics['duplicate_grant_count'] += 1
                active[seq] = event['gpu'], last_ts
            elif event['event'] == 'release':
                grant = active.pop(seq, None)
                if grant is None:
                    diagnostics['orphan_release_count'] += 1
                elif last_ts is not None:
                    gpu, start = grant
                    if start <= last_ts:
                        hold_s_delta = last_ts - start
                        paired.append((gpu, start, last_ts, hold_s_delta))
                        diagnostics['paired_lease_count'] += 1
                    else:
                        diagnostics['inverted_lease_count'] += 1
        unfinished.extend(active.values())
    return paired, unfinished


def _window(spans, start, end):
    bounds = (start is not None) + (end is not None)
    if start is None:
        start = min((a for a, _ in spans), default=None)
    if end is None:
        end = max((b for _, b in spans), default=None)
    if not (_number(start) and _number(end) and end > start):
        if bounds:
            raise ValueError('resolved window must have finite bounds with end greater than start')
        return None, 'unavailable'
    return (start, end), ('activity_envelope', 'mixed_explicit_and_envelope', 'explicit')[bounds]


def _gpu_activity(leases, unfinished, window, diagnostics):
    by_gpu = defaultdict(list)
    diagnostics['unclosed_lease_count'] += len(unfinished)
    if window:
        for gpu, start in unfinished:
            if start < window[1]:
                leases.append((gpu, start, window[1], None))
        for gpu, start, end, _ in leases:
            by_gpu[gpu].append(_clip((start, end), window))
    merged = [iv for intervals in by_gpu.values() for iv in _union(intervals)]
    return _measure(merged), _union(merged)


def _tool_intervals(attempt, clock):
    timing = attempt['timing']
    if attempt.get('invalid_tool_metadata') or timing.get('unfinished_tool_count') not in (0, None):
        return None, 'invalid_tool_interval_turns'
    if timing.get('tool_intervals_truncated') is True:
        return None, 'truncated_tool_interval_turns'
    if timing.get('tool_intervals_truncated') is not False or 'tool_intervals' not in timing:
        return None, 'missing_tool_interval_turns'
    mono = _span(timing, 'mono')
    if mono is None or clock is None:
        return None, 'invalid_tool_interval_turns'
    start, end = mono
    if clock == 'unix':
        wall_start, wall_end = _span(timing, 'unix')
        if abs((wall_end - wall_start) - (end - start)) > 0.05:
            return None, 'invalid_tool_interval_turns'
    mapped = []
    for iv in timing['tool_intervals']:
        if not (isinstance(iv, list) and len(iv) == 2 and all(_finite(v) for v in iv)
                and start - 1e-6 <= iv[0] <= iv[1] <= end + 1e-6):
            return None, 'invalid_tool_interval_turns'
        a, b = (min(end, max(start, x)) for x in iv)
        mapped.append((a, b))
    mapped = _union(mapped)
    tool_wall = timing.get('tool_wall_s')
    if _finite(tool_wall) and ((tool_wall > 0.002 and not mapped) or abs(_measure(mapped) - tool_wall) > 0.05):
        return None, 'invalid_tool_interval_turns'
    if clock == 'unix':
        mapped = [(min(wall_end, wall_start + (a - start)), min(wall_end, wall_start + (b - start)))
                  for a, b in mapped]
    return mapped, None


def _non_tool(timed, clock, window, diagnostics):
    complete, fragments = 0, []
    for attempt in timed:
        tools, reason = _tool_intervals(attempt, clock)
        if reason:
            diagnostics[reason] += 1
            continue
        complete += 1
        if window:
            turn = _clip(_span(attempt['timing'], clock), window)
            if turn[0] < turn[1]:
                # A concurrent worker's tool cannot cancel this worker's wait.
                cuts = _union(_clip(iv, turn) for iv in tools)
                fragments.extend(_subtract([turn], cuts))
    return complete, _union(fragments)


def _timeline(attempts, streams, args, diagnostics):
    timed = [a for a in attempts if 'timing' in a]
    timings = [a['timing'] for a in timed]
    events = [e for stream in streams for e in stream]
    mode = _alignment(timings, events)
    if mode != 'monotonic_exact' and (args.run_start_mono is not None or args.run_end_mono is not None):
        raise ValueError('--run-start-mono and --run-end-mono require monotonic_exact clock alignment')
    clock = {'monotonic_exact': 'mono', 'wall_fallback': 'unix'}.get(mode)
    timestamp = {'mono': 'ts_mono', 'unix': 'ts_wall'}.get(clock)
    leases, unfinished = _pair_leases(streams, timestamp, diagnostics)
    spans = [_span(t, clock) for t in timings] if clock else []
    # Only completed pairs establish the window. Estimated leases are clipped to it.
    spans.extend((a, b) for _, a, b, hold in leases if hold is not None)
    window, source = _window(spans, args.run_start_mono, args.run_end_mono)
    duration = window[1] - window[0] if window else None
    count = args.gpus or len({e['gpu'] for e in events if 'gpu' in e})
    busy, gpu = _gpu_activity(leases, unfinished, window, diagnostics)
    complete, non_tool = _non_tool(timed, clock, window, diagnostics)
    non_tool_s = _measure(non_tool) if complete else None
    covered = bool(events and window)
    exposed = overlap = None
    if complete and covered:
        exposed = _measure(_subtract(non_tool, gpu))
        overlap = non_tool_s - exposed
    counts = Counter(e['event'] for e in events)
    return dict(
        alignment_mode=mode, window_source=source, window_duration_s=duration,
        total_timed_turns=len(timed), complete_tool_interval_turns=complete,
        tool_interval_coverage=complete / len(timed) if timed else None,
        tool_decomposition_complete=bool(timed) and complete == len(timed),
        gpu_broker_available=bool(events), broker_event_count=len(events),
        broker_event_counts={k: counts[k] for k in ('acquire', 'grant', 'release', 'busy', 'error', 'wait', 'timeout')},
        gpu_count=count, denominator_source='explicit' if args.gpus else 'inferred_observed_gpus',
        occupancy_metric='broker lease occupancy',
        occupancy_estimated=bool(diagnostics['unclosed_lease_count'] or diagnostics['boot_change_detected']),
        gpu_busy_union_s=busy if covered else None, gpu_any_busy_s=_measure(gpu) if covered else None,
        gpu_lease_occupancy=busy / (count * duration) if covered and count else None,
        non_tool_union_s=non_tool_s, exposed_non_tool_s=exposed, api_gpu_overlap_s=overlap,
        api_gpu_overlap_ratio=overlap / non_tool_s if overlap is not None and non_tool_s else None,
    )


def _accounting(rows):
    totals = Counter()
    complete = set(TOKEN_KEYS)
    cache_complete = True
    for row in rows:
        if not row:
            continue
        usage = {k: row[k] for k in TOKEN_KEYS if _count(row.get(k))}
        inputs, cached = usage.get('input_tokens'), usage.get('cached_input_tokens')
        if inputs is None or cached is None or cached > inputs:
            cache_complete = False
        elif 'uncached_input_tokens' not in row:
            usage['uncached_input_tokens'] = inputs - cached
        elif usage.get('uncached_input_tokens') != inputs - cached:
            usage.pop('uncached_input_tokens', None)
        if row.get('usage_incomplete'):
            cache_complete = False
        complete.intersection_update(usage)
        totals.update(usage)
    fields = {k: totals.get(k) if k in complete else None for k in TOKEN_KEYS}
    inputs, cached = fields['input_tokens'], fields['cached_input_tokens']
    cost = None
    if cache_complete and fields['uncached_input_tokens'] is not None and fields['output_tokens'] is not None:
        cost = (fields['uncached_input_tokens'] + 0.1 * cached + 4.0 * fields['output_tokens']) / 1e6
    return dict(fields, cache_hit_rate=cached / inputs if cache_complete and inputs else None, costU=cost)


def _transport(attempts):
    health = [a['transport_health'] for a in attempts if 'transport_health' in a]
    return dict(
        attempts_with_transport_health=len(health),
        stderr_scan_complete=sum(h.get('stderr_scan_complete') is True for h in health),
        https_fallback_observed=sum(h.get('provider_transport') == 'https_fallback_observed' for h in health),
        fallback_signature_count=sum(h.get('fallback_signature_count', 0) for h in health),
        fallback_previously_observed=sum(h.get('fallback_previously_observed') is True for h in health),
    )


def _latency(values):
    if not values:
        return dict(p50=None, p90=None, max=None)
    p90 = quantiles(values, n=10, method='inclusive')[8] if len(values) > 1 else values[0]
    return dict(p50=median(values), p90=p90, max=max(values))


def _role_summary(attempts):
    timings = [a['timing'] for a in attempts if 'timing' in a]
    return dict(turn_count=len(attempts), completed_count=sum(a.get('completed') is True for a in attempts),
                images=sum(a.get('images', 0) for a in attempts),
                **{k: _latency([t[k] for t in timings if k in t]) for k in LATENCIES})


def _worker_wall(attempts):
    timings = [a['timing'] for a in attempts if 'timing' in a]
    if not timings or len(timings) != len(attempts):
        return None
    mode = _alignment(timings, [])
    clock = {'monotonic_exact': 'mono', 'wall_fallback': 'unix'}.get(mode)
    if clock:
        spans = [_span(t, clock) for t in timings]
        return max(b for _, b in spans) - min(a for a, _ in spans)
    if all('total_s' in t for t in timings):
        return math.fsum(t['total_s'] for t in timings)
    return None


def _wave(walls):
    known = [w for w in walls if w is not None]
    mid = median(known) if known else None
    longest = max(known, default=None)
    return dict(worker_count=len(walls), timed_worker_count=len(known), median_worker_wall_s=mid,
                max_worker_wall_s=longest, straggler_tail_s=longest - mid if known else None)


def _outliers(groups):
    summaries = []
    # Use deterministic ordinal identifiers. Even syntactically valid models
    # are user-controlled strings and must never appear in either report.
    models = {name: i for i, name in enumerate(sorted({m for m, _ in groups}), 1)}
    for (model, role), values in sorted(groups.items()):
        if len(values) < 3:
            continue
        mid = median(values)
        mad = median(abs(x - mid) for x in values)
        if not mad:
            continue
        scores = [0.6745 * (x - mid) / mad for x in values]
        summaries.append(dict(model_index=models[model], role=role, turn_count=len(values),
                              median_s=mid, mad_s=mad, max_s=max(values), max_modified_z=max(scores),
                              outlier_count=sum(z >= 3.5 for z in scores)))
    return dict(outlier_count=sum(g['outlier_count'] for g in summaries), groups=summaries)


def _profile(root, out_json, out_md, args):
    diagnostics = dict(skipped_hardlink_inputs=0, invalid_json_files=0, invalid_broker_events=0,
                       boot_change_detected=False, duplicate_grant_count=0, orphan_release_count=0,
                       paired_lease_count=0, inverted_lease_count=0, unclosed_lease_count=0,
                       missing_tool_interval_turns=0, truncated_tool_interval_turns=0, invalid_tool_interval_turns=0)
    inputs = _inventory(root, out_json, out_md, diagnostics)
    threads, streams, results = _read_inputs(root, inputs, diagnostics)
    attempts = []
    roles, waves, groups = defaultdict(list), defaultdict(list), defaultdict(list)
    # Keep private harness names and model IDs out of both shareable reports.
    harness_ids = {name: i for i, name in enumerate(sorted({t['harness'] for t in threads if 'harness' in t}), 1)}
    role_agents = defaultdict(set)
    for thread in threads:
        turns = [a for call in thread['calls'] for a in call['attempts']]
        attempts.extend(turns)
        role = thread['role']
        roles[role].extend(turns)
        if 'harness' in thread:
            role_agents[role].add(harness_ids[thread['harness']])
        if thread['wave_key']:
            waves[thread['wave_key']].append(_worker_wall(turns))
        for a in turns:
            latency = a.get('timing', {}).get('non_tool_wall_s')
            if latency is not None:
                model = a.get('model', thread.get('model', ''))
                groups[(thread.get('harness', ''), model), role].append(latency)

    accounting = {scope: {**metadata, **_accounting([usage])} for scope, (metadata, usage) in results.items()}
    accounting['attempt_sum'] = _accounting(
        dict(a['usage'], usage_incomplete=a.get('usage_incomplete'))
        for a in attempts if a['usage'] or a.get('usage_incomplete') is True)
    return dict(thread_count=len(threads), attempt_count=len(attempts),
                **_timeline(attempts, streams, args, diagnostics), diagnostics=diagnostics,
                accounting=accounting, transport_health=_transport(attempts),
                per_role={role: dict(_role_summary(rows), harness_ids=sorted(role_agents[role]))
                          for role, rows in sorted(roles.items())},
                waves={f'wave_{i:02d}': _wave(waves[key]) for i, key in enumerate(sorted(waves), 1)},
                mad_outliers=_outliers(groups))


def _fmt(value, spec='.3f'):
    if value is None:
        return '—'
    return format(value, spec) if isinstance(value, float) else str(value)


def _markdown(s):
    d, h, mad = s['diagnostics'], s['transport_health'], s['mad_outliers']
    gpu_label = f" ({s['gpu_count']}-GPU)" if s['gpu_count'] else ''
    lines = [
        '# Run profile', '', '## Run Overview', '',
        f"{s['thread_count']} threads, {s['attempt_count']} attempts, {s['total_timed_turns']} timed turns. "
        'A dash indicates unavailable data.', '',
        '## Clock Alignment & Coverage', '',
        '| Alignment | Window source | Duration (s) | Tool interval coverage |',
        '|---|---|---:|---:|',
        f"| `{s['alignment_mode']}` | `{s['window_source']}` | {_fmt(s['window_duration_s'])} | "
        f"{_fmt(s['tool_interval_coverage'], '.1%')} |", '',
        f"Complete tool intervals were available for {s['complete_tool_interval_turns']} timed turns. "
        f"Exclusions included {d['missing_tool_interval_turns']} missing, "
        f"{d['truncated_tool_interval_turns']} truncated and {d['invalid_tool_interval_turns']} invalid records.", '',
        f"Skipped {d['skipped_hardlink_inputs']} hard-linked inputs, {d['invalid_json_files']} invalid files "
        f"and {d['invalid_broker_events']} invalid broker events.", '',
        f'## Broker Lease Occupancy{gpu_label}', '',
    ]
    if not s['gpu_broker_available']:
        lines.append('No valid broker events were recorded. GPU lease occupancy and overlap are unavailable.')
    else:
        lines.extend([
            f"{s['broker_event_count']} broker events. GPU denominator source is `{s['denominator_source']}`.", '',
            '| Broker lease occupancy | Leased GPU-seconds | Any GPU leased (s) | Estimated | Boot change |',
            '|---:|---:|---:|---|---|',
            f"| {_fmt(s['gpu_lease_occupancy'], '.2%')} | {_fmt(s['gpu_busy_union_s'])} | "
            f"{_fmt(s['gpu_any_busy_s'])} | {s['occupancy_estimated']} | {d['boot_change_detected']} |", '',
            f"{d['paired_lease_count']} paired leases, {d['unclosed_lease_count']} unclosed leases, "
            f"{d['duplicate_grant_count']} duplicate grants and {d['orphan_release_count']} orphan releases.",
        ])
    lines.extend([
        '',
        '## API vs GPU Overlap & Exposed Non-Tool Wait', '',
        '| Non-tool union (s) | Overlap (s) | Overlap ratio | Exposed wait (s) |', '|---:|---:|---:|---:|',
        f"| {_fmt(s['non_tool_union_s'])} | {_fmt(s['api_gpu_overlap_s'])} | "
        f"{_fmt(s['api_gpu_overlap_ratio'], '.2%')} | {_fmt(s['exposed_non_tool_s'])} |", '',
        '## Accounting Scopes', '',
        'Totals use reported turn usage. costU is a weighted token measure, independent of provider pricing.', '',
        '| Scope | Status | Accounting | Total | Input | Cached | Uncached | Output | Reasoning | Cache hit | costU |',
        '|---|---|---|' + '---:|' * 8,
    ])
    for scope, row in s['accounting'].items():
        lines.append(f"| `{scope}` | {_fmt(row.get('status'))} | {_fmt(row.get('accounting_status'))} | "
                     f"{_fmt(row['total_tokens'])} | {_fmt(row['input_tokens'])} | {_fmt(row['cached_input_tokens'])} | "
                     f"{_fmt(row['uncached_input_tokens'])} | {_fmt(row['output_tokens'])} | "
                     f"{_fmt(row['reasoning_output_tokens'])} | {_fmt(row['cache_hit_rate'], '.2%')} | "
                     f"{_fmt(row['costU'], '.7f')} |")
    lines.extend([
        '', '## Transport Health', '',
        f"{h['attempts_with_transport_health']} attempts reported transport health. "
        f"{h['stderr_scan_complete']} scans completed, {h['https_fallback_observed']} attempts observed HTTPS "
        f"fallback, and {h['fallback_previously_observed']} reported a previous fallback. "
        f"Total fallback signatures — {h['fallback_signature_count']}.", '',
        '## Per-Role Latency', '', 'Each latency cell gives p50 / p90 / max in seconds.', '',
        '| Role | Harness IDs | Turns | Completed | Images | Total | Non-tool | Tool | First output | First text delta |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for role, row in s['per_role'].items():
        cells = [' / '.join(_fmt(row[k][q]) for q in ('p50', 'p90', 'max')) if row[k]['max'] is not None else '—'
                 for k in LATENCIES]
        ids = ', '.join(map(str, row['harness_ids'])) or '—'
        lines.append(f"| {role} | {ids} | {row['turn_count']} | {row['completed_count']} | {row['images']} | "
                     + ' | '.join(cells) + ' |')
    lines.extend(['', '## Wave Straggler Tail', ''])
    if s['waves']:
        lines.extend(['| Wave | Timed / total workers | Median (s) | Max (s) | Tail (s) |', '|---|---:|---:|---:|---:|'])
        for key, w in s['waves'].items():
            lines.append(f"| `{key}` | {w['timed_worker_count']} / {w['worker_count']} | "
                         f"{_fmt(w['median_worker_wall_s'])} | {_fmt(w['max_worker_wall_s'])} | "
                         f"{_fmt(w['straggler_tail_s'])} |")
    else:
        lines.append('No coverage waves recorded.')
    lines.extend(['', '## MAD Outliers', '', f"{mad['outlier_count']} turns had a modified z-score of at least 3.5."])
    if mad['groups']:
        lines.extend(['', '| Model | Role | Turns | Median (s) | MAD (s) | Max (s) | Max score | Outliers |',
                      '|---:|---|---:|---:|---:|---:|---:|---:|'])
        for g in mad['groups']:
            lines.append(f"| {g['model_index']} | {g['role']} | {g['turn_count']} | {_fmt(g['median_s'])} | "
                         f"{_fmt(g['mad_s'])} | {_fmt(g['max_s'])} | {_fmt(g['max_modified_z'])} | {g['outlier_count']} |")
    return '\n'.join(lines) + '\n'


def _write_reports(reports):
    staged = []
    try:
        for path, content in reports:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
                staged.append((Path(f.name), path))
                f.write(content)
        for temp, path in staged:
            os.replace(temp, path)
    finally:
        for temp, _ in staged:
            temp.unlink(missing_ok=True)


def _bound(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise argparse.ArgumentTypeError('expected a finite non-negative monotonic timestamp')
    return x


def _positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError('expected a positive GPU count')
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--gpus', type=_positive_int, metavar='N', help='GPU count for broker lease occupancy')
    parser.add_argument('--run-start-mono', type=_bound, metavar='FLOAT')
    parser.add_argument('--run-end-mono', type=_bound, metavar='FLOAT')
    parser.add_argument('--out-json', type=Path, metavar='PATH', help='default: RUN_DIR/profile_summary.json')
    parser.add_argument('--out-md', type=Path, metavar='PATH', help='default: RUN_DIR/PROFILE.md')
    args = parser.parse_args(argv)
    try:
        if not args.run_dir.is_dir():
            parser.error('run_dir must be an existing directory')
        root = Path(os.path.realpath(args.run_dir))
        out_json = args.out_json or root / 'profile_summary.json'
        out_md = args.out_md or root / 'PROFILE.md'
        summary = _profile(root, out_json, out_md, args)
        data = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n'
        _write_reports([(out_json, data), (out_md, _markdown(summary))])
    except OSError as exc:
        reason = os.strerror(exc.errno) if exc.errno is not None else type(exc).__name__
        parser.error(f'I/O error: {reason}')
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
