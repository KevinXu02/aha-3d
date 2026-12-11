"""Token accounting for Codex author runs from their session rollouts.

`codex exec --json` logs omit usage for failed turns, so each response is read
from ~/.codex/sessions and deduplicated by response id. Input tokens are the
whole context re-sent on every call; attribution charges each tool output for
every later call that re-reads it.
"""
import collections
import json
import os
import re
from pathlib import Path

SESSIONS = Path(os.environ.get('CODEX_HOME', Path.home() / '.codex')) / 'sessions'
CACHE_MISS_THRESHOLD = 10000
IMAGE_TOKENS = 1000      # median measured per attached image in the 50-scene batch
CHARS_PER_TOKEN = 3.9    # median measured on large text tool outputs


def thread_ids(log):
    found = []
    with Path(log).open(errors='replace') as stream:
        for line in stream:
            match = re.search(r'"thread_id":"([^"]+)"', line)
            if match and match.group(1) not in found:
                found.append(match.group(1))
    return found


def rollout(thread):
    matches = sorted(SESSIONS.glob('*/*/*/rollout-*' + thread + '.jsonl'))
    if not matches:
        raise FileNotFoundError('No Codex rollout for thread ' + thread)
    return matches[-1]


def classify(name, code):
    """Coarse purpose of one tool call, used only for attribution."""
    if name in ('wait', 'sleep'):
        return 'wait'
    commands = ' '.join(re.findall(r'cmd:\s*"((?:[^"\\]|\\.)*)"', code)) or code
    if 'write_stdin' in code and 'exec_command' not in code:
        return 'poll'
    if re.fullmatch(r'\s*((tail -n \d+|cat) \S+\.log\s*(&&|;|\\n)?\s*)+', commands.strip()):
        return 'poll'
    if re.search(r'cat > \S+ <<', commands):
        return 'write_file'
    docs = re.search(r'\b(cat|sed -n)\b[^|&]*\.md\b', commands)
    source = re.search(r"(sed -n '[0-9,]+p'|cat|rg -n)[^&|]*\.py\b", commands)
    if docs or source:
        return 'read_repo'
    if 'blender' in commands and ' -b ' in commands:
        return 'run_blender'
    return 'other'


def _output_size(output):
    if isinstance(output, str):
        return len(output), 0
    chars = images = 0
    for part in output or []:
        if part.get('type') == 'input_image':
            images += 1
        else:
            chars += len(part.get('text') or '')
    return chars, images


def _seconds(stamp):
    from datetime import datetime
    return datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp()


def thread_usage(path, miss_threshold=CACHE_MISS_THRESHOLD, since=None, until=None):
    """Usage of one thread; `since`/`until` (ISO times) bound the responses counted,
    e.g. when a later stage continued the same thread."""
    responses, segment, calls, seen, model = [], [], {}, set(), None
    start = _seconds(since) if since else None
    end = _seconds(until) if until else None
    with Path(path).open() as stream:
        for line in stream:
            event = json.loads(line)
            stamp = _seconds(event['timestamp']) if event.get('timestamp') else None
            if stamp is not None and ((start is not None and stamp < start) or (end is not None and stamp >= end)):
                if event.get('type') == 'turn_context' and model is None:
                    model = (event.get('payload') or {}).get('model')
                continue
            kind, payload = event.get('type'), event.get('payload') or {}
            item = payload.get('type') if isinstance(payload, dict) else None
            if kind == 'turn_context' and model is None:
                model = payload.get('model')
            if kind == 'response_item' and item in ('custom_tool_call', 'function_call'):
                calls[payload['call_id']] = (payload.get('name'), payload.get('input') or payload.get('arguments') or '')
            elif kind == 'response_item' and item in ('custom_tool_call_output', 'function_call_output'):
                chars, images = _output_size(payload.get('output'))
                name, code = calls.get(payload['call_id'], ('?', ''))
                segment.append(dict(purpose=classify(name, code), chars=chars, images=images))
            elif kind == 'token_usage_record' and payload.get('response_id') not in seen:
                seen.add(payload.get('response_id'))
                responses.append(dict(usage=payload['usage'], segment=segment, at=event.get('timestamp')))
                segment = []
    totals = collections.Counter()
    for response in responses:
        for key in ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens'):
            totals[key] += response['usage'].get(key, 0)
    carried = collections.Counter()
    poll_calls = poll_input = images = 0
    count = len(responses)
    for index in range(1, count):
        previous, current = responses[index - 1], responses[index]
        remaining = count - index
        outputs = current['segment']
        images += sum(o['images'] for o in outputs)
        if outputs and all(o['purpose'] in ('poll', 'wait') for o in outputs):
            poll_calls += 1
            poll_input += current['usage']['input_tokens']
        added = current['usage']['input_tokens'] - previous['usage']['input_tokens']
        produced = min(previous['usage']['output_tokens'], max(added, 0))
        carried['model_output'] += produced * remaining
        rest = max(added - produced, 0)
        weights = []
        for o in outputs:
            weights.append((o['purpose'], o['chars'] / CHARS_PER_TOKEN))
            if o['images']:
                weights.append(('images', o['images'] * IMAGE_TOKENS))
        total = sum(w for _, w in weights)
        for purpose, weight in weights:
            if total:
                carried[purpose] += rest * weight / total * remaining
    if responses:
        carried['fixed_prompt'] = responses[0]['usage']['input_tokens'] * count
    contexts = [r['usage']['input_tokens'] for r in responses]
    # Uncached input is the expensive part; record where the cache missed and
    # how long the thread had been idle (cache entries expire).
    misses = []
    for index, response in enumerate(responses):
        uncached = response['usage']['input_tokens'] - response['usage']['cached_input_tokens']
        if uncached >= miss_threshold:
            gap = None
            if index and response['at'] and responses[index - 1]['at']:
                gap = round(_seconds(response['at']) - _seconds(responses[index - 1]['at']), 1)
            misses.append(dict(call=index, uncached=uncached, context=response['usage']['input_tokens'], gap_seconds=gap))
    return dict(model=model, calls=count, input_tokens=totals['input_tokens'], cached_input_tokens=totals['cached_input_tokens'],
                uncached_input_tokens=totals['input_tokens'] - totals['cached_input_tokens'],
                output_tokens=totals['output_tokens'], reasoning_output_tokens=totals['reasoning_output_tokens'],
                first_context=contexts[0] if contexts else 0, max_context=max(contexts, default=0),
                mean_context=int(sum(contexts) / len(contexts)) if contexts else 0,
                images=images, poll_only_calls=poll_calls, poll_only_input_tokens=poll_input,
                attributed_input={k: int(v) for k, v in carried.items()}, cache_misses=misses)


def cost_units(usage, weights):
    """Relative cost: weighted uncached input, cached input and output tokens."""
    return (weights['uncached_input'] * usage.get('uncached_input_tokens', 0) +
            weights['cached_input'] * usage.get('cached_input_tokens', 0) +
            weights['output'] * usage.get('output_tokens', 0))


def run_usage(logs, since=None, until=None):
    """Sum usage over the distinct threads referenced by a run's JSONL logs."""
    threads = []
    for log in logs:
        for thread in thread_ids(log):
            if thread not in threads:
                threads.append(thread)
    per_thread = []
    for thread in threads:
        path = rollout(thread)
        per_thread.append(dict(thread=thread, rollout=str(path), **thread_usage(path, since=since, until=until)))
    summed = collections.Counter()
    attributed = collections.Counter()
    for usage in per_thread:
        for key, value in usage.items():
            if isinstance(value, int):
                summed[key] += value
        attributed.update(usage['attributed_input'])
    summary = dict(summed)
    summary['max_context'] = max((u['max_context'] for u in per_thread), default=0)
    summary['mean_context'] = int(summary.get('input_tokens', 0) / max(1, summary.get('calls', 0)))
    summary['cache_hit_rate'] = summary.get('cached_input_tokens', 0) / max(1, summary.get('input_tokens', 0))
    by_model = {}
    for usage in per_thread:
        model = by_model.setdefault(usage['model'] or 'unknown', collections.Counter())
        model.update({k: usage[k] for k in ('calls', 'input_tokens', 'cached_input_tokens', 'uncached_input_tokens',
                                            'output_tokens', 'reasoning_output_tokens')})
    summary['by_model'] = {k: dict(v) for k, v in by_model.items()}
    summary['attributed_input'] = dict(attributed)
    summary['threads'] = per_thread
    return summary
