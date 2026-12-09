"""A's final selection in a fresh, evidence-complete review conversation."""
import json
from pathlib import Path

from aha3d.io import file_record, now, read, write, write_frozen
from aha3d.engine.decision import Thread, attached_evidence


INSTRUCTIONS = """FINAL APPEARANCE REVIEW. This is the final decision within the existing A stage,
not another material generation or refinement round. Review the supplied source photographs
and actual final renders. Prior findings are hypotheses and limitations, not visual acceptance.
Choose only an eligible saved candidate using the requested schema; explain unresolved issues.
Program scores and the joint-fit default are evidence, not a substitute for visual judgment.
Geometry, cameras, materials and lighting are already saved: do not modify them or run producers.
You may read complete evidence files, query local JSON and inspect/revisit images as needed.
No image-view acknowledgement is required. Do not read the author's whole conversation by default.
"""


def prior_findings(author, state):
    """Carry findings, not the material operations/tool history that produced them."""
    rows = []
    for call in author.state['calls']:
        if call['status'] != 'validated':
            continue
        answer = read(call['answer'])
        facts = {key: answer[key] for key in ('observations', 'review', 'reason', 'limitations', 'notes', 'select_id')
                 if answer.get(key)}
        if facts:
            rows.append(dict(decision=call['name'], findings=facts, full_answer=call['answer']))
    selections = {kind: {k: value[k] for k in ('selected', 'reason', 'rule') if k in value}
                  for kind, value in state['agent'].get('selections', {}).items()}
    return dict(decisions=rows, selections=selections, fit_failures=state.get('fit_failures', {}))


def response_rows(thread):
    from aha3d.core.token_usage import rollout
    rows = {}
    if not thread.thread_id:
        return rows
    try:
        with rollout(thread.thread_id).open() as stream:
            for line in stream:
                event = json.loads(line)
                payload = event.get('payload') or {}
                if event.get('type') == 'token_usage_record' and payload.get('response_id'):
                    rows[payload['response_id']] = payload['usage']
    except (OSError, ValueError):
        pass  # Missing accounting stays explicit in Thread.usage().
    return rows


def combined_usage(author, review_record):
    """Union raw response IDs; retain transport lower bounds for missing tails."""
    author_usage = author.usage()
    own_rows = response_rows(author)
    review_rows = review_record['response_usage']
    rows = dict(own_rows); rows.update(review_rows)
    keys = ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens')
    def total(records):
        value = {key: sum(row.get(key, 0) for row in records.values()) for key in keys}
        value['uncached_input_tokens'] = value['input_tokens'] - value['cached_input_tokens']
        return value
    raw = total(rows)
    threads = [dict(role='author', thread_id=author.thread_id, usage=author_usage),
               dict(role='final_review', thread_id=review_record['thread_id'], usage=review_record['usage'])]
    complete = True
    known = dict(raw)
    for item, records in zip(threads, (own_rows, review_rows)):
        usage, subtotal = item['usage'], total(records)
        reported = usage.get('known_usage', usage)
        item['reported_lower_bound'] = {k:reported[k] for k in raw if type(reported.get(k)) is int}
        # Independent thread IDs cannot share a transport tail. Add only the
        # excess beyond that thread's already counted raw responses.
        for key, value in item['reported_lower_bound'].items():
            known[key] += max(0, value - subtotal[key])
        complete &= (usage.get('accounting_status') == 'measured' and bool(records)
                     and all(usage.get(k) == subtotal[k] for k in raw))
    result = dict(accounting_status='measured' if complete else 'partial',
        accounting_available=bool(complete), accounting_source='response_id_union',
        response_ids=list(rows), threads=threads, raw_response_usage=raw,
        note='One A stage; author and final-review response IDs counted once. Reasoning is included in output, cached input in input.')
    if complete:
        result.update(raw, calls=len(rows))
    else:
        result.update(known_usage=known, known_calls=len(rows),
            note=result['note']+' Missing usage is unknown. Per-field lower bounds include any excess transport counts; they are not a complete reconciled bill.')
    return result


def run(stage, config, state, prompt, schema, images, eligible, validate):
    """Supply images to THIS new thread, independent of the author's image history."""
    directory = stage.work/'final_review'
    directory.mkdir(parents=True, exist_ok=True)
    images = list(dict.fromkeys(str(Path(p).resolve()) for p in images))
    candidates = {}
    for identity in eligible:
        candidate = state['candidates'][identity]
        item = candidate.get('item', candidate)
        candidates[identity] = {key: dict(path=str(item[key]), file=file_record(item[key]))
                                for key in ('scene', 'render') if item.get(key)}
    packet = dict(stage='appearance_final_review', eligible_candidates=candidates,
        source={key: dict(path=str(config[key]), file=file_record(config[key]))
                for key in ('source_scene', 'source_image', 'frames', 'cameras', 'keyframes') if config.get(key)},
        images=[dict(path=p, file=file_record(p)) for p in images],
        prior_findings=prior_findings(stage.thread, state),
        complete_state=str(stage.work/'state.json'), author_decisions=str(stage.thread.path),
        instruction='Complete evidence remains queryable. Source/renderer/camera bindings do not assert visual quality.')
    packet_path = directory/'packet.json'
    write_frozen(packet_path, packet)
    author = stage.thread
    # No author decisions follow final review. Finish any tool-transport tail
    # before opening the independent conversation and measuring total A usage.
    author.close()
    review = Thread(directory/'decisions', model=author.state['model'], effort=author.state['effort'],
        codex=author.codex, disable=author.disable, env=author.env, transport=author.state['transport'],
        timeout=author.timeout, capacity_waits=author.waits, deadline_unix=author.deadline_unix,
        **author.answer_limits)
    review.budget, review.budget_stage = author.budget, author.budget_stage
    record = dict(thread_id=review.thread_id, directory=str(directory), packet=str(packet_path),
        started_at=review.state['created_at'], author_thread_id=author.thread_id,
        model=author.state['model'], effort=author.state['effort'], formal_acceptance=False)
    try:
        review.enable_local_tools(stage.root, INSTRUCTIONS)
        answer = review.ask('final_review', prompt+'\nREVIEW PACKET:\n'+json.dumps(packet, separators=(',', ':')),
                            schema, images=images, validate=validate)
        record.update(status='validated', answer=str(review.directory/'01_final_review/answer.json'))
        return answer, record
    finally:
        # Tool transport can finish a pending provider response while closing.
        # Close even when selection fails, before recording final accounting.
        try:
            review.close()
        finally:
            record.update(thread_id=review.thread_id, usage=review.usage(), response_usage=response_rows(review))
            record['response_ids'] = list(record['response_usage'])
            record['image_telemetry'] = attached_evidence(review.thread_id, images, record['started_at'])
            record.setdefault('status', 'incomplete')
            write(directory/'review.json', record)
