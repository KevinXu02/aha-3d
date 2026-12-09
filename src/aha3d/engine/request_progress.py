"""Low-volume request liveness metadata. Never stores model text or reasoning."""
import time
import json
from pathlib import Path
from aha3d.io import now, write


def usage(last):
    names = dict(input_tokens='inputTokens', cached_input_tokens='cachedInputTokens',
                 output_tokens='outputTokens', reasoning_output_tokens='reasoningOutputTokens')
    value = {key:last[name] for key,name in names.items() if name in last}
    if all(type(value.get(k)) is int and value[k] >= 0 for k in ('input_tokens','cached_input_tokens')):
        value['uncached_input_tokens'] = value['input_tokens']-value['cached_input_tokens']
    return value


def trusted_usage(value, completed):
    known = [v for v in value.values() if type(v) is int and v >= 0]
    if not completed and known and not any(known):
        return {}, 'unknown_failed_transport_zero'
    return value, 'reported_complete' if completed else 'reported_incomplete'


def unresolved_rollout_turns(state, path):
    """Old successful responses cannot establish accounting for a later aborted turn."""
    pending = set()
    for call in state.get('calls',[]):
        for index,attempt in enumerate(call.get('attempts',[])):
            if attempt.get('usage_incomplete') or attempt.get('completed') is False or call.get('status') in ('failed','aborted'):
                turn = attempt.get('turn_id')
                log = Path(attempt['log']) if attempt.get('log') else None
                if turn is None and log is not None and log.is_file():
                    for line in log.open():
                        if 'turn/completed' not in line and 'turn/started' not in line: continue
                        try: event=json.loads(line)
                        except ValueError: continue
                        if event.get('method') in ('turn/started','turn/completed'):
                            turn = (event.get('params') or {}).get('turn',{}).get('id',turn)
                pending.add(turn or 'unknown-turn:%s:%s' % (call.get('name'),index))
    if not pending: return []
    for line in path.open():
        if 'token_usage_record' not in line: continue
        try: event=json.loads(line)
        except ValueError: continue
        row=event.get('payload') or {}
        if event.get('type')!='token_usage_record' or not row.get('response_id'): continue
        counters=row.get('usage',{})
        if all(type(counters.get(k)) is int and counters[k]>=0 for k in ('input_tokens','cached_input_tokens','output_tokens')):
            pending.discard(row.get('turn_id'))
    return sorted(pending)


class Progress:
    def __init__(self, path, thread, timeout):
        self.path, self.last_write = path, 0.
        self.value = dict(thread_id=thread, turn_id=None, status='starting', started_at=now(),
            timeout_seconds=timeout, event_count=0, last_event=None, last_event_at=None, usage={},
            usage_complete=False, note='Request events only; a process heartbeat does not establish model progress.')
        self.flush()

    def flush(self):
        try:
            write(self.path,self.value)
        except OSError as error:
            self.value['write_error'] = str(error)[:300]  # Optional telemetry cannot abort a live request.
        self.last_write=time.monotonic()

    def event(self, message):
        method = message.get('method')
        params = message.get('params') or {}
        if not method or params.get('threadId',self.value['thread_id']) != self.value['thread_id']: return
        self.value.update(event_count=self.value['event_count']+1,last_event=method,last_event_at=now())
        if method == 'thread/tokenUsage/updated':
            self.value['usage'] = usage(params.get('tokenUsage',{}).get('last',{}))
        if method == 'turn/completed':
            self.value.update(status=params.get('turn',{}).get('status','completed'),usage_complete=False)
        if time.monotonic()-self.last_write >= 5 or method in ('turn/completed','thread/tokenUsage/updated'):
            self.flush()

    def started(self, identity):
        self.value.update(turn_id=identity,status='running');self.flush()

    def finish(self, status, *, complete=False):
        raw = self.value['usage']
        self.value['usage'], self.value['usage_status'] = trusted_usage(raw,status == 'completed')
        if raw != self.value['usage']: self.value['observed_transport_usage'] = raw
        self.value.update(status=status,finished_at=now(),usage_complete=complete);self.flush()
