"""Low-volume request liveness metadata. Never stores model text or reasoning."""
import json
import math
import os
import time
from pathlib import Path
from aha3d.io import now, write


def _read_boot_id() -> str | None:
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip() or None
    except Exception:
        return None


_BOOT_ID = _read_boot_id()
MAX_TOOL_INTERVALS = 2048


def _clone_timing(timing):
    if timing is None:
        return None
    return dict(timing, tool_intervals=[list(iv) for iv in timing.get('tool_intervals', ())])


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


def _finite_nonneg(x):
    if type(x) not in (int, float):
        return None
    if not 0 <= x <= 1e12:
        return None
    return float(x)


class Progress:
    def __init__(self, path, thread, timeout):
        self._started_mono = time.monotonic()
        try:
            self._started_unix = time.time()
        except Exception:
            self._started_unix = None
        self._first = dict(first_event_s=None, first_output_s=None, first_text_delta_s=None, first_activity_s=None)
        self._counts = dict(command_count=0, image_view_count=0, other_tool_count=0, error_event_count=0)
        self._active_tools: dict[str, str] = {}
        self._completed_tool_ids: set[str] = set()
        self._tool_busy_since: float | None = None
        self._tool_wall_completed_s = 0.0
        self._tool_intervals = []
        self._tool_intervals_truncated = False
        self._command_duration_ms = None
        self._frozen_timing = None
        self.path, self.last_write = path, 0.
        self.value = dict(thread_id=thread, turn_id=None, status='starting', started_at=now(),
            timeout_seconds=timeout, event_count=0, last_event=None, last_event_at=None, usage={},
            usage_complete=False, note='Request events only; a process heartbeat does not establish model progress.')
        self.flush()

    def _observe_timing(self, message, now_mono):
        """Return False for invalid item types so event() skips liveness updates too."""
        try:
            if self._frozen_timing is not None or not isinstance(message, dict):
                return
            method, params = message.get('method'), message.get('params', {})
            if not isinstance(method, str) or not method or not isinstance(params, dict):
                return
            started = method == 'item/started'
            item_type = None
            if started or method == 'item/completed':
                item = params.get('item')
                if not isinstance(item, dict):
                    return
                item_type, item_id = item.get('type'), item.get('id')
                if not isinstance(item_type, str) or not item_type.strip():
                    return False
                if not isinstance(item_id, str) or not item_id:
                    return
                if item_id in self._completed_tool_ids or (started and item_id in self._active_tools):
                    return
                if not started and item_id in self._active_tools and self._active_tools[item_id] != item_type:
                    return False
                duration = _finite_nonneg(item.get('durationMs'))

            elapsed = _finite_nonneg(now_mono - self._started_mono)
            if elapsed is None:
                return
            delta = method == 'item/agentMessage/delta'
            output = delta or method.startswith('item/reasoning/') or (started and item_type in ('reasoning', 'agentMessage'))
            if self._first['first_event_s'] is None:
                self._first['first_event_s'] = elapsed
            if output and self._first['first_output_s'] is None:
                self._first['first_output_s'] = elapsed
            if delta and self._first['first_text_delta_s'] is None:
                self._first['first_text_delta_s'] = elapsed
            if (output or (started and item_type != 'userMessage')) and self._first['first_activity_s'] is None:
                self._first['first_activity_s'] = elapsed
            if method == 'error':
                self._counts['error_event_count'] += 1

            if item_type in (None, 'userMessage', 'agentMessage', 'reasoning', 'hookPrompt'):
                return
            if started:
                if not self._active_tools:
                    self._tool_busy_since = now_mono
                self._active_tools[item_id] = item_type
                return

            if self._active_tools.pop(item_id, None) is not None and not self._active_tools:
                self._close_tool_interval(now_mono)
            self._completed_tool_ids.add(item_id)
            if item_type == 'commandExecution':
                self._counts['command_count'] += 1
                if duration is not None:
                    self._command_duration_ms = (self._command_duration_ms or 0.0) + duration
            elif item_type == 'imageView':
                self._counts['image_view_count'] += 1
            else:
                self._counts['other_tool_count'] += 1
        except Exception:
            pass  # Optional telemetry must never interfere with either streaming guard.

    def _close_tool_interval(self, now_mono):
        busy_m = _finite_nonneg(self._tool_busy_since)
        end_m = _finite_nonneg(now_mono)
        if busy_m is not None and end_m is not None and end_m >= busy_m:
            self._tool_wall_completed_s += end_m - busy_m
            if len(self._tool_intervals) < MAX_TOOL_INTERVALS:
                self._tool_intervals.append([round(busy_m, 6), round(end_m, 6)])
            else:
                self._tool_intervals_truncated = True
        self._tool_busy_since = None

    def _timing_snapshot(self, now_mono, ended_unix=None):
        try:
            if self._frozen_timing is not None:
                return _clone_timing(self._frozen_timing)
            start_m = _finite_nonneg(self._started_mono)
            end_m = _finite_nonneg(now_mono)
            if start_m is None or end_m is None or end_m < start_m:
                return None
            total = end_m - start_m
            wall = self._tool_wall_completed_s
            intervals = [list(iv) for iv in self._tool_intervals]
            truncated = self._tool_intervals_truncated
            busy_m = _finite_nonneg(self._tool_busy_since)
            if busy_m is not None and end_m >= busy_m:
                wall += end_m - busy_m
                if len(intervals) < MAX_TOOL_INTERVALS:
                    intervals.append([round(busy_m, 6), round(end_m, 6)])
                else:
                    truncated = True
            started_unix_val = round(self._started_unix, 6) if _finite_nonneg(self._started_unix) is not None else None
            if _finite_nonneg(ended_unix) is not None:
                ended_unix_val = round(ended_unix, 6)
            elif started_unix_val is not None:
                ended_unix_val = round(self._started_unix + total, 6)
            else:
                ended_unix_val = None
            duration = self._command_duration_ms
            seconds = dict(self._first, total_s=total, tool_wall_s=wall, non_tool_wall_s=max(0.0, total - wall),
                           command_duration_s=None if duration is None else duration / 1000)
            timing = {k: round(v, 3) if v is not None and math.isfinite(v) else None for k, v in seconds.items()}
            return dict(timing, **self._counts, unfinished_tool_count=len(self._active_tools),
                        started_mono=round(start_m, 6), ended_mono=round(end_m, 6),
                        started_unix=started_unix_val, ended_unix=ended_unix_val,
                        boot_id=_BOOT_ID, pid=os.getpid(), tool_intervals=intervals,
                        tool_intervals_truncated=bool(truncated))
        except Exception:
            pass

    def freeze_timing(self, ended_mono=None, ended_unix=None):
        try:
            if self._frozen_timing is None:
                if ended_mono is None:
                    ended_mono = time.monotonic()
                self._frozen_timing = self._timing_snapshot(ended_mono, ended_unix)
                if self._frozen_timing is None:
                    return None
                if self._tool_busy_since is not None:
                    self._close_tool_interval(ended_mono)
            self.value['timing'] = _clone_timing(self._frozen_timing)
            return _clone_timing(self._frozen_timing)
        except Exception:
            pass

    def flush(self):
        timing = self._timing_snapshot(time.monotonic())
        if timing is not None:
            self.value['timing'] = _clone_timing(timing)
        try:
            write(self.path,self.value)
        except (OSError, TypeError, ValueError) as error:
            self.value['write_error'] = type(error).__name__
        self.last_write=time.monotonic()

    def event(self, message):
        if not isinstance(message, dict): return
        method = message.get('method')
        params = message.get('params', {})
        if not isinstance(method, str) or not method or not isinstance(params, dict): return
        if params.get('threadId',self.value['thread_id']) != self.value['thread_id']: return
        if method == 'thread/tokenUsage/updated':
            tokens = params.get('tokenUsage')
            if not isinstance(tokens, dict) or not isinstance(tokens.get('last'), dict):
                return
        if method == 'turn/completed' and not isinstance(params.get('turn'), dict):
            return
        now_mono = time.monotonic()
        if self._observe_timing(message, now_mono) is False:
            return
        self.value.update(event_count=self.value['event_count']+1,last_event=method,last_event_at=now())
        if method == 'thread/tokenUsage/updated':
            self.value['usage'] = usage(tokens['last'])
        if method == 'turn/completed':
            self.value.update(status=params['turn'].get('status','completed'),usage_complete=False)
        if now_mono-self.last_write >= 5 or method in ('turn/completed','thread/tokenUsage/updated'):
            self.flush()

    def started(self, identity):
        self.value.update(turn_id=identity,status='running');self.flush()

    def finish(self, status, *, complete=False, ended_mono=None, ended_unix=None):
        self.freeze_timing(ended_mono, ended_unix=ended_unix)
        raw = self.value['usage']
        self.value['usage'], self.value['usage_status'] = trusted_usage(raw,status == 'completed')
        if raw != self.value['usage']: self.value['observed_transport_usage'] = raw
        self.value.update(status=status,finished_at=now(),usage_complete=complete);self.flush()
