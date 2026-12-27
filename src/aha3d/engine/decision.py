"""Structured model decisions inside a program-driven reconstruction stage.

The controller prepares evidence, validates each response against its schema and
applies the decision. Tool transport exchanges successive requests in a single
app-server turn. The other transports start or resume a turn per decision.
Validated decisions are recorded by name for resuming an interrupted stage.
"""
from concurrent.futures import CancelledError
from contextlib import contextmanager, nullcontext, suppress
from datetime import datetime
from fnmatch import fnmatch
import atexit
import fcntl
import itertools
import json
import logging
import math
import os
from pathlib import Path
import random
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib

from aha3d.io import file_record, now, read, write
from aha3d.engine.budget import BudgetStop, admit, acp_usage
from aha3d.oss_config import DEFAULT_HARNESS
from aha3d.owned_process import cancel_event

# Codex features a decision turn never uses; fewer tools means a shorter fixed prefix.
UNUSED_FEATURES = ('multi_agent', 'plugins', 'apps', 'image_generation', 'browser_use', 'computer_use',
                   'tool_suggest', 'skill_search', 'goals', 'in_app_browser', 'remote_plugin')

NO_TOOLS = '''DECISION TURN RULES. Decide from the attached images and this thread; the program
handles execution. Use no tools. Return one JSON object matching the response schema,
with explanations in its text fields.'''

CORRECTION = '''The program rejected your previous answer: {error}
Return the complete corrected JSON answer for the same request (same schema). Change only
what the rejection requires.'''

CAPACITY = ('at capacity', 'rate limit', 'overloaded', 'temporarily unavailable')

CODEX_RUNTIME = (
    'sessions', 'archived_sessions', 'log', 'logs', '*.log', '*.log.*', 'tmp', '.tmp', 'shell_snapshots',
    'cache', 'models_cache.json', 'plugins', 'packages', 'memories',
    'history.jsonl', 'session_index.jsonl', 'thread-writer-locks', 'db-backups', 'app-server-*', 'ipc',
    'installation_id', 'version.json', '.*_migration', 'tui-thread-reference-capabilities',
    '*.sqlite*', '*.db*', '*.lock*', '*.pid',
)

LOCAL_FILESYSTEMS = {'ext2/ext3', 'xfs', 'btrfs', 'tmpfs', 'ramfs', 'overlayfs', 'zfs', 'f2fs'}
TURN_END = ('task_complete', 'turn_complete', 'turn_aborted')
LOGGER = logging.getLogger(__name__)

DECISION_TOOL = dict(type='function', name='submit_decision',
                     description='Submit the JSON answer to the current request (answer_json "" before the first request); '
                                 'the result is the next request as JSON {"request": text, "images": [paths]}.',
                     inputSchema=dict(type='object', properties=dict(answer_json=dict(type='string')), required=['answer_json']))

TOOL_LOOP = '''DECISION LOOP. This stage runs as ONE conversation turn. Each decision request is the result of
the submit_decision tool, and you answer it by calling submit_decision again. Never reply with a plain
message until a result says STAGE COMPLETE. Use exactly this cell every time, first with ANSWER = "",
then with ANSWER = JSON.stringify(your answer object):
  // @exec: {"max_output_tokens": 20000}
  const out = await tools.submit_decision({answer_json: ANSWER});
  const raw = typeof out === "string" ? out : Array.isArray(out) ? out.map(x => x.text || "").join("") : (out.text || JSON.stringify(out));
  const req = JSON.parse(raw.slice(raw.indexOf("{")));
  text(req.request);
  for (const p of req.images) image((await tools.view_image({path: p})).image_url);
The program may need many minutes before it returns the next request. When a cell reports "Script
running with cell ID N", call the wait tool ONCE with
{"cell_id": "N", "yield_time_ms": 1800000, "max_tokens": 20000}; call it again only if it returns while
the cell is still running. Use the explicit 20000 output-token budget for every exec and every wait
so the complete request, schema and images fit. Open each
image once, in that cell; use no other tool. Every request states its response schema; a rejected answer
returns as a request to correct it.'''


class DecisionError(ValueError):
    resource_stop = None


class AuthenticationRequired(DecisionError):
    resource_stop = 'authentication_required'


class PermissionDenied(DecisionError):
    resource_stop = 'permission_denied'


RESUMABLE_STOPS = (PermissionDenied.resource_stop, AuthenticationRequired.resource_stop, 'cancelled')


class AppServerShutdownError(DecisionError):
    def __init__(self, server):
        super().__init__(f'Could not reap codex app-server PID {server.process.pid}; see {server.transcript}.stderr')
        self.server = server


class StartupError(DecisionError):
    """The agent exited or timed out before it received a prompt."""


class CapacityError(DecisionError):
    """A provider declined a request before any observable work began."""


class PendingDecision(RuntimeError):
    def __init__(self, name, directory):
        super().__init__(f"Decision {name} in {directory} is recorded as running; "
                         f"call resume_failed({name!r}) after its producer stops")


def _text_sha256(text):
    import hashlib
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _local_codex_home():
    for candidate in ('/var/tmp', None, '/tmp', '/dev/shm'):
        root = candidate or tempfile.gettempdir()
        if not os.access(root, os.W_OK | os.X_OK):
            continue
        kind = subprocess.run(['stat', '-f', '-c', '%T', '--', root], capture_output=True, text=True)
        if kind.returncode == 0 and kind.stdout.strip() in LOCAL_FILESYSTEMS:
            try:
                return Path(tempfile.mkdtemp(prefix=f'aha3d-codex-{os.getuid()}-', dir=root))
            except OSError:
                continue
    raise DecisionError('No writable node-local temporary filesystem for Codex')


def _complete_rollout_size(stream):
    end = stream.seek(0, os.SEEK_END)
    while end:
        start = max(0, end - 4096)
        stream.seek(start)
        newline = stream.read(end - start).rfind(b'\n')
        if newline >= 0:
            return start + newline + 1
        end = start
    return 0


def _rollout_rank(path, checkpoint):
    with path.open('rb') as stream:
        length = _complete_rollout_size(stream)
        mtime = os.fstat(stream.fileno()).st_mtime_ns
        if not checkpoint:
            return True, length, mtime
        kinds, key, identity = checkpoint
        needle = identity.encode()
        stream.seek(0)
        remaining = length
        while remaining and (line := stream.readline(remaining)):
            remaining -= len(line)
            if needle not in line or not line.endswith(b'\n'):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            payload = event.get('payload') if isinstance(event, dict) else None
            if isinstance(payload, dict) and payload.get('type', event.get('type')) in kinds and payload.get(key) == identity:
                return True, length, mtime
        return False, length, mtime


def _select_rollout(paths, checkpoint):
    source, (has_checkpoint, length, _) = max(
        ((path, _rollout_rank(path, checkpoint)) for path in paths),
        key=lambda candidate: candidate[1], default=(None, (False, 0, 0)))
    if has_checkpoint and length:
        return source, length


def _copy_rollout(source, target, *, length=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix='.rollout-')
    try:
        with os.fdopen(fd, 'wb') as stream, source.open('rb') as rollout:
            if length is None:
                length = _complete_rollout_size(rollout)
            if not length:
                raise OSError(f'Codex rollout has no complete records: {source}')
            rollout.seek(0)
            while length:
                block = rollout.read(min(length, 1 << 20))
                if not block:
                    raise OSError(f'Codex rollout was truncated while copying {source}')
                stream.write(block)
                length -= len(block)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _toml_string(value):
    return json.dumps(value, ensure_ascii=False).replace('\x7f', r'\u007f')


def _toml_value(value):
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, dict):
        entries = (f'{_toml_string(key)} = {_toml_value(item)}' for key, item in value.items())
        return '{' + ', '.join(entries) + '}'
    if isinstance(value, list):
        return '[' + ', '.join(map(_toml_value, value)) + ']'
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return repr(value)
    return value.isoformat()


class OutputGuardError(DecisionError):
    """An interrupted answer must never be treated as a recoverable parsed decision."""
    pass


def events(log):
    found = []
    if Path(log).exists():
        for line in Path(log).read_text(errors='replace').splitlines():
            try:
                found.append(json.loads(line))
            except ValueError:
                continue
    return found


def turn_usage(found):
    usage = {}
    for event in found:
        if event.get('type') == 'turn.completed' and event.get('usage'):
            for key, value in event['usage'].items():
                if isinstance(value, int):
                    usage[key] = usage.get(key, 0) + value
    if 'input_tokens' in usage and 'cached_input_tokens' in usage:
        usage['uncached_input_tokens'] = usage['input_tokens'] - usage['cached_input_tokens']
    return usage


def tool_items(found):
    """Items other than messages, reasoning and transport notices: a decision turn should have none."""
    return [e['item'].get('type') for e in found if e.get('type') == 'item.completed'
            and e.get('item', {}).get('type') not in ('agent_message', 'reasoning', 'error')]


def run_process(command, log, *, cwd, prompt, timeout, env=None):
    log = Path(log)
    with log.open('w') as stream:
        child = subprocess.Popen(list(map(str, command)), cwd=cwd, env=dict(os.environ, **(env or {})),
                                 stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        receipt = dict(pid=child.pid, command=list(map(str, command)), started_at=now())
        write(str(log) + '.process.json', receipt)
        try:
            child.communicate(prompt.encode(), timeout=timeout)
            code = child.returncode
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            code = 124
    receipt.update(returncode=code, finished_at=now())
    write(str(log) + '.process.json', receipt)
    Path(str(log) + '.exit').write_text(str(code) + '\n')
    return code


class AppServer:
    """One long-lived `codex app-server` process: newline-delimited JSON-RPC on stdio."""

    def __init__(self, command, *, cwd, env, transcript, experimental=False):
        self.transcript = Path(transcript)
        self.closing = False
        self.selector = None
        self.stderr = open(str(transcript) + '.stderr', 'ab')
        self.transport_monitor = None
        with suppress(Exception):
            from aha3d.engine.transport_monitor import TransportMonitor
            st = os.fstat(self.stderr.fileno())
            self.transport_monitor = TransportMonitor(
                str(transcript) + '.stderr',
                bound_dev_ino=(st.st_dev, st.st_ino),
                initial_offset=st.st_size,
            )
        try:
            self.process = subprocess.Popen(list(map(str, command)), cwd=cwd, env=dict(os.environ, **env), stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=self.stderr, start_new_session=True)
        except BaseException:
            self.stderr.close()
            raise
        try:
            self.selector = selectors.DefaultSelector()
            self.selector.register(self.process.stdout, selectors.EVENT_READ)
            self.buffer, self.ids = b'', itertools.count(1)
            capabilities = dict(experimentalApi=True) if experimental else {}
            self.request('initialize', dict(clientInfo=dict(name='aha3d-fixed', version='1'), capabilities=capabilities), timeout=120)
            self.send(dict(method='initialized'))
        except BaseException:
            self.close()
            raise

    def alive(self):
        return self.process.poll() is None

    def log(self, direction, message):
        with self.transcript.open('a') as stream:
            stream.write(json.dumps(dict(at=now(), direction=direction, message=message)) + '\n')

    def send(self, message):
        self.log('out', message)
        try:
            self.process.stdin.write((json.dumps(message) + '\n').encode())
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise DecisionError('codex app-server closed its input; see %s.stderr' % self.transcript) from error

    def read(self, deadline):
        """The next message, or None at the deadline."""
        while b'\n' not in self.buffer:
            if not self.alive() and not self.selector.select(0):
                raise DecisionError('codex app-server exited (%s); see %s.stderr' % (self.process.returncode, self.transcript))
            if not self.selector.select(max(0, min(5, deadline - time.monotonic()))):
                if time.monotonic() >= deadline:
                    return None
                continue
            chunk = os.read(self.process.stdout.fileno(), 1 << 20)
            if not chunk:
                raise DecisionError('codex app-server closed its output; see %s.stderr' % self.transcript)
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b'\n', 1)
        try:
            return json.loads(line)
        except ValueError:
            return dict(method='unparsed', params=dict(text=line.decode(errors='replace')[:2000]))

    def handle(self, message, sink, accept=()):
        """Decline server requests (decision turns grant no tools or approvals) except ACCEPT; pass messages on."""
        if 'method' in message and 'id' in message and message['method'] not in accept:
            self.send(dict(id=message['id'], error=dict(code=-32601, message='Decision turns grant no tools or approvals')))
        if sink is not None and 'method' in message:
            sink(message)

    def request(self, method, params, *, timeout=600, sink=None):
        number = next(self.ids)
        self.send(dict(id=number, method=method, params=params))
        deadline = time.monotonic() + timeout
        while True:
            message = self.read(deadline)
            if message is None:
                raise DecisionError('codex app-server did not answer %s within %d s' % (method, timeout))
            if message.get('id') == number and 'method' not in message:
                if 'error' in message:
                    raise DecisionError('%s failed: %s' % (method, json.dumps(message['error'])[:1000]))
                return message.get('result') or {}
            self.handle(message, sink)

    def turn(self, thread, text, images, schema, effort, timeout, *, model=None,
             max_answer_chars=None, max_json_whitespace_chars=2048,
             max_json_trailing_whitespace_chars=512, progress=None, idle_timeout=None, usage_guard=None, service_tier=None):
        """Run one guarded decision turn. Interrupts never yield a partial success."""
        from aha3d.engine.answer_guard import AnswerGuard
        guard = AnswerGuard(max_answer_chars,max_json_whitespace_chars,max_json_trailing_whitespace_chars)
        found, pending, identity, interrupted = [], [], None, False
        last_activity = time.monotonic()
        params = dict(threadId=thread, effort=effort, outputSchema=schema, input=[
            dict(type='text', text=text, text_elements=[]), *[dict(type='localImage', path=str(p)) for p in images]])
        if model is not None: params['model'] = model
        if service_tier is not None: params['serviceTierForTurn'] = service_tier

        def abort(reason, error_type=OutputGuardError):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                # Do not recursively read RPC replies inside turn/start's event sink.
                # This also catches early deltas before the turn/start reply arrives.
                try:
                    self.send(dict(id=next(self.ids), method='turn/interrupt',
                                   params=dict(threadId=thread, turnId=identity)))
                except (OSError, DecisionError) as error:
                    reason += '; interrupt delivery failed: ' + str(error)[:200]
            raise error_type(reason + '; interrupt requested once, incomplete output is not a decision')

        def receive(message):
            nonlocal identity, last_activity
            payload = message.get('params') or {}
            if payload.get('threadId',thread) != thread: return
            turn = payload.get('turnId')
            if message.get('method') in ('turn/started','turn/completed'):
                turn = payload.get('turn',{}).get('id',turn)
            if identity is None:
                if message.get('method') == 'turn/started' and turn is not None:
                    identity = turn
                    if progress: progress.started(identity)
                    waiting = list(pending); pending.clear()
                    for buffered in waiting: receive(buffered)
                else:
                    # A prior turn may leave delayed usage/completion notifications.
                    # Only the new start event/reply establishes current-turn identity.
                    if turn is not None or message.get('method') in ('item/agentMessage/delta','item/completed'):
                        pending.append(message)
                    return
            if turn is not None and turn != identity: return
            found.append(message)
            method = message.get('method', '')
            if method.startswith(('item/', 'turn/')) or method == 'thread/tokenUsage/updated':
                last_activity = time.monotonic()
            if progress: progress.event(message)
            if usage_guard:
                try: usage_guard(message)
                except BudgetStop as error: abort(str(error), BudgetStop)
            reason = guard.observe(message)
            if reason and identity is not None: abort(reason)

        deadline = time.monotonic() + timeout
        result = self.request('turn/start', params, timeout=min(600,timeout), sink=receive)
        returned_id = result['turn']['id']
        if identity is not None and identity != returned_id:
            raise DecisionError('turn/start response identity differs from streamed decision')
        if identity is None:
            identity = returned_id
            if progress: progress.started(identity)
        waiting = list(pending); pending.clear()
        for buffered in waiting: receive(buffered)
        if guard.violation: abort(guard.violation)
        while not any(m.get('method') == 'turn/completed' and m['params']['turn']['id'] == identity for m in found):
            wait_until = min(deadline, last_activity + idle_timeout) if idle_timeout else deadline
            message = self.read(wait_until)
            if message is None:
                reason = ('Decision request made no progress for %d s' % idle_timeout
                          if idle_timeout and wait_until < deadline else 'Decision turn exceeded %d s' % timeout)
                try:
                    self.request('turn/interrupt', dict(threadId=thread, turnId=identity), timeout=60)
                finally:
                    raise DecisionError(reason)
            self.handle(message, receive)
        return found

    def close(self):
        self.closing = True
        try:
            # EOF gives the server a chance to flush its rollout and exit on its own.
            with suppress(OSError):
                self.process.stdin.close()
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(self.process.pid, sig)
                else:
                    return
            self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise AppServerShutdownError(self) from error
        finally:
            for resource in (self.selector, self.process.stdin, self.process.stdout, self.stderr):
                if resource is not None:
                    with suppress(OSError):
                        resource.close()


def app_turn(found):
    """Answer text, per-turn usage, status, error and tool items of one app-server turn."""
    texts = [m['params']['item'].get('text') for m in found if m.get('method') == 'item/completed'
             and m['params']['item'].get('type') == 'agentMessage']
    usage = next((m['params']['tokenUsage']['last'] for m in reversed(found) if m.get('method') == 'thread/tokenUsage/updated'), {})
    usage = dict(input_tokens=usage.get('inputTokens'), cached_input_tokens=usage.get('cachedInputTokens'),
                 output_tokens=usage.get('outputTokens'), reasoning_output_tokens=usage.get('reasoningOutputTokens')) if usage else {}
    if usage.get('input_tokens') is not None and usage.get('cached_input_tokens') is not None:
        usage['uncached_input_tokens'] = usage['input_tokens'] - usage['cached_input_tokens']
    turn = next((m['params']['turn'] for m in found if m.get('method') == 'turn/completed'), {})
    errors = [m['params'].get('error', {}).get('message', '') for m in found if m.get('method') == 'error']
    tools = [m['params']['item'].get('type') for m in found if m.get('method') == 'item/completed'
             and m['params']['item'].get('type') not in ('userMessage', 'agentMessage', 'reasoning', 'hookPrompt')]
    error = (turn.get('error') or {}).get('message') or ' '.join(errors)
    return (texts[-1] if texts else None), usage, turn.get('status'), error, tools


class Thread:
    """One conversation of decision turns, persisted in DIRECTORY/thread.json."""

    def __init__(self, directory, *, model, effort='high', codex='codex', disable=UNUSED_FEATURES, timeout=3600,
                 env=None, capacity_waits=(60, 180, 600), transport='tool', budget=None, budget_stage='geometry', deadline_unix=None,
                 max_answer_chars=None, max_json_whitespace_chars=2048, max_json_trailing_whitespace_chars=512,
                 service_tier=None, config=None):
        self.agent_config = config or {}
        if config is None and transport == 'acp':
            self.agent_config = {'harness': 'codex'}
        harness = self.agent_config.get('harness', DEFAULT_HARNESS)
        if config is not None:
            transport = 'app-server' if harness == 'native' else 'acp'
            budget = config.get('model_budget')
            service_tier = config.get('runtime', {}).get('service_tier')
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'thread.json'
        self.codex, self.disable, self.timeout, self.env, self.waits = codex, tuple(disable), timeout, env or {}, capacity_waits
        self.service_tier = service_tier
        self.server, self.pending = None, None
        self._base_codex_home = Path(os.environ.get('CODEX_HOME') or Path.home() / '.codex').expanduser().resolve()
        self._codex_home = None
        self._owns_codex_home = False
        self._unpublished_rollout = False
        self._producer_lock = None
        self.deadline_unix = deadline_unix
        from aha3d.engine.answer_guard import limit
        self.answer_limits = dict(max_answer_chars=limit(max_answer_chars,'max_answer_chars'),
            max_json_whitespace_chars=limit(max_json_whitespace_chars,'max_json_whitespace_chars'),
            max_json_trailing_whitespace_chars=limit(max_json_trailing_whitespace_chars,'max_json_trailing_whitespace_chars'))
        from aha3d.engine.budget import ModelBudget
        self.budget = ModelBudget(budget) if budget else None
        self.budget_stage = budget_stage
        if transport not in ('tool', 'app-server', 'exec', 'acp'):
            raise DecisionError('Unknown decision transport: ' + transport)
        with self._lock_thread() if transport == 'acp' else nullcontext():
            if self.path.exists():
                self.state = read(self.path)
                if (self.state['model'], self.state['effort']) != (model, effort):
                    raise DecisionError('Decision thread model/effort changed; use a new directory')
                self.state.setdefault('transport', 'exec')
                if (self.state['transport'] == 'acp') != (transport == 'acp') or (
                        transport == 'acp' and self.state.get('harness') != harness):
                    raise DecisionError('Decision harness changed. Use a new directory.')
            else:
                self.state = dict(model=model, effort=effort, thread=None, calls=[], created_at=now(), transport=transport,
                                  policy='One thread per stage; one tool-free turn per decision; corrections in the same thread')
                if transport == 'acp':
                    self.state['harness'] = harness
                self._save()
        if self.budget and self.state['transport'] != 'app-server':
            raise DecisionError('Budgeted model calls require the metered app-server transport')

    def enable_local_tools(self, cwd, instructions, *, resend=None, call_work_dir=None, writable='full'):
        """Opt reconstruction threads into native code tools, including resumed sessions.

        By default the instructions are prepended to every decision (geometry). Opt-in
        resend='after_compaction' sends them with the first decision of the thread and again only
        after the model's context was compacted (a contextCompaction item in a turn), after a
        failed turn or when they change; call_work_dir='work' creates DIRECTORY/NN_name/work for
        every decision before its turn (appearance)."""
        if resend not in (None, 'after_compaction'):
            raise DecisionError('Unknown tool-instruction policy: %s' % resend)
        workdir = str(Path(cwd).resolve())
        changed = not self.state.get('local_tools') or self.state.get('tool_workdir') != workdir
        if self.state['transport'] == 'acp':
            changed = changed or writable != self.state.get('access')
        if changed and self.server:
            self.close()
            self.server = None
        with self._producer():
            if self.state['transport'] == 'acp':
                self.state['access'] = writable
            if self.state.get('tool_instructions') != instructions:
                self.state.pop('instructions_delivered_to', None)
            self.state.update(local_tools=True, tool_workdir=workdir, tool_instructions=instructions,
                              policy='Persistent reconstruction conversation with native code tools and structured decisions')
            if resend:
                delivered = self.state.get('tool_instructions_deliveries') or []
                if not delivered:
                    self.state['tool_instructions_due'] = 'first_decision'
                elif delivered[-1].get('sha256') != _text_sha256(instructions):
                    self.state['tool_instructions_due'] = 'instructions_changed'
                self.state['tool_instructions_policy'] = resend
            else:  # the default: prepend to every decision, or once per conversation when host managed
                self.state.pop('tool_instructions_policy', None)
                self.state.pop('tool_instructions_due', None)
            if call_work_dir:
                self.state['call_work_dir'] = call_work_dir
            self._save()

    def _instructed(self, name, text):
        """TEXT with the tool instructions in front when they are due (opt-in policy only)."""
        due = self.state.get('tool_instructions_due')
        if not due:
            return text
        self.state.setdefault('tool_instructions_deliveries', []).append(
            dict(call=name, reason=due, at=now(), sha256=_text_sha256(self.state['tool_instructions'])))
        self.state['tool_instructions_due'] = None
        self._save()
        return self.state['tool_instructions'] + '\n' + text

    def _note_compactions(self, record, attempt, found):
        """Record context compactions of a turn; the instructions are sent again with the next request."""
        items = [m['params']['item'].get('id') for m in found if m.get('method') == 'item/completed'
                 and (m.get('params', {}).get('item') or {}).get('type') == 'contextCompaction']
        if items:
            attempt['context_compactions'] = len(items)
            self.state.setdefault('context_compactions', []).append(
                dict(call=record['name'], attempt=len(record['attempts']), items=items, at=now()))
            if self.state.get('tool_instructions_policy'):
                self.state['tool_instructions_due'] = 'after_compaction'

    @property
    def workdir(self):
        return Path(self.state.get('tool_workdir', self.directory))

    @property
    def sandbox(self):
        return 'danger-full-access' if self.state.get('local_tools') else 'read-only'

    @property
    def thread_id(self):
        return self.state['thread']

    def _save(self):
        write(self.path, self.state, compact=True)

    def logs(self):
        return [a['log'] for c in self.state['calls'] for a in c['attempts'] if a.get('log')]

    def _runtime_service_tier(self):
        tier = getattr(self, 'service_tier', None)
        if tier is not None:
            return tier
        context_path = self.directory / 'reconstruction_context.json'
        if context_path.is_file():
            with suppress(OSError, ValueError, TypeError):
                ctx = read(context_path)
                if isinstance(ctx, dict):
                    runtime = ctx.get('runtime')
                    tier = (runtime.get('service_tier') if isinstance(runtime, dict) else None) or ctx.get('service_tier')
                    if tier is not None:
                        return tier
        return self.env.get('AHA3D_SERVICE_TIER') or os.environ.get('AHA3D_SERVICE_TIER')

    def _effective_service_tier(self):
        if self.budget and self.budget.policy.get('service_tier') is not None:
            return 'fast' if self.budget.policy['service_tier'] == 'fast' else None
        return 'fast' if self._runtime_service_tier() == 'fast' else None

    def command(self, schema, result, images):
        flags = [part for feature in self.disable for part in ('--disable', feature)]
        # Reconstruction opts into native code tools; fixed decision baselines retain read-only.
        config = ['-c', 'approval_policy="never"', '--sandbox', self.sandbox, '-c', 'project_doc_max_bytes=0']
        if self._effective_service_tier() == 'fast':
            config += ['-c', 'service_tier="fast"']
        effort = ['-c', 'model_reasoning_effort="%s"' % self.state['effort']]
        attach = [part for image in images for part in ('--image', str(image))]
        tail = ['--json', '--output-schema', str(schema), '--output-last-message', str(result)]
        if self.thread_id:
            return [self.codex, 'exec', *flags, '-C', str(self.workdir), *config, 'resume', '--skip-git-repo-check',
                    '--model', self.state['model'], *effort, *attach, *tail, self.thread_id, '-']
        return [self.codex, 'exec', *flags, '--model', self.state['model'], *effort, *config, '--skip-git-repo-check',
                '-C', str(self.workdir), *attach, *tail, '-']

    def config(self):
        flags = [part for feature in self.disable for part in ('--disable', feature)]
        if self.state.get('host_managed_reconstruction'):
            skills = sorted((self.workdir/'.agents/skills').rglob('SKILL.md'))
            if skills:
                paths = (json.dumps(str(p.resolve()), ensure_ascii=False).replace('\x7f', r'\u007f') for p in skills)
                entries = ','.join('{path=' + path + ',enabled=false}' for path in paths)
                flags += ['-c', 'skills.config=[' + entries + ']']
        config = [*flags, '-c', 'approval_policy="never"', '-c', 'sandbox_mode="%s"' % self.sandbox, '-c', 'project_doc_max_bytes=0',
                  '-c', 'model_reasoning_effort="%s"' % self.state['effort']]
        if self._effective_service_tier() == 'fast':
            config += ['-c', 'service_tier="fast"']
        return config

    def _rollouts(self, sessions, thread_id=None):
        return list(sessions.glob(f'*/*/*/rollout-*-{thread_id or self.thread_id}.jsonl'))

    def _explicit_codex_home(self):
        return (self.workdir / Path(self.env['CODEX_HOME']).expanduser()).resolve()

    def _link_codex_config(self):
        for source in self._base_codex_home.iterdir():
            if not any(fnmatch(source.name, pattern) for pattern in CODEX_RUNTIME):
                (self._codex_home / source.name).symlink_to(source)
        try:
            with (self._base_codex_home / 'config.toml').open('rb') as stream:
                config = tomllib.load(stream)
        except (FileNotFoundError, tomllib.TOMLDecodeError):
            return
        relocated = False
        for table in (config, *config.get('profiles', {}).values()):
            for key, value in table.items():
                if not key.endswith(('instructions_file', 'prompt_file')) or not isinstance(value, str):
                    continue
                relative = Path(os.path.normpath(value))
                if relative.is_absolute():
                    continue
                if '..' in relative.parts:
                    table[key] = str((self._base_codex_home / value).resolve())
                    relocated = True
                    continue
                source, target = self._base_codex_home / relative, self._codex_home / relative
                if source.is_file() and not target.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.symlink_to(source)
        if relocated:
            target = self._codex_home / 'config.toml'
            contents = ''.join(f'{_toml_string(key)} = {_toml_value(value)}\n' for key, value in config.items())
            target.unlink()
            target.write_text(contents, encoding='utf-8')

    def _prepare_codex_home(self):
        if self._codex_home is None:
            if 'CODEX_HOME' in self.env:
                self._codex_home = self._explicit_codex_home()
                self._codex_home.mkdir(parents=True, exist_ok=True)
            else:
                self._codex_home = _local_codex_home()
                self._owns_codex_home = True
            atexit.register(self.close)
            if self._owns_codex_home and self._base_codex_home.is_dir():
                self._link_codex_config()
        rollout = self._restore_rollout()
        if self._owns_codex_home and self.state.get('codex_home') != str(self._codex_home):
            self.state['codex_home'] = str(self._codex_home)
            self._save()
        return rollout

    def _restore_rollout(self):
        if not self.thread_id:
            return None
        sessions = self._codex_home / 'sessions'
        roots = [sessions]
        if self._owns_codex_home:
            recorded = self.state.get('codex_home')
            if recorded and Path(recorded) != self._codex_home:
                roots.append(Path(recorded) / 'sessions')
            roots.append(self._base_codex_home / 'sessions')
        matches = {path: root for root in roots for path in self._rollouts(root)}
        standalone = self.directory / 'rollout.jsonl'
        candidates = [*matches, standalone] if self._owns_codex_home and standalone.is_file() else matches
        checkpoint = self.state.get('last_checkpoint')
        selected = _select_rollout(candidates, checkpoint)
        if selected is None:
            raise DecisionError(f'No Codex rollout for {self.thread_id} in {sessions} with checkpoint {checkpoint}')
        source, length = selected
        if source in matches:
            target = sessions / source.relative_to(matches[source])
            if source == target and source.stat().st_size == length:
                return target
        else:
            # A standalone copy has no date path. Recover it from the session metadata.
            with source.open() as stream:
                meta = json.loads(stream.readline())
            stamp = datetime.fromisoformat((meta['payload'].get('timestamp') or meta['timestamp']).replace('Z', '+00:00'))
            name = f'rollout-{stamp:%Y-%m-%dT%H-%M-%S}-{self.thread_id}.jsonl'
            target = sessions / stamp.strftime('%Y/%m/%d') / name
        _copy_rollout(source, target, length=length)
        if not _select_rollout([target], checkpoint):
            raise DecisionError(f'Restored Codex rollout at {target} is missing checkpoint {checkpoint}')
        return target

    def _rollout_checkpoint(self, thread_id, checkpoint):
        sessions = self._codex_home / 'sessions'
        deadline = time.monotonic() + 10
        while True:
            try:
                if selected := _select_rollout(self._rollouts(sessions, thread_id), checkpoint):
                    return selected
            except OSError as error:
                raise DecisionError(f'Could not sync Codex rollout in {sessions}: {error}') from error
            if time.monotonic() >= deadline:
                raise DecisionError(f'Could not sync Codex rollout for {thread_id} in {sessions}: checkpoint unavailable')
            time.sleep(0.05)

    def _publish_rollout(self, source, length, checkpoint):
        if self._owns_codex_home:
            target = self._base_codex_home / source.relative_to(self._codex_home)
            try:
                source_rank = (True, length, source.stat().st_mtime_ns)
                if target.exists() and source_rank < _rollout_rank(target, checkpoint):
                    return
                _copy_rollout(source, target, length=length)
                if not _select_rollout([target], checkpoint):
                    raise DecisionError(f'Published Codex rollout at {target} is missing checkpoint {checkpoint}')
            except OSError as error:
                raise DecisionError(f'Could not sync Codex rollout from {source} to {target}: {error}') from error

    def _sync_rollouts(self, *, checkpoint=None):
        if self._codex_home is not None and self.thread_id:
            required = checkpoint or self.state.get('last_checkpoint')
            source, length = self._rollout_checkpoint(self.thread_id, required)
            self._publish_rollout(source, length, required)
            if checkpoint:
                self.state['last_checkpoint'] = checkpoint
                self._save()

    def session(self):
        """Start one persistent agent for this conversation, restoring it when possible."""
        if self.state['transport'] == 'acp':
            if self.server is None:
                previous = self.thread_id
                self.server = self._open()
                self.state['thread'] = self.server.session_id
                if previous and not self.server.restored:
                    self.state.pop('instructions_delivered_to', None)
                    self.state['replaced_session'] = previous
                    self.state['needs_context'] = True
                self._save()
            return self.server
        if self.server:
            if self.server.alive() and not self.server.closing:
                return self.server
            self.server.close()
            self.server = None
        self.pending = None
        rollout = self._prepare_codex_home()
        tool = self.state['transport'] == 'tool'
        # Config overrides also keep state local when the base config or environment sets these paths.
        flags = ['-c', 'sqlite_home=' + json.dumps(str(self._codex_home)),
                 '-c', 'log_dir=' + json.dumps(str(self._codex_home / 'log'))]
        env = dict(self.env, CODEX_HOME=str(self._codex_home))
        resume_path = dict(path=str(rollout)) if rollout and len(self._rollouts(self._codex_home / 'sessions')) > 1 else {}
        try:
            server = AppServer([self.codex, 'app-server', *self.config(), *flags], cwd=self.workdir, env=env,
                               transcript=self.directory / 'app_server.jsonl', experimental=tool or bool(resume_path))
        except AppServerShutdownError as error:
            self.server = error.server
            raise
        self.server = server
        try:
            if self.thread_id:
                server.request('thread/resume', dict(threadId=self.thread_id, cwd=str(self.workdir), **resume_path,
                    **(dict(sandbox=self.sandbox, approvalPolicy='never') if self.state.get('local_tools') else {})))
            else:
                start = dict(model=self.state['model'], cwd=str(self.workdir), sandbox=self.sandbox, approvalPolicy='never')
                if tool:
                    start['dynamicTools'] = [DECISION_TOOL]
                result = server.request('thread/start', start)
                identity = result['thread']['id']
                if not self._rollouts(self._codex_home / 'sessions', identity):
                    # Naming materializes a new, empty rollout without starting a model turn.
                    server.request('thread/name/set', dict(threadId=identity, name='AHA-3D decisions'))
                checkpoint = (('session_meta',), 'id', identity)
                source, length = self._rollout_checkpoint(identity, checkpoint)
                self._unpublished_rollout = True
                self._publish_rollout(source, length, checkpoint)
                self.state.update(thread=identity, last_checkpoint=checkpoint)
                self._save()
                self._unpublished_rollout = False
        except BaseException:
            server.close()
            self.server = None
            raise
        return server

    def close(self):
        try:
            if self.server and self.server.alive() and self.pending is not None:
                # End the decision turn: the model replies once and the turn completes.
                try:
                    self.server.send(dict(id=self.pending['id'], result=dict(success=True, contentItems=[dict(
                        type='inputText', text=json.dumps(dict(request='STAGE COMPLETE. Reply with the single word done.', images=[])))])))
                    deadline = time.monotonic() + 300
                    while True:
                        message = self.server.read(deadline)
                        if message is None or message.get('method') == 'turn/completed':
                            break
                        self.server.handle(message, None)
                except DecisionError:
                    pass
        finally:
            self.pending = None
            try:
                if self.server:
                    self.server.close()
                    self.server = None
                if self.state['transport'] != 'acp':
                    self._sync_rollouts()
                if self._owns_codex_home and not self._unpublished_rollout:
                    shutil.rmtree(self._codex_home)
                self._codex_home = None
                self._owns_codex_home = False
                self._unpublished_rollout = False
                atexit.unregister(self.close)
            except (OSError, DecisionError):
                LOGGER.exception('Codex home retained for recovery at %s', self._codex_home)
                raise
            finally:
                if self.server is None or not self.server.alive():
                    self._release_producer_lock()

    def _turn(self, call, record, text, images):
        started = time.monotonic()
        text_bytes = len(text.encode('utf-8'))
        schema_bytes = (call / 'schema.json').stat().st_size
        from .evidence import describe
        media = [describe(p) for p in images]
        image_bytes = [m["bytes"] for m in media]
        payload = dict(started_at=now(), text_bytes=text_bytes, schema_bytes=schema_bytes,
                       image_count=len(images), image_bytes=sum(image_bytes), media=media,
                       pixels=sum(m['width']*m['height'] for m in media),
                       largest_image_bytes=max(image_bytes, default=0), status='running',
                       historical_thresholds_exceeded=dict(text_14kb=text_bytes > 14000,
                           text_schema_48kb=text_bytes + schema_bytes > 48000,
                           images_8=len(images) > 8, image_bytes_6mb=sum(image_bytes) > 6000000),
                       threshold_action='log_only')
        record.setdefault('payloads', []).append(payload)
        self._save()
        try:
            if self.state['transport'] == 'acp':
                answer = self._acp_turn(call, record, text, images)
            elif self.state['transport'] == 'tool':
                answer = self._tool_turn(call, record, text, images)
            elif self.state['transport'] == 'app-server':
                with self.budget.turn_lock if self.budget else nullcontext():
                    if self.budget and self.deadline_unix is not None and time.time() >= self.deadline_unix:
                        raise BudgetStop('Model deadline reached while waiting for budget turn')
                    answer = self._app_turn(call, record, text, images)
            else:
                answer = self._exec_turn(call, record, text, images)
            payload['status'] = 'completed'
            return answer
        except BaseException as exc:
            payload.update(status='failed', error=str(exc))
            raise
        finally:
            payload.update(finished_at=now(), wall_seconds=time.monotonic() - started)
            failed_app_turn = payload['status'] == 'failed' and self.state['transport'] == 'app-server'
            with suppress(Exception) if failed_app_turn else nullcontext():
                self._save()

    def _remaining(self):
        if self.deadline_unix is None:
            return self.timeout
        remaining = self.deadline_unix - time.time()
        if remaining <= 0:
            raise BudgetStop('Stage deadline reached before starting the next decision')
        return remaining

    def _open(self):
        from .acp_session import Session
        timeout = min(120, self._remaining())
        client = Session(self.agent_config, self.workdir, self.env, self.state.get('access', 'read'), self.directory)
        return client.start(self.thread_id, timeout)

    def reconnect(self):
        """Resolve a saved session before deciding which images still need delivery."""
        if self.state['transport'] != 'acp' or self.server or not self.thread_id:
            return False
        with self._producer():
            self.session()
            return bool(self.state.get('needs_context'))

    def _context(self):
        """Point a replacement agent at the verified revision and saved decisions."""
        answers = [call['answer'] for call in self.state['calls'] if call['status'] == 'validated']
        context = dict(decision_log=str(self.path), latest_answers=answers[-4:])
        if root := self.agent_config.get('_geometry_out'):
            state = Path(root) / 'agent_state.json'
            if state.exists():
                scene = read(state)
                context.update(state=str(state), candidate=scene.get('active_candidate'),
                               preparation=scene.get('preparation_handoff'), operations=str(state.with_name('operations.md')))
        if answers and not self.state.get('local_tools'):
            context['prior_answer'] = read(answers[-1])
        return ('Resuming in a fresh session. Use the verified scene and saved decisions below. '
                'Inspect previous evidence again as needed. Do not repeat completed operations.\n'
                + json.dumps(context, separators=(',', ':')) + '\n')

    def _acp_turn(self, call, record, text, images):
        from .answer_guard import AnswerGuard

        schema = read(call / 'schema.json')
        contract = (f"\nDecision: {record['name']}\nReturn exactly one JSON object with no markdown or other text. "
                    "Use this JSON Schema:\n" + json.dumps(schema, separators=(',', ':')))
        for wait in (*self.waits, None):
            index = len(record['attempts']) + 1
            log = call / f'turn_{index:02d}.jsonl'
            attempt = dict(log=str(log), at=now(), images=len(images), completed=False, usage_incomplete=True)
            record['attempts'].append(attempt)
            self._save()
            try:
                agent = self.session()
                record['session_id'] = self.thread_id
                prompt = text + contract
                if self.state.get('needs_context'):
                    prompt = self._context() + prompt
                if self.state.get('local_tools') and self.state.get('instructions_delivered_to') != self.thread_id:
                    prompt = self.state['tool_instructions'] + '\n' + prompt
                with admit(self.agent_config, attempt) as remaining:
                    timeout = self._remaining()
                    if remaining is not None:
                        prompt += f'\nRemaining geometry token budget: {remaining}. Prioritize the most important work.'
                    (call / f'prompt_{index:02d}.md').write_text(prompt)
                    self._save()
                    guard = AnswerGuard(
                        self.answer_limits['max_answer_chars'],
                        self.answer_limits['max_json_whitespace_chars'],
                        self.answer_limits['max_json_trailing_whitespace_chars'],
                    )
                    answer = agent.turn(
                        prompt, images, schema=schema, model=record['model'], effort=record['effort'],
                        timeout=timeout, log=log, attempt=attempt, guard=guard,
                        idle_timeout=self.timeout if self.deadline_unix else None,
                    )
                self.state.pop('needs_context', None)
                if attempt.get('context_compactions'):
                    self.state.setdefault('context_compactions', []).append(dict(call=record['name'], at=now()))
                    self.state.pop('instructions_delivered_to', None)
                elif self.state.get('local_tools'):
                    self.state['instructions_delivered_to'] = self.thread_id
                return answer
            except StartupError:
                attempt['startup_failed'] = True
                raise
            except CapacityError:
                if wait is None or self.agent_config.get('token_budget'):
                    raise
                attempt['retry_after'] = random.uniform(wait / 2, wait)
                self._save()
            delay = min(attempt['retry_after'], self._remaining())
            cancel = cancel_event.get()
            if cancel is None:
                time.sleep(delay)
            elif cancel.wait(delay):
                raise CancelledError()

    def _await_call(self, server, found, deadline):
        """Messages until the model's next submit_decision call; None when the turn ended instead."""
        while True:
            message = server.read(deadline)
            if message is None:
                raise DecisionError('No decision within %d s' % self.timeout)
            server.handle(message, found.append, accept=('item/tool/call',))
            if message.get('method') == 'item/tool/call' and message['params'].get('tool') == 'submit_decision':
                return message
            if message.get('method') == 'turn/completed':
                self._sync_rollouts(checkpoint=(TURN_END, 'turn_id', message['params']['turn']['id']))
                return None

    def _tool_turn(self, call, record, text, images):
        """Deliver one request as the result of the pending submit_decision call; return the next call's answer."""
        number = len(record['attempts']) + 1
        log = call / ('turn_%02d.jsonl' % number)
        (call / ('prompt_%02d.md' % number)).write_text(text)
        server, found = self.session(), []
        deadline = time.monotonic() + self.timeout
        for restart in range(2):
            if self.pending is None:
                # A new turn (first decision, a restarted controller, or a model that ended the turn).
                turn_params = dict(threadId=self.thread_id, input=[dict(type='text', text=(TOOL_LOOP.replace('use no other tool', 'use native tools as needed between decisions')
                    if self.state.get('local_tools') else TOOL_LOOP), text_elements=[])])
                if (tier := self._effective_service_tier()) is not None:
                    turn_params['serviceTierForTurn'] = tier
                server.request('turn/start', turn_params, sink=found.append)
                self.pending = self._await_call(server, found, deadline)
                if self.pending is None:
                    continue
            schema = json.dumps(read(call / 'schema.json'), separators=(',', ':'))
            request = dict(request=text + '\nRESPONSE SCHEMA of answer_json (JSON Schema; every key required): ' + schema,
                           images=[str(p) for p in images])
            server.send(dict(id=self.pending['id'], result=dict(success=True, contentItems=[dict(type='inputText', text=json.dumps(request))])))
            self.pending = self._await_call(server, found, deadline)
            if self.pending is not None:
                # Rollout readers inspect tool output while this long-lived turn is paused.
                self._sync_rollouts(checkpoint=(('function_call',), 'call_id', self.pending['params']['callId']))
                break
        log.write_text('\n'.join(json.dumps(m, separators=(',', ':')) for m in [dict(type='thread.started', thread_id=self.thread_id), *found]) + '\n')
        usage = {}
        for message in found:
            if message.get('method') == 'thread/tokenUsage/updated':
                for key, name in (('inputTokens', 'input_tokens'), ('cachedInputTokens', 'cached_input_tokens'),
                                  ('outputTokens', 'output_tokens'), ('reasoningOutputTokens', 'reasoning_output_tokens')):
                    value = message['params']['tokenUsage']['last'].get(key)
                    if type(value) is int and value >= 0 and usage.get(name, 0) is not None:
                        usage[name] = usage.get(name, 0) + value
                    else:
                        # Missing telemetry is unknown, including reasoning tokens.
                        usage[name] = None
        if usage.get('input_tokens') is not None and usage.get('cached_input_tokens') is not None:
            usage['uncached_input_tokens'] = usage['input_tokens'] - usage['cached_input_tokens']
        tools = [m['params']['item'].get('type') for m in found if m.get('method') == 'item/completed'
                 and m['params']['item'].get('type') not in ('userMessage', 'agentMessage', 'reasoning', 'hookPrompt')]
        attempt = dict(log=str(log), exit=0 if self.pending else 1, usage=usage, tool_items=tools, images=len(images),
                       completed=self.pending is not None, transport='tool', model_requests=sum(
                           m.get('method') == 'thread/tokenUsage/updated' for m in found), at=now())
        record['attempts'].append(attempt)
        self._note_compactions(record, attempt, found)
        self._save()
        if self.pending is None:
            raise DecisionError('The model ended the decision turn without calling submit_decision; see %s' % log)
        arguments = self.pending['params'].get('arguments') or {}
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        return arguments.get('answer_json', '')

    def _app_turn(self, call, record, text, images):
        """One paid turn in the stage's app-server process; retries only service-capacity refusals."""
        original_text = text
        for wait in (*self.waits, None):
            text = original_text
            number = len(record['attempts']) + 1
            log = call / ('turn_%02d.jsonl' % number)
            progress_path = call / ('request_progress_%02d.json' % number)
            attempt = dict(progress=str(progress_path), completed=False,
                           usage_incomplete=True, transport='app-server', at=now())
            record['attempts'].append(attempt)
            self._save()
            (call / ('prompt_%02d.md' % number)).write_text(text)
            server = self.session()
            selected_model = record.get('model', self.state['model'])
            timeout = min(self.timeout, self.budget.policy['request_timeout_seconds']) if self.budget else self.timeout
            idle_timeout = None
            if self.deadline_unix is not None:
                remaining = self.deadline_unix-time.time()
                if self.state.get('local_tools') and not self.budget:
                    # Long reconstruction/tool turns use the authorized stage budget.
                    # self.timeout remains an inactivity limit, not a hidden wall limit.
                    idle_timeout, timeout = self.timeout, remaining
                else:
                    timeout = min(timeout, remaining)
            if timeout <= 0:
                raise DecisionError('Stage deadline reached before starting a model request')
            ticket = self.budget.reserve(self.directory, self.thread_id, selected_model, text, len(images), stage=self.budget_stage) if self.budget else None
            if self.budget:
                budget_state = read(self.budget.path)
                text += ('\nMODEL BUDGET STATUS: ' + json.dumps(dict(
                    limit_usd=self.budget.policy['limit_usd'], spent_usd=budget_state['spent_usd'],
                    remaining_usd=max(0, self.budget.policy['limit_usd']-budget_state['spent_usd']),
                    reserved_for_this_attempt_usd=budget_state['attempts'][-1]['reserved_usd'])) +
                    '\nPrioritize high-impact source-supported geometry: structural openings, missing major objects, '
                    'major scale/pose errors, support, collision and occlusion. Judge importance from multiview '
                    'coverage, silhouette, semantic role and evidence confidence, not size alone. '
                    'Defer cosmetic and uncertain edits; list unresolved defects honestly. '
                    'A budget stop never establishes acceptance. The host enforces this budget.')
                (call / ('prompt_%02d.md' % number)).write_text(text)
            controls = dict(self.answer_limits)
            if self.budget:
                controls['usage_guard'] = self.budget.stream_guard(ticket)
                cap = self.budget.policy['max_answer_chars']
                controls['max_answer_chars'] = min(cap,controls['max_answer_chars']) if controls['max_answer_chars'] is not None else cap
            if (service_tier := self._effective_service_tier()) is not None:
                controls['service_tier'] = service_tier
            from aha3d.engine.request_progress import Progress, _clone_timing
            monitor = getattr(server, 'transport_monitor', None)
            if monitor is not None:
                with suppress(Exception):
                    monitor.begin_attempt()
            progress = Progress(progress_path, self.thread_id, timeout)
            turn_ended = None
            turn_ended_unix = None
            try:
                try:
                    found = server.turn(self.thread_id, text, images, read(call / 'schema.json'),
                                        record.get('effort', self.state['effort']),
                                        timeout, model=selected_model, progress=progress,
                                        **dict(controls, **({'idle_timeout':idle_timeout} if idle_timeout else {})))
                finally:
                    # Stop the clock before logging, parsing or accounting, even on interruption.
                    with suppress(Exception):
                        turn_ended = time.monotonic()
                    with suppress(Exception):
                        turn_ended_unix = time.time()
                    with suppress(Exception):
                        timing = progress.freeze_timing(turn_ended, ended_unix=turn_ended_unix)
                        if timing is not None:
                            attempt['timing'] = timing
                    if monitor is not None:
                        with suppress(Exception):
                            health = monitor.finish_attempt()
                            if isinstance(health, dict):
                                attempt['transport_health'] = dict(health)
            except Exception as error:
                with suppress(Exception):
                    status = 'output_guard_interrupt_requested' if isinstance(error, OutputGuardError) else 'interrupted_or_failed'
                    progress.finish(status, ended_mono=turn_ended, ended_unix=turn_ended_unix)
                    if 'timing' not in attempt and isinstance(progress.value.get('timing'), dict):
                        attempt['timing'] = _clone_timing(progress.value['timing'])
                with suppress(Exception):
                    attempt.update(usage=progress.value['usage'],
                        observed_transport_usage=progress.value.get('observed_transport_usage'), usage_status=progress.value.get('usage_status'),
                        model=selected_model, turn_id=progress.value['turn_id'])
                with suppress(Exception):
                    self._save()
                if self.budget:
                    try:
                        self.budget.retain(ticket, progress.value['turn_id'], str(error))
                    except Exception as retain_error:
                        with suppress(Exception):
                            attempt['budget_retain_error'] = f'{type(retain_error).__name__}: {str(retain_error)[:200]}'
                        with suppress(Exception):
                            self._save()
                raise  # Never resubmit an unfinished request automatically.
            try:
                # thread.started first, as in `codex exec --json`, so token tools find the thread.
                log.write_text('\n'.join(json.dumps(m, separators=(',', ':')) for m in [dict(type='thread.started', thread_id=self.thread_id), *found]) + '\n')
                answer, usage, status, error, tools = app_turn(found)
                progress.value['usage'] = usage
                progress.value['turn_id'] = next((m['params']['turn']['id'] for m in reversed(found) if m.get('method') == 'turn/completed'),progress.value['turn_id'])
                progress.finish(status, ended_mono=turn_ended, ended_unix=turn_ended_unix,
                                complete=status == 'completed' and all(type(usage.get(k)) is int for k in ('input_tokens','cached_input_tokens','output_tokens')))
                with suppress(Exception):
                    if 'timing' not in attempt and isinstance(progress.value.get('timing'), dict):
                        attempt['timing'] = _clone_timing(progress.value['timing'])
                observed_usage = usage
                usage = progress.value['usage']
                attempt.update(log=str(log), exit=0 if status == 'completed' else 1, usage=usage, tool_items=tools,
                               observed_transport_usage=observed_usage, usage_incomplete=status != 'completed',
                               usage_status=progress.value.get('usage_status'), turn_id=progress.value['turn_id'],
                               model=record.get('model', self.state['model']),
                               images=len(images), completed=status == 'completed', transport='app-server', at=now())
                self._note_compactions(record, attempt, found)
                if self.budget:
                    completed = next((m['params']['turn']['id'] for m in reversed(found)
                                      if m.get('method') == 'turn/completed'), None)
                    totals = next((m['params']['tokenUsage']['last'] for m in reversed(found)
                                   if m.get('method') == 'thread/tokenUsage/updated'), None)
                    if status == 'completed':
                        self.budget.settle(ticket, completed, totals)
                    else:
                        self.budget.retain(ticket, completed, 'Model turn ended as '+str(status)+'; final coverage unknown')
                self._sync_rollouts(checkpoint=(TURN_END, 'turn_id', progress.value['turn_id']))
                if status == 'completed' and answer:
                    return answer
                if any('max_output_tokens' in json.dumps(m).lower() for m in found if m.get('method') in ('error','turn/completed')):
                    raise OutputGuardError('Model output limit exceeded; incomplete decision retained without automatic retry')
                if wait is None or not any(word in (error or '').lower() for word in CAPACITY):
                    raise DecisionError('Model turn %s: %s; see %s' % (status, (error or 'no answer')[:500], log))
                self._save()
            except Exception:
                with suppress(Exception):
                    self._save()
                raise
            time.sleep(wait)

    def _exec_turn(self, call, record, text, images):
        """One paid model turn in a new `codex exec` process; retries only service-capacity refusals."""
        for wait in (*self.waits, None):
            number = len(record['attempts']) + 1
            log, result = call / ('turn_%02d.jsonl' % number), call / ('answer_%02d.txt' % number)
            (call / ('prompt_%02d.md' % number)).write_text(text)
            code = run_process(self.command(call / 'schema.json', result, images), log, cwd=self.directory,
                               prompt=text, timeout=self.timeout, env=self.env)
            found = events(log)
            if not self.thread_id:
                self.state['thread'] = next((e['thread_id'] for e in found if e.get('type') == 'thread.started'), None)
            completed = any(e.get('type') == 'turn.completed' for e in found)
            # turn.completed of a resumed `codex exec` reports the session's cumulative usage; per-turn
            # usage comes from the rollout (Thread.usage).
            attempt = dict(log=str(log), exit=code, reported_usage=turn_usage(found), tool_items=tool_items(found),
                           images=len(images), completed=completed, at=now())
            record['attempts'].append(attempt)
            self._save()
            if code == 0 and completed and result.exists():
                return result.read_text()
            message = ' '.join(str(e.get('message') or e.get('error', {}).get('message', '')) for e in found
                               if e.get('type') in ('error', 'turn.failed'))
            if wait is None or not any(word in message.lower() for word in CAPACITY):
                raise DecisionError('Model turn failed (exit %s): %s; see %s' % (code, message[:500] or 'no answer', log))
            time.sleep(wait)

    def _lock_thread(self):
        stream = (self.directory / '.thread.lock').open('a')
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            stream.close()
            raise DecisionError('Decision producer is active in ' + str(self.directory)) from error
        return stream

    @contextmanager
    def _producer(self):
        try:
            if self._producer_lock is None:
                self._producer_lock = self._lock_thread()
                # Another handle may have authorized or completed a call since open.
                saved = read(self.path)
                self.state['calls'] = saved['calls']
                if saved['thread']:
                    self.state['thread'] = saved['thread']
                if 'codex_home' in saved:
                    self.state['codex_home'] = saved['codex_home']
                if 'last_checkpoint' in saved:
                    self.state['last_checkpoint'] = saved['last_checkpoint']
            yield
        finally:
            if self.server is None or not self.server.alive():
                self._release_producer_lock()

    def _release_producer_lock(self):
        if self._producer_lock is not None:
            self._producer_lock.close()
            self._producer_lock = None

    def resume_failed(self, name):
        """Explicitly authorize one new attempt after a stopped failed request.

        This never retries inside ask(), resets a budget, or discards prior telemetry.
        Call only when the previous producer has stopped, before resuming its controller.
        """
        if self.server is not None and self.server.alive():
            raise DecisionError('Close the previous decision server before authorizing a retry')
        with self._lock_thread():
            self.state = read(self.path)
            record = next((c for c in self.state['calls'] if c['name'] == name), None)
            if not record or record['status'] not in ('failed', 'running', *RESUMABLE_STOPS):
                raise DecisionError('Only a stopped failed or interrupted decision can be resumed')
            record.update(status='retry_authorized', retry_authorized_at=now())
            self._save()

    def ask(self, name, prompt, schema, *, images=(), validate=None, corrections=1, model=None, effort=None, resync=False,
            response_instructions='', payload_schema=None):
        """Return the validated answer of decision NAME; a validated answer is never paid for again."""
        with self._producer():
            return self._ask(name, prompt, schema, images, validate, corrections, model, resync,
                             response_instructions, payload_schema, effort=effort)

    def _ask(self, name, prompt, schema, images, validate, corrections, model, resync,
             response_instructions, payload_schema, effort=None):
        acp = self.state['transport'] == 'acp'
        managed = acp or self.state.get('host_managed_reconstruction')
        instructions = self.state.get('tool_instructions') if self.state.get('local_tools') else None
        # Opt-in (enable_local_tools resend=...): instructions only when due, per attempt below.
        once = bool(instructions and self.state.get('tool_instructions_policy'))
        if instructions:
            prompt = prompt.replace(NO_TOOLS, '')
            delivered = 'instructions_delivered_to' in self.state and self.state['instructions_delivered_to'] == self.thread_id
            if acp and resync:
                self.state.pop('instructions_delivered_to', None)
            if not acp and not once and (not managed or resync or not delivered) and not prompt.startswith(instructions + '\n'):
                prompt = instructions + '\n' + prompt
        effective_effort = self.state['effort'] if effort is None else effort
        if not isinstance(effective_effort, str) or not effective_effort.strip():
            raise DecisionError('Decision effort must be a nonempty string')
        if effective_effort != self.state['effort'] and self.state['transport'] not in ('app-server', 'acp'):
            raise DecisionError('Per-decision effort selection requires app-server or ACP transport')
        effective_model = self.state['model'] if model is None else model
        if not acp and (not isinstance(effective_model, str) or not effective_model.strip()):
            raise DecisionError('Decision model must be a nonempty string')
        if effective_model != self.state['model'] and self.state['transport'] not in ('app-server', 'acp'):
            raise DecisionError('Per-decision model selection requires app-server or ACP transport')
        record = next((c for c in self.state['calls'] if c['name'] == name), None)
        if record and record.get('effort', self.state['effort']) != effective_effort:
            raise DecisionError('Cached decision effort changed; use a new output')
        if record and record.get('model', self.state['model']) != effective_model:
            raise DecisionError('Cached decision model changed; use a new output')
        if record and record['status'] == 'validated':
            return read(record['answer'])
        # A saved managed prompt already includes the response instructions.
        if not record or not managed:
            prompt += response_instructions
        if record:
            if record['status'] == 'running':
                raise PendingDecision(name, self.directory)
            if record['status'] != 'retry_authorized':
                error = DecisionError(f"Decision {name} ended as {record['status']}. Inspect it before retrying.")
                if record['status'] in RESUMABLE_STOPS:
                    error.resource_stop = record['status']
                raise error
            call = Path(record['directory'])
            if not _same_schema(read(call / 'schema.json'), schema):
                raise DecisionError('Resumed decision schema changed')
            payload_schema_path = call / 'payload_schema.json'
            saved_payload_schema = read(payload_schema_path) if payload_schema_path.exists() else None
            if not _same_schema(saved_payload_schema, payload_schema):
                raise DecisionError('Resumed decision payload schema changed')
            if managed:
                prompt = (call/'prompt_base_01.md').read_bytes().decode()
            saved_images = [row['path'] for row in record['images']]
            if images and [str(Path(p).resolve()) for p in images] != saved_images:
                raise DecisionError('Resumed decision image list changed')
            for row in record['images']:
                if file_record(row['path']) != row['file']:
                    raise DecisionError('Resumed decision evidence changed: '+row['path'])
            images = [row['path'] for row in record['images']]
            record.update(status='running', resumed_at=now(), effort=effective_effort)
        else:
            images = [str(Path(p).resolve()) for p in images]
            call = self.directory / ('%02d_%s' % (len(self.state['calls']) + 1, name))
            call.mkdir(parents=True, exist_ok=False)
            write(call / 'schema.json', schema)
            if payload_schema is not None:
                write(call / 'payload_schema.json', payload_schema)
            if managed:
                (call/'prompt_base_01.md').write_bytes(prompt.encode())
            record = dict(name=name, directory=str(call), status='running', started_at=now(), attempts=[],
                          model=effective_model, effort=effective_effort,
                          images=[dict(path=p, file=file_record(p)) for p in images])
            self.state['calls'].append(record)
        if self.state.get('call_work_dir'):
            (call / self.state['call_work_dir']).mkdir(exist_ok=True)
        self._save()
        text, attached = prompt, images
        for correction in range(corrections + 1):
            if once:
                text = self._instructed(name, text)
            try:
                answer = self._turn(call, record, text, attached)
                if managed and instructions and text.startswith(instructions + '\n'):
                    self.state['instructions_delivered_to'] = self.thread_id
            except (DecisionError, BudgetStop, CancelledError, KeyboardInterrupt) as exc:
                status = getattr(exc, 'resource_stop', None) or 'failed'
                if isinstance(exc, (CancelledError, KeyboardInterrupt)):
                    status = 'cancelled'
                elif isinstance(exc, OutputGuardError):
                    status = 'aborted'
                elif isinstance(exc, BudgetStop) and not acp:
                    status = 'budget_stopped'
                record.update(status=status, finished_at=now())
                self.state.pop('instructions_delivered_to', None)
                if once:
                    # What the model kept of a failed turn is unknown: send the instructions again.
                    self.state['tool_instructions_due'] = 'after_failed_turn'
                with suppress(Exception) if self.state['transport'] == 'app-server' else nullcontext():
                    self._save()
                raise
            try:
                if acp:
                    value = json.loads(answer, parse_float=_finite_json_float, parse_constant=_finite_json_float)
                    _validate_schema(value, schema)
                else:
                    value = json.loads(answer)
                if validate:
                    checked = validate(value)
                    value = value if checked is None else checked
            except (ValueError, TypeError, KeyError) as exc:
                record['attempts'][-1]['rejected'] = str(exc)[:2000]
                self._save()
                if correction == corrections:
                    record.update(status='rejected', finished_at=now())
                    self._save()
                    failure=DecisionError('Decision %s rejected after %d correction(s): %s' % (name,corrections,exc))
                    failure.recoverable=True
                    raise failure from exc
                # The images are already in the thread; a correction attaches nothing new.
                text, attached = CORRECTION.format(error=str(exc)[:2000]) + response_instructions, []
                continue
            write(call / 'answer.json', value)
            record.update(status='validated', answer=str(call / 'answer.json'), finished_at=now())
            self._save()
            return value

    def usage(self):
        """Best available accounting; missing telemetry never invalidates a decision.

        Rollouts are authoritative. Transport records are a labelled fallback;
        exec's cumulative snapshots cannot be summed as per-attempt usage.
        Unknown totals are omitted and identified explicitly, never set to zero.
        """
        if self.state['transport'] == 'acp':
            return acp_usage(self.state)
        try:
            from aha3d.core.token_usage import CACHE_MISS_THRESHOLD, rollout, thread_usage
            if not self.thread_id:
                return self._reported_usage('Thread has no ID; rollout accounting is unavailable')
            if 'CODEX_HOME' in self.env:
                sessions = self._explicit_codex_home() / 'sessions'
                selected = _select_rollout(self._rollouts(sessions), self.state.get('last_checkpoint'))
                if selected is None:
                    return self._reported_usage('No Codex rollout with the required checkpoint in ' + str(sessions))
                path, _ = selected
            else:
                path = rollout(self.thread_id)
            usage = thread_usage(path, miss_threshold=0)
            rows = usage['cache_misses']
            usage['cache_misses'] = [r for r in rows if r['uncached'] >= CACHE_MISS_THRESHOLD]
            if not usage.get('calls'):
                return self._reported_usage('Codex rollout contains no response usage records: ' + str(path))
        except Exception as exc:
            # Accounting is optional telemetry, separate from the validated answer.
            return self._reported_usage('%s: %s' % (type(exc).__name__, exc))
        from aha3d.engine.request_progress import unresolved_rollout_turns
        try:
            unresolved = unresolved_rollout_turns(self.state,path)
        except Exception as error:
            return self._reported_usage('Rollout coverage check unavailable: ' + str(error))
        if unresolved:
            return dict(accounting_status='partial',accounting_source='rollout',accounting_available=False,
                known_usage={k:usage[k] for k in ('input_tokens','cached_input_tokens','uncached_input_tokens','output_tokens','reasoning_output_tokens') if k in usage},
                known_calls=usage['calls'],unreconciled_turn_ids=unresolved,
                note='Recorded responses are known; aborted/failed turns still need response-ID rollout reconciliation.')
        usage.update(accounting_status='measured', accounting_source='rollout', accounting_available=True)
        try:
            usage['prefix_hit'] = _prefix_hit(rows)
        except Exception as exc:
            usage['prefix_hit'] = dict(rate=None, error='%s: %s' % (type(exc).__name__, exc))
        return usage

    def _reported_usage(self, error):
        """Retain transport evidence without inventing a complete token ledger."""
        keys = ('input_tokens', 'cached_input_tokens', 'uncached_input_tokens',
                'output_tokens', 'reasoning_output_tokens')
        rows, per_attempt, request_counts = [], [], []
        for call in self.state.get('calls', []):
            for index, attempt in enumerate(call.get('attempts', [])):
                source = 'usage' if isinstance(attempt.get('usage'), dict) and attempt['usage'] else 'reported_usage'
                raw = attempt.get(source)
                raw = dict(raw) if isinstance(raw, dict) else None
                transport = attempt.get('transport', self.state.get('transport', 'exec'))
                cumulative = source == 'reported_usage'
                failed = attempt.get('completed') is False or call.get('status') in ('failed','aborted')
                if raw is not None and transport == 'app-server' and failed:
                    from aha3d.engine.request_progress import trusted_usage
                    raw, _ = trusted_usage(raw,False)
                    raw = raw or None
                rows.append(dict(call=call.get('name'), attempt=index + 1, transport=transport,
                                 model=attempt.get('model', call.get('model', self.state['model'])),
                                 source=source if raw else None, cumulative=cumulative if raw else None,
                                 usage=raw, log=attempt.get('log'), usage_incomplete=attempt.get('usage_incomplete',False) or failed,
                                 observed_transport_usage=attempt.get('observed_transport_usage')))
                # Only per-attempt records may contribute to fallback totals.
                if raw is not None and not cumulative:
                    normalized = {key: raw[key] for key in keys if type(raw.get(key)) is int and raw[key] >= 0}
                    if 'input_tokens' in normalized and 'cached_input_tokens' in normalized:
                        normalized['uncached_input_tokens'] = normalized['input_tokens'] - normalized['cached_input_tokens']
                    per_attempt.append(normalized)
                    requests = attempt.get('model_requests') if transport == 'tool' else 1
                    request_counts.append(requests if type(requests) is int and requests >= 0 else None)
        complete = bool(rows) and not any(row['usage_incomplete'] for row in rows) and len(per_attempt) == len(rows) and all(
            'input_tokens' in row and 'output_tokens' in row for row in per_attempt)
        totals = {key: sum(row[key] for row in per_attempt) for key in keys
                  if per_attempt and all(key in row for row in per_attempt)}
        status = 'reported' if complete else 'partial' if totals else 'unavailable'
        result = dict(accounting_status=status, accounting_source='transport_reports',
                      accounting_available=complete, error=error, reported=[row['usage'] for row in rows],
                      reported_attempts=rows, reported_attempt_count=len(per_attempt),
                      total_attempt_count=len(rows),
                      note='Per-attempt transport usage only; exec reported_usage is cumulative and is not summed. '
                           'Missing fields/attempts are unknown; this is not rollout-verified accounting.')
        if complete:
            result.update(totals)
            if all(count is not None for count in request_counts):
                result['calls'] = sum(request_counts)
            by_model = {}
            for row, usage, count in zip(rows, per_attempt, request_counts):
                bucket = by_model.setdefault(row['model'], dict(usages=[], requests=[]))
                bucket['usages'].append(usage)
                bucket['requests'].append(count)
            result['by_model'] = {}
            for model, bucket in by_model.items():
                result['by_model'][model] = {
                    key: sum(usage[key] for usage in bucket['usages'])
                    for key in keys if all(key in usage for usage in bucket['usages'])}
                if all(count is not None for count in bucket['requests']):
                    result['by_model'][model]['calls'] = sum(bucket['requests'])
        elif totals:
            result['known_usage'] = totals
        result['unavailable_fields'] = [key for key in keys if not complete or key not in totals]
        if 'calls' not in result:
            result['unavailable_fields'].append('calls')
        return result


def prefix_hit(path):
    """Cached share of the reusable part of each context (everything but the turn's new content).

    The overall hit rate falls when calls become few, because new evidence is a larger share
    of a smaller total; this measures whether anything ALREADY SENT was paid for again.
    The first response of a thread has no reusable part and is left out.
    """
    from aha3d.core.token_usage import thread_usage
    return _prefix_hit(thread_usage(path, miss_threshold=0)['cache_misses'])


def _prefix_hit(rows):
    cached = reusable = 0
    for previous, current in zip(rows, rows[1:]):
        new = max(0, current['context'] - previous['context'])
        reuse = current['context'] - new
        cached += min(reuse, current['context'] - current['uncached'])
        reusable += reuse
    return dict(cached=cached, reusable=reusable, rate=cached / reusable if reusable else None,
                note='Responses after the first; reusable = context - growth since the previous response')


def attached_evidence(thread, images, since):
    """Record available image delivery telemetry without an inspection gate."""
    from aha3d.core.image_grid import _session_image_telemetry
    from aha3d.core.token_usage import rollout
    try:
        path = rollout(thread) if thread else None
    except (OSError, ValueError):
        path = None
    return _session_image_telemetry(path, thread, images, since, attached=True)


def strict_object(properties, required=None):
    """A JSON schema object in the strict structured-output form (every key required, no extras)."""
    return dict(type='object', additionalProperties=False, properties=properties,
                required=list(required if required is not None else properties))


STRING = dict(type='string')
INTEGER = dict(type='integer')
BOOLEAN = dict(type='boolean')


def array(items):
    return dict(type='array', items=items)


DECISION_ENVELOPE = strict_object(dict(decision_kind=STRING, payload_json=STRING))
_SCHEMA_TYPES = {'object': dict, 'array': list, 'string': str, 'integer': int, 'boolean': bool, 'null': type(None)}


def _same_schema(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _validate_schema(value, schema, path='$'):
    """Validate the JSON Schema keywords used by wrapped decisions."""
    def matches(kind):
        if kind != 'number':
            return type(value) is _SCHEMA_TYPES[kind]
        try:
            return type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            return False

    if 'type' in schema:
        kinds = schema['type']
        if not any(matches(kind) for kind in ([kinds] if isinstance(kinds, str) else kinds)):
            raise ValueError(f'{path}: expected type {kinds!r}')

    # The shell review accepts either null or an object describing part changes.
    if 'anyOf' in schema:
        for option in schema['anyOf']:
            try:
                _validate_schema(value, option, path)
            except ValueError:
                continue
            break
        else:
            raise ValueError(f'{path}: does not match any allowed schema')

    if 'enum' in schema and not any(value == item and (type(value) is bool) == (type(item) is bool)
                                    for item in schema['enum']):
        raise ValueError(f"{path}: expected one of {schema['enum']!r}")
    if type(value) is dict:
        properties = schema.get('properties', {})
        additional = schema.get('additionalProperties', True)
        for key in schema.get('required', ()):
            if key not in value:
                raise ValueError(f'{path}: missing required property {key!r}')
        for key, item in value.items():
            rule = properties.get(key, additional)
            if rule is False:
                raise ValueError(f'{path}: unexpected property {key!r}')
            if isinstance(rule, dict):
                _validate_schema(item, rule, f'{path}.{key}')
    elif type(value) is list:
        if len(value) < schema.get('minItems', 0):
            raise ValueError(f"{path}: expected at least {schema['minItems']} items")
        if 'maxItems' in schema and len(value) > schema['maxItems']:
            raise ValueError(f"{path}: expected at most {schema['maxItems']} items")
        if 'items' in schema:
            for index, item in enumerate(value):
                _validate_schema(item, schema['items'], f'{path}[{index}]')
    elif type(value) is str:
        if len(value) < schema.get('minLength', 0):
            raise ValueError(f"{path}: expected at least {schema['minLength']} characters")
    elif type(value) in (int, float):
        if 'minimum' in schema and value < schema['minimum']:
            raise ValueError(f"{path}: less than the minimum {schema['minimum']}")
        if 'maximum' in schema and value > schema['maximum']:
            raise ValueError(f"{path}: greater than the maximum {schema['maximum']}")


def _finite_json_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f'Non-finite JSON number {token}')
    return value


def ask_payload(thread, name, prompt, schema, *, validate=None, **kwargs):
    """Use a stable response schema and record only the validated inner answer."""
    record = next((c for c in thread.state['calls'] if c['name'] == name), None)
    if record and not _same_schema(schema, DECISION_ENVELOPE) and _same_schema(
            read(Path(record['directory']) / 'schema.json'), schema):
        return thread.ask(name, prompt, schema, validate=validate, **kwargs)

    response_instructions = (
        f'\nSet decision_kind to {json.dumps(name)}. Return the complete answer as a compact JSON-encoded string '
        'in payload_json, matching this JSON Schema: ' + json.dumps(schema, separators=(',', ':')))

    def unwrap(answer):
        _validate_schema(answer, DECISION_ENVELOPE)
        if answer['decision_kind'] != name:
            raise ValueError(f'decision_kind must be {name!r}')
        try:
            payload = json.loads(answer['payload_json'], parse_float=_finite_json_float,
                                 parse_constant=_finite_json_float)
        except ValueError as error:
            raise ValueError(f'payload_json is not valid JSON: {error}') from error
        _validate_schema(payload, schema)
        checked = validate(payload) if validate is not None else None
        return payload if checked is None else checked

    return thread.ask(name, prompt, DECISION_ENVELOPE, validate=unwrap,
                      response_instructions=response_instructions, payload_schema=schema, **kwargs)


def apply_edits(text, edits):
    """Exact search/replace edits in order; each `old` must occur exactly once at its turn."""
    for number, edit in enumerate(edits, 1):
        old, new = edit.get('old'), edit.get('new')
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            raise ValueError('Edit %d needs nonempty old and a new string' % number)
        count = text.count(old)
        if count != 1:
            raise ValueError('Edit %d: old text occurs %d times in the current script; quote a longer exact passage'
                             % (number, count))
        text = text.replace(old, new)
    return text
