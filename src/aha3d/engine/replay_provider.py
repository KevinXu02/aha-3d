"""Offline replay of recorded native and ACP decision attempts."""
from collections import deque
from contextlib import ExitStack, suppress
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import stat
import time

from aha3d.engine.answer_guard import AnswerGuard, limit
from aha3d.engine.budget import BudgetStop, ModelBudget
from aha3d.engine.decision import DecisionError, OutputGuardError, Thread, UNUSED_FEATURES
from aha3d.io import now


def canonical_schema_sha256(schema) -> str | None:
    if schema is None:
        return None
    return prompt_sha256(json.dumps(schema, sort_keys=True, separators=(',', ':'), ensure_ascii=False))


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _require_nofollow_support():
    if not hasattr(os, 'O_NOFOLLOW') or not hasattr(os, 'O_DIRECTORY'):
        raise RuntimeError('Offline replay requires O_NOFOLLOW and O_DIRECTORY')


def _rel_parts(rel_path: str | Path, *, name_max=255) -> tuple[str, ...]:
    raw = os.fspath(rel_path)
    parts = tuple(raw.split('/'))
    if '\x00' in raw or any(part in ('', '.', '..') for part in parts):
        raise ValueError(f'Invalid relative path: {raw!r}')
    if any(len(part.encode('utf-8')) > name_max for part in parts):
        raise ValueError(f'Path component exceeds {name_max} bytes: {raw!r}')
    return parts


def _ident(fd):
    st = os.fstat(fd)
    return st.st_dev, st.st_ino


def _descend(fd, parts, *, create=False, forbid_ident=None):
    """Consume fd and return the last open directory, closing every predecessor."""
    try:
        if forbid_ident is not None and _ident(fd) == forbid_ident:
            raise ValueError('Replay thread directory would be inside the fixture')
        for part in parts:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, dir_fd=fd)
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            previous, fd = fd, child
            os.close(previous)
            if forbid_ident is not None and _ident(fd) == forbid_ident:
                raise ValueError('Replay thread directory would be inside the fixture')
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_dir_fd(path: Path) -> int:
    _require_nofollow_support()
    real = Path(os.path.realpath(path))
    return _descend(os.open('/', os.O_RDONLY | os.O_DIRECTORY), real.parts[1:])


def _ancestors_of_dir_fd(fd: int) -> set[tuple[int, int]]:
    _require_nofollow_support()
    ancestors = set()
    cur = os.dup(fd)
    try:
        while True:
            current = _ident(cur)
            ancestors.add(current)
            parent = os.open('..', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur)
            previous, cur = cur, parent
            os.close(previous)
            if _ident(cur) == current:
                return ancestors
    finally:
        os.close(cur)


def _assert_disjoint_dir_fds(fd_a: int, fd_b: int, label: str):
    if _ident(fd_a) in _ancestors_of_dir_fd(fd_b) or _ident(fd_b) in _ancestors_of_dir_fd(fd_a):
        raise ValueError(f'{label} overlaps its input directory')


def _open_regular_under(root_fd: int, rel_path: str | Path):
    _require_nofollow_support()
    *dirs, leaf = _rel_parts(rel_path)
    parent = _descend(os.dup(root_fd), dirs)
    try:
        fd = os.open(leaf, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | os.O_NOFOLLOW, dir_fd=parent)
    finally:
        os.close(parent)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f'Expected a regular file: {rel_path}')
        return os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise


def _write_atomic_under(root_fd: int, rel_path: str | Path, data: bytes):
    _write_files_under(root_fd, {_rel_parts(rel_path): data})


def _write_files_under(root_fd, files):
    """Finish writing every temporary sibling before replacing any destination."""
    _require_nofollow_support()
    staged = deque()
    with ExitStack() as parents:
        try:
            for parts, data in files.items():
                parent = _descend(os.dup(root_fd), parts[:-1], create=True)
                parents.callback(os.close, parent)
                tmp = '.replay-' + secrets.token_hex(16)
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
                staged.append((parent, tmp, parts[-1]))
                try:
                    with os.fdopen(fd, 'wb', closefd=False) as stream:
                        stream.write(data)
                        stream.flush()
                finally:
                    os.close(fd)
            while staged:
                parent, tmp, leaf = staged[0]
                os.replace(tmp, leaf, src_dir_fd=parent, dst_dir_fd=parent)
                staged.popleft()
        finally:
            for parent, tmp, _ in staged:
                with suppress(FileNotFoundError):
                    os.unlink(tmp, dir_fd=parent)


def _check_destination(root_fd, parts):
    try:
        parent = _descend(os.dup(root_fd), parts[:-1])
    except FileNotFoundError:
        return
    try:
        with suppress(FileNotFoundError):
            if not stat.S_ISREG(os.lstat(parts[-1], dir_fd=parent).st_mode):
                raise ValueError(f'Unsafe replay destination: {"/".join(parts)}')
    finally:
        os.close(parent)


class ReplayMismatchError(DecisionError):
    def __init__(self, conversation_key, cursor, reason, mismatched_fields=()):
        fields = list(mismatched_fields)
        self.details = dict(conversation_key=conversation_key, cursor=cursor, reason=reason,
                            mismatched_fields=fields)
        suffix = f' ({", ".join(fields)})' if fields else ''
        super().__init__(f'Replay {conversation_key!r} at cursor {cursor}: {reason}{suffix}')


def _valid_duration(value):
    return type(value) in (int, float) and 0 <= value < math.inf


class ReplayAppServer:
    """Match one request per recorded attempt. Only total turn latency is paced."""

    def __init__(self, fixture_dir, conversation_key, *, workspace=None, match_mode='strict',
                 latency_scale=0.0, initial_cursor=0, on_cursor_advance=None,
                 clock=time.monotonic, sleeper=time.sleep, _fixture_fd=None):
        if match_mode not in ('strict', 'structural'):
            raise ValueError('Invalid replay match mode')
        if not _valid_duration(latency_scale):
            raise ValueError('latency_scale must be finite and nonnegative')
        if type(initial_cursor) is not int or initial_cursor < 0:
            raise ValueError('initial_cursor must be a nonnegative integer')
        self.conversation_key, self.match_mode = conversation_key, match_mode
        self.latency_scale, self._clock, self._sleeper = latency_scale, clock, sleeper
        self._cursor, self._on_cursor_advance = initial_cursor, on_cursor_advance
        self._alive, self.closing = True, False
        self._ws_fd = None
        self._fixture_fd = os.dup(_fixture_fd) if _fixture_fd is not None else _open_dir_fd(Path(fixture_dir))
        try:
            with _open_regular_under(self._fixture_fd, 'manifest.json') as stream:
                conversations = json.load(stream)['conversations']
            if conversation_key not in conversations:
                raise ReplayMismatchError(conversation_key, initial_cursor, 'conversation_not_found')
            self._attempts = conversations[conversation_key]['attempts']
            if workspace is not None:
                self._ws_fd = _open_dir_fd(Path(workspace))
                _assert_disjoint_dir_fds(self._fixture_fd, self._ws_fd, 'replay workspace')
        except BaseException:
            self.close()
            raise

    def alive(self):
        return self._alive

    def close(self):
        self._alive, self.closing = False, True
        if self._ws_fd is not None:
            os.close(self._ws_fd)
            self._ws_fd = None
        if self._fixture_fd is not None:
            os.close(self._fixture_fd)
            self._fixture_fd = None

    def _restore_side_effects(self, side_effects):
        files = {}
        prefixes = set()
        name_max = 255
        with suppress(AttributeError, ValueError, OSError, NotImplementedError):
            fs_max = os.pathconf(self._ws_fd, 'PC_NAME_MAX')
            if fs_max > 0:
                name_max = min(name_max, fs_max)
        for entry in side_effects:
            parts = _rel_parts(entry['rel_path'], name_max=name_max)
            parents = {parts[:i] for i in range(1, len(parts))}
            if parts in files or parts in prefixes or any(p in files for p in parents):
                raise ValueError(f'Conflicting replay destinations: {"/".join(parts)}')
            prefixes.update(parents)
            _check_destination(self._ws_fd, parts)
            sha = entry['sha256']
            if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
                raise ValueError('Invalid artifact SHA-256')
            with _open_regular_under(self._fixture_fd, Path('artifacts') / f'{sha}.py') as stream:
                data = stream.read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f'Artifact SHA-256 mismatch: {sha}')
            files[parts] = data
        _write_files_under(self._ws_fd, files)

    def _match(self, text, images, schema, model, effort):
        if not self._alive or self.closing:
            raise DecisionError('Replay server is closed')
        if self._cursor >= len(self._attempts):
            raise ReplayMismatchError(self.conversation_key, self._cursor, 'unexpected_extra_call')
        record = self._attempts[self._cursor]
        missing = []
        if 'schema_sha256' not in record or (schema is not None and not record['schema_sha256']):
            missing.append('schema_sha256')
        if self.match_mode == 'strict' and not record.get('prompt_sha256'):
            missing.append('prompt_sha256')
        if missing:
            raise ReplayMismatchError(self.conversation_key, self._cursor, 'missing_fingerprint', missing)
        actual = dict(model=model, effort=effort, schema_sha256=canonical_schema_sha256(schema),
                      image_count=len(images))
        if self.match_mode == 'strict':
            actual['prompt_sha256'] = prompt_sha256(text)
        mismatches = [k for k, v in actual.items() if k not in record or record[k] != v]
        if mismatches:
            raise ReplayMismatchError(self.conversation_key, self._cursor, 'request_mismatch', mismatches)

        self._cursor += 1
        if self._on_cursor_advance is not None:
            self._on_cursor_advance(self._cursor)
        if self._ws_fd is not None and record.get('side_effects'):
            self._restore_side_effects(record['side_effects'])

        return record

    def _pace(self, record, t0, deadline, timeout):
        total_s = (record.get('timing') or {}).get('total_s')
        target_deadline = t0 + self.latency_scale * (total_s if _valid_duration(total_s) else 0.0)
        if deadline is not None and (self._clock() > deadline or target_deadline > deadline):
            if self.latency_scale > 0:
                self._sleeper(max(0.0, deadline - self._clock()))
            raise DecisionError(f'Replay turn timed out after {timeout}s')
        if self.latency_scale > 0:
            self._sleeper(max(0.0, target_deadline - self._clock()))
            if deadline is not None and self._clock() > deadline:
                raise DecisionError(f'Replay turn timed out after {timeout}s')

    def turn(self, thread, text, images, schema, effort, timeout, *, model=None,
             max_answer_chars=None, max_json_whitespace_chars=2048,
             max_json_trailing_whitespace_chars=512, progress=None, idle_timeout=None, usage_guard=None, service_tier=None):
        t0 = self._clock()
        deadline = t0 + timeout if timeout is not None else None
        record = self._match(text, images, schema, model, effort)
        guard = AnswerGuard(max_answer_chars, max_json_whitespace_chars, max_json_trailing_whitespace_chars)
        found, pending, identity, completed = [], [], None, False
        suffix = '; interrupt requested once, incomplete output is not a decision'

        def start(turn):
            nonlocal identity
            identity = turn
            if progress:
                progress.started(identity)
            waiting = list(pending)
            pending.clear()
            for buffered in waiting:
                receive(buffered)
                if completed:
                    break

        def receive(message):
            nonlocal completed
            payload = message.get('params') or {}
            if payload.get('threadId', thread) != thread:
                return
            method = message.get('method')
            turn = payload.get('turnId')
            if method in ('turn/started', 'turn/completed'):
                turn = payload.get('turn', {}).get('id', turn)
            if identity is None:
                recorded_completion = method == 'turn/completed' and turn == record.get('recorded_turn_id')
                if turn is not None and (method == 'turn/started' or recorded_completion):
                    start(turn)
                    if completed:
                        return
                else:
                    if turn is not None or method in ('item/agentMessage/delta', 'item/completed'):
                        pending.append(message)
                    return
            if turn is not None and turn != identity:
                return
            found.append(message)
            if progress:
                progress.event(message)
            if usage_guard:
                try:
                    usage_guard(message)
                except BudgetStop as error:
                    raise BudgetStop(str(error) + suffix) from error
            reason = guard.observe(message)
            if reason:
                raise OutputGuardError(reason + suffix)
            completed = method == 'turn/completed' and payload.get('turn', {}).get('id') == identity

        with _open_regular_under(self._fixture_fd, record['events_file']) as stream:
            for index, line in enumerate(stream):
                message = json.loads(line)
                if index == 0 and message.get('type') == 'thread.started':
                    continue
                params = message.get('params') or {}
                if 'threadId' in params and params['threadId'] == record.get('recorded_thread_id'):
                    message = dict(message, params=dict(params, threadId=thread))
                receive(message)
                if completed:
                    break
        if identity is None and record.get('recorded_turn_id') is not None:
            start(record['recorded_turn_id'])
        if guard.violation:
            raise OutputGuardError(guard.violation + suffix)
        if not completed:
            raise DecisionError(f'Missing replay turn/completed for {identity!r}')

        self._pace(record, t0, deadline, timeout)
        return found


class ReplaySession(ReplayAppServer):
    """Replay an ACP trace without starting a subprocess or contacting the agent."""

    restored = True

    @property
    def session_id(self):
        return f'replay-{self.conversation_key}'

    def _copy_trace(self, source, log):
        # Pin the parent so the destination cannot be redirected into the fixture.
        parent = _open_dir_fd(log.parent)
        try:
            if _ident(self._fixture_fd) in _ancestors_of_dir_fd(parent):
                raise ValueError('Replay log would be inside the fixture')
            fd = os.open(log.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        finally:
            os.close(parent)
        terminal = None
        with os.fdopen(fd, 'wb') as output, _open_regular_under(self._fixture_fd, source) as stream:
            for row in stream:
                output.write(row)
                if row.strip():
                    terminal = row
        try:
            return json.loads(terminal) if terminal else {}
        except ValueError as error:
            raise DecisionError('Malformed replay result') from error

    def turn(self, text, images, *, schema, model, effort, timeout, log, attempt, guard, idle_timeout=None):
        t0 = self._clock()
        deadline = t0 + timeout if timeout is not None else None
        record = self._match(text, images, schema, model, effort)
        # A terminal result is authoritative. Partial deltas and tool output never
        # count as a completed decision, even if they happen to contain valid JSON.
        result = self._copy_trace(record['events_file'], Path(log))
        if not isinstance(result, dict) or result.get('type') != 'result' or result.get('stop_reason') != 'end_turn':
            raise DecisionError('Replay trace has no completed decision')
        if not isinstance(result.get('text'), str):
            raise DecisionError('Replay result has no answer text')
        usage = result.get('usage') or dict(calls=1)
        if not isinstance(usage, dict):
            raise DecisionError('Malformed replay usage')
        attempt.update(usage=usage, usage_incomplete=usage.get('total_tokens') is None, stop_reason='end_turn')
        for key in ('context_tokens', 'context_compactions'):
            if record.get(key) is not None:
                attempt[key] = record[key]
        if guard and (reason := guard.feed(result['text'])):
            raise OutputGuardError(reason)

        self._pace(record, t0, deadline, timeout)
        attempt.update(completed=True, timing=dict(total_s=self._clock() - t0))
        return result['text']


def _thread_dir_fd(directory, fixture_fd):
    if directory.exists():
        return _open_dir_fd(directory)
    missing = []
    ancestor = directory
    while not ancestor.exists():
        missing.append(ancestor.name)
        ancestor = ancestor.parent
    parent = _open_dir_fd(ancestor)
    try:
        fixture_ident = _ident(fixture_fd)
        if fixture_ident in _ancestors_of_dir_fd(parent):
            raise ValueError('Replay thread directory would be inside the fixture')
    except BaseException:
        os.close(parent)
        raise
    return _descend(parent, reversed(missing), create=True, forbid_ident=fixture_ident)


class _ReplayBudget(ModelBudget):
    """Keep admission and streaming guards offline. Transport totals lack raw response IDs."""

    def _sync(self, state):
        state['spent_usd'] = sum(self._charge(row) for row in state['responses'].values())

    def settle(self, ticket, turn_id, expected_last):
        reason = 'Replay has no raw rollout for budget reconciliation'
        self.retain(ticket, turn_id, reason)
        raise BudgetStop(reason)


class ReplayThread(Thread):
    """Use the normal decision, validation, progress and accounting paths without Codex."""

    def __init__(self, directory, fixture_dir, conversation_key, *, model, effort='high',
                 workspace=None, match_mode='strict', latency_scale=0.0, clock=time.monotonic,
                 sleeper=time.sleep, disable=UNUSED_FEATURES, timeout=3600, env=None,
                 capacity_waits=(60, 180, 600), transport='app-server', budget=None,
                 budget_stage='geometry', deadline_unix=None, max_answer_chars=None,
                 max_json_whitespace_chars=2048, max_json_trailing_whitespace_chars=512, **kwargs):
        if transport != 'app-server' or 'codex' in kwargs:
            raise ReplayMismatchError(conversation_key, 0, 'forbidden_live_transport')
        if kwargs:
            raise TypeError(f'Unexpected replay options: {", ".join(kwargs)}')
        self.fixture_dir, self.conversation_key = Path(fixture_dir), conversation_key
        self._options = dict(workspace=workspace, match_mode=match_mode, latency_scale=latency_scale,
                             clock=clock, sleeper=sleeper)
        self.server, self.pending, self._producer_lock = None, None, None
        self._dir_fd = None
        self._fixture_fd = _open_dir_fd(self.fixture_dir)
        try:
            directory = Path(directory)
            if directory.is_symlink():
                raise ValueError('Replay thread directory must not be a symlink')
            # Resolve '..' before finding the ancestor that authorizes directory creation.
            self.directory = Path(os.path.realpath(directory))
            self._dir_fd = _thread_dir_fd(self.directory, self._fixture_fd)
            _assert_disjoint_dir_fds(self._fixture_fd, self._dir_fd, 'replay thread directory')
            self.path = self.directory / 'thread.json'
            with _open_regular_under(self._fixture_fd, 'manifest.json') as stream:
                conversation = json.load(stream)['conversations'].get(conversation_key, {})
            self._transport = conversation.get('transport', 'app-server')
            if self._transport not in ('acp', 'app-server'):
                raise ReplayMismatchError(conversation_key, 0, 'forbidden_live_transport')
            self.agent_config = {'harness': 'replay'}
            try:
                with _open_regular_under(self._dir_fd, 'thread.json') as stream:
                    self.state = json.load(stream)
            except FileNotFoundError:
                self.state = dict(model=model, effort=effort, thread=None, calls=[], created_at=now(),
                                  transport=self._transport,
                                  policy='One thread per stage; one tool-free turn per decision; corrections in the same thread')
            self._require_replay_transport()
            if (self.state['model'], self.state['effort']) != (model, effort):
                raise DecisionError('Decision thread model/effort changed; use a new directory')

            self.codex, self.env = '/nonexistent/replay-forbids-codex', {}
            self.disable, self.timeout, self.waits = tuple(disable), timeout, capacity_waits
            self._base_codex_home = self.directory / '.replay_codex_home_disabled'
            self._codex_home = None
            self._owns_codex_home = self._unpublished_rollout = False
            self.deadline_unix = deadline_unix
            self.answer_limits = dict(
                max_answer_chars=limit(max_answer_chars, 'max_answer_chars'),
                max_json_whitespace_chars=limit(max_json_whitespace_chars, 'max_json_whitespace_chars'),
                max_json_trailing_whitespace_chars=limit(max_json_trailing_whitespace_chars,
                                                       'max_json_trailing_whitespace_chars'))
            self.budget = _ReplayBudget(budget) if budget else None
            self.budget_stage = budget_stage
            if self.state['thread'] is None:
                self.state['thread'] = f'replay-{conversation_key}'
            self.state.setdefault('replay_cursor', 0)
            self._save()
        except BaseException:
            self.close()
            raise

    def _save(self):
        _write_atomic_under(self._dir_fd, 'thread.json', (json.dumps(self.state, indent=2) + '\n').encode('utf-8'))

    def _advance_replay_cursor(self, n):
        self.state['replay_cursor'] = n
        self._save()

    def _open(self):
        if self._fixture_fd is None:
            raise DecisionError('Replay thread is closed')
        return ReplaySession(self.fixture_dir, self.conversation_key, **self._options,
                             initial_cursor=self.state['replay_cursor'],
                             on_cursor_advance=self._advance_replay_cursor, _fixture_fd=self._fixture_fd)

    def session(self):
        if self._transport == 'acp':
            return super().session()
        if self.server:
            if self.server.alive() and not self.server.closing:
                return self.server
            self.server.close()
        if self._fixture_fd is None:
            raise DecisionError('Replay thread is closed')
        self.server = ReplayAppServer(self.fixture_dir, self.conversation_key, **self._options,
                                      initial_cursor=self.state['replay_cursor'],
                                      on_cursor_advance=self._advance_replay_cursor, _fixture_fd=self._fixture_fd)
        return self.server

    def _forbidden(self):
        return ReplayMismatchError(self.conversation_key, self.state.get('replay_cursor', 0),
                                   'forbidden_live_transport')

    def _require_replay_transport(self):
        if self.state.get('transport') != self._transport:
            raise self._forbidden()

    def _turn(self, call, record, text, images):
        self._require_replay_transport()
        return super()._turn(call, record, text, images)

    def _tool_turn(self, call, record, text, images):
        raise self._forbidden()

    def _exec_turn(self, call, record, text, images):
        raise self._forbidden()

    def _prepare_codex_home(self):
        pass

    def _link_codex_config(self):
        pass

    def _restore_rollout(self):
        pass

    def _publish_rollout(self, source, length, checkpoint):
        pass

    def _sync_rollouts(self, *, checkpoint=None):
        pass

    def usage(self):
        if self._transport == 'acp':
            return super().usage()
        return self._reported_usage('Offline replay uses recorded transport usage')

    def close(self):
        if self.server:
            self.server.close()
            self.server = None
        if self._dir_fd is not None:
            os.close(self._dir_fd)
            self._dir_fd = None
        if self._fixture_fd is not None:
            os.close(self._fixture_fd)
            self._fixture_fd = None
        self._release_producer_lock()
