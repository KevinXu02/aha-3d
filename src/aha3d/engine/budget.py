"""Durable model-admission budget; estimates cannot guarantee provider billing caps."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
from threading import Lock
import time

from aha3d.io import lock, now, read, write


class BudgetStop(RuntimeError):
    """Stop generation without another model correction or retry."""

    resource_stop = "model_budget"


class ModelBudget:
    # Each ledger has one pending ticket. Its filesystem lock protects individual
    # updates, so local decision threads must also take turns through settlement.
    _turn_locks = {}

    def __init__(self, policy):
        self.policy = dict(policy)
        self.path = Path(self.policy['ledger']).resolve()
        self.turn_lock = self._turn_locks.setdefault(self.path, Lock())
        for key in ('limit_usd', 'reserve_usd', 'request_timeout_seconds', 'max_answer_chars', 'max_requests'):
            value = self.policy[key]
            if type(value) not in (int, float) or not 0 < value < float('inf'):
                raise ValueError('Budget needs positive finite ' + key)
        for key in ('max_answer_chars', 'max_requests'):
            if type(self.policy[key]) is not int:
                raise ValueError('Budget needs integer ' + key)
        for rates in self.policy['rates_per_million'].values():
            if len(rates) != 3 or any(type(v) not in (int, float) or not 0 <= v < float('inf') for v in rates):
                raise ValueError('Budget rates must contain three finite nonnegative prices')

    def _state(self):
        state = read(self.path) if self.path.exists() else dict(
            policy=self.policy, threads={}, responses={}, attempts=[], pending=None)
        if state['policy'] != self.policy:
            raise BudgetStop('Budget identity/policy changed; do not create a fresh allowance on resume')
        return state

    def _charge(self, response):
        model, usage = response['model'], response['usage']
        if model not in self.policy['rates_per_million']:
            raise BudgetStop('Unknown model price: ' + str(model))
        rates = list(self.policy['rates_per_million'][model])
        long = self.policy.get('long_context', {})
        if usage['input_tokens'] > long.get('threshold_input_tokens', float('inf')):
            rates = [rates[0]*long['input_multiplier'], rates[1]*long['input_multiplier'],
                     rates[2]*long['output_multiplier']]
        return sum(v * rate / 1e6 for v, rate in zip([
            usage['input_tokens'] - usage['cached_input_tokens'], usage['cached_input_tokens'],
            usage['output_tokens']], rates))

    def _sync(self, state):
        from aha3d.core.token_usage import rollout
        keys = ('input_tokens', 'cached_input_tokens', 'output_tokens')
        for identity in state['threads']:
            try:
                path = rollout(identity)
            except FileNotFoundError:
                saved = Path(state['threads'][identity]) / 'thread.json'
                calls = read(saved).get('calls', []) if saved.exists() else []
                if (any(a['thread'] == identity for a in state['attempts'])
                        or any(c.get('attempts') or c.get('status') in
                               ('validated', 'rejected', 'failed', 'budget_stopped') for c in calls)):
                    raise BudgetStop('Historical raw usage is missing; no additional model request')
                continue  # Demonstrably new thread with no previous requests.
            model = None
            lines = path.read_text().splitlines(keepends=True)
            for index, line in enumerate(lines):
                try:
                    event = json.loads(line)
                except ValueError:
                    if index == len(lines)-1 and not line.endswith('\n'):
                        break  # Incomplete live write is not zero-cost usage.
                    raise BudgetStop('Malformed raw usage log: ' + str(path))
                payload = event.get('payload') or {}
                if event.get('type') == 'turn_context':
                    model = payload.get('model')
                if event.get('type') != 'token_usage_record':
                    continue
                rid, usage = payload.get('response_id'), payload.get('usage', {})
                if (not isinstance(rid, str) or not rid or not payload.get('turn_id')
                        or any(type(usage.get(k)) is not int or usage[k] < 0 for k in keys)
                        or usage['cached_input_tokens'] > usage['input_tokens']):
                    raise BudgetStop('Incomplete raw response accounting; retain reservation and stop')
                response = dict(thread=identity, turn_id=payload['turn_id'], model=model,
                                usage={k: usage[k] for k in keys},
                                turn_token_usage=payload.get('turn_token_usage'),
                                thread_token_usage=payload.get('thread_token_usage'))
                self._charge(response)  # Validate price before admitting another call.
                old = state['responses'].get(rid)
                if old:
                    if (any(old[k] != response[k] for k in ('thread', 'turn_id', 'model'))
                            or any(response['usage'][k] < old['usage'][k] for k in keys)):
                        raise BudgetStop('Non-monotonic response accounting; manual reconciliation required')
                state['responses'][rid] = response
        state['spent_usd'] = sum(self._charge(row) for row in state['responses'].values())

    def import_history(self, directories):
        """Register already-paid threads when adding a guard to an existing experiment."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with lock(self.path.with_suffix('.lock')):
            state = self._state()
            if state['attempts'] or state['pending']:
                raise BudgetStop('History import must precede all guarded model attempts')
            for directory in directories:
                directory = Path(directory).resolve()
                thread = read(directory / 'thread.json')
                if (not thread.get('thread') or any(c.get('status') not in ('validated', 'rejected')
                                                   or not c.get('attempts') for c in thread['calls'])):
                    raise BudgetStop('History has an unresolved model turn; reconcile before admission')
                state['threads'][thread['thread']] = str(directory)
            self._sync(state)
            for identity, directory in state['threads'].items():
                for call in read(Path(directory) / 'thread.json')['calls']:
                    for attempt in call['attempts']:
                        events = [json.loads(line) for line in Path(attempt['log']).read_text().splitlines()]
                        turns = [e['params']['turn']['id'] for e in events if e.get('method') == 'turn/completed']
                        if len(turns) != 1:
                            raise BudgetStop('Imported attempt lacks a terminal transport record')
                        rows = [r for r in state['responses'].values()
                                if r['thread'] == identity and r['turn_id'] == turns[0]]
                        if not rows or any(sum(r['usage'][key] for r in rows) !=
                                           (rows[-1].get('turn_token_usage') or {}).get(key)
                                           for key in ('input_tokens', 'cached_input_tokens', 'output_tokens')):
                            raise BudgetStop('Imported attempt lacks complete raw accounting')
            state['imported_attempts'] = sum(len(c.get('attempts', []))
                for directory in state['threads'].values() for c in read(Path(directory)/'thread.json')['calls'])
            state['status'] = 'budget_stopped' if state['spent_usd'] >= self.policy['limit_usd'] else 'ready'
            state['history_imported_at'] = now()
            write(self.path, state)

    def reserve(self, directory, thread, model, text, image_count, *, stage="geometry"):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with lock(self.path.with_suffix('.lock')):
            state = self._state()
            if state.get('status') == 'budget_stopped':
                reason = 'unresolved usage' if state['pending'] else state.get('stop_reason', 'limit reached')
                raise BudgetStop(f'Model budget already stopped: {reason}')
            state['threads'][thread] = str(Path(directory).resolve())
            try:
                self._sync(state)
            except BudgetStop as error:
                state.update(status='budget_stopped', accounting_status='unresolved', eligible_for_budget_claim=False,
                             stop_reason=str(error))
                write(self.path, state)
                raise
            write(self.path, state)
            if state['pending']:
                raise BudgetStop('An earlier attempt has unresolved usage; no further model requests')
            if len(state['attempts']) + state.get('imported_attempts', 0) >= self.policy['max_requests']:
                state.update(status='budget_stopped',stop_reason='Model transport-attempt cap reached')
                write(self.path,state)
                raise BudgetStop('Model transport-attempt cap reached')
            if model not in self.policy['rates_per_million']:
                raise BudgetStop('Unknown model price: ' + model)
            # Do not assume prefix-cache hits. This is a risk buffer, not a token/billing upper bound.
            context = max((r['usage']['input_tokens'] + r['usage']['output_tokens']
                           for r in state['responses'].values() if r['thread'] == thread), default=0)
            rates = self.policy['rates_per_million'][model]
            input_allowance = context + len(text.encode('utf-8')) + 4096 * image_count
            allowance = self.policy.get('stage_allowances', {}).get(stage, {})
            floor = allowance.get('reserve_usd', self.policy['reserve_usd'])
            output_tokens = allowance.get('output_tokens', 8000)
            if any(type(v) not in (int, float) or not 0 < v < float('inf') for v in (floor, output_tokens)):
                raise ValueError('Stage reservation allowances must be finite positive numbers')
            reserve = max(floor, self._charge(dict(model=model, usage=dict(
                input_tokens=input_allowance, cached_input_tokens=0, output_tokens=output_tokens))))
            if state['spent_usd'] + reserve > self.policy['limit_usd']:
                state['status'] = 'budget_stopped'
                state['stop_reason'] = dict(spent_usd=state['spent_usd'], next_reserve_usd=reserve)
                write(self.path, state)
                raise BudgetStop('Model budget admission stopped: spent $%.4f + reserve $%.4f > $%.2f' %
                                 (state['spent_usd'], reserve, self.policy['limit_usd']))
            ticket = len(state['attempts']) + 1
            attempt = dict(id=ticket, thread=thread, model=model, stage=stage, reserved_usd=reserve,
                           spent_before_usd=state['spent_usd'],
                           thread_tokens_before={k:sum(r['usage'][k] for r in state['responses'].values() if r['thread']==thread)
                               for k in ('input_tokens','cached_input_tokens','output_tokens')}, input_allowance_tokens=input_allowance,
                           output_allowance_tokens=output_tokens, started_at=now(), status='reserved')
            state['attempts'].append(attempt)
            state['pending'] = ticket
            write(self.path, state)
            return ticket

    def settle(self, ticket, turn_id, expected_last):
        if not turn_id:
            self.retain(ticket, turn_id, 'Terminal turn identity unavailable')
            raise BudgetStop('Terminal usage unavailable; reservation retained and generation stopped')
        deadline = time.monotonic() + 10
        while True:
            with lock(self.path.with_suffix('.lock')):
                state = self._state()
                if state['pending'] != ticket:
                    raise BudgetStop('Budget attempt/reservation changed')
                try:
                    self._sync(state)
                except BudgetStop as error:
                    state.update(status='budget_stopped', accounting_status='unresolved',
                                 eligible_for_budget_claim=False,stop_reason=str(error))
                    write(self.path,state)
                    raise
                attempt = state['attempts'][ticket-1]
                rows = [r for r in state['responses'].values()
                        if r['turn_id'] == turn_id and r['thread'] == attempt['thread']]
                thread_rows = [r for r in state['responses'].values() if r['thread'] == attempt['thread']]
                # Raw response IDs and cumulative counters include compaction and failed output.
                # Failed transport may report zeros; never let that erase reconciled raw usage.
                complete = bool(rows) and all(
                    sum(r['usage'][key] for r in rows) == (rows[-1].get('turn_token_usage') or {}).get(key)
                    and sum(r['usage'][key] for r in thread_rows) == (rows[-1].get('thread_token_usage') or {}).get(key)
                    for key, remote in [('input_tokens', 'inputTokens'),
                                        ('cached_input_tokens', 'cachedInputTokens'),
                                        ('output_tokens', 'outputTokens')])
                if rows and complete:
                    attempt.update(status='accounted', turn_id=turn_id, finished_at=now(),
                                   accounting_source='response_id_rollout_cumulative_reconciled',
                                   transport_last=expected_last,
                                   transport_last_matches=bool(expected_last) and all(
                                       rows[-1]['usage'][key] == expected_last.get(remote) for key,remote in
                                       [('input_tokens','inputTokens'),('cached_input_tokens','cachedInputTokens'),('output_tokens','outputTokens')]),
                                   actual_estimated_usd=sum(self._charge(r) for r in rows))
                    state['pending'] = None
                    state['accounting_status'] = 'reconciled'
                    state['status'] = 'budget_stopped' if state['spent_usd'] >= self.policy['limit_usd'] else 'ready'
                    state['overshoot'] = state['spent_usd'] > self.policy['limit_usd']
                    state['eligible_for_budget_claim'] = not state['overshoot']
                    write(self.path, state)
                    # A fully completed answer is already paid. Allow local validation/apply;
                    # the controller stops before any further model request.
                    return
                write(self.path, state)
            if time.monotonic() >= deadline:
                self.retain(ticket, turn_id, 'Response usage unavailable or incomplete')
                raise BudgetStop('Response usage unavailable; reservation retained and generation stopped')
            time.sleep(.1)  # Host-only wait, no model invocation.


    def retain(self, ticket, turn_id, reason):
        """Record known charges after an interrupted/failed attempt; unknown is never zero."""
        with lock(self.path.with_suffix('.lock')):
            state = self._state()
            try:
                self._sync(state)
            except BudgetStop as error:
                reason += '; ' + str(error)
            state.update(status='budget_stopped', accounting_status='unresolved',
                         eligible_for_budget_claim=False, stop_reason=reason)
            if ticket and ticket <= len(state['attempts']):
                state['attempts'][ticket-1].update(status='usage_unresolved', turn_id=turn_id,
                    stopped_at=now(), reason=reason)
            write(self.path, state)

    def stream_guard(self, ticket):
        """Conservative in-flight threshold; native tool responses and compaction count."""
        initial = self._state()
        attempt = initial['attempts'][ticket-1]
        before, model = attempt['spent_before_usd'], attempt['model']
        keys=[('input_tokens','inputTokens'),('cached_input_tokens','cachedInputTokens'),('output_tokens','outputTokens')]
        def check(message):
            if message.get('method') != 'thread/tokenUsage/updated': return
            packet=message.get('params',{}).get('tokenUsage',{})
            # Prefer all thread responses since this turn's reservation, not just last.
            total=packet.get('total',{})
            usage={key:total.get(remote) for key,remote in keys}
            cumulative=all(type(v) is int and v>=0 for v in usage.values())
            if cumulative:
                usage={k:v-attempt['thread_tokens_before'][k] for k,v in usage.items()}
            else:
                usage={key:packet.get('last',{}).get(remote) for key,remote in keys}
            valid = all(type(v) is int and v >= 0 for v in usage.values())
            valid = valid and usage['cached_input_tokens'] <= usage['input_tokens']
            if not valid:
                raise BudgetStop('Streaming usage is incomplete; stop rather than assume zero cost')
            with lock(self.path.with_suffix('.lock')):
                state = self._state()
                self._sync(state)
                rows = [r for r in state['responses'].values() if r['thread'] == attempt['thread']]
                raw_delta = {k:sum(r['usage'][k] for r in rows)-attempt['thread_tokens_before'][k]
                             for k, _ in keys}
                spent = state.get('spent_usd', before)
                basis = 'raw response IDs individually priced'
                estimate = spent
                if cumulative and usage == raw_delta:
                    pass  # Exact coverage: never reprice multiple responses as one long request.
                elif cumulative:
                    residual = {k:usage[k]-raw_delta[k] for k, _ in keys}
                    last = {k:packet.get('last', {}).get(remote) for k, remote in keys}
                    if (all(type(v) is int and v >= 0 for v in last.values())
                            and residual == last and last['cached_input_tokens'] <= last['input_tokens']):
                        # Raw prefix plus precisely one as-yet-unrecorded response.
                        estimate = spent + self._charge(dict(model=model, usage=last))
                        basis = 'raw response IDs plus one counter-bound last response'
                    elif all(v <= 0 for v in residual.values()):
                        basis = 'raw response IDs ahead of streaming notification'
                    else:
                        # Boundary-ambiguous live totals are coverage, not a request.
                        # Standard pricing is a lower bound; known long-response
                        # premiums are retained in spent. Settlement must reconcile.
                        rates = self.policy['rates_per_million'][model]
                        base = lambda u: sum(v*r/1e6 for v,r in zip(
                            [u['input_tokens']-u['cached_input_tokens'],
                             u['cached_input_tokens'],u['output_tokens']], rates))
                        estimate = max(spent, spent + base(usage) - base(raw_delta))
                        basis = 'unresolved response boundaries; standard residual lower bound'
                else:
                    # No total coverage: last is a genuine single response, but may
                    # already be in raw. Use a lower bound rather than double charge.
                    estimate = max(spent, before + self._charge(dict(model=model, usage=usage)))
                    basis = 'last response lower bound; cumulative coverage unavailable'
                state['stream_estimated_usd'] = estimate
                state['stream_estimate_basis'] = basis
                write(self.path, state)
            if max(spent, estimate) >= self.policy['limit_usd']:
                raise BudgetStop('Observed cumulative model usage reached the G cost limit; interrupt requested')
        return check


class TokenBudgetStop(BudgetStop):
    resource_stop = "token_budget"


def sum_usage(rows):
    """Publish a total only when every contributing turn reported that counter."""
    rows = list(rows)
    totals, known = {}, {}
    for key in (
        "calls", "total_tokens", "input_tokens", "cached_input_tokens",
        "uncached_input_tokens", "output_tokens", "reasoning_output_tokens",
    ):
        values = [row.get(key, row.get("known_usage", {}).get(key)) for row in rows]
        counts = [value for value in values if type(value) is int]
        if counts:
            known[key] = sum(counts)
        if all(type(row.get(key)) is int for row in rows):
            totals[key] = known.get(key, 0)
    complete = "total_tokens" in totals
    status = "partial" if known.get("total_tokens") else "unavailable"
    return dict(totals, known_usage=known, accounting_available=complete,
                accounting_status="reported" if complete else status)


def acp_usage(state):
    return sum_usage(
        attempt.get("usage", {}) for call in state["calls"] for attempt in call["attempts"]
    )


def check_usage(usage, remaining):
    if remaining is None:
        return
    total = usage.get("total_tokens")
    if total is None:
        raise TokenBudgetStop("The agent did not report turn tokens. Remaining token budget is unknown.")
    if total > remaining:
        raise TokenBudgetStop(f"The last turn used {total} tokens with {remaining} remaining.")


@contextmanager
def admit(config, attempt):
    """Only serialize paid turns when a shared budget is explicitly requested.

    ACP can report tokens after a turn. Reserve the remaining allowance before
    sending it, so a crash or concurrent worker cannot silently reuse it.
    """
    limit = config.get("token_budget")
    if limit is None:
        yield None
        return

    path = Path(config["_token_ledger"])
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = read(path) if path.exists() else dict(limit=limit, spent=0)
        if ledger["limit"] != limit:
            raise TokenBudgetStop("The saved geometry token limit differs from this run")
        if ledger.get("pending"):
            raise TokenBudgetStop("A previous turn has unconfirmed token usage. See " + str(path))
        remaining = limit - ledger["spent"]
        if remaining <= 0:
            raise TokenBudgetStop("Geometry token budget exhausted")
        ledger["pending"] = dict(log=attempt["log"], started_at=now())
        write(path, ledger)
        try:
            yield remaining
        finally:
            usage = attempt.get("usage", {})
            if usage.get("total_tokens") is not None or not attempt.get("submitted"):
                ledger["spent"] += usage.get("total_tokens", 0)
                del ledger["pending"]
                write(path, ledger)
        check_usage(usage, remaining)
