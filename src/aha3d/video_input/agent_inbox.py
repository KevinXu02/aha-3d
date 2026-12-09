"""Durable user updates consumed by the reconstruction controller between decisions.

Queued, delivered-to-model, and executed are distinct. This channel never starts
another model, mutates a live config, or extends an experiment's budget.
"""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import json
import os
import time
import uuid
from aha3d.io import read, write, now


@contextmanager
def _transaction(out):
    # Short filesystem transaction only; never held during model/tool execution.
    with (Path(out)/'.instruction.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _ended(out):
    state = Path(out)/'instruction_state.json'
    if state.exists(): return read(state)['status'] == 'closed'
    return any((Path(out)/p).exists() for p in ('geometry_result.json', 'geometry_partial.json'))


def start(out):
    """Called only by the admitted controller on an explicit run/continuation."""
    with _transaction(out):
        write(Path(out)/'instruction_state.json', dict(status='running', at=now()))


def seal(out):
    """Atomically close admission and snapshot undelivered instructions."""
    with _transaction(out):
        rows = pending(out)
        write(Path(out)/'instruction_state.json',
              dict(status='closed', at=now(), pending=[r['id'] for r in rows]))
        return rows


def enqueue(out, text):
    out = Path(out).resolve()
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Instruction must contain text')
    if not (out/'binding.json').is_file():
        raise ValueError('Queue to an initialized geometry output')
    with _transaction(out):
        if _ended(out):
            raise ValueError('Geometry stage has ended; use an explicit continuation')
        inbox = out/'instructions'; inbox.mkdir(parents=True, exist_ok=True)
        identity = '%020d_%s' % (time.time_ns(), uuid.uuid4().hex)
        row = dict(id=identity, text=text.strip(), queued_at=now())
        # Readers only see complete immutable messages.
        temporary = inbox/(identity+'.tmp')
        with temporary.open('x') as stream:
            json.dump(row, stream); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(inbox/(identity+'.json'))
        return row


def messages(out):
    return [read(p) for p in sorted((Path(out)/'instructions').glob('*.json'))]


def pending(out, rows=None):
    return [r for r in (messages(out) if rows is None else rows) if not (Path(out)/'instructions/receipts'/(r['id']+'.json')).is_file()]


def prompt(rows):
    if not rows: return ''
    return ('\nLATEST USER INSTRUCTIONS (later updates supersede conflicting earlier task scope; '
            'the allocation deadlines remain unchanged). A delivered message is not proof the work is done:\n' +
            '\n'.join('[%s] %s' % (r['id'], r['text']) for r in rows))


def delivered(out, rows, decision):
    for row in rows:
        write(Path(out)/'instructions/receipts'/(row['id']+'.json'),
              dict(id=row['id'], status='delivered_to_model', decision=decision, at=now(),
                   executed=False, note='Validated decision after the request included this instruction; inspect operation receipts for execution.'))


def status(out):
    root = Path(out)
    rows = []
    for message in messages(root):
        receipt = root/'instructions/receipts'/(message['id']+'.json')
        rows.append(dict(message, delivery=read(receipt) if receipt.exists() else dict(status='queued', executed=False)))
    return dict(stage_ended=_ended(root), messages=rows)
