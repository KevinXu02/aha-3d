"""Versioned workflow deltas, acknowledged only by a completed author decision.

Snapshots and per-decision packets are immutable. Full findings remain queryable;
unchanged state adds no new text to the persistent conversation.
"""
import copy
from difflib import SequenceMatcher
import json
import sys
from pathlib import Path

from aha3d.io import read, signature, write_frozen
from aha3d.json_query import command as query_command

FORMAT = 'refinement_context_v1'


def _row_ids(rows):
    if not all(isinstance(row, dict) and isinstance(row.get('id'), str) for row in rows):
        return None
    ids = [row['id'] for row in rows]
    return ids if len(set(ids)) == len(ids) else None


def _patch(before, after, path=''):
    if before == after and json.dumps(before, sort_keys=True) == json.dumps(after, sort_keys=True):
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        rows = []
        for key in sorted(before.keys() | after.keys()):
            child = path + '/' + key.replace('~', '~0').replace('/', '~1')
            if key not in after:
                rows.append(dict(op='remove', path=child))
            elif key not in before:
                rows.append(dict(op='add', path=child, value=after[key]))
            else:
                rows.extend(_patch(before[key], after[key], child))
        return rows
    if isinstance(before, list) and isinstance(after, list):
        old_ids, new_ids = _row_ids(before), _row_ids(after)
        if old_ids is not None and new_ids is not None:
            rows = []
            # Patch later spans first so edits cannot shift earlier array indices.
            for tag, start, end, new_start, new_end in reversed(
                    SequenceMatcher(None, old_ids, new_ids, autojunk=False).get_opcodes()):
                if tag == 'equal':
                    for index, new_index in zip(range(start, end), range(new_start, new_end)):
                        rows.extend(_patch(before[index], after[new_index], f'{path}/{index}'))
                else:
                    for index in reversed(range(start, end)):
                        rows.append(dict(op='remove', path=f'{path}/{index}'))
                    for index, value in enumerate(after[new_start:new_end], start):
                        rows.append(dict(op='add', path=f'{path}/{index}', value=value))
            return rows
    return [dict(op='replace', path=path, value=after)]


def _finding_map(rows):
    result = {}
    for row in rows:
        key = (row['kind'], row['id'])
        if key in result:
            raise ValueError('Duplicate workflow finding identity: ' + str(key))
        result[key] = row
    return result


def _finding_changes(before, after):
    old, new = _finding_map(before), _finding_map(after)
    added = [new[key] for key in sorted(new.keys() - old.keys())]
    pending = [row for row in added if row['kind'] == 'object' and
               row['status'] == 'pending' and row['reason'] == 'Not reviewed on this revision']
    return dict(
        # The placeholder reason is shared once, without truncating any IDs.
        pending_added=[row['id'] for row in pending],
        added=[row for row in added if row not in pending],
        updated=[new[key] for key in sorted(new.keys() & old.keys()) if new[key] != old[key]],
        removed=[dict(kind=key[0], id=key[1]) for key in sorted(old.keys() - new.keys())])


def _load(checkpoint, conversation):
    if not checkpoint or checkpoint.get('format') != FORMAT or checkpoint.get('conversation') != conversation:
        return None
    try:
        value = read(checkpoint['snapshot'])
        return value if signature(value) == checkpoint['version'] else None
    except (OSError, ValueError, KeyError):
        return None


def prepare(state, out, decision, workflow, findings, *, conversation, reset=False, python=None):
    """Prepare or replay one exact packet; this never advances delivered state.

    A saved packet binds retries/crash recovery to the state actually offered for
    that decision. The controller requests a snapshot after restart or resync.
    """
    folder = Path(out).resolve() / 'workflow_context'
    packet_path = folder / 'decisions' / signature(conversation) / (decision + '.json')
    if packet_path.exists():
        saved = read(packet_path)
        checkpoint = saved['checkpoint']
        # An initial snapshot can precede native thread creation. Replaying a
        # complete snapshot is safe; a delta requires its original conversation.
        binding = checkpoint['conversation'] if checkpoint['mode'] == 'snapshot' else conversation
        if _load(checkpoint, binding) is None:
            raise ValueError('Prepared workflow context changed or belongs to another conversation')
        return saved['text'], dict(checkpoint, conversation=conversation)
    snapshot = dict(format=FORMAT, workflow=copy.deepcopy(workflow), findings=copy.deepcopy(findings))
    version = signature(snapshot)
    snapshot_path = folder / 'snapshots' / (version + '.json')
    write_frozen(snapshot_path, snapshot)
    previous = state.get('workflow_context_delivered')
    before = _load(previous, conversation)
    if not reset and before is not None and previous['version'] == version:
        return '', None
    full = reset or before is None
    packet = dict(format=FORMAT, mode='snapshot' if full else 'delta',
                  base_version=None if full else previous['version'], version=version,
                  snapshot=str(snapshot_path), candidate=workflow.get('candidate'))
    if full:
        packet['workflow'] = workflow
        packet['findings'] = _finding_changes([], findings)
        packet['detail_query'] = query_command(snapshot_path, '/findings',
            ['kind','id','status','reason'], python=python or sys.executable)+' --all'
        packet['reading'] = ('Pending means not reviewed. For the findings projected for this role, '
            'use detail_query with the configured Python. Add --ids ID --id-key id for a root. '
            'A concern and object may share an ID: read the full array in that case. '
            'Apply deltas only to base_version; request sync_workflow if context is missing. '
            'Apply workflow_patch operations in order; interpret a numeric pointer token as an index when its parent is an array. '
            'No new packet means unchanged workflow, never visual acceptance.')
        if 'placement_provenance' in workflow:
            packet['reading'] += (' Placement provenance defaults apply to measurement rows; '
                                  'exceptions map artifact paths to root IDs (empty path means null).')
    else:
        packet['workflow_patch'] = _patch(before['workflow'], workflow)
        packet['findings'] = _finding_changes(before['findings'], findings)
    text = '\nWORKFLOW STATE: ' + json.dumps(packet, separators=(',', ':'))
    checkpoint = dict(format=FORMAT, conversation=conversation, version=version,
                      snapshot=str(snapshot_path), mode=packet['mode'])
    write_frozen(packet_path, dict(text=text, checkpoint=checkpoint))
    return text, checkpoint


def delivered(state, checkpoint, *, conversation):
    if checkpoint is not None:
        if _load(checkpoint, conversation) is None:
            raise ValueError('Cannot acknowledge changed workflow context')
        state['workflow_context_delivered'] = dict(checkpoint, conversation=conversation)
