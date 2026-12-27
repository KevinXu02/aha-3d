#!/usr/bin/env python3
"""Copy native and ACP attempts into a new replay fixture. Treat fixtures as private run data."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from aha3d.engine.replay_provider import (
    _ancestors_of_dir_fd, _assert_disjoint_dir_fds, _ident, _open_dir_fd, _open_regular_under,
    _rel_parts, _write_atomic_under, canonical_schema_sha256, prompt_sha256,
)


def _thread_directories(cur_fd, relative=Path()):
    names = os.listdir(cur_fd)
    if 'thread.json' in names:
        yield relative
    for name in sorted(names):
        if name == 'rollouts' or not stat.S_ISDIR(os.lstat(name, dir_fd=cur_fd).st_mode):
            continue
        child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
        try:
            yield from _thread_directories(child, relative / name)
        finally:
            os.close(child)


def _read(run_fd, path):
    with _open_regular_under(run_fd, path) as stream:
        return stream.read()


def _scripts(run_fd, root, out_fd, directory):
    answer = json.loads(_read(run_fd, directory / 'answer.json'))
    if not isinstance(answer, dict):
        return []
    arguments = answer.get('arguments')
    if arguments is None and answer.get('arguments_json'):
        arguments = json.loads(answer['arguments_json'])
    path = (arguments or answer).get('script_path')
    if not path:
        return []
    if os.path.isabs(path):
        path = str(Path(path).relative_to(root))
    rel = Path(*_rel_parts(path))
    if rel.suffix != '.py':
        raise ValueError(f'Expected a Python script: {rel}')
    data = _read(run_fd, rel)
    sha = hashlib.sha256(data).hexdigest()
    _write_atomic_under(out_fd, Path('artifacts') / f'{sha}.py', data)
    return [dict(rel_path=str(rel), sha256=sha)]


def _conversation(run_fd, root, out_fd, relative, state, include_scripts):
    records = []
    for index, call in enumerate(state['calls'], 1):
        # Only use the call folder name. Absolute log paths may describe a different machine.
        folder = Path(call['directory']).name if call.get('directory') else f'{index:02d}_{call["name"]}'
        directory = relative / Path(*_rel_parts(folder))
        target = Path('conversations') / directory
        schema = _read(run_fd, directory / 'schema.json')
        schema_hash = canonical_schema_sha256(json.loads(schema))
        _write_atomic_under(out_fd, target / 'schema.json', schema)
        for number, attempt in enumerate(call['attempts'], 1):
            prompt_name = f'prompt_{number:02d}.md'
            events_name = f'turn_{number:02d}.jsonl'
            prompt = _read(run_fd, directory / prompt_name)
            events = _read(run_fd, directory / events_name)
            header = json.loads(events.partition(b'\n')[0])
            thread_id = header.get('thread_id', state.get('thread'))
            _write_atomic_under(out_fd, target / prompt_name, prompt)
            _write_atomic_under(out_fd, target / events_name, events)
            effects = []
            if include_scripts and call['status'] == 'validated' and number == len(call['attempts']):
                effects = _scripts(run_fd, root, out_fd, directory)
            records.append(dict(
                call_name=call['name'], attempt=number,
                model=attempt.get('model', call.get('model', state['model'])),
                effort=call.get('effort', state['effort']),
                context_tokens=attempt.get('context_tokens'), context_compactions=attempt.get('context_compactions'),
                image_count=attempt.get('images', len(call.get('images', []))),
                schema_sha256=schema_hash, prompt_sha256=prompt_sha256(prompt.decode('utf-8')),
                schema_file=str(target / 'schema.json'), prompt_file=str(target / prompt_name),
                events_file=str(target / events_name), recorded_thread_id=thread_id,
                recorded_turn_id=attempt.get('turn_id'), timing=attempt.get('timing') or {},
                side_effects=effects))
    return dict(transport=state['transport'], attempts=records)


def record_fixture(run_dir, out, *, include_scripts=False):
    root, out = Path(os.path.realpath(run_dir)), Path(out)
    with ExitStack() as stack:
        run_fd = _open_dir_fd(root)
        stack.callback(os.close, run_fd)
        if out.is_symlink() or out.exists():
            raise ValueError('Fixture output must be a new directory')
        parent = Path(os.path.realpath(out.parent))
        parent_fd = _open_dir_fd(parent)
        stack.callback(os.close, parent_fd)
        if _ident(run_fd) in _ancestors_of_dir_fd(parent_fd) or root.is_relative_to(parent / out.name):
            raise ValueError('Fixture output overlaps the run')
        os.mkdir(out.name, dir_fd=parent_fd)
        out_fd = os.open(out.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        stack.callback(os.close, out_fd)
        if os.listdir(out_fd):
            raise ValueError('Fixture output must be empty')
        actual_parent = os.open('..', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=out_fd)
        try:
            if _ident(actual_parent) != _ident(parent_fd):
                raise ValueError('Fixture output parent changed')
        finally:
            os.close(actual_parent)
        _assert_disjoint_dir_fds(run_fd, out_fd, 'fixture output')

        conversations = {}
        for relative in _thread_directories(run_fd):
            state = json.loads(_read(run_fd, relative / 'thread.json'))
            if state.get('transport') in ('app-server', 'acp'):
                conversations[str(relative)] = _conversation(run_fd, root, out_fd, relative, state, include_scripts)
        manifest = dict(version=1, latency_mode='attempt_total', conversations=conversations)
        _write_atomic_under(out_fd, 'manifest.json', (json.dumps(manifest, indent=2) + '\n').encode('utf-8'))
        return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--include-scripts', action='store_true')
    args = parser.parse_args(argv)
    try:
        record_fixture(args.run_dir, args.out, include_scripts=args.include_scripts)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
