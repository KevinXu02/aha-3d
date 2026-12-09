"""Read-only, explicitly paged access to complete local JSON evidence."""
import argparse
import json
from pathlib import Path
import shlex

from aha3d.io import file_record


def pointer(value, path):
    """RFC 6901 JSON Pointer; no eval, wildcard expansion or implicit recursion."""
    if path == '':
        return value
    if not isinstance(path, str) or not path.startswith('/'):
        raise ValueError('Paths must be JSON Pointers, e.g. /layout/parts')
    for raw in path[1:].split('/'):
        if any(raw[i:i+2] not in ('~0', '~1') for i, c in enumerate(raw) if c == '~'):
            raise ValueError('Invalid JSON Pointer escape')
        key = raw.replace('~1', '/').replace('~0', '~')
        if isinstance(value, list):
            if not key.isdigit() or (len(key) > 1 and key[0] == '0'):
                raise ValueError('Array pointers require a nonnegative index')
            try:
                value = value[int(key)]
            except IndexError as exc:
                raise ValueError('Array pointer is out of range: '+path) from exc
        elif isinstance(value, dict) and key in value:
            value = value[key]
        else:
            raise ValueError('JSON path does not exist: '+path)
    return value


def describe(value):
    if isinstance(value, dict):
        return dict(type='object', count=len(value), keys=list(value))
    if isinstance(value, list):
        return dict(type='array', count=len(value))
    if isinstance(value, str):
        return dict(type='string', characters=len(value))
    return dict(type='scalar', value=value)


def query(source, *, paths=None, keys=None, ids=None, id_key='id', offset=0,
          limit=20, summary=None, values=False):
    """Pagination is a display choice; limit=None explicitly returns all matches."""
    if type(offset) is not int or offset < 0 or (limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError('offset must be nonnegative; limit must be positive or null for all')
    if summary is None:
        summary = not (keys is not None or ids is not None or values)
    source = Path(source).resolve()
    record = file_record(source)
    with source.open() as stream:
        document = json.load(stream)
    selections = []
    for path in paths or ['']:
        value = pointer(document, path)
        if ids is not None:
            if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
                raise ValueError('ID selection requires an array of objects')
            wanted = set(ids)
            available = [row.get(id_key) for row in value]
            if len(ids) != len(wanted):
                raise ValueError('Duplicate requested IDs')
            if any(available.count(identity) != 1 for identity in wanted):
                raise ValueError('Requested IDs must exist uniquely in the selected array')
            value = [row for row in value if row.get(id_key) in wanted]
        missing_keys = {}
        if keys is not None:
            def project(row):
                if not isinstance(row, dict):
                    raise ValueError('Key projection requires objects')
                for key in keys:
                    if key not in row:
                        missing_keys[key] = missing_keys.get(key, 0) + 1
                return {key: row[key] for key in keys if key in row}
            value = [project(row) for row in value] if isinstance(value, list) else project(value)
        if summary:
            # Key lists are themselves paged; the complete source is never changed.
            brief = describe(value)
            available = brief.pop('keys', None)
            total = len(available) if available is not None else 0
            page = available[offset:None if limit is None else offset+limit] if available is not None else []
            if available is not None:
                brief['keys'] = page
            result = dict(summary=brief, returned=len(page), total=total,
                          next_offset=offset+len(page) if offset+len(page) < total else None)
        else:
            total = len(value) if isinstance(value, (dict, list)) else 1
            end = None if limit is None else offset+limit
            if isinstance(value, list):
                page = value[offset:end]
                returned = len(page)
            elif isinstance(value, dict):
                page = dict(list(value.items())[offset:end]); returned = len(page)
            else:
                page = value if offset == 0 else None; returned = int(offset == 0)
            result = dict(value=page, total=total, returned=returned,
                          next_offset=offset+returned if offset+returned < total else None)
        result.update(mode='summary' if summary else 'values', path=path, offset=offset, complete=result['next_offset'] is None and offset == 0)
        if keys is not None:
            result['projection_keys'] = keys
            result['missing_key_counts_before_pagination'] = missing_keys
        selections.append(result)
    return dict(source=str(source), source_file=record, selections=selections,
                interpretation='Selected JSON only; not evidence inspection or quality acceptance. Full source remains available.')


def command(path, pointer_path='', keys=None, *, python, values=False):
    argv = [str(python), '-m', 'aha3d.json_query', str(Path(path).resolve())]
    if pointer_path:
        argv += ['--path', pointer_path]
    if keys:
        argv += ['--keys', *keys]
    if values:
        argv.append('--values')
    return 'PYTHONPATH=' + shlex.quote(str(Path(__file__).resolve().parents[1])) + ' ' + shlex.join(argv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--path', action='append', dest='paths', help='Repeatable RFC 6901 pointer')
    parser.add_argument('--keys', nargs='+')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--id-key', default='id')
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--all', action='store_true', help='Explicitly return every matching value')
    parser.add_argument('--summary', action='store_true', default=None)
    parser.add_argument('--values', action='store_true', help='Explicitly expand selected values, subject to pagination')
    args = parser.parse_args()
    result = query(args.source, paths=args.paths, keys=args.keys, ids=args.ids,
                   id_key=args.id_key,
                   offset=args.offset, limit=None if args.all else args.limit,
                   summary=args.summary, values=args.values or args.all)
    print(json.dumps(result, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    main()
