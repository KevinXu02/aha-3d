"""Provide per-decision evidence, collect proposal files and report failed operations."""
import copy
import json
import os
from pathlib import Path
import re
import shlex

from aha3d.io import file_record, read

WORK = 'work'
# Module run by the agent's self-check command (named here so the run's code identity includes it).
SELF_CHECK = 'aha3d.video_input.proposal_check'
PROPOSAL_FILE = 'proposal.json'
NAME = re.compile(r'^d1_(?P<first>lighting|texture)_proposal$|^d_(?P<kind>lighting|texture)_review_(?P<attempt>\d+)$')

INSTRUCTIONS = '''APPEARANCE DECISION TOOLS. These replace the earlier no-tools wording: use the shell, Python and the image
tool to read evidence and to write and check proposal files, then return the structured answer. The program
applies, renders, compares, fits and selects; do not edit scenes, render, run Blender producers or change code.
- WORK DIRECTORY: every request names its own work_dir in its DECISION MANIFEST. Write all your files there
  (drafts, scratch scripts, the proposal); never write into the code root {code_root}, the inventory, earlier
  decisions or candidate scenes.
- PROPOSALS ARE FILES. Write a requested proposal as ONE JSON object (the object proposal_json used to encode) to
  work_dir/{proposal_file}, run the self-check, then answer proposal_path = "{proposal_file}" and proposal_json = "".
  The program resolves that filename in this decision's work_dir. Leave both fields empty when no proposal is requested.
  Never paste the proposal into the answer: the program reads the file, saves a copy with this attempt in the decision
  record and validates it exactly like an inline proposal; later edits of the file change nothing. Wherever a
  request says proposal_json supplies, lists or contains a proposal, that is the content of this file.
- SELF-CHECK before answering: the manifest gives the exact command. It runs the program's answer checks, the
  apply checks per operation and the Blender geometry preflight on the stage input (CPU, about 20 s for 300
  operations) and prints every failing operation with its fix. Fix or remove each failing operation: otherwise it
  is left out of the apply, or it fails its whole keyframe group.
- JOB WAITING: start each exec cell with // @exec: {{"yield_time_ms": 60000}}. Set yield_time_ms: 30000 in
  every tools.exec_command and tools.write_stdin call. While the latest command result has a session_id, call
  write_stdin with that ID and chars: "" in the same cell. Collect every output chunk and emit them when the
  command exits. If a cell is still running, call wait with {{"cell_id": "N", "yield_time_ms": 1800000}},
  using the returned cell ID for N. Call wait again only if it reports the cell is still running. Never poll with short yields.
- EVIDENCE: the manifest lists the exact paths of this decision (stage input and candidate scenes, apply result,
  comparison report with metrics and sheets, previous proposal, inventory, frame photos). Read them directly; do
  not search src/, docs, skills or assets: the PROPOSAL REFERENCE below lists every field and check. For large JSON
  use {json_query} FILE (summary), then --path /key --ids ID --keys a b --offset 0 --limit 5.
- IMAGES: each request attaches its new images. Open further images (sheets, renders, frame photos) with the image
  tool only when the decision needs them, each once.
- Geometry, cameras and assets are locked: no asset search, helper registration or geometry diagnostics.
EXECUTION CONTEXT: {context}
'''


# ---------- D2: thread configuration ----------

def python_command(config, root):
    return 'PYTHONPATH=%s %s' % (shlex.quote(str(Path(root) / 'src')), shlex.quote(str(config['runtime']['python'])))


def instructions(config, root, work, reference):
    command = python_command(config, root)
    context = dict(code_root=str(root), appearance_work=str(work), python=config['runtime']['python'],
                   proposal_reference=reference)
    return INSTRUCTIONS.format(code_root=root, proposal_file=PROPOSAL_FILE, json_query=command + ' -m aha3d.json_query',
                               context=json.dumps(context))


def configure(thread, config, root, work):
    """Appearance tool instructions instead of the geometry block of reconstruction_scripts.configure_thread."""
    from aha3d.video_input import proposal_reference
    root, work = Path(root).resolve(), Path(work).resolve()
    # The same deadline configure_thread derives for the appearance stage.
    deadline = config.get('appearance_deadline_unix') or config.get('geometry_deadline_unix')
    if deadline is not None:
        thread.deadline_unix = deadline
        if isinstance(getattr(thread, 'env', None), dict):
            thread.env['AHA3D_DEADLINE_UNIX'] = str(deadline)
    path, page = proposal_reference.write_reference(work / 'fixed' / 'context' / 'proposal_reference.md', root)
    text = instructions(config, root, work, path) + '\n' + page
    directory = Path(getattr(thread, 'directory', None) or work / 'decisions')
    thread.enable_local_tools(directory, text, resend='after_compaction', call_work_dir=WORK)
    return dict(reference=path, instructions_chars=len(text))


# ---------- D1: proposal files ----------

def decision_dir(thread, name, work):
    """The directory Thread.ask uses for decision NAME (it creates it): the recorded one, else the next number."""
    calls = (getattr(thread, 'state', None) or {}).get('calls', [])
    record = next((c for c in calls if c.get('name') == name and c.get('directory')), None)
    if record:
        return Path(record['directory'])
    directory = Path(getattr(thread, 'directory', None) or Path(work) / 'decisions')
    return directory / ('%02d_%s' % (len(calls) + 1, name))


def file_schema(schema):
    """Add the decision-local proposal filename to the strict answer schema."""
    if 'proposal_json' not in schema.get('properties', {}) or 'proposal_path' in schema['properties']:
        return schema
    value = copy.deepcopy(schema)
    properties = {}
    for key, item in value['properties'].items():
        if key == 'proposal_json':
            properties['proposal_path'] = dict(type='string', enum=['', PROPOSAL_FILE])
        properties[key] = item
    value['properties'] = properties
    required = list(value.get('required', []))
    required.insert(required.index('proposal_json') if 'proposal_json' in required else len(required), 'proposal_path')
    value['required'] = required
    return value


def _write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.%s.%d.tmp' % (path.name, os.getpid()))
    temporary.write_bytes(data)
    temporary.replace(path)


def file_answers(validate, call, work_dir, *, current_attempts=None):
    """Save each attempt's draft and validate it as a JSON proposal."""
    call, work_dir = Path(call), Path(work_dir)
    number = 0

    def check(value):
        nonlocal number
        number += 1
        value = dict(value)
        given = str(value.get('proposal_path') or '').strip()
        record = None
        if given:
            source = Path(given) if Path(given).is_absolute() else work_dir / given
            expected = work_dir.parent.resolve() / work_dir.name / PROPOSAL_FILE
            if not source.is_file():
                raise ValueError(f'proposal_path {given} is not a file: write the proposal to {expected}')
            if source.resolve() != expected:
                raise ValueError(f'proposal_path must resolve to the decision draft at {expected}')
            data = source.read_bytes()
            attempts = current_attempts() if current_attempts is not None else None
            index = len(attempts) if attempts is not None else number
            copy_path = call / ('proposal_%02d.json' % index)
            _write_bytes(copy_path, data)
            record = dict(path=str(copy_path), file=file_record(copy_path), source=str(expected))
            if attempts is not None:
                attempts[-1]['proposal_file'] = record
            text = data.decode('utf-8')
            inline = str(value.get('proposal_json') or '').strip()
            if inline:
                try:
                    same = json.loads(inline) == json.loads(text)
                except ValueError:
                    same = False
                if not same:
                    raise ValueError('Give the proposal once: proposal_path with proposal_json "" (the inline '
                                     'proposal_json differs from the file)')
            value['proposal_json'] = text
        try:
            checked = validate(value) if validate else value
        except ValueError as exc:
            if record is None and not str(value.get('proposal_json') or '').strip() and \
                    str(exc).startswith('proposal_json is not valid JSON'):
                raise ValueError('This answer needs a proposal: write it to %s and answer proposal_path with "%s" '
                                 '(proposal_json "")' % (work_dir / PROPOSAL_FILE, PROPOSAL_FILE)) from exc
            raise
        checked = value if checked is None else checked
        if record:
            # The decision record keeps the parsed proposal and the copy, not a second inline text.
            checked = dict(checked, proposal_json='', proposal_file=record)
        return checked
    return check


def receive(stage, name, answer):
    """After a (possibly cached) answer: its proposal copy must be unchanged; record it in the stage state."""
    record = answer.get('proposal_file') if isinstance(answer, dict) else None
    if not record:
        return answer
    if not Path(record['path']).is_file() or file_record(record['path']) != record['file']:
        raise ValueError('Recorded proposal file of decision %s changed or is missing: %s' % (name, record['path']))
    from aha3d.video_input import appearance as backend
    state = stage.state()
    files = state['agent'].setdefault('proposal_files', {})
    if files.get(name) != record:
        files[name] = record
        backend._save(stage.config, state)
    return answer


def prepare(stage, name, prompt, schema, validate):
    """Add the manifest, file schema and loader to proposal-capable decisions."""
    if 'proposal_json' in schema.get('properties', {}):
        call = decision_dir(stage.thread, name, stage.work)
        prompt = prompt + '\n' + manifest(stage, name, call)
        schema = file_schema(schema)
        validate = file_answers(validate, call, call / WORK,
                                current_attempts=lambda: stage.thread.state['calls'][-1]['attempts'])
    return prompt, schema, validate


# ---------- failure delta (D1) ----------

def object_roots(inventory):
    """object or root name -> root, from the compact inventory (roots -> views -> parts)."""
    roots = {}
    for root, data in (inventory or {}).get('roots', {}).items():
        roots[root] = root
        for parts in (data.get('views') or {}).values():
            for part in parts if isinstance(parts, list) else []:
                if isinstance(part, dict) and part.get('object'):
                    roots.setdefault(part['object'], root)
    return roots


def _names(op):
    names = op.get('objects') or []
    return [names] if isinstance(names, str) else list(names)


def merge_failed(failed, delta, roots):
    """The full proposal applied after a failed apply: DELTA's operations for the roots it redoes, FAILED's for all
    others. A redone root is one a DELTA operation names (through its objects) or its material_coverage lists. An
    operation of FAILED that also names redone roots keeps only its other objects. Returns (merged, record)."""
    root = lambda name: roots.get(name, name)
    redone = {root(n) for op in delta.get('materials', []) for n in _names(op)}
    redone |= {c.get('root') for c in delta.get('material_coverage', []) if isinstance(c, dict) and c.get('root')}
    kept, dropped, trimmed = [], [], []
    for index, op in enumerate(failed.get('materials', [])):
        names = _names(op)
        left = [n for n in names if root(n) not in redone]
        if not left:
            dropped.append(index)
            continue
        if len(left) < len(names):
            trimmed.append(index)
            op = dict(op, objects=left)
        kept.append(copy.deepcopy(op))
    coverage = [copy.deepcopy(c) for c in failed.get('material_coverage', [])
                if not (isinstance(c, dict) and c.get('root') in redone)]
    merged = dict(copy.deepcopy(failed), observations=delta.get('observations') or failed.get('observations'),
                  materials=kept + copy.deepcopy(delta.get('materials', [])),
                  material_coverage=coverage + copy.deepcopy(delta.get('material_coverage', [])),
                  light_groups=[], material_responses=[])
    # A failed partial correction stays a correction of the same candidate (its correction_of is kept).
    return merged, dict(redone_roots=sorted(redone), kept_operations=len(kept), dropped_operations=dropped,
                        trimmed_operations=trimmed, added_operations=len(delta.get('materials', [])))


# ---------- D3: manifest and failure packet ----------


def _receipt(work, label):
    path = Path(work) / 'fixed' / (label + '.json')
    if not path.is_file():
        return path, None
    try:
        receipt = read(path)
    except ValueError:
        return path, None
    return path, receipt.get('result') if receipt.get('status') == 'complete' else None


def _cap(items, limit=12):
    items = list(items)
    return items if len(items) <= limit else items[:limit] + ['+%d more' % (len(items) - limit)]


def _frame(op):
    return op.get('frame') if isinstance(op.get('source_texture'), dict) else None


def failure_packet(work, kind, number, applied, plan_first=None):
    """Structured findings of apply KIND_NUMBER (its recorded result APPLIED), or None when nothing failed."""
    from aha3d.video_input.proposal_reference import fix_for
    if not isinstance(applied, dict):
        return None
    failed = applied.get('status') == 'failed'
    groups, skipped = list(applied.get('failed_groups') or []), list(applied.get('skipped_operations') or [])
    if not (failed or groups or skipped or applied.get('preflight_error')):
        return None
    work = Path(work)
    proposal_path = work / 'fixed' / ('%s_%d_proposal.json' % (kind, number))
    proposal = read(proposal_path) if proposal_path.is_file() else {}
    ops = proposal.get('materials') or []
    preflight_path = work / 'apply' / ('%s_%d' % (kind, number)) / 'preflight.json'
    preflight = read(preflight_path) if preflight_path.is_file() else {}

    def describe(index):
        op = ops[index] if 0 <= index < len(ops) else {}
        return dict(index=index, objects=_cap(_names(op)), source_material=op.get('source_material'),
                    mapping=(op.get('source_texture') or {}).get('mapping') if isinstance(op.get('source_texture'), dict) else None,
                    frame=op.get('frame'))
    kept = [i for i in range(len(ops)) if str(i) not in preflight]
    order = list(dict.fromkeys(_frame(ops[i]) for i in kept if _frame(ops[i]) is not None))
    first = order[0] if order else plan_first
    if failed and not groups and kind == 'texture' and ops:
        # A total failure records its groups only in the error text: "keyframe SLOT: error" per failed group.
        error = applied.get('error') or ''
        parts = re.split(r'(?:^|;\s|:\s)keyframe (\d+): ', error)
        for slot, text in zip(parts[1::2], parts[2::2]):
            slot = int(slot)
            members = [i for i in kept if (_frame(ops[i]) if _frame(ops[i]) is not None else first) == slot]
            if not any(g['slot'] == slot for g in groups):
                groups.append(dict(slot=slot, operations=members, error=re.sub(r'^keyframe \d+: ', '', text)))
    rows = []
    for group in groups:
        slot = group.get('slot')
        members = group.get('operations') or []
        rows.append(dict(group=order.index(slot) if slot in order else None, keyframe=slot, operations=members,
                         objects=_cap(sorted({n for i in members if 0 <= i < len(ops) for n in _names(ops[i])})),
                         source_materials=_cap(sorted({ops[i].get('source_material') for i in members
                                                       if 0 <= i < len(ops) and ops[i].get('source_material')})),
                         error=str(group.get('error', ''))[:800], fixes=fix_for(group.get('error', ''))))
    left_out = {int(i): e for i, e in preflight.items()}
    for entry in skipped:
        left_out.setdefault(int(entry['index']), entry.get('error', ''))
    operations = [dict(describe(i), error=str(e)[:400], fixes=fix_for(e)) for i, e in sorted(left_out.items())]
    packet = dict(kind=kind, apply=number, status=applied.get('status'), failed_groups=rows,
                  preflight_left_out=operations, preflight_error=applied.get('preflight_error'),
                  preflight=str(preflight_path) if preflight_path.is_file() else None)
    if not rows:  # the group errors carry the original error otherwise
        packet['error'] = str(applied.get('error') or '')[:1500] or None
    return {k: v for k, v in packet.items() if v not in (None, [])}


def _stage_input(state, kind):
    from aha3d.workflow import appearance_agent
    try:
        return appearance_agent.stage_input(state, kind)
    except Exception:
        return None


def self_check_command(stage, call, kind, extra=()):
    """The exact self-check command (W = the appearance_control directory, set in the command itself)."""
    proposal = Path(call) / WORK / PROPOSAL_FILE
    try:
        proposal = '"$W"/' + shlex.quote(str(proposal.relative_to(stage.work)))
    except ValueError:
        proposal = shlex.quote(str(proposal))
    return ' '.join(['W=%s;' % shlex.quote(str(stage.work)), python_command(stage.config, stage.root), '-m', SELF_CHECK,
                     '--work "$W" --kind', kind, '--proposal', proposal, *extra])


def correction_mode(stage, state, kind, attempt):
    """('partial', corrected) | ('after_failure', attempt) | ('full', None): what a correction of KIND lists."""
    if kind != 'texture':
        return 'full', None
    corrected = 'texture_%d' % state['agent']['applied'].get('texture', 0)
    if corrected in state.get('candidates', {}):
        return 'partial', corrected
    _, applied = _receipt(stage.work, 'apply_texture_%d' % attempt)
    if isinstance(applied, dict) and applied.get('status') == 'failed':
        return 'after_failure', attempt
    return 'full', None


def manifest(stage, name, call):
    """Exact paths for decision NAME (read from the run's own records; nothing is written)."""
    work, call = Path(stage.work), Path(call)

    def short(path):
        try:
            return 'W/' + str(Path(path).relative_to(work))
        except (TypeError, ValueError):
            return str(path)
    lines = ['DECISION MANIFEST (exact paths; W = %s):' % work,
             'work_dir: %s (write all your files here)' % (call / WORK),
             'proposal_file: %s -> answer proposal_path = "%s", proposal_json ""' % (call / WORK / PROPOSAL_FILE, PROPOSAL_FILE)]
    try:
        state = stage.state()
    except Exception:
        state = {}
    candidates = state.get('candidates', {}) if isinstance(state, dict) else {}
    match = NAME.match(name)
    reference = work / 'fixed' / 'context' / 'proposal_reference.md'
    checks, packet = [], None
    if match and isinstance(state.get('agent'), dict):
        kind = match.group('first') or match.group('kind')
        attempt = int(match.group('attempt') or 0)
        if match.group('first'):
            checks.append(('%s proposal' % kind, kind, []))
        else:
            mode, value = correction_mode(stage, state, kind, attempt)
            extra = {'partial': ['--correction-of', str(value)], 'after_failure': ['--after-failure', str(value)]}.get(mode, [])
            checks.append(('%s correction' % kind, kind, extra))
            if kind == 'lighting':
                checks.append(('next texture proposal on selection', 'texture', []))
        start = _stage_input(state, kind)
        if start in candidates:
            lines.append('stage_input: %s = %s' % (start, short(candidates[start].get('scene'))))
        if attempt:
            path, applied = _receipt(work, 'apply_%s_%d' % (kind, attempt))
            if applied is not None:
                lines.append('apply_result: %s (status %s%s)' % (short(path), applied.get('status'), ''.join(
                    ', %d %s' % (len(applied[k]), k) for k in ('failed_groups', 'skipped_operations') if applied.get(k))))
                packet = failure_packet(work, kind, attempt, applied)
            path, report = _receipt(work, 'compare_%s_%d' % (kind, attempt))
            if report is not None:
                lines.append('comparison: %s (metrics_clip_lpips, %d sheets, incumbent %s)' % (
                    short(path), len(report.get('sheets') or []), report.get('incumbent')))
                scenes = ['%s = %s' % (n, short(candidates[n]['scene'])) for n in report.get('options') or [] if n in candidates]
                if scenes:
                    lines.append('candidates: ' + '; '.join(scenes))
            previous = work / 'fixed' / ('%s_%d_proposal.json' % (kind, attempt))
            if previous.is_file():
                lines.append('previous_proposal: %s (applied as %s_%d)' % (short(previous), kind, attempt))
    files = (state.get('agent') or {}).get('proposal_files') or {} if isinstance(state, dict) else {}
    if files:
        lines.append('earlier proposal files: ' + '; '.join('%s = %s' % (k, short(v['path'])) for k, v in files.items()))
    summary = getattr(stage, 'summary', None) or {}
    index = work / 'fixed' / 'context' / 'lazy_inventory_index.json'
    inventory = [short(p) for p in (summary.get('compact_inventory'), index if index.is_file() else None) if p]
    if inventory:
        lines.append('inventory: ' + ' (index of every root, material and view slot: '.join(inventory) +
                     (')' if len(inventory) > 1 else ''))
    config = getattr(stage, 'config', None) or {}
    if config.get('frames'):
        lines.append('frames (slot -> photo path, timeline_frame): %s' % short(config['frames']))
    if reference.is_file():
        lines.append('proposal_reference: %s' % short(reference))
    for label, kind, extra in checks:
        lines.append('self_check (%s): %s' % (label, self_check_command(stage, call, kind, extra)))
    if packet:
        lines.append('FAILURE PACKET (apply %s_%d; fix these operations before reusing them): %s' % (
            packet['kind'], packet['apply'], json.dumps(packet, separators=(',', ':'))))
    return '\n'.join(lines) + '\n'
