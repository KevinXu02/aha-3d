"""Replay a finished video appearance run's agent answers through the current code.

    python tools/appearance_replay.py --recorded RUN_OUT --config CONFIG --out NEW_OUT [--trace]

Replay requires a recorded full appearance run. The fast analytical mode makes no agent decisions.

RUN_OUT is the `--out` of a finished `python -m aha3d.video_input run --stage appearance` run, CONFIG the same
run configuration (paths may differ). The program side (window screens, keyframes, applies, renders, fits,
scores, selections) runs for real; every agent decision returns the answer the recorded run's model gave: each
attempt's raw answer, read from its turn log, goes through the current validator, so a rejection the recorded
run saw must happen again and the validated answer must equal the recorded one.

The report (NEW_OUT/replay_report.json) lists, per decision, whether the prompt, schema, attached images and
validated answer equal the recorded ones (run and code paths normalized), and the final selection and metrics of
both runs. Renders are not bit-reproducible (Cycles at 16 adaptive samples with denoising; a 0.02% change of one
fitted emission strength changes the noise of a whole view), so the fits, scores and sheets that follow from them
differ slightly between two runs of the same code. `"equal"` is exact equality; `"equivalent"` allows only that:
prompts equal with decimal numbers, file sizes, large integers (times) and the order of the ID index lists
ignored, the same number of attached images, semantically identical JSON answers, identical rejections and selections, and final metrics
within METRIC_TOLERANCE. The exit status is 0 when the replay is equivalent.

--report-only rebuilds the report of an existing NEW_OUT (for example after a change to this comparison).

--trace also writes NEW_OUT/replay_trace.json: every function of src/ that this (controller) process ran, as
[file, first line, name]. Blender and scorer subprocesses are not traced.
"""
import argparse
import json
import re
import shutil
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from aha3d.io import file_record, now, read, write  # noqa: E402

CONTROL = 'appearance/closed_loop/appearance_control'
METRIC_TOLERANCE = 0.002


class ReplayError(RuntimeError):
    pass


def raw_answers(record):
    """Raw answer, rejection and captured proposal of each completed decision attempt."""
    from aha3d.engine.decision import app_turn
    rows = []
    for attempt in record.get('attempts', []):
        log = attempt.get('log')
        if not log or not Path(log).is_file() or not attempt.get('completed', attempt.get('exit') == 0):
            continue
        lines = [json.loads(line) for line in Path(log).read_text().splitlines() if line.strip()]
        found = [m for m in lines if m.get('type') != 'thread.started']
        text = app_turn(found)[0]
        if text is None:
            continue
        rejected = attempt.get('rejected')
        proposal = (attempt if rejected else read(record['answer'])).get('proposal_file')
        rows.append((text, rejected, proposal))
    return rows


def _recorded_calls(folder):
    state = read(Path(folder) / 'thread.json')
    return {call['name']: (state, call) for call in state['calls'] if call.get('status') == 'validated'}


class ReplayThread:
    """Stands in for aha3d.engine.decision.Thread: same directory layout and records, recorded answers."""

    def __init__(self, recorded, directory, *, model='replay', effort='high',
                 transport='app-server', **_):
        self.source = {name: call for name, (_, call) in _recorded_calls(recorded).items()}
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'thread.json'
        self.state = dict(model=model, effort=effort, thread=None, calls=[], created_at=now(), transport=transport,
                          replay_of=str(recorded))
        self.codex, self.disable, self.env, self.timeout, self.waits = 'codex', (), None, 3600, ()
        self.deadline_unix, self.answer_limits, self.budget, self.budget_stage = None, {}, None, 'appearance'
        self._save()

    thread_id = property(lambda self: None)

    def _save(self):
        write(self.path, self.state)

    def enable_local_tools(self, cwd, instructions, *, resend=None, call_work_dir=None):
        self.state.update(local_tools=True, tool_workdir=str(Path(cwd).resolve()), tool_instructions=instructions)
        if call_work_dir:
            self.state['call_work_dir'] = call_work_dir
        self._save()

    def usage(self):
        return {}

    def close(self):
        pass

    def ask(self, name, prompt, schema, *, images=(), validate=None, corrections=1, model=None, resync=False):
        from aha3d.engine.decision import NO_TOOLS
        record = next((c for c in self.state['calls'] if c['name'] == name), None)
        if record and record['status'] == 'validated':
            return read(record['answer'])
        source = self.source.get(name)
        if source is None:
            raise ReplayError('The recorded run has no validated decision %s: the replay diverged' % name)
        if self.state.get('local_tools'):
            prompt = prompt.replace(NO_TOOLS, '')
        images = [str(Path(p).resolve()) for p in images]
        call = self.directory / ('%02d_%s' % (len(self.state['calls']) + 1, name))
        call.mkdir(parents=True, exist_ok=False)
        if self.state.get('call_work_dir'):
            (call / self.state['call_work_dir']).mkdir(exist_ok=True)
        write(call / 'schema.json', schema)
        (call / 'prompt_01.md').write_text(prompt)
        record = dict(name=name, directory=str(call), status='running', started_at=now(), attempts=[],
                      images=[dict(path=p, file=file_record(p)) for p in images])
        self.state['calls'].append(record)
        self._save()
        value, rejections = None, []
        from aha3d.video_input.appearance_decisions import PROPOSAL_FILE, WORK
        for text, rejected, captured in raw_answers(source):
            attempt = {}
            record['attempts'].append(attempt)
            try:
                value = json.loads(text)
                if isinstance(value, dict) and value.get('proposal_path'):
                    draft = call / WORK / PROPOSAL_FILE
                    if captured:
                        draft.parent.mkdir(exist_ok=True)
                        shutil.copyfile(captured['path'], draft)
                        value['proposal_path'] = PROPOSAL_FILE
                    else:
                        # An attempt without a captured file cannot borrow another attempt's draft.
                        draft.unlink(missing_ok=True)
                if validate:
                    checked = validate(value)
                    value = value if checked is None else checked
            except (ValueError, TypeError, KeyError) as exc:
                rejections.append(dict(recorded=rejected, replayed=str(exc)[:2000]))
                attempt['rejected'] = str(exc)[:2000]
                value = None
                continue
            if not attempt:
                record['attempts'].pop()
            if rejected:
                rejections.append(dict(recorded=rejected, replayed=None))
            break
        if value is None:
            record.update(status='rejected', finished_at=now())
            self._save()
            raise ReplayError('Decision %s: the recorded answers no longer validate: %s' % (name, rejections[-1:]))
        write(call / 'answer.json', value)
        record.update(status='validated', answer=str(call / 'answer.json'), finished_at=now())
        self._save()
        return value


def _install(recorded_out):
    """Replay the fixed appearance controller’s recorded decisions."""
    from aha3d.video_input import fixed_appearance
    control = Path(recorded_out) / CONTROL
    fixed_appearance.CheckedThread = lambda directory, **kw: ReplayThread(
        control / 'decisions', directory, **kw)



def _normalizer(pairs):
    pairs = sorted(((str(a), str(b)) for a, b in pairs if a and b and str(a) != str(b)), key=lambda p: -len(p[0]))

    def normalize(value):
        if isinstance(value, str):
            for old, new in pairs:
                value = value.replace(old, new)
            return value
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        return value
    return normalize


def _strip_instructions(text, thread_state):
    instructions = thread_state.get('tool_instructions')
    if instructions and text.startswith(instructions + '\n'):
        return text[len(instructions) + 1:]
    return text


def _answer_view(value):
    """Compare proposal records independently of their run directories."""
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if k != 'proposal_path'}
        if isinstance(value.get('proposal_file'), dict):
            value['proposal_file'] = read(value['proposal_file']['path'])
    return value


def _answer_semantics(answer):
    if not isinstance(answer, dict):
        return answer
    answer = dict(answer)
    for field in ('proposal_json', 'review_json', 'choices_json'):
        if isinstance(answer.get(field), str) and answer[field]:
            try:
                answer[field] = json.loads(answer[field])
            except ValueError:
                pass
    return answer


_NUMBER = re.compile(r'-?\d+\.\d+(?:[eE]-?\d+)?|\d{7,}|(?<="size":)\s*\d+|(?<="size": )\d+')
_ID_INDEX = 'COMPLETE ID INDEX: '


def _loose(text):
    """TEXT with decimal numbers, large integers and file sizes masked and the ID index lists sorted (built from sets)."""
    lines = []
    for line in text.splitlines():
        if line.startswith(_ID_INDEX):
            try:
                index = json.loads(line[len(_ID_INDEX):])
                line = _ID_INDEX + json.dumps({k: sorted(v) if isinstance(v, list) else v for k, v in index.items()},
                                              sort_keys=True)
            except ValueError:
                pass
        lines.append(_NUMBER.sub('#', line))
    return '\n'.join(lines)


def _metric_gap(old, new):
    """Largest absolute difference between two equally shaped metric trees, or None when the shapes differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        if set(old) != set(new):
            return None
        gaps = [_metric_gap(old[k], new[k]) for k in old]
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return None
        gaps = [_metric_gap(a, b) for a, b in zip(old, new)]
    elif isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return abs(old - new)
    else:
        return 0.0 if old == new else None
    return None if None in gaps else max(gaps, default=0.0)


def _rejections(recorded, replayed):
    earlier = [a['rejected'] for a in recorded.get('attempts', []) if a.get('rejected')]
    later = [a['rejected'] for a in replayed.get('attempts', []) if a.get('rejected')]
    return [dict(recorded=earlier[i] if i < len(earlier) else None,
                 replayed=later[i] if i < len(later) else None)
            for i in range(max(len(earlier), len(later)))]


def _same_image(first, second):
    from PIL import Image, ImageChops
    try:
        with Image.open(first) as a, Image.open(second) as b:
            return a.size == b.size and ImageChops.difference(
                a.convert('RGBA'), b.convert('RGBA')).getbbox(alpha_only=False) is None
    except OSError:
        return False


def compare(recorded_out, new_out, recorded_root, new_root):
    recorded_out, new_out = Path(recorded_out).resolve(), Path(new_out).resolve()
    normalize = _normalizer([(recorded_out, new_out), (recorded_root, new_root)])
    recorded_calls = _recorded_calls(recorded_out / CONTROL / 'decisions')
    path = new_out / CONTROL / 'decisions/thread.json'
    calls = []
    replayed = read(path)['calls']
    same_decisions = [row['name'] for row in replayed] == list(recorded_calls)
    for record in replayed:
        if record['name'] not in recorded_calls:
            calls.append(dict(name=record['name'], equal=False, equivalent=False))
            continue
        recorded_state, recorded_record = recorded_calls[record['name']]
        source = Path(recorded_record['directory'])
        call = Path(record['directory'])
        recorded_prompt = normalize(_strip_instructions((source / 'prompt_01.md').read_text(), recorded_state))
        new_prompt = (call / 'prompt_01.md').read_text()
        recorded_images = [i['path'] for i in recorded_record['images']]
        new_images = [i['path'] for i in record.get('images', [])]
        differing_images = abs(len(recorded_images) - len(new_images)) + sum(
            not _same_image(a, b) for a, b in zip(recorded_images, new_images))
        answer_path = call / 'answer.json'
        new_answer = read(answer_path) if answer_path.exists() else None
        old_answer = normalize(_answer_view(read(source / 'answer.json')))
        new_answer = _answer_view(new_answer)
        rejections = _rejections(recorded_record, record)
        item = dict(name=record['name'], prompt=recorded_prompt == new_prompt,
                    prompt_loose=_loose(recorded_prompt) == _loose(new_prompt),
                    schema=read(source / 'schema.json') == read(call / 'schema.json'),
                    images=differing_images == 0, images_differing=differing_images,
                    images_count=len(recorded_images) == len(new_images),
                    answer=old_answer == new_answer,
                    answer_equivalent=_answer_semantics(old_answer) == _answer_semantics(new_answer),
                    rejections=rejections)
        same_rejections = all(normalize(r['recorded']) == r['replayed'] for r in rejections)
        item['equal'] = all(item[k] for k in ('prompt', 'schema', 'images', 'answer')) and same_rejections
        item['equivalent'] = all(item[k] for k in ('prompt_loose', 'schema', 'images_count', 'answer_equivalent')) and \
            same_rejections
        calls.append(item)
    old = read(recorded_out / 'appearance/closed_loop/appearance_result.json')
    new = read(new_out / 'appearance/closed_loop/appearance_result.json')
    final = {}
    for key in ('selected', 'stage_order', 'stage_winners', 'final_metrics'):
        row = dict(recorded=old.get(key), replayed=new.get(key), equal=normalize(old.get(key)) == new.get(key))
        if key == 'final_metrics':
            row['max_gap'] = _metric_gap(old.get(key), new.get(key))
            row['equivalent'] = row['max_gap'] is not None and row['max_gap'] <= METRIC_TOLERANCE
        else:
            row['equivalent'] = row['equal']
        final[key] = row
    report = dict(recorded=str(recorded_out), replayed=str(new_out), metric_tolerance=METRIC_TOLERANCE,
                  same_decisions=same_decisions, calls=calls, final=final,
                  equal=same_decisions and all(c['equal'] for c in calls) and all(v['equal'] for v in final.values()),
                  equivalent=same_decisions and bool(calls) and all(c['equivalent'] for c in calls) and
                  all(v['equivalent'] for v in final.values()))
    write(new_out / 'replay_report.json', report)
    return report


def _tracer(folder):
    """(start, stop): record the functions of FOLDER that run in this process, in every thread."""
    folder, used = str(folder), set()

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename.startswith(folder):
            code = frame.f_code
            used.add((code.co_filename, code.co_firstlineno, code.co_name))

    def start():
        threading.setprofile(profile)
        sys.setprofile(profile)

    def stop():
        sys.setprofile(None)
        threading.setprofile(None)
        return sorted([str(Path(f).relative_to(folder)), line, name] for f, line, name in used)
    return start, stop


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--recorded', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trace', action='store_true', help='record the functions this process runs')
    parser.add_argument('--report-only', action='store_true', help='only rebuild the report of an existing --out')
    args = parser.parse_args(argv)
    recorded = args.recorded.resolve()
    if not (recorded / 'appearance/closed_loop/appearance_result.json').is_file():
        parser.error('--recorded must be a finished appearance run (no appearance_result.json)')
    config = read(recorded / CONTROL / 'agent_config.json')
    if config.get('mode', 'full') != 'full':
        parser.error('Replay requires full appearance mode. Fast analytical runs have no agent decisions.')
    recorded_root = config.get('code_root')
    if args.report_only:
        new_root = read(args.out / CONTROL / 'agent_config.json').get('code_root')
        return _finish(compare(recorded, args.out, recorded_root, new_root))
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('--out must be new or empty')
    _install(recorded)
    from aha3d.video_input.fixed_pipeline import run
    start, stop = _tracer(ROOT / 'src')
    if args.trace:
        start()
    try:
        run(read(args.config), args.out, ROOT, stage='appearance')
    finally:
        if args.trace:
            write(args.out / 'replay_trace.json', stop())
    return _finish(compare(recorded, args.out, recorded_root, ROOT))


def _finish(report):
    print(json.dumps(dict(equal=report['equal'], equivalent=report['equivalent'],
                          calls=[(c['name'], c['equal'], c['equivalent']) for c in report['calls']],
                          final={k: [v['equal'], v['equivalent']] for k, v in report['final'].items()},
                          max_metric_gap=report['final']['final_metrics']['max_gap']), indent=1))
    return 0 if report['equivalent'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
