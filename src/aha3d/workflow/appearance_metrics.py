"""Bound source-photo crop feedback, independent of official full-image scoring."""
import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

from aha3d import owned_process
from aha3d.io import read, signature, write
from aha3d.runtime import gpu_lease_fds

POLICY = 'rgb_native_crop_no_mask'
INTEGRITY_ERRORS = ('Crop input changed', 'Crop raster mismatch')

def metrics_runtime(config):
    runtime = config.get('runtime', {})
    settings = dict(runtime.get('appearance_metrics') or {})
    settings.update(config.get('appearance_metrics') or {})
    if not settings.get('python'):
        settings['python'] = runtime['python']
    return settings


def cache_environment(runtime):
    """Explicit metric caches override inherited launcher cache aliases."""
    env = {k: str(runtime[k]) for k in ('HF_HOME', 'TORCH_HOME') if runtime.get(k)}
    hub = runtime.get('HF_HUB_CACHE')
    if not hub and runtime.get('HF_HOME'):
        hub = str(Path(runtime['HF_HOME']) / 'hub')
    if hub:
        # Transformers 4 and huggingface_hub read different aliases at import.
        env.update({k: str(hub) for k in
                    ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE')})
    return env

def image_binding(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), file=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                         inode=stat.st_ino, device=stat.st_dev))


class _PacketError(ValueError):
    """A validation failure specific to one crop packet."""


def validate_packet(packet):
    from PIL import Image
    if packet.get('preprocessing',{}).get('policy') != POLICY:
        raise _PacketError('Unsupported crop preprocessing')
    if packet['incumbent'] not in packet['candidates']:raise _PacketError('Missing current best')
    if set(packet.get('incumbents',{}).values())-set(packet['candidates']):raise _PacketError('Unknown per-root incumbent')
    size=None
    for binding in [packet['source'],*packet['candidates'].values()]:
        if image_binding(binding['path']) != binding: raise _PacketError('Crop input changed')
        with Image.open(binding['path']) as im:
            if size is None:size=im.size
            if im.size!=size:raise _PacketError('Crop raster mismatch')
    for root,box in packet['regions'].items():
        if box is None:continue
        if (len(box)!=4 or any(type(v)!=int for v in box) or not
                (0<=box[0]<box[2]<=size[0] and 0<=box[1]<box[3]<=size[1])):
            raise _PacketError('Invalid source-linked bounds: '+root)
    return size

def metric_deltas(value, incumbent):
    return {k:value[k]-incumbent[k] if value.get(k) is not None and incumbent.get(k) is not None else None
            for k in ('clip_cosine','lpips')}

def crop_regions(inventory,size):
    w,h=size;roots={}
    for name,obj in inventory['objects'].items():
        if obj.get('type') not in ('MESH','CURVE','SURFACE','FONT','META'):continue
        if obj.get('owning_roots') and not obj.get('root'):continue
        root=obj.get('root') or name;b=obj.get('projected_bounds')
        roots.setdefault(root,None)
        if not b:continue
        box=[max(0,int(b[0]*w)),max(0,int((1-b[3])*h)),min(w,int(b[2]*w)+1),min(h,int((1-b[1])*h)+1)]
        if box[2]<=box[0] or box[3]<=box[1]:continue
        old=roots[root];roots[root]=box if old is None else [min(old[0],box[0]),min(old[1],box[1]),max(old[2],box[2]),max(old[3],box[3])]
    return {'__full__':[0,0,w,h],**roots}

def candidate_score_cache(out, packet, binding, runtime):
    """Per-candidate rows of one view, keyed by everything they depend on: the source and candidate image
    paths and file metadata, the regions, the crop policy and the scorer. A candidate scored in an earlier comparison of the same
    view (the incumbent, or an option compared again) reuses its exact rows instead of being scored again."""
    from aha3d.appearance import scoring
    key=signature(dict(policy=POLICY,scorer=scoring.SCORER,runtime=runtime,source=packet['source'],
                       candidate=binding,regions=packet['regions']))
    return Path(out).parent.parent.parent/'by_candidate'/(key+'.json')

def region_score_cache(out, packet, binding, runtime):
    """Rows shared by all region selections for one source and candidate pair."""
    from aha3d.appearance import scoring
    key = signature(dict(policy=POLICY, scorer=scoring.SCORER, runtime=runtime,
                         source=packet['source'], candidate=binding))
    return Path(out).parent.parent.parent / 'by_candidate' / ('regions_' + key + '.json')


PREPARE_THREADS = 4


def _merge_region_scores(path, new_rows):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        # Distinct packets can finish in different scorer processes for the same image pair.
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached_rows = read(path) if path.exists() else {}
        rows = {**new_rows, **cached_rows}
        write(path, rows)
    return rows


def _source_clip_input(source, box):
    from aha3d.appearance import scoring
    with source.crop(box) as crop:
        return scoring.clip_image_input(crop)


def _candidate_inputs(source, candidate, box):
    from aha3d.appearance import scoring
    with candidate.crop(box) as crop:
        clip_input = scoring.clip_image_input(crop)
        if min(crop.size) < 32:
            return clip_input, None
        with source.crop(box) as source_crop:
            return clip_input, scoring.lpips_input(source_crop, crop)


def _score_candidate(source, path, missing, source_embeddings):
    from PIL import Image
    import torch
    from aha3d.appearance import scoring

    rows = {}
    batch_size = scoring.CLIP_BATCH_SIZE
    with Image.open(path) as opened, opened.convert('RGB') as candidate, ThreadPoolExecutor(PREPARE_THREADS) as pool:
        prepare = partial(_candidate_inputs, source, candidate)
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            clip_inputs, lpips_inputs = zip(*pool.map(prepare, (box for _, box in batch)))
            source_features = torch.stack([source_embeddings[tuple(box)] for _, box in batch])
            candidate_features = scoring.clip_encode_batch(clip_inputs)
            similarities = scoring.clip_cosine_batch(source_features, candidate_features)
            for (root, box), clip, lpips_input in zip(batch, similarities, lpips_inputs):
                small = lpips_input is None
                rows[root] = dict(available=True, clip_cosine=clip,
                    lpips=None if small else scoring.lpips_score(lpips_input), bounds=box,
                    lpips_unavailable_reason='Visible crop below LPIPS minimum 32 pixels' if small else None,
                    visible_region_policy='Projected rectangle includes occluders; no segmentation mask; inspect source/render')
    return rows


def evaluate_crop_packet(packet, out, runtime, *, load_models=None):
    """Evaluate one evidence packet, reusing scores and batching CLIP for the remaining regions."""
    from PIL import Image
    from aha3d.appearance import scoring

    if load_models is None:
        os.environ.update(cache_environment(runtime))
        load_models = scoring.load
    validate_packet(packet)
    identities=dict(policy=POLICY, scorer=scoring.SCORER)
    regions = packet['regions']
    region_keys = {root: json.dumps([root, box], separators=(',', ':')) for root, box in regions.items()}
    cache_paths, rows_by_cache, pending, source_boxes = {}, {}, {}, {}
    for identity, binding in packet['candidates'].items():
        cached = candidate_score_cache(out, packet, binding, runtime)
        cache_paths[identity] = cached
        if cached in rows_by_cache:
            continue
        if cached.exists():
            rows_by_cache[cached] = read(cached)['rows']
            continue
        region_path = region_score_cache(out, packet, binding, runtime)
        cached_regions = read(region_path) if region_path.exists() else {}
        values = rows_by_cache[cached] = {root: cached_regions.get(key) for root, key in region_keys.items()}
        missing, new_rows = [], {}
        for root, box in regions.items():
            if values[root] is not None:
                continue
            if box is None:
                new_rows[root] = dict(available=False, reason='No projected visible region',
                                      clip_cosine=None, lpips=None, bounds=None)
            else:
                missing.append((root, box))
                source_boxes[tuple(box)] = None
        pending[cached] = (binding, region_path, missing, new_rows)

    with ExitStack() as stack:
        if source_boxes:
            load_models()
            opened = stack.enter_context(Image.open(packet['source']['path']))
            source = stack.enter_context(opened.convert('RGB'))
            with ThreadPoolExecutor(PREPARE_THREADS) as pool:
                inputs = pool.map(partial(_source_clip_input, source), source_boxes)
                source_embeddings = dict(zip(source_boxes, scoring.clip_encode_batch(list(inputs))))
        for cached, (binding, region_path, missing, new_rows) in pending.items():
            if missing:
                new_rows.update(_score_candidate(source, binding['path'], missing, source_embeddings))
            values = rows_by_cache[cached]
            if new_rows:
                merged = _merge_region_scores(region_path, {region_keys[root]: row for root, row in new_rows.items()})
                values.update({root: merged[region_keys[root]] for root in new_rows})
            write(cached, dict(schema_version=1, source=packet['source'], candidate=binding, regions=regions, rows=values))

    rows = {identity: rows_by_cache[cached] for identity, cached in cache_paths.items()}
    incumbents = packet.get('incumbents', {})
    values = {}
    for identity, candidate_rows in rows.items():
        values[identity] = {}
        for root, row in candidate_rows.items():
            incumbent = rows[incumbents.get(root, packet['incumbent'])][root]
            values[identity][root] = dict(row, delta_vs_incumbent=metric_deltas(row, incumbent))
    result=dict(schema_version=1,packet=packet,packet_sha256=signature(packet),preprocessing=identities,
        values=values,directions={'clip_cosine':'higher better','lpips':'lower better'},
        status='Appearance feedback only; scores do not establish source fidelity')
    write(out,result);return result


def _skippable_packet_error(exc):
    # JSON decoding, model loading and scoring can also raise ValueError.
    return isinstance(exc, _PacketError) and str(exc) not in INTEGRITY_ERRORS


def _serve(protocol, skip_failed_packets):
    from aha3d.appearance import scoring

    pinned = None

    def evaluate(request):
        out = Path(request['out'])
        cached = out.exists()
        if not cached or pinned is not None:
            runtime = read(request['runtime'])
            environment = cache_environment(runtime)
            key = runtime | environment
            if pinned is not None and pinned != key:
                raise RuntimeError('Metrics worker scoring runtime changed')
        if cached:
            return dict(ok=True, cached=True)
        packet = read(request['packet'])

        def load_models():
            nonlocal pinned
            if pinned is None:
                os.environ.update(environment)
                scoring.load()
                pinned = key

        try:
            evaluate_crop_packet(packet, out, runtime, load_models=load_models)
        except ValueError as exc:
            if not skip_failed_packets or not _skippable_packet_error(exc):
                raise
            print('Metric packet %s failed: %s' % (request['packet'], exc), file=sys.stderr, flush=True)
            return dict(ok=False, fatal=False, skipped=True, error=str(exc))
        return dict(ok=True)

    for line in sys.stdin:
        request = None
        try:
            request = json.loads(line)
            response = evaluate(request)
        except Exception as exc:
            response = dict(ok=False, fatal=True, error=str(exc))
        if isinstance(request, dict) and 'id' in request:
            response['id'] = request['id']
        print(json.dumps(response), file=protocol, flush=True)
        if response.get('fatal'):
            return 1
    return 0


class MetricsWorker:
    """One synchronous scoring process for sequential packets under a GPU lease."""

    def __init__(self, python, log, *, cwd=None, env=None, skip_failed_packets=False):
        self.skip_failed_packets = skip_failed_packets
        self._fatal = False
        self._sequence = 0
        command = [python, '-m', 'aha3d.workflow.appearance_metrics', '--worker']
        if skip_failed_packets:
            command.append('--skip-failed-packets')
        command = owned_process.parent_bound_command(command, signal.SIGKILL)
        self.log = Path(log)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open('a') as stream:
            self.process = subprocess.Popen(command, cwd=cwd, env={**os.environ, **(env or {})},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stream,
                start_new_session=True, pass_fds=gpu_lease_fds())

    def _exchange(self, request, timeout, cancel):
        child = self.process
        if cancel is None:
            cancel = owned_process.cancel_event.get()
        deadline = time.monotonic() + owned_process.capped(timeout)
        data = memoryview((json.dumps(request) + '\n').encode())
        line = bytearray()
        # Readiness only promises some bytes. Bound partial writes and partial replies too.
        while not line.endswith(b'\n'):
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError('Metrics worker timed out')
            wait = min(remaining, .1) if cancel is not None else remaining
            if data:
                if select.select([], [child.stdin], [], wait)[1]:
                    sent = os.write(child.stdin.fileno(), data[:select.PIPE_BUF])
                    data = data[sent:]
            elif select.select([child.stdout], [], [], wait)[0]:
                chunk = os.read(child.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError('Metrics worker closed the protocol stream')
                line.extend(chunk)
        response = json.loads(line)
        if not isinstance(response, dict) or response.get('id') != request['id']:
            raise RuntimeError('Invalid metrics worker response ID')
        return response

    def evaluate(self, packet_path, runtime_path, out_path, *, timeout=3600, cancel=None):
        self._sequence += 1
        request = dict(id=self._sequence, packet=str(packet_path), runtime=str(runtime_path), out=str(out_path))
        try:
            response = self._exchange(request, timeout, cancel)
        except BaseException as exc:
            self.close(abort=True)
            if isinstance(exc, (OSError, ValueError)):
                raise RuntimeError(f'Metrics worker protocol error: {exc}') from exc
            raise
        match response:
            case {'ok': True}:
                return 'ok'
            case {'ok': False, 'fatal': False, 'skipped': True, 'error': str()} if self.skip_failed_packets:
                return 'skipped'
            case {'ok': False, 'fatal': True, 'error': str(error)}:
                self._fatal = True
                self.close()
                if error in INTEGRITY_ERRORS:
                    raise ValueError(error)
                raise RuntimeError(error)
            case _:
                self.close(abort=True)
                raise RuntimeError('Invalid metrics worker response')

    @owned_process.interruptible_signals(defer=True)
    def close(self, abort=False):
        child = self.process
        if child.stdout.closed:
            return
        try:
            with child.stdout, ExitStack() as cleanup:
                # Descendants can still hold the GPU lease after the leader exits.
                cleanup.callback(owned_process._stop, child, grace=1)
                child.stdin.close()
                if not abort:
                    code = child.wait(timeout=10)
                    if code != 0 and not self._fatal:
                        raise RuntimeError(f'Metrics worker exited with code {code}; see {self.log}')
        except subprocess.TimeoutExpired as exc:
            if not abort and not self._fatal:
                raise RuntimeError(f'Metrics worker timed out on shutdown; see {self.log}') from exc
        except OSError:
            if not abort and not self._fatal:
                raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(abort=exc_type is not None)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--jobs', type=Path)
    mode.add_argument('--worker', action='store_true')
    p.add_argument('--skip-failed-packets', action='store_true')
    p.add_argument('--packet');p.add_argument('--runtime');p.add_argument('--out')
    a=p.parse_args()
    if a.worker:
        # Reserve the original pipe for replies before importing any scorer code.
        with os.fdopen(os.dup(1), 'w', buffering=1) as protocol:
            os.dup2(2, 1)
            sys.stdout = sys.stderr
            sys.exit(_serve(protocol, a.skip_failed_packets))
    if a.jobs:
        for job in read(a.jobs):
            if Path(job['out']).exists():
                continue
            packet, runtime = read(job['packet']), read(job['runtime'])
            try:
                evaluate_crop_packet(packet, Path(job['out']), runtime)
            except ValueError as exc:
                if not a.skip_failed_packets or not _skippable_packet_error(exc):
                    raise
                print('Metric packet %s failed: %s' % (job['packet'], exc), flush=True)
    else:
        if not (a.packet and a.runtime and a.out):
            p.error('--packet, --runtime, and --out are required unless --jobs or --worker is set')
        evaluate_crop_packet(read(a.packet),Path(a.out),read(a.runtime))
