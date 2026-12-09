"""Bound source-photo crop feedback, independent of official full-image scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from aha3d.appearance import scoring
from aha3d.io import read, signature, write

POLICY = 'rgb_native_crop_no_mask'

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


def validate_packet(packet):
    from PIL import Image
    if packet.get('preprocessing',{}).get('policy') != POLICY:
        raise ValueError('Unsupported crop preprocessing')
    if packet['incumbent'] not in packet['candidates']:raise ValueError('Missing current best')
    if set(packet.get('incumbents',{}).values())-set(packet['candidates']):raise ValueError('Unknown per-root incumbent')
    size=None
    for binding in [packet['source'],*packet['candidates'].values()]:
        if image_binding(binding['path']) != binding: raise ValueError('Crop input changed')
        with Image.open(binding['path']) as im:
            if size is None:size=im.size
            if im.size!=size:raise ValueError('Crop raster mismatch')
    for root,box in packet['regions'].items():
        if box is None:continue
        if (len(box)!=4 or any(type(v)!=int for v in box) or not
                (0<=box[0]<box[2]<=size[0] and 0<=box[1]<box[3]<=size[1])):
            raise ValueError('Invalid source-linked bounds: '+root)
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
    key=signature(dict(policy=POLICY,scorer=scoring.SCORER,runtime=runtime,source=packet['source'],
                       candidate=binding,regions=packet['regions']))
    return Path(out).parent.parent.parent/'by_candidate'/(key+'.json')

def region_score_cache(out, packet, binding, runtime):
    """Rows shared by all region selections for one source and candidate pair."""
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
    with source.crop(box) as crop:
        return scoring.clip_image_input(crop)


def _candidate_inputs(source, candidate, box):
    with candidate.crop(box) as crop:
        clip_input = scoring.clip_image_input(crop)
        if min(crop.size) < 32:
            return clip_input, None
        with source.crop(box) as source_crop:
            return clip_input, scoring.lpips_input(source_crop, crop)


def _score_candidate(source, path, missing, source_embeddings):
    from PIL import Image
    import torch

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


def evaluate_crop_packet(packet, out, runtime):
    """Evaluate one evidence packet, reusing scores and batching CLIP for the remaining regions."""
    import os
    from PIL import Image

    os.environ.update(cache_environment(runtime))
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
            scoring.load()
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

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=Path)
    p.add_argument('--skip-failed-packets', action='store_true')
    p.add_argument('--packet');p.add_argument('--runtime');p.add_argument('--out')
    a=p.parse_args()
    if a.jobs:
        for job in read(a.jobs):
            if Path(job['out']).exists():
                continue
            packet, runtime = read(job['packet']), read(job['runtime'])
            try:
                evaluate_crop_packet(packet, Path(job['out']), runtime)
            except (ValueError, RuntimeError) as exc:
                if not a.skip_failed_packets or str(exc) in ('Crop input changed', 'Crop raster mismatch'):
                    raise
                print('Metric packet %s failed: %s' % (job['packet'], exc), flush=True)
    else:
        if not (a.packet and a.runtime and a.out):
            p.error('--packet, --runtime, and --out are required unless --jobs is set')
        evaluate_crop_packet(read(a.packet),Path(a.out),read(a.runtime))
