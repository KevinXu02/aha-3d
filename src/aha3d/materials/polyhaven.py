"""Poly Haven metadata, flat color previews and immutable PBR bundles.

Network access happens only on explicit search/index/fetch calls. No API key.
"""
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

API = 'https://api.polyhaven.com/'
CREDIT = 'Powered by Poly Haven — https://polyhaven.com'


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.part-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save(path, value):
    atomic(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def read(path):
    return json.loads(Path(path).read_text())


@contextlib.contextmanager
def lock(path):
    """Atomic directory lock works on shared/NFS storage; stale locks fail visibly."""
    import socket
    path = Path(str(path) + 'dir')
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 10
    while True:
        try:
            path.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError('Material cache busy; retry after writer finishes. Inspect abandoned lock owner: ' + str(path))
            time.sleep(.2)
    try:
        save(path / 'owner.json', dict(pid=os.getpid(), host=socket.gethostname()))
        yield
    finally:
        (path / 'owner.json').unlink(missing_ok=True)
        path.rmdir()


def asset_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,127}', value):
        raise ValueError('Invalid Poly Haven asset ID')
    return value


def remote(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != 'https' or parsed.username or parsed.password or parsed.port not in (None, 443) or not (
        parsed.hostname in ('polyhaven.com', 'dl.polyhaven.org') or (parsed.hostname or '').endswith('.polyhaven.com')
    ):
        raise ValueError('Expected an HTTPS Poly Haven URL')
    return url


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, remote(newurl))


def download(url, max_bytes=128 * 1024 * 1024):
    request = urllib.request.Request(remote(url), headers={'User-Agent': 'Aha3D/1.0 (material retrieval)'})
    for attempt in range(3):
        try:
            with urllib.request.build_opener(SafeRedirect).open(request, timeout=45) as response:
                data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError('Material response exceeds download budget')
            return data
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            delay = exc.headers.get('Retry-After', str(2 ** attempt))
            try:
                delay = float(delay)
            except ValueError:
                delay = 2 ** attempt
            if delay > 60:
                raise RuntimeError('API asks for a later retry: %s seconds' % delay) from exc
            time.sleep(max(0, delay))
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def checked_download(spec):
    data = download(spec['url'])
    if len(data) != spec['size']:
        raise ValueError('Download size mismatch: ' + spec['url'])
    if spec.get('md5') and hashlib.md5(data, usedforsecurity=False).hexdigest() != spec['md5'].lower():
        raise ValueError('Download checksum mismatch: ' + spec['url'])
    return data


def cached_file(path, spec):
    path = Path(path)
    if path.is_file() and path.stat().st_size == spec['size']:
        if not spec.get('md5'):
            return
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).hexdigest() == spec['md5'].lower():
                return
    atomic(path, checked_download(spec))


def choose_file(files, channel, resolution):
    formats = files.get(channel, {}).get(resolution, {})
    for extension in ('png', 'jpg', 'jpeg'):
        if extension in formats:
            return extension, formats[extension]
    raise ValueError('Missing %s/%s PNG or JPEG' % (channel, resolution))


class Library:
    def __init__(self, cache):
        self.cache = Path(cache).resolve()

    def api(self, endpoint, refresh=False):
        path = self.cache / 'metadata' / (identity(endpoint) + '.json')
        with lock(path.with_suffix('.lock')):
            if path.exists() and not refresh:
                return read(path)
            value = json.loads(download(API + endpoint, max_bytes=32 * 1024 * 1024))
            save(path, value)
            return value

    def search(self, query, limit=12, refresh=False):
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 100 or not 1 <= limit <= 100:
            raise ValueError('Search needs 1–100 characters and limit 1–100')
        endpoint = 'search?' + urllib.parse.urlencode(dict(q=query.strip().lower(), t='textures', limit=limit))
        result = self.api(endpoint, refresh)
        return [dict(id=asset_id(row['slug']), api_score=row['score'], api_rank=i + 1)
                for i, row in enumerate(result['results'])]

    def catalog(self, category=None, refresh=False):
        query = dict(type='textures')
        if category:
            query['category'] = category
        return self.api('assets?' + urllib.parse.urlencode(query), refresh)

    def metadata(self, slug, refresh=False):
        return self.api('info/' + asset_id(slug), refresh)

    def files(self, slug, refresh=False):
        return self.api('files/' + asset_id(slug), refresh)

    def preview(self, slug, refresh=False):
        """Cache a 256px flat Diffuse tile, not a shaded sphere thumbnail."""
        from PIL import Image
        info, files = self.metadata(slug, refresh), self.files(slug, refresh)
        resolutions = files.get('Diffuse', {})
        if not resolutions:
            raise ValueError('Asset has no Diffuse map: ' + slug)
        resolution = min(resolutions, key=lambda r: int(r.rstrip('k')) * (1000 if r.endswith('k') else 1))
        _, spec = choose_file(files, 'Diffuse', resolution)
        key = identity(dict(file=spec, resize='contain-256-v1'))
        path = self.cache / 'previews' / slug / (key + '.png')
        with lock(path.with_suffix('.lock')):
            if not path.exists():
                data = checked_download(spec)
                with Image.open(io.BytesIO(data)) as source:
                    image = source.convert('RGB')
                image.thumbnail((256, 256), Image.Resampling.LANCZOS)
                buffer = io.BytesIO(); image.save(buffer, format='PNG')
                atomic(path, buffer.getvalue())
            row = dict(id=slug, name=info['name'], category=info.get('category'),
                       categories=info.get('categories', []), dimensions_mm=info.get('dimensions'),
                       preview=str(path),
                       source='https://polyhaven.com/a/' + slug, source_file=spec)
            save(self.cache / 'previews' / slug / 'entry.json', row)
        return row

    def fetch(self, slug, resolution='1k', tile_m=None, rotation=0., refresh=False):
        asset_id(slug)
        if resolution not in ('1k', '2k', '4k'):
            raise ValueError('Resolution must be 1k, 2k or 4k')
        info, files = self.metadata(slug, refresh), self.files(slug, refresh)
        if info.get('type') != 1:
            raise ValueError('Expected a texture asset')
        dimensions = info.get('dimensions', [])
        if tile_m is None:
            if len(dimensions) < 2:
                raise ValueError('Asset has no physical dimensions; provide tile_m explicitly')
            tile_m = [dimensions[0] / 1000, dimensions[1] / 1000]
        if isinstance(tile_m, (float, int)):
            tile_m = [tile_m, tile_m]
        if len(tile_m) != 2 or any(not math.isfinite(v) or v <= 0 for v in tile_m):
            raise ValueError('tile_m must contain two positive metre values')
        if not math.isfinite(rotation) or not -180 <= rotation <= 180:
            raise ValueError('Invalid rotation')
        channels = dict(baseColor='Diffuse', roughness='Rough', normal='nor_gl')
        if 'Metal' in files:
            channels['metallic'] = 'Metal'
        selected = {key: choose_file(files, channel, resolution) for key, channel in channels.items()}
        version = identity(dict(files=selected, tile_m=tile_m, rotation=rotation))
        directory = self.cache / 'bundles' / slug / resolution / version
        with lock(directory.parent / (version + '.lock')):
            maps = {}
            for key, (extension, spec) in selected.items():
                maps[key] = key + '.' + extension
                cached_file(directory / maps[key], spec)
            bundle = dict(schema_version=1, generator='scanned-pbr-v1', maps=maps,
                          mapping=dict(tile_m=tile_m, rotation=rotation),
                          provenance=dict(provider='Poly Haven', id=slug, name=info['name'],
                                          source='https://polyhaven.com/a/' + slug, authors=info.get('authors'),
                                          license='CC0-1.0', files={k: v[1] for k, v in selected.items()}))
            save(directory / 'material.json', bundle)
        return str(directory / 'material.json')
