#!/usr/bin/env python3
"""Pack a validated roomkit_browser export into artifact-sized files.

    python tools/roomkit_browser/pack_artifact.py EXPORT_DIR OUT_DIR TITLE
The viewer bundle is inlined into index.html; scene data is split into gzip chunks stored as base64 text
(artifacts serve neither .gz nor application/gzip; each text file < 15 MB): data/scene.gz.b64.txt (everything
but meshes), data/meshes-N.gz.b64.txt (meshes in export order), data/albedo-N.jpg (colour atlases),
data/props-N.gz.b64.txt (swap-asset templates). Coordinates are rounded to 0.1 mm, normals to 1e-3 and UVs to
1e-6. The viewer code itself is unchanged: a small loader assembles window.ROOMKIT_SCENE first and wraps fetch
so any *.b64.txt URL returns its decoded gzip bytes (the tabletop module decompresses prop chunks itself).
"""
import base64
import gzip
import html
import json
import sys
import tempfile
from pathlib import Path

TOOL = Path(__file__).resolve().parent


def pack(src, out, title):
    data = out / 'data'
    data.mkdir()
    manifest = json.loads((src / 'demo-fast.html.json').read_text())
    scene_url, viewer_url = manifest['initial_files']
    scene = json.loads(gzip.decompress((src / scene_url).read_bytes()))
    scene['title'] = title
    DECIMALS = {'positions': 4, 'normals': 3, 'albedo_uv': 6, 'material_uv': 6, 'lightmap_uv': 6}
    LIMIT = 11 * 1024 * 1024  # gzip bytes; base64 adds a third
    report = {'source': src.name, 'files': {}}


    def rounded(mesh):
        for key, digits in DECIMALS.items():
            if isinstance(mesh.get(key), list):
                mesh[key] = [round(v, digits) for v in mesh[key]]
        return mesh


    def write_blob(name, blob):
        if len(blob) > LIMIT:
            raise SystemExit(f'{name} is {len(blob)} bytes after gzip; split further')
        text = base64.b64encode(blob)
        (data / name).write_bytes(text)
        report['files'][name] = {'gzip': len(blob), 'text': len(text)}
        return 'data/' + name


    def write_gz(name, value):
        raw = json.dumps(value, separators=(',', ':')).encode()
        return write_blob(name, gzip.compress(raw, 9, mtime=0))


    meshes = [rounded(m) for m in scene.pop('meshes')]
    chunks, current, size = [], [], 0
    for mesh in meshes:
        n = len(json.dumps(mesh, separators=(',', ':')))
        if current and size + n > 30 * 1024 * 1024:
            chunks.append(current); current, size = [], 0
        current.append(mesh); size += n
    chunks.append(current)
    scene['_mesh_chunks'] = [write_gz(f'meshes-{i}.gz.b64.txt', c) for i, c in enumerate(chunks)]
    report['meshes'] = len(meshes)
    for i, atlas in enumerate(scene.get('albedo_atlases') or []):
        name = f'albedo-{i}.jpg'
        (data / name).write_bytes(base64.b64decode(atlas.pop('base64')))
        atlas['url'] = 'data/' + name
        report['files'][name] = {'bytes': (data / name).stat().st_size}
    for i, template in enumerate((scene.get('tabletop') or {}).get('templates', [])):
        if template.get('meshes_url'):
            meshes = json.loads(gzip.decompress((src / template['meshes_url']).read_bytes()))
            template['meshes_url'] = write_gz(f'props-{i}.gz.b64.txt', [rounded(m) for m in meshes])
        elif template.get('meshes'):
            template['meshes'] = [rounded(m) for m in template['meshes']]
    for i, actor in enumerate((scene.get('animation') or {}).get('actors', [])):
        for j, segment in enumerate(actor['segments']):
            segment['url'] = write_blob(f'actor-{i}-{j}.gz.b64.txt', (src / segment['url']).read_bytes())
    write_gz('scene.gz.b64.txt', scene)

    viewer = (src / viewer_url).read_text()
    loader = ("(async()=>{try{"
              "const status=document.getElementById('hint');if(status)status.textContent='Loading scene…';"
              "const unpack=s=>Uint8Array.fromBase64?Uint8Array.fromBase64(s):Uint8Array.from(atob(s),c=>c.charCodeAt(0));"
              "const plainFetch=window.fetch.bind(window);"
              "window.fetch=async(u,...o)=>{const r=await plainFetch(u,...o);if(!r.ok||!String(u).endsWith('.b64.txt'))return r;"
              "return new Response(unpack((await r.text()).trim()),{status:200});};"
              "const gz=async u=>{const r=await fetch(u);if(!r.ok)throw Error('Download failed: '+u+' ('+r.status+')');"
              "return JSON.parse(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).text());};"
              "const scene=await gz('data/scene.gz.b64.txt');"
              "scene.meshes=(await Promise.all(scene._mesh_chunks.map(gz))).flat();delete scene._mesh_chunks;"
              "await Promise.all((scene.albedo_atlases||[]).map(async a=>{const r=await fetch(a.url);if(!r.ok)throw Error('Download failed: '+a.url);"
              "const b=await r.blob();a.base64=await new Promise((ok,no)=>{const f=new FileReader();f.onload=()=>ok(String(f.result).split(',')[1]);"
              "f.onerror=no;f.readAsDataURL(b);});delete a.url;}));"
              "window.ROOMKIT_SCENE=scene;\n" + viewer.replace('</script', '<\\/script') +
              "\n}catch(e){document.getElementById('error').textContent='Scene loading failed: '+e.message;console.error(e);}})();")
    page = (TOOL / 'template.html').read_text()
    assert page.count('/*SCENE_DATA*/') == 1 and page.count('/*VIEWER_CODE*/') == 1
    page = page.replace('/*SCENE_DATA*/', '').replace('/*VIEWER_CODE*/', loader)
    # The artifact skeleton supplies doctype, html/head/body, charset and viewport.
    for tag in ('<!doctype html>', '<html lang="en">', '<head>', '</head>', '<body>', '</body>', '</html>',
                '<meta charset="utf-8">', '<meta name="viewport" content="width=device-width,initial-scale=1">'):
        page = page.replace(tag, '')
    # The artifact viewer grants no download permission, so file-export buttons would do nothing.
    page = page.replace('</style>', '#download-layout,#material-download{display:none!important}</style>', 1)
    start, end = page.index('<title>'), page.index('</title>')
    page = page[:start] + '<title>' + html.escape(title) + page[end:]
    (out / 'index.html').write_text(page.lstrip())
    report['files']['index.html'] = {'bytes': (out / 'index.html').stat().st_size}
    (out / 'pack.json').write_text(json.dumps(report, indent=1))
    return {k: v.get('text', v.get('bytes')) for k, v in report['files'].items()}


if __name__ == '__main__':
    src, target, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.artifact-') as staging:
        out = Path(staging) / 'site'
        out.mkdir()
        summary = pack(src, out, title)
        out.rename(target)
    print(json.dumps(summary))
