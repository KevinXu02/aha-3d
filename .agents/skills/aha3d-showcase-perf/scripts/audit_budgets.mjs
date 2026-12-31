// node --experimental-vm-modules audit_budgets.mjs MANIFEST [--site SITE] [--strict-budgets] [PATH ...]
import assert from 'node:assert/strict'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { basename, dirname, extname, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import vm from 'node:vm'
import { contains } from '../../aha3d-showcase-interaction/scripts/runtime/polygons.js'

const { values: { site, 'strict-budgets': strictBudgets }, positionals: [manifest, ...paths] } = parseArgs({
  options: { site: { type: 'string' }, 'strict-budgets': { type: 'boolean' } }, allowPositionals: true,
})
assert(manifest && vm.SourceTextModule, 'Use node --experimental-vm-modules audit_budgets.mjs MANIFEST [--site SITE] [--strict-budgets] [PATH ...]')
const limits = { textureSide: 8192, propDraws: 15 }
const report = { modules: 0, html: 0, css: 0, sourceBytes: 0, textures: 0, maxSide: 0, glbs: [] }
const errors = [], warnings = []
const packs = new Set()

function asset(url) {
  assert(typeof url === 'string' && url.length, 'Missing asset URL')
  if (site && !statSync(resolve(site, url), { throwIfNoEntry: false })?.isFile())
    errors.push('Missing asset ' + url)
}

function index(rows, label) {
  assert(Array.isArray(rows), 'Expected array ' + label)
  const result = new Map()
  for (const row of rows) {
    assert(typeof row.id === 'string' && /^[\w-]+$/.test(row.id), 'Invalid ' + label + ' ID')
    assert(!result.has(row.id), 'Duplicate ' + label + ' ID ' + row.id)
    result.set(row.id, row)
  }
  return result
}

function vector(v, n, label) {
  assert(Array.isArray(v) && v.length === n && v.every(Number.isFinite), 'Invalid ' + label)
}
function polygon(points, label) {
  assert(Array.isArray(points) && points.length >= 3, 'Invalid polygon ' + label)
  for (const point of points) vector(point, 2, label)
}

function checkManifest(cfg) {
  const rooms = index(cfg.rooms, 'room')
  const props = index(cfg.props, 'prop')
  const fixtures = index(cfg.fixtures, 'fixture')
  index([...cfg.seats, ...cfg.props], 'interaction')
  const audio = cfg.audio
  const playlists = index(audio.playlists ?? [], 'playlist')
  index(cfg.rooms.flatMap(r => [r, ...(r.propPacks ?? [])]), 'atlas')
  assert(rooms.size, 'No rooms')
  vector(cfg.start, 3, 'start')
  assert(cfg.time >= 0 && cfg.time <= 1 && cfg.eye > 0, 'Invalid time or eye height')
  assert(['Auto', 'Low', 'Medium', 'High', 'Ultra'].includes(cfg.quality ?? 'Auto'), 'Unknown quality')
  if (cfg.pixelBudget != null) assert(Number.isFinite(cfg.pixelBudget) && cfg.pixelBudget > 0, 'Invalid pixel budget')
  if (cfg.exterior) asset(cfg.exterior)
  for (const scene of cfg.scenes ?? []) {
    assert(scene.title && scene.path, 'Missing scene title or path')
    asset(scene.preview)
  }
  for (const f of fixtures.values()) {
    assert(!['base', 'day', 'ao', 'normal'].includes(f.id), 'Reserved pass ' + f.id)
    vector(f.position, 3, f.id)
  }
  for (const item of [...cfg.fixtures, ...cfg.seats, ...cfg.props, ...(audio.hums ?? [])])
    assert(rooms.has(item.room), 'Unknown room ' + item.room)
  for (const p of props.values()) {
    vector(p.pivot, 3, p.id)
    if (p.displacement) vector(p.displacement, 3, p.id)
    if (p.rooms) {
      assert(Number.isFinite(p.angle) && p.angle !== 0, 'Missing door angle ' + p.id)
      assert(p.rooms.length === 2 && p.rooms.includes(p.room) && p.rooms.every(id => rooms.has(id)) &&
        p.rooms[0] !== p.rooms[1], 'Invalid door connection ' + p.id)
      vector(p.leaf, 2, p.id)
      polygon(p.corridor, p.id)
    }
    if (p.kind === 'switch') assert(fixtures.has(p.fixture), 'Unknown fixture on ' + p.id)
    if (p.kind === 'key') assert(audio.instruments?.[p.instrument]?.some(
      sample => Number.isInteger(p.midi) && Math.abs(sample.midi - p.midi) <= 1), 'Missing sample for ' + p.id)
    if (p.aoMap) asset(p.aoMap)
    if (p.kind === 'tape' || p.playlist)
      assert(playlists.has(p.playlist) || (!site && cfg.sceneId && p.playlist === 'classical'), 'Unknown playlist on ' + p.id)
  }
  for (const seat of cfg.seats) {
    vector(seat.eye, 3, seat.id)
    vector(seat.exitPos, 3, seat.id)
  }
  for (const room of rooms.values()) {
    const packByObject = new Map((room.propPacks ?? []).flatMap(pack => pack.objects.map(name => [name, pack.id])))
    const posed = new Set()
    for (const p of props.values()) {
      if (p.room === room.id && (p.angle != null || p.displacement) &&
          !p.fixture && !['motor', 'player'].includes(p.kind)) {
        for (const name of p.objects) posed.add(packByObject.get(name) ?? room.id)
      }
    }
    for (const e of room.enclosures ?? []) {
      const leaves = Object.entries(e.open)
      assert(e.interior.length && leaves.length, 'Empty enclosure in ' + room.id)
      for (const name of e.interior) posed.add(packByObject.get(name) ?? room.id)
      for (const [id, amount] of leaves) {
        const leaf = props.get(id)
        assert(leaf?.room === room.id && amount > 0 && amount <= 1 &&
          (leaf.displacement || Number.isFinite(leaf.angle)), 'Invalid enclosure leaf ' + id)
      }
    }
    assert(room.walk.length, 'Missing walk surface ' + room.id)
    vector(room.irSends, 2, room.id + ' irSends')
    for (const zone of [room, ...(room.zones ?? [])]) {
      if (zone.surface) assert(Object.hasOwn(audio.clips, zone.surface), 'Unknown surface ' + zone.surface)
      if (zone !== room) polygon(zone.polygon, room.id)
    }
    for (const poly of room.walk) polygon(poly, room.id)
    for (const win of room.windows) {
      vector(win.center, 3, room.id)
      vector(win.normal, 3, room.id)
      vector(win.size, 2, room.id)
    }
    const passes = ['day', ...cfg.fixtures.filter(f => f.room === room.id).map(f => f.id)]
    for (const [fixture, door] of Object.entries(room.spill ?? {})) {
      const owner = fixtures.get(fixture)?.room
      const pair = props.get(door)?.rooms
      assert(owner !== room.id && pair?.includes(owner) && pair.includes(room.id), 'Invalid spill ' + fixture)
      passes.push(fixture)
    }
    for (const ext of ['json', 'hdr']) asset('assets/' + room.id + '.' + ext)
    if (room.probeFixture) asset('assets/' + room.id + '-fixture.hdr')
    for (const { id } of [room, ...(room.propPacks ?? [])]) {
      if (id !== room.id) packs.add(id)
      if (room.lod) {
        if (id !== room.id) packs.add(id + '-lod1')
        asset('assets/' + id + '-lod1.glb')
      }
      asset('assets/' + id + '.glb')
      asset('assets/' + id + '-base.webp')
      for (const pass of passes) {
        asset('assets/' + id + '-' + pass + '.webp')
        if (posed.has(id)) asset('assets/' + id + '-open.' + pass + '.webp')
      }
    }
  }
  assert(cfg.rooms[0].walk.some(poly => contains(cfg.start[0], cfg.start[2], poly)),
    'Start must lie in the first room walk area')
  if (playlists.size) assert(audio.player, 'Playlists need an audio player')
  if (audio.player) {
    assert(rooms.has(audio.player.room), 'Unknown player room')
    vector(audio.player.position, 3, 'player')
  }
  for (const h of audio.hums ?? []) vector(h.position, 3, h.room + ' hum')
  for (const list of playlists.values()) {
    assert(Array.isArray(list.tracks) && list.tracks.length, 'Empty playlist ' + list.id)
    for (const track of list.tracks) asset(track.url)
  }
  for (const bank of Object.values(audio.instruments ?? [])) for (const sample of bank) asset(sample.url)
  for (const urls of Object.values(audio.clips)) {
    assert(Array.isArray(urls) && urls.length, 'Expected a non-empty clip array')
    urls.forEach(asset)
  }
  for (const url of [audio.ir, audio.musicIr]) if (url) asset(url)
  for (const item of [...cfg.props, ...cfg.seats, ...(audio.hums ?? []), audio.ambience?.accents, audio.player])
    for (const key of ['clip', 'loop', 'closeClip', 'stopClip', 'standClip', 'motor'])
      if (item?.[key]) assert(Object.hasOwn(audio.clips, item[key]), 'Unknown clip ' + item[key])
}

// Read headers only. Embedded glTF images use the same limits as loose files.
function dimensions(b) {
  if (b.toString('ascii', 1, 4) === 'PNG') return [b.readUInt32BE(16), b.readUInt32BE(20)]
  if (b.toString('ascii', 1, 6) === 'KTX 2') return [b.readUInt32LE(20), b.readUInt32LE(24)]
  if (b.toString('ascii', 8, 12) === 'WEBP') {
    switch (b.toString('ascii', 12, 16)) {
      case 'VP8X': return [1 + b.readUIntLE(24, 3), 1 + b.readUIntLE(27, 3)]
      case 'VP8L': return [1 + (b.readUInt32LE(21) & 16383), 1 + ((b.readUInt32LE(21) >>> 14) & 16383)]
      case 'VP8 ': return [b.readUInt16LE(26) & 16383, b.readUInt16LE(28) & 16383]
    }
  }
  if (b.toString('ascii', 0, 2) === '#?') {
    const match = b.toString('ascii', 0, 4096).match(/-Y (\d+) \+X (\d+)/)
    if (match) return [+match[2], +match[1]]
  }
  if (b.readUInt16BE() === 0xffd8) {
    for (let i = 2; i + 9 <= b.length && b[i] === 0xff; i += 2 + b.readUInt16BE(i + 2)) {
      if ([0xc0, 0xc1, 0xc2].includes(b[i + 1])) return [b.readUInt16BE(i + 7), b.readUInt16BE(i + 5)]
    }
  }
  throw Error('Unknown image header')
}

function texture(name, b) {
  const [w, h] = dimensions(b)
  assert(w && h, 'Invalid texture dimensions')
  report.textures++
  report.maxSide = Math.max(report.maxSide, w, h)
  if (Math.max(w, h) > limits.textureSide) warnings.push(name + ' texture ' + w + 'x' + h)
}

function glb(file, b) {
  assert(b.length >= 20 && b.toString('ascii', 0, 4) === 'glTF' && b.readUInt32LE(4) === 2 &&
    b.readUInt32LE(8) === b.length && b.toString('ascii', 16, 20) === 'JSON', 'Invalid GLB 2 header')
  const jsonLen = b.readUInt32LE(12)
  const end = 20 + jsonLen
  assert(end <= b.length, 'GLB JSON chunk exceeds file size')
  const g = JSON.parse(b.toString('utf8', 20, end))
  let binLen = 0
  if (end < b.length) {
    assert(end + 8 <= b.length && b.toString('ascii', end + 4, end + 8) === 'BIN\0', 'Invalid GLB BIN chunk header')
    binLen = b.readUInt32LE(end)
    assert(end + 8 + binLen <= b.length, 'GLB BIN chunk exceeds file size')
  }
  const bufferLengths = (g.buffers ?? []).map((buf) => {
    const need = buf.byteLength ?? 0
    if (buf.uri?.startsWith('data:')) {
      const len = Buffer.from(buf.uri.split(',')[1] ?? '', 'base64').length
      assert(len >= need, 'GLB data URI buffer truncated')
      return len
    }
    if (buf.uri) {
      const len = statSync(resolve(dirname(file), decodeURIComponent(buf.uri))).size
      assert(len >= need, 'External GLB buffer truncated: ' + buf.uri)
      return len
    }
    assert(binLen > 0 && binLen >= need, 'GLB BIN chunk missing or truncated')
    return binLen
  })
  for (const view of g.bufferViews ?? []) {
    const blen = bufferLengths[view.buffer]
    assert(blen != null && (view.byteOffset ?? 0) + (view.byteLength ?? 0) <= blen, 'GLB bufferView out of range')
  }
  for (const [i, image] of (g.images ?? []).entries()) {
    const name = file + '#image' + i
    if (image.uri?.startsWith('data:')) texture(name, Buffer.from(image.uri.split(',')[1], 'base64'))
    else if (image.uri) texture(name, readFileSync(resolve(dirname(file), decodeURIComponent(image.uri))))
    else {
      const view = g.bufferViews[image.bufferView]
      const offset = end + 8 + (view.byteOffset ?? 0)
      texture(name, b.subarray(offset, offset + view.byteLength))
    }
  }
  // Estimate a single colour pass in the default scene, including shared meshes and GPU instances.
  let draws = 0, triangles = 0
  function visit(i) {
    const node = g.nodes[i]
    if (node.mesh != null) {
      const attrs = node.extensions?.EXT_mesh_gpu_instancing?.attributes
      const copies = attrs ? g.accessors[Object.values(attrs)[0]].count : 1
      for (const p of g.meshes[node.mesh].primitives) {
        const count = g.accessors[p.indices ?? p.attributes.POSITION].count
        const mode = p.mode ?? 4
        draws++
        triangles += copies * (mode === 4 ? Math.floor(count / 3) : mode === 5 || mode === 6 ? Math.max(0, count - 2) : 0)
      }
    }
    node.children?.forEach(visit)
  }
  g.scenes[g.scene ?? 0].nodes.forEach(visit)
  const id = basename(file, extname(file))
  report.glbs.push({ file, bytes: b.length, draws, triangles, materials: g.materials?.length ?? 0 })
  if (draws > limits.draws || (packs.has(id) && draws > limits.propDraws)) warnings.push(file + ' draws ' + draws)
  if (triangles > limits.triangles) warnings.push(file + ' triangles ' + triangles)
}

const seen = new Set()
function scan(file) {
  if (seen.has(file)) return
  seen.add(file)
  const stat = statSync(file)
  if (stat.isDirectory()) {
    for (const name of readdirSync(file)) if (name !== 'node_modules' && name !== '.git') scan(resolve(file, name))
    return
  }
  if (stat.size >= 45_000_000) warnings.push(file + ' is ' + stat.size + ' bytes (target <45 MB)')
  const ext = extname(file).toLowerCase()
  try {
    if (['.js', '.mjs', '.css', '.html'].includes(ext)) {
      const code = readFileSync(file, 'utf8')
      report.sourceBytes += stat.size
      if (ext === '.js' || ext === '.mjs') {
        new vm.SourceTextModule(code, { identifier: file })
        report.modules++
      } else {
        assert(code.trim(), 'Empty file')
        report[ext.slice(1)]++
        if (site && file === resolve(site, 'index.html')) {
          for (const [, url] of code.matchAll(/<(?:script|link)\b[^>]*?\b(?:src|href)=["']([^"']+)["']/gi))
            if (!url.startsWith('data:')) asset(url)
        }
      }
    } else if (ext === '.json' && file !== resolve(manifest)) JSON.parse(readFileSync(file, 'utf8'))
    else if (ext === '.glb') glb(file, readFileSync(file))
    else if (/^\.(png|jpe?g|webp|ktx2|hdr)$/.test(ext)) texture(file, readFileSync(file))
  } catch (error) {
    errors.push(file + ' ' + error.message)
  }
}

try {
  const cfg = JSON.parse(readFileSync(manifest, 'utf8'))
  Object.assign(limits, cfg.budgets)
  if (site && cfg.sceneId && cfg.audio.player) {
    const { prepareAudio } = await import('../../aha3d-showcase-sound/scripts/runtime/audio.js')
    await prepareAudio(cfg, url => JSON.parse(readFileSync(resolve(site, url), 'utf8')))
  }
  checkManifest(cfg)
} catch (error) {
  errors.push(manifest + ' ' + error.message)
}
if (!site && !paths.length) {
  const skills = resolve(import.meta.dirname, '../..')
  for (const name of readdirSync(skills))
    if (/^aha3d-(realtime-showcase|showcase-(interaction|visual|sound|perf))$/.test(name))
      paths.push(resolve(skills, name, 'scripts'))
}
if (site) paths.push(site)
for (const path of paths) scan(resolve(path))
console.log(JSON.stringify({ ...report, errors, warnings }, null, 2))
if (errors.length || (strictBudgets && warnings.length)) process.exitCode = 1
