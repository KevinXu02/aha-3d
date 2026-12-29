import { execFileSync } from 'node:child_process'
import { copyFileSync, cpSync, mkdirSync, writeFileSync, existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { createRequire } from 'node:module'

const [stage, ...args] = process.argv.slice(2)
if (!((stage === 'bake' && args.length === 2) || (stage === 'assemble' && args.length === 1)))
  throw Error('Expected bake source.blend run | assemble run')
const out = resolve(args.at(-1))
const site = resolve(out, 'site')
const manifest = resolve('showcase_manifest.json')
const cfg = JSON.parse(readFileSync(manifest))
const sibling = (skill, path) => resolve(import.meta.dirname, '../../../aha3d-showcase-' + skill, 'scripts', path)

if (stage === 'bake') {
  const source = resolve(args[0])
  const packed = resolve(out, 'packed.blend')
  const options = ['--manifest', manifest, '--out', out]
  const script = (name) => sibling('visual', 'bake/' + name + '.py')
  function blender(file, name, ...extra) {
    execFileSync(process.env.BLENDER ?? 'blender',
      ['-b', file, '--python-exit-code', '1', '-P', script(name), '--', ...options, ...extra],
      { stdio: 'inherit' })
  }
  if (source === packed) throw Error('Choose a distinct output folder')
  const hasJoints = cfg.props?.some(p =>
    !['switch', 'player', 'motor'].includes(p.kind) &&
    !p.fixture &&
    ('angle' in p || 'displacement' in p) &&
    (p.objects?.length || p.angle || p.displacement?.some(Boolean))
  )
  if (hasJoints) blender(source, 'audit_joints', '--mode', 'source')
  if (!existsSync(packed)) {
    if (cfg.artwork?.length) blender(source, 'audit_zfight')
    if (cfg.cavities?.length) blender(source, 'measure_cavity_clearance')
    if (cfg.fixtures?.some(f => f.bulbs?.length)) blender(source, 'audit_bulbs')
    blender(source, 'extract_and_pack_uv2')
  }
  blender(packed, 'bake_lightmaps')
  blender(packed, 'capture_hdr_probe')
  execFileSync(process.env.PYTHON ?? 'python3', [script('denoise_and_encode'), ...options], {
    stdio: 'inherit',
  })
} else {
  mkdirSync(site, { recursive: true })
  cpSync('media', resolve(site, 'assets/audio'), { recursive: true })
  if (existsSync('ui')) cpSync('ui', resolve(site, 'assets/ui'), { recursive: true })
  copyFileSync(manifest, resolve(site, 'showcase_manifest.json'))
  for (const name of ['index.html', 'style.css', 'switcher.css'])
    copyFileSync(sibling('interaction', 'runtime/' + name), resolve(site, name))
  const credits = ['licenses.txt', 'visual-licenses.txt', 'ui-licenses.txt']
    .filter((file) => file === 'licenses.txt' || existsSync(file))
    .map((file) => readFileSync(file, 'utf8'))
  writeFileSync(resolve(site, 'licenses.txt'), credits.join('\n'))
  writeFileSync(resolve(site, '.nojekyll'), '')

  const require = createRequire(import.meta.url)
  const { build } = require('esbuild')
  const packageRoot = name => resolve(require.resolve(name), '../..')
  const three = packageRoot('three')
  const libs = resolve(three, 'examples/jsm/libs')
  copyFileSync(resolve(three, 'LICENSE'), resolve(site, 'three-license.txt'))
  for (const [dir, files] of [
    ['basis', ['basis_transcoder.js', 'basis_transcoder.wasm']],
    ['draco/gltf', ['draco_wasm_wrapper.js', 'draco_decoder.js', 'draco_decoder.wasm']],
  ]) {
    const dest = resolve(site, 'assets', dir.split('/')[0])
    mkdirSync(dest, { recursive: true })
    for (const file of files) copyFileSync(resolve(libs, dir, file), resolve(dest, file))
  }
  let bvh
  try {
    bvh = packageRoot('three-mesh-bvh')
  } catch (error) {
    if (error.code !== 'MODULE_NOT_FOUND') throw error
  }
  if (bvh) copyFileSync(resolve(bvh, 'LICENSE'), resolve(site, 'bvh-license.txt'))
  const entryPoints = { app: resolve(import.meta.dirname, 'main.js') }
  if (cfg.rooms.some(room => room.lod)) entryPoints['lod-worker'] = sibling('perf', 'runtime/lod-worker.js')
  await build({
    entryPoints,
    define: { __HAS_BVH__: String(!!bvh) },
    bundle: true,
    nodePaths: [resolve(three, '..')],
    format: 'esm',
    minify: true,
    outdir: site,
  })
  execFileSync(process.execPath, [
    '--experimental-vm-modules', sibling('perf', 'audit_budgets.mjs'), manifest, '--site', site,
  ], { stdio: 'inherit' })
}
