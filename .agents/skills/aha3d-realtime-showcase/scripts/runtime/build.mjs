import { execFileSync } from 'node:child_process'
import { copyFileSync, cpSync, mkdirSync, writeFileSync, existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { build } from 'esbuild'

const [stage, ...args] = process.argv.slice(2)
if (!((stage === 'bake' && args.length === 2) || (stage === 'assemble' && args.length === 1)))
  throw Error('Expected bake source.blend run | assemble run')
const out = resolve(args.at(-1))
const site = resolve(out, 'site')
const manifest = resolve('showcase_manifest.json')
const sibling = (skill, path) => resolve(import.meta.dirname, '../../../aha3d-showcase-' + skill, 'scripts', path)

if (stage === 'bake') {
  const source = resolve(args[0])
  const packed = resolve(out, 'packed.blend')
  const options = ['--manifest', manifest, '--out', out]
  const script = (name) => sibling('visual', 'bake/' + name + '.py')
  function blender(file, name) {
    execFileSync(process.env.BLENDER ?? 'blender',
      ['-b', file, '--python-exit-code', '1', '-P', script(name), '--', ...options],
      { stdio: 'inherit' })
  }
  if (source === packed) throw Error('Choose a distinct output folder')
  if (!existsSync(packed)) {
    blender(source, 'audit_bulbs')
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
  copyFileSync(sibling('interaction', 'runtime/index.html'), resolve(site, 'index.html'))
  const credits = ['licenses.txt', 'visual-licenses.txt', 'ui-licenses.txt']
    .filter((file) => file === 'licenses.txt' || existsSync(file))
    .map((file) => readFileSync(file, 'utf8'))
  writeFileSync(resolve(site, 'licenses.txt'), credits.join('\n'))
  copyFileSync('node_modules/three/LICENSE', resolve(site, 'three-license.txt'))
  writeFileSync(resolve(site, '.nojekyll'), '')
  await build({
    entryPoints: [resolve(import.meta.dirname, 'main.js')],
    bundle: true,
    format: 'esm',
    outfile: resolve(site, 'app.js'),
  })
}
