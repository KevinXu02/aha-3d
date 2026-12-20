// Blender writes tightly packed accessors into a temporary external buffer.
// Compact both tiers without quantizing the retained UV0 or LightUV corners.
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { MeshoptSimplifier as simplify } from 'meshoptimizer'

const [input, output, ratio] = process.argv.slice(2)
const doc = JSON.parse(readFileSync(input))
const bin = resolve(dirname(input), doc.buffers[0].uri)
const data = readFileSync(bin)
function read(id, width) {
  const a = doc.accessors[id], view = doc.bufferViews[a.bufferView]
  const Type = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[a.componentType]
  return new Type(data.buffer, data.byteOffset + (view.byteOffset ?? 0) + (a.byteOffset ?? 0), a.count * width)
}
function pack(path) {
  execFileSync('gltfpack', ['-i', input, '-o', path, '-c', '-kv', '-kn', '-km', '-ke', '-noq'])
}

// Only the proxy carries images. Keep named material slots identical in the worker asset.
const high = { ...doc, materials: doc.materials.map(({ name }) => ({ name })) }
delete high.images
delete high.textures
delete high.samplers
writeFileSync(input, JSON.stringify(high))
pack(output)

function winding(uv, a, b, c) {
  const x = 2 * a, y = 2 * b, z = 2 * c
  return Math.sign((uv[y] - uv[x]) * (uv[z + 1] - uv[x + 1]) -
    (uv[z] - uv[x]) * (uv[y + 1] - uv[x + 1]))
}

await simplify.ready
for (const mesh of doc.meshes) for (const p of mesh.primitives) {
  const index = read(p.indices, 1)
  if (index.length < 900) continue
  const position = read(p.attributes.POSITION, 3)
  const uv = read(p.attributes.TEXCOORD_0, 2), light = read(p.attributes.TEXCOORD_1, 2)
  const attributes = new Float32Array(2 * uv.length)
  for (let i = 0; i < uv.length; i++) {
    attributes[2 * i] = uv[i]
    attributes[2 * i + 1] = light[i]
  }
  const [proxy] = simplify.simplifyWithAttributes(Uint32Array.from(index), position, 3,
    attributes, 4, [0.02, 0.15, 0.02, 0.15], null, 3 * Math.floor(index.length * ratio / 3),
    0.012, ['LockBorder', 'ErrorAbsolute'])
  // Keep a primitive intact if a collapse folds or flattens a lightmap chart.
  const sign = new Int8Array(position.length / 3)
  for (let i = 0; i < index.length; i += 3) {
    const a = index[i], b = index[i + 1], c = index[i + 2]
    sign[a] = sign[b] = sign[c] = winding(light, a, b, c)
  }
  let safe = proxy.length > 0
  for (let i = 0; safe && i < proxy.length; i += 3) {
    const a = proxy[i], b = proxy[i + 1], c = proxy[i + 2]
    safe = sign[a] * winding(light, a, b, c) > 0
  }
  if (safe) {
    index.set(proxy)
    doc.accessors[p.indices].count = proxy.length
  }
}
writeFileSync(bin, data)
writeFileSync(input, JSON.stringify(doc))
pack(output.replace(/\.glb$/, '-lod1.glb'))
