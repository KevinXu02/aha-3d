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

// Cyclic rotations preserve the same corners and winding. Reversal does not.
function triangleKey(a, b, c) {
  if (b < a && b < c) return `${b},${c},${a}`
  if (c < a && c < b) return `${c},${a},${b}`
  return `${a},${b},${c}`
}

function triangleIssue(position, normal, a, b, c) {
  const x = 3 * a, y = 3 * b, z = 3 * c
  const ux = position[y] - position[x], uy = position[y + 1] - position[x + 1], uz = position[y + 2] - position[x + 2]
  const vx = position[z] - position[x], vy = position[z + 1] - position[x + 1], vz = position[z + 2] - position[x + 2]
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
  const scale = Math.max(ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz)
  const area = Math.hypot(nx, ny, nz)
  if (!(area > 1e-12 * scale)) return 'collapsed'
  if (normal) for (const i of [x, y, z]) {
    const dot = nx * normal[i] + ny * normal[i + 1] + nz * normal[i + 2]
    const length = Math.hypot(normal[i], normal[i + 1], normal[i + 2])
    if (!(dot >= -1e-3 * area * length)) return 'backward'
  }
  return null
}

await simplify.ready
for (const mesh of doc.meshes) for (const p of mesh.primitives) {
  const index = read(p.indices, 1)
  if (index.length < 900) continue
  const position = read(p.attributes.POSITION, 3)
  const uv = read(p.attributes.TEXCOORD_0, 2), light = read(p.attributes.TEXCOORD_1, 2)
  const normal = p.attributes.NORMAL == null ? null : read(p.attributes.NORMAL, 3)
  const weights = [0.02, 0.15, 0.02, 0.15]
  if (normal) weights.push(0.01, 0.01, 0.01)
  const stride = weights.length
  const attributes = new Float32Array(stride * position.length / 3)
  for (let i = 0; i < position.length / 3; i++) {
    const j = i * stride
    attributes[j] = uv[2 * i]
    attributes[j + 1] = light[2 * i]
    attributes[j + 2] = uv[2 * i + 1]
    attributes[j + 3] = light[2 * i + 1]
    if (normal) {
      attributes[j + 4] = normal[3 * i]
      attributes[j + 5] = normal[3 * i + 1]
      attributes[j + 6] = normal[3 * i + 2]
    }
  }
  const [proxy] = simplify.simplifyWithAttributes(Uint32Array.from(index), position, 3,
    attributes, stride, weights, null, 3 * Math.floor(index.length * ratio / 3),
    0.012, ['LockBorder', 'ErrorAbsolute'])
  // Keep a primitive intact if a collapse folds or flattens a lightmap chart.
  const backward = new Map()
  const sign = new Int8Array(position.length / 3)
  for (let i = 0; i < index.length; i += 3) {
    const a = index[i], b = index[i + 1], c = index[i + 2]
    sign[a] = sign[b] = sign[c] = winding(light, a, b, c)
    if (normal && triangleIssue(position, normal, a, b, c) === 'backward') {
      const key = triangleKey(a, b, c)
      backward.set(key, (backward.get(key) ?? 0) + 1)
    }
  }
  let safe = proxy.length > 0
  for (let i = 0; safe && i < proxy.length; i += 3) {
    const a = proxy[i], b = proxy[i + 1], c = proxy[i + 2]
    const issue = triangleIssue(position, normal, a, b, c)
    safe = sign[a] * winding(light, a, b, c) > 0 && issue !== 'collapsed'
    if (issue === 'backward') {
      // Only unchanged source triangles may retain existing opposition.
      const key = triangleKey(a, b, c)
      const remaining = backward.get(key) ?? 0
      safe = safe && remaining > 0
      backward.set(key, remaining - 1)
    }
  }
  if (safe) {
    index.set(proxy)
    doc.accessors[p.indices].count = proxy.length
  }
}
writeFileSync(bin, data)
writeFileSync(input, JSON.stringify(doc))
pack(output.replace(/\.glb$/, '-lod1.glb'))
