import { BackSide, Box3, DoubleSide, Matrix4, Ray, Vector3 } from 'three'

// Index the XZ footprints of stationary obstacles. Mutable visit stamps deduplicate
// one query without allocating sets or string keys in the walk loop.
export function spatialGrid(size = 1) {
  const columns = new Map()
  const cell = x => Math.floor(x / size)
  let visit = 0
  function add(item, box) {
    const entry = { item, box, seen: 0 }
    for (let x = cell(box.min.x); x <= cell(box.max.x); x++) {
      if (!columns.has(x)) columns.set(x, new Map())
      const column = columns.get(x)
      for (let z = cell(box.min.z); z <= cell(box.max.z); z++) {
        if (!column.has(z)) column.set(z, [])
        column.get(z).push(entry)
      }
    }
  }
  function query({ min, max }, callback) {
    visit++
    for (let x = cell(min.x); x <= cell(max.x); x++) {
      const column = columns.get(x)
      if (!column) continue
      for (let z = cell(min.z); z <= cell(max.z); z++) {
        const bucket = column.get(z)
        if (!bucket) continue
        for (const entry of bucket) {
          if (entry.seen === visit) continue
          entry.seen = visit
          const box = entry.box
          if (box.max.x >= min.x && box.min.x <= max.x &&
              box.max.z >= min.z && box.min.z <= max.z) callback(entry.item)
        }
      }
    }
  }
  return { add, query }
}

// The grid rejects distant meshes. For large unaccelerated GLB primitives,
// bound contiguous triangle runs in local space so moving parts reuse the index.
const chunks = new WeakMap()
async function indexTriangles(g) {
  const position = g.attributes.position, index = g.index
  const end = Math.min((index ?? position).count, g.drawRange.start + g.drawRange.count)
  const ranges = [], v = new Vector3()
  let start = performance.now()
  for (let first = g.drawRange.start; first < end; first += 384) {
    const box = new Box3(), last = Math.min(first + 384, end)
    for (let i = first; i < last; i++)
      box.expandByPoint(v.fromBufferAttribute(position, index ? index.getX(i) : i))
    ranges.push({ first, last, box })
    if (performance.now() - start > 4) {
      await new Promise(requestAnimationFrame)
      start = performance.now()
    }
  }
  chunks.set(g, ranges)
}

export async function accelerate(root) {
  const bvh = typeof __HAS_BVH__ !== 'undefined' && __HAS_BVH__
    ? await import('three-mesh-bvh').catch(() => null) : null
  const meshes = []
  root.traverse(node => {
    if (node.isMesh && !node.isSkinnedMesh && !node.morphTargetInfluences) meshes.push(node)
  })
  // Yield between geometries. An individual BVH build is synchronous.
  let start = performance.now()
  for (const mesh of meshes) {
    const g = mesh.geometry
    if (!g.boundingBox) g.computeBoundingBox()
    if (!g.boundingSphere) g.computeBoundingSphere()
    if (!mesh.isInstancedMesh && (g.index ?? g.attributes.position).count > 30000) {
      if (bvh) {
        if (!g.boundsTree) bvh.computeBoundsTree.call(g, { indirect: true })
        mesh.raycast = bvh.acceleratedRaycast
      } else if (!Array.isArray(mesh.material) && !chunks.has(g)) await indexTriangles(g)
    }
    if (performance.now() - start > 4) {
      await new Promise(requestAnimationFrame)
      start = performance.now()
    }
  }
}

export function createPicker() {
  const extent = new Box3(), fixed = spatialGrid(), moving = [], hits = [], bounds = new Box3(), end = new Vector3()
  const local = new Ray(), inverse = new Matrix4(), point = new Vector3()
  const a = new Vector3(), b = new Vector3(), c = new Vector3()
  const closest = { object: null, distance: Infinity }
  let ray
  function testChunks(mesh, ranges) {
    local.copy(ray.ray).applyMatrix4(inverse.copy(mesh.matrixWorld).invert())
    const { attributes: { position }, index } = mesh.geometry
    const side = mesh.material.side
    for (const range of ranges) {
      if (!local.intersectsBox(range.box)) continue
      for (let i = range.first; i < range.last; i += 3) {
        a.fromBufferAttribute(position, index ? index.getX(i) : i)
        b.fromBufferAttribute(position, index ? index.getX(i + 1) : i + 1)
        c.fromBufferAttribute(position, index ? index.getX(i + 2) : i + 2)
        const hit = side === BackSide ? local.intersectTriangle(c, b, a, true, point)
          : local.intersectTriangle(a, b, c, side !== DoubleSide, point)
        if (!hit) continue
        const d = point.applyMatrix4(mesh.matrixWorld).distanceTo(ray.ray.origin)
        if (d >= ray.near && d <= ray.far && d < closest.distance) {
          closest.object = mesh
          closest.distance = d
        }
      }
    }
  }
  function add(root, dynamic = false) {
    root.traverse(mesh => {
      if (!mesh.isMesh || mesh.isReflector || mesh.userData.exterior) return
      const box = new Box3().setFromObject(mesh)
      const item = { mesh, box }
      if (dynamic) moving.push(item)
      else {
        fixed.add(item, box)
        extent.union(box)
      }
    })
  }
  function test({ mesh, box }) {
    if (!mesh.layers.test(ray.layers) || !ray.ray.intersectsBox(box)) return
    for (let node = mesh; node; node = node.parent) if (!node.visible) return
    const ranges = chunks.get(mesh.geometry)
    if (ranges && !Array.isArray(mesh.material) && !mesh.isInstancedMesh) testChunks(mesh, ranges)
    else mesh.raycast(ray, hits)
  }
  function nearest(caster) {
    ray = caster
    ray.firstHitOnly = true
    closest.distance = Infinity
    hits.length = 0
    bounds.set(ray.ray.origin, ray.ray.origin)
    if (Number.isFinite(ray.far)) bounds.expandByPoint(ray.ray.at(ray.far, end)).intersect(extent)
    else bounds.copy(extent)
    fixed.query(bounds, test)
    for (const item of moving) {
      const mesh = item.mesh
      mesh.updateWorldMatrix(true, false)
      if (mesh.isInstancedMesh || mesh.isSkinnedMesh || mesh.morphTargetInfluences) item.box.setFromObject(mesh)
      else item.box.copy(mesh.geometry.boundingBox).applyMatrix4(mesh.matrixWorld)
      test(item)
    }
    let best = closest.distance < Infinity ? closest : undefined
    for (const hit of hits) if (!best || hit.distance < best.distance) best = hit
    return best
  }
  return { add, nearest }
}

export function createHover() {
  const world = new Matrix4(), projection = new Matrix4()
  let last = -Infinity, urgent = true
  return {
    force() { urgent = true },
    due(camera, dirty = false, now = performance.now()) {
      if (!urgent && (now - last < 50 || (!dirty &&
          world.equals(camera.matrixWorld) && projection.equals(camera.projectionMatrix)))) return false
      last = now
      urgent = false
      world.copy(camera.matrixWorld)
      projection.copy(camera.projectionMatrix)
      return true
    },
  }
}
