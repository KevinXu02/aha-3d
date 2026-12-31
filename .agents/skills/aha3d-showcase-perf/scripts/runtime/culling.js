import { Box3, Frustum, Matrix4, Vector3 } from 'three'
import { roomAt } from '../../../aha3d-showcase-interaction/scripts/runtime/polygons.js'

// Conservative world-space portal bounds. Include the reveal, not just the leaf.
function aperture(door) {
  const box = new Box3(), p = door.portal
  if (p) return box.set(box.min.fromArray(p.min), box.max.fromArray(p.max))
  const [x, y, z] = door.pivot
  box.expandByPoint(new Vector3(x, y, z))
  box.expandByPoint(new Vector3(x + door.leaf[0], y + 3, z + door.leaf[1]))
  for (const [a, b] of door.corridor) box.expandByPoint(new Vector3(a, y, b))
  return box.expandByScalar(0.05)
}

// Fit the four side planes through the eye and the edges of an upright opening.
function opening(center, across, height) {
  const up = new Vector3(0, height, 0)
  const corners = [center.clone().sub(across).sub(up), center.clone().sub(across).add(up),
    center.clone().add(across).add(up), center.clone().add(across).sub(up)]
  const normal = across.clone().cross(up).normalize()
  const cone = new Frustum()
  return (eye, frustum) => {
    if (Math.abs(normal.dot(eye) - normal.dot(center)) < 0.25) return frustum
    cone.copy(frustum)
    for (let i = 0; i < 4; i++) {
      const plane = cone.planes[i].setFromCoplanarPoints(eye, corners[i], corners[(i + 1) % 4])
      if (plane.distanceToPoint(center) < 0) plane.negate()
      plane.constant += 0.04
    }
    return cone
  }
}

// Keep one draw per batch. Repack instance transforms and colors only on cell changes.
function exteriorBatch(mesh) {
  const geo = mesh.geometry
  if (!mesh.isInstancedMesh || mesh.morphTexture ||
      Object.values(geo.attributes).some(a => a.isInstancedBufferAttribute)) {
    const box = new Box3().setFromObject(mesh)
    return sees => { mesh.visible = sees(box) }
  }
  if (!geo.boundingBox) geo.computeBoundingBox()
  const cells = new Map(), matrix = new Matrix4(), bounds = new Box3()
  const transforms = mesh.instanceMatrix.clone(), colors = mesh.instanceColor?.clone()
  for (let i = 0; i < mesh.count; i++) {
    mesh.getMatrixAt(i, matrix)
    matrix.premultiply(mesh.matrixWorld)
    const key = matrix.elements.slice(12, 15).map(x => Math.floor(x / 2)).join()
    if (!cells.has(key)) cells.set(key, { box: new Box3(), rows: [] })
    const cell = cells.get(key)
    cell.box.union(bounds.copy(geo.boundingBox).applyMatrix4(matrix))
    cell.rows.push(i)
  }
  mesh.frustumCulled = false
  return sees => {
    let changed = false
    for (const cell of cells.values()) {
      const visible = sees(cell.box)
      if (visible !== cell.visible) changed = true
      cell.visible = visible
    }
    if (!changed) return
    let n = 0
    for (const cell of cells.values()) if (cell.visible) for (const row of cell.rows) {
      mesh.instanceMatrix.copyAt(n, transforms, row)
      mesh.instanceColor?.copyAt(n, colors, row)
      n++
    }
    mesh.count = n
    mesh.visible = n > 0
    mesh.instanceMatrix.needsUpdate = true
    if (colors) mesh.instanceColor.needsUpdate = true
  }
}

export function culling(cfg, parts) {
  const rooms = cfg.rooms.map(room => ({ room, nodes: [], fixed: [], edges: [], cones: [] }))
  const byId = new Map(rooms.map(r => [r.room.id, r]))
  const queue = [], bays = [], clip = new Matrix4(), frustum = new Frustum()
  const hidden = [], windows = [], openings = [], batches = []
  let exterior, current
  for (const door of cfg.props) {
    if (!door.rooms) continue
    const [a, b] = door.rooms.map(id => byId.get(id))
    const box = aperture(door)
    const half = box.getSize(new Vector3()).multiplyScalar(0.5)
    const along = new Vector3(door.leaf[0], 0, door.leaf[1]).normalize()
    along.multiplyScalar(Math.abs(along.x) * half.x + Math.abs(along.z) * half.z)
    const aim = opening(box.getCenter(new Vector3()), along, half.y)
    a.edges.push({ door, box, aim, to: b })
    b.edges.push({ door, box, aim, to: a })
  }
  function registerExterior(model) {
    exterior = model
    model.updateWorldMatrix(true, true)
    model.traverseVisible(node => {
      node.renderOrder = 1
      if (node.isMesh) batches.push(exteriorBatch(node))
    })
    for (const owner of rooms) for (const w of owner.room.windows) {
      const center = new Vector3(...w.center), height = w.size[1] / 2 + 0.12
      const along = new Vector3(w.normal[2], 0, -w.normal[0]).multiplyScalar(w.size[0] / 2 + 0.12)
      const box = new Box3().setFromPoints([center.clone().sub(along), center.clone().add(along)])
      box.expandByVector(new Vector3(0.12, height, 0.12))
      windows.push({ owner, box, aim: opening(center, along, height) })
    }
  }
  function register(room, root) {
    const owner = byId.get(room.id)
    const shared = new Set(room.shared), keep = []
    root.traverse(node => {
      if (node.userData.frame || shared.has(node.userData.source)) keep.push(node)
    })
    for (const node of keep) root.parent.attach(node)
    owner.nodes.push(root)
    root.updateWorldMatrix(true, true)
    root.traverseVisible(node => {
      if (node.isMesh && !node.userData.exterior)
        owner.fixed.push({ node, box: new Box3().setFromObject(node).expandByScalar(0.025) })
    })
    for (const p of cfg.props) {
      if (p.room === room.id && !p.rooms) owner.nodes.push(parts.get(p.id).group)
    }
    for (const branch of owner.nodes) branch.traverse(node => {
      const index = node.userData.enclosure
      if (index == null) return
      const { open, threshold = 0.005 } = room.enclosures[index]
      bays.push({ node, leaves: Object.keys(open).map(id => parts.get(id)), threshold })
      node.userData.interior = true
    })
  }
  function visit(r) {
    if (r.visible) return
    r.visible = true
    queue.push(r)
  }
  function sees(owner, box) {
    if (!frustum.intersectsBox(box)) return false
    if (!owner.cones.length) return true
    for (const cone of owner.cones) if (cone.intersectsBox(box)) return true
    return false
  }
  function outside(box) {
    if (frustum.intersectsBox(box))
      for (const cone of openings) if (cone.intersectsBox(box)) return true
    return false
  }
  // Restore only camera exclusions for shadow and mirror passes.
  function reveal(all) {
    for (const node of hidden) node.visible = all
  }
  function near(id, position) {
    const r = byId.get(id)
    if (r.room === current) return true
    if (r.visible) for (const { to, door, box } of r.edges)
      if (to.room === current && parts.get(door.id)?.open > 0 && box.distanceToPoint(position) <= 1.35) return true
    return false
  }
  function update(camera) {
    reveal(true)
    hidden.length = 0
    for (const bay of bays) {
      let exposed = false
      for (const leaf of bay.leaves) if (leaf.open > bay.threshold) exposed = true
      bay.node.visible = exposed
    }
    camera.updateMatrixWorld()
    frustum.setFromProjectionMatrix(clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse))
    queue.length = 0
    const eye = camera.position
    current = roomAt(cfg, eye)
    for (const r of rooms) {
      r.visible = false
      r.here = r.room === current
      r.cones.length = 0
      for (const edge of r.edges) if (edge.box.containsPoint(eye)) r.here = true
      if (r.here) visit(r)
    }
    // Keep every possible entrance to a room in a cyclic floor plan.
    for (let i = 0; i < queue.length; i++) {
      for (const { to, door, box, aim } of queue[i].edges) {
        if (to.here || !(parts.get(door.id)?.open > 0) || !frustum.intersectsBox(box)) continue
        to.cones.push(aim(eye, frustum))
        visit(to)
      }
    }
    if (!queue.length) for (const r of rooms) r.visible = true
    for (const r of rooms) {
      if (!r.visible) hidden.push(...r.nodes)
      else for (const { node, box } of r.fixed)
        if (node.visible && !sees(r, box)) hidden.push(node)
    }
    reveal(false)
    if (exterior?.visible) {
      openings.length = 0
      for (const { owner, box, aim } of windows)
        if (owner.visible && sees(owner, box)) openings.push(aim(eye, frustum))
      for (const batch of batches) batch(outside)
    }
    return current?.id
  }
  return { register, registerExterior, update, reveal, near }
}
