import * as T from 'three'
import { accelerate } from './cpu_perf.js'

function geometry({ index, fields }) {
  const g = new T.BufferGeometry()
  if (index) g.setIndex(new T.BufferAttribute(index, 1))
  for (const [key, a] of Object.entries(fields))
    g.setAttribute(key, a.stride
      ? new T.InterleavedBufferAttribute(new T.InterleavedBuffer(a.array, a.stride), a.size, a.offset, a.normalized)
      : new T.BufferAttribute(a.array, a.size, a.normalized))
  return g
}

// One scene graph owns the pivots, materials and atlas bindings at both resolutions.
export function roomLOD(view, camera, visibility, invalidatePick) {
  const batches = []
  const { gl } = view
  let loading = false
  async function load(room, atlas) {
    const path = 'assets/' + atlas
    const { scene } = await view.loader.loadAsync(path + (room.lod ? '-lod1.glb' : '.glb'))
    if (room.lod && !view.isTouchDevice) {
      const items = []
      scene.traverse(node => {
        if (!node.isMesh) return
        const key = (node.userData.atlas ? node : node.parent).name + '/' + node.material.name
        items.push({ node, key, low: node.geometry })
      })
      batches.push({ id: room.id, path, items, active: false })
    }
    return scene
  }
  async function stream(batch) {
    loading = true
    let worker
    try {
      worker = new Worker(new URL('./lod-worker.js', import.meta.url), { type: 'module' })
      const meshes = await new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => data.error ? reject(Error(data.error)) : resolve(data.meshes)
        worker.onerror = reject
        worker.postMessage(new URL(batch.path + '.glb', document.baseURI).href)
      })
      const stage = new T.Scene(), hidden = new T.MeshBasicMaterial({ visible: false })
      let bytes = 0
      for (const item of batch.items) {
        const mesh = new T.Mesh(geometry(meshes.get(item.key)), hidden)
        mesh.frustumCulled = false
        stage.add(mesh)
        item.high = mesh.geometry
        item.lowRay = item.node.raycast
        for (const a of Object.values(mesh.geometry.attributes)) bytes += a.array.byteLength
        if (bytes < 4000000 && item !== batch.items.at(-1)) continue
        await accelerate(stage)
        // Three uploads attributes before testing material visibility.
        await new Promise(requestAnimationFrame)
        const clear = gl.autoClear, shadow = gl.shadowMap.needsUpdate
        gl.autoClear = gl.shadowMap.needsUpdate = false
        try { gl.render(stage, camera) }
        finally {
          gl.autoClear = clear
          gl.shadowMap.needsUpdate = shadow
        }
        for (const m of stage.children) m.geometry.userData.raycast = m.raycast
        stage.clear()
        bytes = 0
      }
      batch.ready = true
    } catch (error) {
      batch.failed = true
      console.error(batch.path, error)
    } finally {
      worker?.terminate()
      loading = false
    }
  }
  function select(resident, current) {
    let next
    for (const batch of batches) {
      const near = resident.has(batch.id) && view.quality.current.name !== 'Low' &&
        (current === batch.id || visibility.near(batch.id, camera.position))
      if (near && !batch.ready && !batch.failed && (!next || batch.id === current)) next = batch
      const active = near && !!batch.ready
      if (active === batch.active) continue
      batch.active = active
      for (const { node, high, low, lowRay } of batch.items) {
        node.geometry = active ? high : low
        node.raycast = active ? high.userData.raycast : lowRay
      }
      invalidatePick()
    }
    if (next && !loading) stream(next)
  }
  function auxiliary(draw, reveal = true) {
    if (reveal) visibility.reveal(true)
    for (const b of batches) if (b.active) for (const i of b.items) i.node.geometry = i.low
    try { return draw() }
    finally {
      for (const b of batches) if (b.active) for (const i of b.items) i.node.geometry = i.high
      if (reveal) visibility.reveal(false)
    }
  }
  const shadow = gl.shadowMap, render = shadow.render.bind(shadow)
  shadow.render = (lights, scene, eye) => shadow.needsUpdate && lights.length
    ? auxiliary(() => render(lights, scene, eye)) : render(lights, scene, eye)
  return { load, select, auxiliary }
}
