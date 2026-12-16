import * as T from 'three'
export function interactions(canvas, scene, camera, cfg, parts, lights, walk, events, resident) {
  const ray = new T.Raycaster()
  ray.far = cfg.reach ?? 3
  function register(roomId) {
    for (const p of [...cfg.props, ...cfg.seats]) {
      if (p.room !== roomId) continue
      const group = new T.Group()
      group.position.fromArray(p.pivot ?? p.eye)
      scene.add(group)
      const nodes = []
      scene.traverse((o) => {
        if (o.userData.part === p.id) nodes.push(o)
      })
      if (!nodes.length) throw Error('Missing part ' + p.id)
      for (const n of nodes) group.attach(n)
      group.userData.action = p
      parts.set(p.id, { group, p, value: 0, velocity: 0, target: 0, open: 0 })
    }
  }
  function pick(x = innerWidth / 2, y = innerHeight / 2) {
    ray.setFromCamera(new T.Vector2((x / innerWidth) * 2 - 1, 1 - (y / innerHeight) * 2), camera)
    let node = ray
      .intersectObjects(scene.children, true)
      .find((h) => h.object.isMesh && h.object.visible)?.object
    while (node && !node.userData.action) node = node.parent
    return node?.userData.action
  }
  function activate(p) {
    if (!p) return
    const q = parts.get(p.id)
    if (p.eye) return walk.sit(p)
    if (p.rooms?.some((id) => !resident.has(id))) return
    if (p.kind === 'player') return events.onMusicControl('toggle')
    if (p.fixture) {
      const f = lights.fixtures[p.fixture]
      f.override = 1 - Math.round(f.override ?? f.power.value)
    } else q.target = 1 - q.target
    events.onInteract(!q.target && p.closeClip ? p.closeClip : p.clip, q.group, p)
  }
  function update(dt) {
    let dirty = false
    for (const q of parts.values()) {
      const { p, group } = q
      if (p.eye || (p.kind === 'player' && !p.speed)) continue
      if (p.kind === 'player') q.target = Number(events.musicState().playing)
      const prev = q.value
      if (p.fixture) q.target = lights.fixtures[p.fixture].power.value
      if (p.kind === 'motor' || p.kind === 'player') {
        q.velocity = T.MathUtils.damp(q.velocity, q.target * p.speed, q.target ? 3 : 1.5, dt)
        if (Math.abs(q.velocity) < 0.001 && !q.target) q.velocity = 0
        q.value += q.velocity * dt
        if (p.kind === 'motor') events.motor(p, group, Math.abs(q.velocity / p.speed))
      } else {
        const w = p.frequency ?? 9,
          e = Math.exp(-w * dt),
          offset = q.value - q.target,
          b = q.velocity + w * offset
        q.value = T.MathUtils.clamp(q.target + (offset + b * dt) * e, 0, 1)
        q.velocity = (q.velocity - w * b * dt) * e
        if (Math.abs(q.value - q.target) + Math.abs(q.velocity) < 0.0001) {
          q.value = q.target
          q.velocity = 0
        }
        q.open = Math.sin(Math.min(Math.PI / 2, Math.abs(q.value * (p.angle ?? Math.PI / 2))))
      }
      if (Math.abs(prev - q.value) < 1e-7) continue
      dirty = true
      if (p.rooms) events.onDoorAngle(p.id, p.angle * q.value)
      if (p.displacement)
        group.position.fromArray(p.pivot).addScaledVector(new T.Vector3(...p.displacement), q.value)
      else
        group.setRotationFromAxisAngle(new T.Vector3(...(p.axis ?? [0, 1, 0])), q.value * (p.angle ?? 1))
      if (!q.velocity && prev !== q.target) events.onInteract(p.stopClip, group, p)
    }
    return dirty
  }
  let drag
  canvas.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button === 0) drag = { x: e.clientX, y: e.clientY, dx: 0, dy: 0 }
  })
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return
    drag.dx += e.movementX
    drag.dy += e.movementY
    if (Math.max(Math.hypot(drag.dx, drag.dy), Math.hypot(e.clientX - drag.x, e.clientY - drag.y)) > 5)
      drag = null
  })
  canvas.addEventListener('pointerup', (e) => {
    if (!drag || e.pointerType !== 'mouse') return
    drag = null
    if (document.pointerLockElement === canvas) activate(pick())
    else {
      const p = pick(e.clientX, e.clientY)
      if (p) activate(p)
      else canvas.requestPointerLock?.()?.catch(() => {})
    }
  })
  return { register, activate, pick, update }
}
