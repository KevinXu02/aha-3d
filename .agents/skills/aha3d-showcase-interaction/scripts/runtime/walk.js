import { Vector3, MathUtils as M } from 'three'

export function inside([x, z], poly) {
  let hit = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [a, b] = poly[i],
      [c, d] = poly[j]
    if (b > z != d > z && x < ((c - a) * (z - b)) / (d - b) + a) hit = !hit
  }
  return hit
}
export function roomAt(cfg, v) {
  const p = [v.x, v.z]
  return (
    cfg.rooms.find((r) => r.walk.some((poly) => inside(p, poly))) ??
    cfg.rooms.find((r) => cfg.props.some((d) => d.rooms?.includes(r.id) && inside(p, d.corridor)))
  )
}
export function walk(canvas, camera, cfg, parts, onStep, onInteract, resident) {
  const pos = new Vector3(...cfg.start),
    keys = new Set()
  const doors = cfg.props.filter((p) => p.leaf)
  const radius = cfg.radius ?? 0.16
  let yaw = cfg.yaw ?? 0,
    pitch = 0,
    skipMoves = 2,
    stride = 0,
    bob = 0,
    seat = null,
    transfer = null
  function leaf(d, value) {
    const [x, , z] = d.pivot,
      [dx, dz] = d.leaf
    const a = d.angle * value,
      c = Math.cos(a),
      s = Math.sin(a)
    const u = dx * c + dz * s,
      v = dz * c - dx * s
    return {
      u,
      v,
      distance(p) {
        const t = M.clamp(((p.x - x) * u + (p.z - z) * v) / (u * u + v * v), 0, 1)
        return Math.hypot(p.x - x - t * u, p.z - z - t * v)
      },
    }
  }
  function allowed(p, exit = false) {
    const contains = (poly) => inside([p.x, p.z], poly)
    if (!cfg.rooms.some((r) => resident.has(r.id) && r.walk.some(contains)) &&
        !doors.some((d) => parts.has(d.id) && contains(d.corridor))) return false
    return doors.every((d) => {
      const q = parts.get(d.id)
      if (exit) {
        // Reserve an exit clear of the entire swept disk, including future door motion.
        return Math.hypot(p.x - d.pivot[0], p.z - d.pivot[2]) > Math.hypot(...d.leaf) + radius
      }
      return q?.exempt || leaf(d, q?.value ?? 0).distance(p) > radius
    })
  }
  function move(dx, dz) {
    const n = Math.ceil(Math.hypot(dx, dz) / (0.4 * radius))
    function attempt(x, z) {
      const to = pos.clone().add(new Vector3(x, 0, z))
      if (!allowed(to)) return false
      pos.copy(to)
      return true
    }
    if (!n) return
    dx /= n
    dz /= n
    for (let i = 0; i < n; i++) {
      if (attempt(dx, dz) || (dx && attempt(dx, 0)) || (dz && attempt(0, dz))) continue
      for (const d of doors) {
        const edge = leaf(d, parts.get(d.id)?.value ?? 0),
          { u, v } = edge
        const amount = (dx * u + dz * v) / (u * u + v * v)
        if (edge.distance(pos) < radius * 1.6 && attempt(u * amount, v * amount)) break
      }
    }
  }
  function sit(target) {
    if (transfer) return
    if (seat) target = null
    if (!target && !seat) return
    const exit = new Vector3(...(target ?? seat).exitPos)
    if (!allowed(exit, true)) throw Error('Seat exit intersects a wall or door sweep')
    const p = target ?? seat
    onInteract(target ? p.clip : p.standClip, parts.get(p.id).group, p)
    bob = 0
    transfer = { from: pos.clone(), to: target ? new Vector3(...target.eye) : exit, t: 0, target, yaw }
    seat = target ?? seat
  }
  function turn(dx, dy) {
    if (transfer) return
    yaw -= dx
    pitch = M.clamp(pitch - dy, -1.45, 1.45)
    if (seat) yaw = M.clamp(yaw, seat.yaw - 1.35, seat.yaw + 1.35)
  }
  document.addEventListener('pointerlockchange', () => {
    skipMoves = 2
    keys.clear()
    if (document.pointerLockElement === canvas) canvas.focus()
  })
  document.addEventListener('mousemove', (e) => {
    if (document.pointerLockElement !== canvas) return
    if (skipMoves > 0) {
      skipMoves--
      return
    }
    const { movementX: x, movementY: y } = e
    if (Math.max(Math.abs(x), Math.abs(y)) > 120) return
    turn(M.clamp(x, -60, 60) * 0.0018, M.clamp(y, -60, 60) * 0.0018)
  })
  addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.altKey || e.metaKey || (e.code === 'Space' && e.target.matches?.('input,button'))) return
    keys.add(e.code)
    if (e.code === 'Space' && seat) sit(null)
  })
  addEventListener('keyup', (e) => keys.delete(e.code))
  addEventListener('blur', () => keys.clear())
  function update(dt, input) {
    for (const d of doors) {
      const q = parts.get(d.id)
      if (!q) continue
      const distance = leaf(d, q.value).distance(pos)
      if (distance > radius) q.exempt = false
      else if (Math.abs(q.velocity) > 0.001) q.exempt = true
    }
    const x = input.x + keys.has('KeyD') - keys.has('KeyA'),
      z = input.z + keys.has('KeyS') - keys.has('KeyW')
    if (transfer) {
      const f = transfer
      f.t = Math.min(1, f.t + dt / 0.65)
      const k = M.smoothstep(f.t, 0, 1)
      pos.lerpVectors(f.from, f.to, k)
      if (f.target) {
        const a = f.target.yaw - f.yaw
        yaw = f.yaw + Math.atan2(Math.sin(a), Math.cos(a)) * k
      }
      if (f.t === 1) {
        seat = f.target
        if (seat) yaw = seat.yaw
        transfer = null
      }
    } else if (seat) {
      if (x || z) sit(null)
    } else {
      const prev = pos.clone(),
        speed = (dt * (cfg.speed ?? 1.65)) / Math.max(1, Math.hypot(x, z))
      move(
        (Math.cos(yaw) * x + Math.sin(yaw) * z) * speed,
        (Math.cos(yaw) * z - Math.sin(yaw) * x) * speed,
      )
      const distanceMoved = prev.distanceTo(pos)
      stride += distanceMoved
      const r = roomAt(cfg, pos)
      pos.y = (r?.floor ?? 0) + cfg.eye
      if (distanceMoved) onStep(pos, r, distanceMoved)
      bob = M.damp(bob, distanceMoved ? 1 : 0, 12, dt)
    }
    camera.position.copy(pos)
    if (!seat) camera.position.y += bob * 0.016 * Math.sin((2 * Math.PI * stride) / cfg.audio.stride)
    camera.rotation.set(pitch, yaw, 0, 'YXZ')
    camera.updateMatrixWorld()
  }
  function place(p, y = 0, v = 0) {
    pos.fromArray(p)
    yaw = y
    pitch = v
    seat = transfer = null
    bob = 0
    keys.clear()
  }
  return {
    keys,
    turn,
    move,
    allowed,
    sit,
    update,
    pos,
    place,
    get pitch() {
      return pitch
    },
    get yaw() {
      return yaw
    },
    get seat() {
      return seat
    },
    get moving() {
      return !!transfer
    },
  }
}
