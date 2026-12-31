import { Box3, Vector3, MathUtils as M } from 'three'
import { spatialGrid } from '../../../aha3d-showcase-perf/scripts/runtime/cpu_perf.js'
import { seating } from './seats.js'
import { contains, roomAt } from './polygons.js'

export function walk(canvas, camera, cfg, parts, onStep, onInteract, resident) {
  const pos = new Vector3(...cfg.start),
    keys = new Set()
  const doors = cfg.props.filter((p) => p.leaf)
  const radius = cfg.radius ?? 0.16
  let yaw = cfg.yaw ?? 0,
    pitch = cfg.pitch ?? 0,
    skipMoves = 2,
    stride = 0,
    bob = 0
  const seats = seating(pos, parts, doors, radius, allowed, onInteract)
  const index = spatialGrid(), point = new Box3(), to = new Vector3()
  for (const door of doors) {
    const bounds = new Box3()
    bounds.min.fromArray(door.pivot)
    bounds.max.copy(bounds.min)
    index.add(door, bounds.expandByScalar(Math.hypot(...door.leaf) + radius))
  }
  let u, v, blocked
  function distance(d, value, p) {
    const x = p.x - d.pivot[0], z = p.z - d.pivot[2]
    const [dx, dz] = d.leaf
    const a = d.angle * value, c = Math.cos(a), s = Math.sin(a)
    u = dx * c + dz * s
    v = dz * c - dx * s
    const t = M.clamp((x * u + z * v) / (u * u + v * v), 0, 1)
    return Math.hypot(x - t * u, z - t * v)
  }
  function testDoor(d) {
    const part = parts.get(d.id)
    if (!part?.exempt && distance(d, part?.value ?? 0, point.min) <= radius) blocked = true
  }
  function onFloor(p) {
    for (const room of cfg.rooms) {
      if (!resident.has(room.id)) continue
      for (const poly of room.walk) if (contains(p.x, p.z, poly)) return true
    }
    for (const d of doors)
      if (d.corridor && contains(p.x, p.z, d.corridor) && d.rooms.every(id => resident.has(id))) return true
    return false
  }
  function allowed(p) {
    if (!onFloor(p)) return false
    blocked = false
    point.min.copy(p)
    point.max.copy(p)
    index.query(point, testDoor)
    return !blocked
  }
  function attempt(x, z) {
    to.set(pos.x + x, pos.y, pos.z + z)
    if (!allowed(to)) return false
    pos.copy(to)
    return true
  }
  function move(dx, dz) {
    const n = Math.ceil(Math.hypot(dx, dz) / (0.4 * radius))
    if (!n) return
    dx /= n
    dz /= n
    for (let i = 0; i < n; i++) {
      if (attempt(dx, dz) || (dx && attempt(dx, 0)) || (dz && attempt(0, dz))) continue
      for (const d of doors) {
        if (distance(d, parts.get(d.id)?.value ?? 0, pos) >= radius * 1.6) continue
        const amount = (dx * u + dz * v) / (u * u + v * v)
        if (attempt(u * amount, v * amount)) break
      }
    }
  }
  function sit(target) {
    if (seats.start(target, yaw)) bob = 0
  }
  // Pan at authored poses. Cutting between them avoids flying through walls.
  const viewpoints = cfg.viewpoints?.length ? cfg.viewpoints.slice(0, 7)
    : [{ title: 'Entry', position: cfg.start, yaw, pitch }]
  let mode = 'walk', viewIndex = 0, elapsed = 0
  function visit(i) {
    const pose = viewpoints[i]
    if (!pose || !allowed(to.fromArray(pose.position))) return false
    place(pose.position, pose.yaw, pose.pitch)
    viewIndex = i
    elapsed = 0
    return true
  }
  function setMode(next) {
    if (next === 'tour' && !visit(viewIndex)) return
    if (document.pointerLockElement === canvas) document.exitPointerLock()
    keys.clear()
    mode = document.body.dataset.cameraMode = next
  }
  setMode('walk')
  canvas.addEventListener('pointerdown', e => {
    if (mode === 'free' && e.pointerType === 'mouse') canvas.setPointerCapture(e.pointerId)
  })
  canvas.addEventListener('pointermove', e => {
    if (mode === 'free' && e.pointerType === 'mouse' && e.buttons === 1)
      turn(e.movementX * 0.004, e.movementY * 0.004)
  })
  function turn(dx, dy) {
    if (seats.moving || mode === 'tour') return
    const seat = seats.active
    yaw -= dx
    pitch = M.clamp(pitch - dy, -1.45, 1.45)
    if (seat) yaw = M.clamp(yaw, seat.yaw - 1.35, seat.yaw + 1.35)
  }
  document.addEventListener('pointerlockchange', () => {
    skipMoves = 2
    if (document.pointerLockElement === canvas) canvas.focus()
    else keys.clear()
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
    if (document.querySelector('dialog[open], body.screenFocus, #loader') || (document.pointerLockElement !== canvas &&
        e.target.matches?.('input,select,textarea,[contenteditable]'))) return
    if (e.ctrlKey || e.altKey || e.metaKey || (e.code === 'Space' && e.target.matches?.('input,button'))) return
    if (e.code === 'Space' && seats.active && !e.repeat) {
      e.preventDefault()
      if (mode !== 'walk') setMode('walk')
      sit(null)
    }
    if (mode === 'walk' && /^Key[WASD]$/.test(e.code)) keys.add(e.code)
  })
  addEventListener('keyup', (e) => keys.delete(e.code))
  addEventListener('blur', () => keys.clear())
  function update(dt, input) {
    for (const d of doors) {
      const q = parts.get(d.id)
      if (!q) continue
      if (distance(d, q.value, pos) > radius) q.exempt = false
      else if (Math.abs(q.velocity) > 0.001) q.exempt = true
    }
    const x = input.x + keys.has('KeyD') - keys.has('KeyA'),
      z = input.z + keys.has('KeyS') - keys.has('KeyW')
    if (mode === 'tour') {
      if (!document.querySelector('dialog[open]')) elapsed += dt
      if (elapsed >= 7 && !visit((viewIndex + 1) % viewpoints.length)) setMode('walk')
      yaw = (viewpoints[viewIndex].yaw ?? 0) - 0.32 * Math.sin(Math.PI * elapsed / 7) ** 2
    } else if (seats.moving) {
      yaw = seats.step(dt)
    } else if (mode === 'free') {
      bob = 0
    } else if (seats.active) {
      if (x || z) sit(null)
    } else {
      const prevX = pos.x, prevZ = pos.z,
        speed = (dt * (cfg.speed ?? 1.65)) / Math.max(1, Math.hypot(x, z))
      move(
        (Math.cos(yaw) * x + Math.sin(yaw) * z) * speed,
        (Math.cos(yaw) * z - Math.sin(yaw) * x) * speed,
      )
      const distanceMoved = Math.hypot(pos.x - prevX, pos.z - prevZ)
      stride += distanceMoved
      if (distanceMoved) {
        const r = roomAt(cfg, pos)
        pos.y = (r?.floor ?? 0) + cfg.eye
        onStep(pos, r, distanceMoved)
      }
      bob = M.damp(bob, distanceMoved ? 1 : 0, 12, dt)
    }
    camera.position.copy(pos)
    if (!seats.active) camera.position.y += bob * 0.016 * Math.sin((2 * Math.PI * stride) / (cfg.audio.stride ?? 0.64))
    camera.rotation.set(pitch, yaw, 0, 'YXZ')
    camera.updateMatrixWorld()
  }
  function place(p, y = 0, v = 0) {
    pos.fromArray(p)
    yaw = y
    pitch = v
    seats.reset()
    bob = 0
    keys.clear()
  }
  return {
    viewpoints,
    visit,
    setMode,
    get mode() { return mode },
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
      return seats.active
    },
    get moving() {
      return seats.moving
    },
  }
}
