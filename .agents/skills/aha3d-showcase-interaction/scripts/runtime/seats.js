import { Group, Vector3, MathUtils as M } from 'three'

// Register fixed seating in the same spatial index as walls and props. A seat
// needs an actual surface hit, so a gap between cushions stays transparent.
export function registerSeats(root, seats, tagged, parts, picker) {
  for (const seat of seats) {
    const nodes = tagged.get(seat.id)
    if (!nodes) throw Error('Missing seat ' + seat.id)
    for (const node of nodes) node.userData.action = seat
    // Atlas meshes can share the room origin. Anchor foley at the seat.
    const group = new Group()
    group.position.fromArray(seat.eye)
    parts.set(seat.id, { p: seat, group })
  }
  root.updateWorldMatrix(true, true)
  picker.add(root)
}

// Project the hinge onto the transfer segment. Keep the entire path clear
// even if a door reverses mid-transfer.
function clear(from, to, doors, radius) {
  const dx = to.x - from.x, dz = to.z - from.z
  return doors.every(({ pivot, leaf }) => {
    const x = pivot[0] - from.x, z = pivot[2] - from.z
    const t = M.clamp((x * dx + z * dz) / (dx * dx + dz * dz || 1), 0, 1)
    return Math.hypot(x - dx * t, z - dz * t) > Math.hypot(...leaf) + radius
  })
}

export function seating(pos, parts, doors, radius, allowed, onInteract) {
  let active = null, transfer = null
  function start(target, yaw) {
    if (transfer || (!target && !active)) return false
    if (active) target = null
    const seat = target ?? active
    const exit = new Vector3(...seat.exitPos)
    const eye = new Vector3(...seat.eye)
    if (!allowed(exit) || !clear(eye, exit, doors, radius))
      throw Error('Invalid seat exit or door sweep overlap for ' + seat.id)
    if (target && !clear(pos, eye, doors, radius)) return false
    onInteract(target ? seat.clip : seat.standClip, parts.get(seat.id).group, seat)
    const delta = seat.yaw - yaw
    transfer = { from: pos.clone(), to: target ? eye : exit, t: 0, target, yaw,
      arc: target ? Math.atan2(Math.sin(delta), Math.cos(delta)) : 0 }
    active = seat
    return true
  }
  function step(dt) {
    const f = transfer
    f.t = Math.min(1, f.t + dt / 0.65)
    const k = M.smoothstep(f.t, 0, 1)
    pos.lerpVectors(f.from, f.to, k)
    if (f.t === 1) {
      active = f.target
      transfer = null
      if (active) return active.yaw
    }
    return f.yaw + f.arc * k
  }
  return {
    start, step,
    reset() { active = transfer = null },
    get active() { return active },
    get moving() { return !!transfer },
  }
}
