export function contains(x, z, poly) {
  let hit = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [a, b] = poly[i],
      [c, d] = poly[j]
    if ((b > z) !== (d > z) && x < ((c - a) * (z - b)) / (d - b) + a) hit = !hit
  }
  return hit
}
export function roomAt(cfg, v) {
  for (const room of cfg.rooms)
    for (const poly of room.walk)
      if (contains(v.x, v.z, poly)) return room
  for (const door of cfg.props)
    if (door.corridor && contains(v.x, v.z, door.corridor))
      return cfg.rooms.find(room => room.id === door.room)
}
