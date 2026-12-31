import { MathUtils as M } from 'three'

export function touch(canvas, get, walk, actions, isTouchDevice) {
  const stick = get('stick'), nub = get('nub')
  const input = { x: 0, z: 0, reset }
  let move, look

  if (isTouchDevice) {
    for (const type of ['gesturestart', 'gesturechange', 'gestureend'])
      canvas.addEventListener(type, e => e.preventDefault(), { passive: false })
    // Secondary touches lack a compatibility click while the other thumb steers.
    const button = get('action')
    button.addEventListener('pointerup', e => {
      if (e.pointerType === 'touch' && !e.isPrimary &&
          button.contains(document.elementFromPoint(e.clientX, e.clientY))) button.click()
    })
  }

  function releaseStick() {
    move = null
    input.x = input.z = 0
    stick.classList.remove('active')
    stick.style.transform = nub.style.transform = ''
  }
  function reset() {
    look = null
    releaseStick()
    walk.keys.clear()
  }
  function steer(x, y) {
    const { radius } = move
    const dx = x - move.ox, dy = y - move.oy, distance = Math.hypot(dx, dy)
    const nx = dx / (distance || 1), ny = dy / (distance || 1)
    const amount = M.clamp((distance / radius - 0.085) / 0.915, 0, 1)
    input.x = amount * nx
    input.z = amount * ny
    // Follow the thumb beyond the radius so reversing takes effect immediately.
    if (distance > radius) {
      move.ox = x - nx * radius
      move.oy = y - ny * radius
    }
    stick.style.transform = `translate3d(${move.ox - radius}px,${move.oy - radius}px,0)`
    nub.style.transform = `translate3d(${x - move.ox}px,${y - move.oy}px,0)`
  }
  canvas.addEventListener('pointerdown', e => {
    if (e.pointerType !== 'touch' || walk.mode === 'tour') return
    const rect = canvas.getBoundingClientRect()
    const short = Math.min(rect.width, rect.height)
    const x = e.clientX, y = e.clientY
    const left = walk.mode === 'walk' && x - rect.left < rect.width / 2
    if (left ? move : look) return
    e.preventDefault()
    canvas.setPointerCapture(e.pointerId)
    const finger = { id: e.pointerId, x, y, time: e.timeStamp, travel: 0 }
    if (left) {
      const radius = M.clamp(short * 0.14, 40, 78)
      move = { ...finger, ox: x, oy: y, radius }
      stick.style.setProperty('--diameter', 2 * radius + 'px')
      stick.classList.add('active')
      steer(x, y)
    } else look = { ...finger, scale: 2.7 / Math.max(320, short) }
  })
  function drag(e) {
    const finger = move?.id === e.pointerId ? move : look?.id === e.pointerId ? look : null
    if (!finger) return
    const dx = e.clientX - finger.x, dy = e.clientY - finger.y
    const distance = Math.hypot(dx, dy)
    finger.x = e.clientX
    finger.y = e.clientY
    finger.travel += distance
    if (finger === move) steer(finger.x, finger.y)
    else if (distance && distance <= 160) walk.turn(dx * finger.scale, dy * finger.scale)
    return finger
  }
  function release(e) {
    if (move?.id === e.pointerId) releaseStick()
    if (look?.id === e.pointerId) look = null
  }
  canvas.addEventListener('pointermove', drag)
  canvas.addEventListener('pointerup', e => {
    const finger = drag(e)
    release(e)
    if (finger && finger.travel < 12 && e.timeStamp - finger.time < 300)
      actions.activate(actions.pick(finger.x, finger.y))
  })
  canvas.addEventListener('pointercancel', release)
  canvas.addEventListener('lostpointercapture', release)
  addEventListener('blur', reset)
  addEventListener('resize', reset)
  document.addEventListener('visibilitychange', reset)
  document.addEventListener('focusin', e => {
    if (e.target.closest('dialog')) reset()
    else if (e.target.matches('input,select,textarea')) walk.keys.clear()
  })
  return input
}
