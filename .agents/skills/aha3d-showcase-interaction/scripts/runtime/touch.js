export function touch(canvas, get, walk, actions, isTouchDevice) {
  const stick = get('stick')
  const nub = get('nub')
  const input = { x: 0, z: 0, reset }
  if (isTouchDevice) {
    for (const type of ['gesturestart', 'gesturechange', 'gestureend'])
      document.addEventListener(type, (e) => e.preventDefault(), { passive: false })
    for (const button of document.querySelectorAll('button:not(#playlist button)')) {
      // Secondary fingers lack a compatibility click while another thumb steers.
      button.onpointerup = (e) => {
        if (e.pointerType === 'touch' && !e.isPrimary && document.elementFromPoint(e.clientX, e.clientY) === button)
          button.click()
      }
    }
  }
  let move = null
  let look = null

  function reset() {
    move = null
    look = null
    input.x = input.z = 0
    if (stick) {
      stick.classList.remove('active')
      stick.style.transform = ''
    }
    if (nub) nub.style.transform = ''
  }

  function showStick(ox, oy, dx, dy) {
    if (!stick || !nub) return
    stick.classList.add('active')
    stick.style.transform = `translate3d(${ox - stick.offsetWidth / 2}px,${oy - stick.offsetHeight / 2}px,0)`
    nub.style.transform = `translate3d(${dx}px,${dy}px,0)`
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (e.pointerType !== 'touch') return
    const rect = canvas.getBoundingClientRect()
    const shortSide = Math.min(rect.width, rect.height)
    const isLeft = e.clientX - rect.left < rect.width * 0.5
    if (isLeft && !move) {
      const radius = Math.max(40, Math.min(78, shortSide * 0.14))
      move = {
        id: e.pointerId,
        x: e.clientX,
        y: e.clientY,
        startX: e.clientX,
        startY: e.clientY,
        time: e.timeStamp,
        distanceMoved: 0,
        radius,
      }
      canvas.setPointerCapture(e.pointerId)
      stick.style.setProperty('--diameter', 2 * radius + 'px')
      showStick(move.x, move.y, 0, 0)
      e.preventDefault()
      return
    }
    if (!isLeft && !look) {
      look = {
        id: e.pointerId,
        x: e.clientX,
        y: e.clientY,
        time: e.timeStamp,
        distanceMoved: 0,
        scale: 2.7 / Math.max(320, shortSide),
      }
      canvas.setPointerCapture(e.pointerId)
      e.preventDefault()
    }
  })

  canvas.addEventListener('pointermove', (e) => {
    if (move && e.pointerId === move.id) {
      const dx = e.clientX - move.x
      const dy = e.clientY - move.y
      const dist = Math.hypot(dx, dy)
      move.distanceMoved += Math.hypot(e.clientX - move.startX, e.clientY - move.startY)
      move.startX = e.clientX
      move.startY = e.clientY
      const mag = Math.min(1, Math.max(0, (dist / move.radius - 0.085) / 0.915))
      const nx = dx / (dist || 1)
      const ny = dy / (dist || 1)
      input.x = mag * nx
      input.z = mag * ny
      // Follow-anchor: pull origin behind thumb once past radius for instant reversal.
      if (dist > move.radius) {
        move.x = e.clientX - nx * move.radius
        move.y = e.clientY - ny * move.radius
      }
      const clamped = Math.min(dist, move.radius)
      showStick(move.x, move.y, nx * clamped, ny * clamped)
      return
    }
    if (look && e.pointerId === look.id) {
      const dx = e.clientX - look.x
      const dy = e.clientY - look.y
      look.x = e.clientX
      look.y = e.clientY
      look.distanceMoved += Math.hypot(dx, dy)
      if (Math.abs(dx) <= 160 && Math.abs(dy) <= 160 && (dx || dy)) {
        walk.turn(dx * look.scale, dy * look.scale)
      }
    }
  })

  function release(e) {
    if (move && e.pointerId === move.id) {
      const quickTap = e.type === 'pointerup' && move.distanceMoved < 12 && e.timeStamp - move.time < 300
      move = null
      input.x = input.z = 0
      if (stick) {
        stick.classList.remove('active')
        stick.style.transform = ''
      }
      if (nub) nub.style.transform = ''
      if (quickTap && actions) actions.activate(actions.pick(e.clientX, e.clientY))
      return
    }
    if (look && e.pointerId === look.id) {
      const quickTap = e.type === 'pointerup' && look.distanceMoved < 12 && e.timeStamp - look.time < 300
      look = null
      if (quickTap && actions) actions.activate(actions.pick(e.clientX, e.clientY))
    }
  }

  canvas.addEventListener('pointerup', release)
  canvas.addEventListener('pointercancel', release)
  canvas.addEventListener('lostpointercapture', (e) => {
    if (move?.id === e.pointerId || look?.id === e.pointerId) release(e)
  })
  addEventListener('blur', reset)
  addEventListener('resize', reset)
  document.addEventListener('visibilitychange', reset)
  return input
}
