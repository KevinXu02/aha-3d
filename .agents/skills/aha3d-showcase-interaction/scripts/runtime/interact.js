import * as T from 'three'
import { createHover, createPicker } from '../../../aha3d-showcase-perf/scripts/runtime/cpu_perf.js'
import { registerSeats } from './seats.js'

// Mount a scene-authored <dialog class="screen"> with a single system title bar.
function screenFocus(p, canvas) {
  const panel = document.getElementById(p.screen)
  if (!panel.querySelector(':scope > header')) {
    const bar = document.createElement('header'), close = document.createElement('button')
    bar.textContent = p.title
    close.setAttribute('aria-label', 'Close')
    close.onclick = () => panel.close()
    bar.prepend(close)
    panel.prepend(bar)
    panel.setAttribute('aria-label', p.title)
  }
  if (document.pointerLockElement) document.exitPointerLock()
  document.body.classList.add('screenFocus')
  // A touch release on the room can synthesize a click on the newly opened panel.
  const events = new AbortController(), options = { capture: true, signal: events.signal }
  let pressed = false
  panel.addEventListener('pointerdown', e => { pressed = e.target !== panel }, options)
  panel.addEventListener('pointercancel', () => { pressed = false }, options)
  panel.addEventListener('click', e => {
    if (!pressed && (e.detail || e.pointerType)) {
      e.preventDefault()
      e.stopImmediatePropagation()
    }
    pressed = false
  }, options)
  panel.addEventListener('close', () => {
    events.abort()
    document.body.classList.remove('screenFocus')
    canvas.focus({ preventScroll: true })
  }, { once: true })
  panel.showModal()
}

export function interactions(canvas, scene, camera, cfg, parts, lights, walk, events, resident, inspect) {
  const ray = new T.Raycaster()
  ray.layers.enable(1)
  ray.far = cfg.reach ?? 3
  const picker = createPicker(), clock = createHover(), ndc = new T.Vector2()
  let dirty = true, focus
  function register(roomId, root) {
    const tagged = new Map()
    root.traverse(node => {
      const id = node.userData.part
      if (!id) return
      if (!tagged.has(id)) tagged.set(id, [])
      tagged.get(id).push(node)
    })
    for (const p of cfg.props) {
      if (p.room !== roomId) continue
      const group = new T.Group()
      group.position.fromArray(p.pivot)
      scene.add(group)
      const nodes = tagged.get(p.id)
      if (!nodes) throw Error('Missing part ' + p.id)
      for (const n of nodes) group.attach(n)
      group.userData.action = p
      group.updateMatrixWorld(true)
      const animated = p.kind === 'switch' ? p.angle != null || !!p.displacement :
        !['inspect', 'screen', 'tape', 'key'].includes(p.kind) && (p.kind !== 'player' || !!p.speed)
      picker.add(group, animated)
      if (!animated) {
        parts.set(p.id, { p, group })
        continue
      }
      const axis = p.displacement
        ? new T.Vector3(...p.displacement)
        : new T.Vector3(...(p.axis ?? [0, 1, 0])).normalize()
      parts.set(p.id, { group, p, axis, value: 0, velocity: 0, target: 0, open: 0 })
    }
    registerSeats(root, cfg.seats.filter(p => p.room === roomId), tagged, parts, picker)
    clock.force()
  }
  function pick(x, y) {
    if (walk.moving || walk.mode !== 'walk') return
    if (x == null) ndc.set(0, 0)
    else {
      const rect = canvas.getBoundingClientRect()
      ndc.set(2 * (x - rect.left) / rect.width - 1, 1 - 2 * (y - rect.top) / rect.height)
    }
    ray.setFromCamera(ndc, camera)
    let node = picker.nearest(ray)?.object
    while (node && !node.userData.action) node = node.parent
    return node?.userData.action
  }
  function hover() {
    if (clock.due(camera, dirty)) {
      focus = pick()
      dirty = false
    }
    return focus
  }
  function activate(p) {
    if (!p || walk.mode !== 'walk' || walk.moving || document.querySelector('dialog[open]')) return
    clock.force()
    const q = parts.get(p.id)
    if (p.kind === 'screen') return screenFocus(p, canvas)
    if (p.kind === 'key') return events.note(p)
    if (p.kind === 'inspect') return inspect(q.group, p)
    if (p.kind === 'tape') {
      events.onInteract(p.clip, q.group, p)
      return events.selectPlaylist(p.playlist)
    }
    if (p.eye) return walk.sit(p)
    if (p.rooms?.some((id) => !resident.has(id))) return
    if (p.kind === 'player') return events.onMusicControl('toggle')
    if (p.fixture) {
      lights.toggle(p.fixture)
      q.target = Number(lights.isOn(p.fixture))
    } else q.target = 1 - q.target
    events.onInteract(!q.target && p.closeClip ? p.closeClip : p.clip, q.group, p)
  }
  function update(dt) {
    let moved = false
    for (const q of parts.values()) {
      const { p, group } = q
      if (!q.axis) continue
      if (p.kind === 'player') q.target = Number(events.musicState().playing)
      const prev = q.value
      if (p.fixture) q.target = Number(lights.isOn(p.fixture))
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
      if (p.kind !== 'player') moved = true
      if (p.rooms) events.onDoorAngle(p.id, p.angle * q.value)
      if (p.displacement)
        group.position.fromArray(p.pivot).addScaledVector(q.axis, q.value)
      else
        group.setRotationFromAxisAngle(q.axis, q.value * (p.angle ?? 1))
      group.updateMatrixWorld()
      if (!q.velocity && prev !== q.target) events.onInteract(p.stopClip, group, p)
    }
    dirty ||= moved
    return moved
  }
  let drag
  canvas.addEventListener('pointerdown', (e) => {
    if (walk.mode === 'walk' && e.pointerType === 'mouse' && e.button === 0) drag = { x: e.clientX, y: e.clientY, dx: 0, dy: 0 }
  })
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return
    drag.dx += e.movementX
    drag.dy += e.movementY
    if (Math.max(Math.hypot(drag.dx, drag.dy), Math.hypot(e.clientX - drag.x, e.clientY - drag.y)) > 5)
      drag = null
  })
  canvas.addEventListener('pointercancel', () => { drag = null })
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
  return { register, activate, pick, hover, update, invalidatePick: clock.force }
}
