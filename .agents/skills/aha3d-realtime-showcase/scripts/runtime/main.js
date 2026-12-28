import * as T from 'three'
import { accelerate } from '../../../aha3d-showcase-perf/scripts/runtime/cpu_perf.js'
import { roomLOD } from '../../../aha3d-showcase-perf/scripts/runtime/lod.js'
import { culling } from '../../../aha3d-showcase-perf/scripts/runtime/culling.js'
import { warmRoom, shadowRefresh } from '../../../aha3d-showcase-perf/scripts/runtime/render_perf.js'
import { inspection } from '../../../aha3d-showcase-interaction/scripts/runtime/inspect.js'
import { switcher } from '../../../aha3d-showcase-interaction/scripts/runtime/switcher.js'
import { renderer } from '../../../aha3d-showcase-visual/scripts/runtime/renderer.js'
import { lighting } from '../../../aha3d-showcase-visual/scripts/runtime/lighting.js'
import { walk } from '../../../aha3d-showcase-interaction/scripts/runtime/walk.js'
import { interactions } from '../../../aha3d-showcase-interaction/scripts/runtime/interact.js'
import { audio } from '../../../aha3d-showcase-sound/scripts/runtime/audio.js'
import { hud } from '../../../aha3d-showcase-interaction/scripts/runtime/hud.js'
import { touch } from '../../../aha3d-showcase-interaction/scripts/runtime/touch.js'

const cfg = await (await fetch(new URL('./showcase_manifest.json', import.meta.url))).json()
const canvas = document.querySelector('canvas'),
  scene = new T.Scene(),
  camera = new T.PerspectiveCamera(68, 1, 0.035, 150)
const view = renderer(canvas, camera, cfg)
const flash = new T.SpotLight(0xfff3dd, 14, 14, 0.46, 0.65)
flash.visible = false
flash.target.position.z = -1
camera.add(flash, flash.target)
scene.add(camera)
const parts = new Map(),
  sound = audio(cfg, parts, view.isTouchDevice)
const get = hud(cfg, view, sound, flash)
get.sync(sound.musicState())
switcher(cfg, get, view.isTouchDevice)
const inspector = inspection(view.gl, scene, sound)
const visibility = culling(cfg, parts)
const refresh = shadowRefresh(view.gl)
const lights = await lighting(scene, view, cfg, parts, visibility)
const resident = new Set()
const player = walk(canvas, camera, cfg, parts, sound.onStep, sound.onInteract, resident)
const actions = interactions(canvas, scene, camera, cfg, parts, lights, player, sound, resident, inspector.open)
view.lod = roomLOD(view, camera, visibility, actions.invalidatePick)
const input = touch(canvas, get, player, actions, view.isTouchDevice)
async function loadRoom(room) {
  const root = await view.lod.load(room, room.id)
  const textures = await lights.patch(room, root)
  await accelerate(root)
  await warmRoom(view.gl, root, camera, scene, textures)
  scene.add(root)
  actions.register(room.id, root)
  visibility.register(room, root)
  resident.add(room.id)
  view.reflectionVersion++
  view.gl.shadowMap.needsUpdate = true
}
const [entry, ...neighbors] = cfg.rooms
get('load').textContent = 'Loading ' + entry.id + '…'
await loadRoom(entry)
view.quality.reset()
let lastTime, torch
const slider = get('time'),
  action = get('action')
get('auto').onclick = () => cfg.fixtures.forEach((f) => lights.setMode(f.id, 'Auto'))
action.onclick = () => (player.seat ? player.sit(null) : actions.activate(actions.pick()))
addEventListener('keydown', (e) => {
  if (e.code === 'KeyF' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey &&
      !e.target.matches?.('input,select,textarea,[contenteditable]') &&
      !document.querySelector('dialog[open]')) action.click()
})
function update(dt) {
  const delta = player.keys.has('KeyE') - player.keys.has('KeyQ')
  if (delta) slider.value = +slider.value + dt * 0.18 * delta
  const t = +slider.value
  if (lastTime !== t) {
    lights.setTime(t)
    sound.onTimeChange(t)
    lastTime = t
  }
  const moving = actions.update(dt)
  lights.update(dt)
  if (moving || flash.visible || torch !== flash.visible) view.reflectionVersion++
  torch = flash.visible
  refresh(moving)
  player.update(dt, input)
  sound.update(camera, player.seat?.room)
  get.sync(sound.musicState())
  const current = visibility.update(camera)
  view.lod.select(resident, player.seat?.room ?? current)
  const p = actions.hover()
  const label = player.seat ? 'Stand' : !p ? '' :
    p.fixture ? (view.isTouchDevice ? '' : 'F · ') + (p.label ?? 'Lights') +
      (lights.isOn(p.fixture) ? ' · Turn off' : ' · Turn on') :
    p.label ?? (p.eye ? 'Sit' : p.kind === 'inspect' ? 'Inspect' : 'Use')
  if (action.textContent !== label) {
    action.hidden = !label
    action.textContent = label
  }
}
function draw() {
  view.render(scene)
}
const qa = new URLSearchParams(location.search).has('qa')
let previous = performance.now()
function frame(now) {
  const ms = now - previous
  previous = now
  const dt = T.MathUtils.clamp(ms / 1000, 0, 0.08)
  if (!document.hidden) {
    if (inspector.active) inspector.draw(dt)
    else {
      update(dt)
      if (!qa) {
        view.quality.sample(now, ms)
        draw()
      }
    }
  }
  requestAnimationFrame(frame)
}
get('load').remove()
frame(previous)
for (const room of neighbors) await loadRoom(room)
view.disposeLoaders()
if (qa) {
  update(0)
  draw()
  window.demo = {
    cfg,
    view,
    resident,
    player,
    parts,
    lights,
    flash,
    actions,
    sound,
    slider,
    update,
    draw,
    input,
    // Sample inside each reveal up to the exterior plane, away from central mullions.
    blockedWindows(room) {
      if (!room.windows.length) return []
      const ray = new T.Raycaster(), opaque = []
      ray.layers.enable(1)
      ray.far = 0.315
      visibility.reveal(true)
      scene.traverseVisible(o => {
        if (o.isMesh && !o.userData.exterior && !o.userData.glass) opaque.push(o)
      })
      visibility.reveal(false)
      const blocked = []
      for (const w of room.windows) {
        const n = new T.Vector3(...w.normal), across = new T.Vector3(n.z, 0, -n.x)
        for (const x of [-0.25, 0.25]) for (const y of [-0.25, 0.25]) {
          const start = new T.Vector3(...w.center).addScaledVector(n, -0.3).addScaledVector(across, x * w.size[0])
          start.y += y * w.size[1]
          ray.set(start, n)
          for (const { object, face } of ray.intersectObjects(opaque, false)) {
            const m = Array.isArray(object.material) ? object.material[face.materialIndex] : object.material
            if (m.visible && (!m.transparent || m.opacity >= 1)) blocked.push(object.name || m.name)
          }
        }
      }
      return [...new Set(blocked)]
    },
    luminance(stats = false, shadow) {
      draw()
      const gl = view.gl.getContext(),
        pixels = new Uint8Array(canvas.width * canvas.height * 4)
      gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels)
      const count = pixels.length / 4
      const values = stats && new Float32Array(count)
      let sum = 0, clipped = 0
      for (let i = 0; i < pixels.length; i += 4) {
        const y = 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2]
        sum += y
        if (values) values[i / 4] = y
        if (y > 254.9) clipped++
      }
      if (!stats) return sum / count
      values.sort()
      const median = (values[(count - 1) >> 1] + values[count >> 1]) / 2
      const result = { median, clipped: clipped / count }
      if (shadow) {
        const { width, height } = canvas
        const [x, y, w, h] = shadow
        if (!(x >= 0 && y >= 0 && w > 0 && h > 0 && x + w <= 1 && y + h <= 1))
          throw Error('Invalid normalized shadow rectangle')
        let maxRB = 0
        for (let row = Math.floor(y * height); row < (y + h) * height; row++) {
          for (let col = Math.floor(x * width); col < (x + w) * width; col++) {
            const i = 4 * ((height - 1 - row) * width + col)
            maxRB = Math.max(maxRB, Math.abs(pixels[i] - pixels[i + 2]))
          }
        }
        result.maxRB = maxRB
        result.contrast = values[Math.floor(count * 0.9)] - values[Math.floor(count * 0.1)]
      }
      return result
    },
  }
}
