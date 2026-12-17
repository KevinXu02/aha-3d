import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { renderer } from '../../../aha3d-showcase-visual/scripts/runtime/renderer.js'
import { lighting } from '../../../aha3d-showcase-visual/scripts/runtime/lighting.js'
import { walk } from '../../../aha3d-showcase-interaction/scripts/runtime/walk.js'
import { interactions } from '../../../aha3d-showcase-interaction/scripts/runtime/interact.js'
import { audio } from '../../../aha3d-showcase-sound/scripts/runtime/audio.js'
import { hud } from '../../../aha3d-showcase-interaction/scripts/runtime/hud.js'
import { touch } from '../../../aha3d-showcase-interaction/scripts/runtime/touch.js'

const cfg = await (await fetch('./showcase_manifest.json')).json()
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
if (cfg.audio.ambienceVolume != null) sound.setAmbienceVolume(cfg.audio.ambienceVolume)
const get = hud(cfg, view, sound, flash)
get.sync(sound.musicState())
const lights = await lighting(scene, view, cfg, parts)
const resident = new Set()
const player = walk(canvas, camera, cfg, parts, sound.onStep, sound.onInteract, resident)
const actions = interactions(canvas, scene, camera, cfg, parts, lights, player, sound, resident)
const input = touch(canvas, get, player, actions, view.isTouchDevice)
const loader = new GLTFLoader()
async function loadRoom(room) {
  const { scene: root } = await loader.loadAsync('assets/' + room.id + '.glb')
  await lights.patch(room, root)
  scene.add(root)
  actions.register(room.id)
  resident.add(room.id)
  view.gl.shadowMap.needsUpdate = true
}
const [entry, ...neighbors] = cfg.rooms
get('load').textContent = 'Loading ' + entry.id + '…'
await loadRoom(entry)
let lastTime
const slider = get('time'),
  action = get('action')
get('auto').onclick = () => Object.values(lights.fixtures).forEach((x) => (x.override = null))
action.onclick = () => (player.seat ? player.sit(null) : actions.activate(actions.pick()))
addEventListener('keydown', (e) => {
  if (e.code === 'KeyF' && !e.repeat) action.click()
})
function update(dt) {
  const delta = player.keys.has('KeyE') - player.keys.has('KeyQ')
  if (delta) slider.value = +slider.value + dt * 0.18 * delta
  const t = +slider.value
  if (lastTime !== t) {
    sound.onTimeChange(t)
    lastTime = t
  }
  lights.update(t, dt)
  if (actions.update(dt)) view.gl.shadowMap.needsUpdate = true
  player.update(dt, input)
  sound.update(camera)
  get.sync(sound.musicState())
  const p = actions.pick()
  action.hidden = !p && !player.seat
  action.textContent = player.seat ? 'Stand' : (p?.label ?? (p?.eye ? 'Sit' : 'Use'))
}
function draw() {
  view.render(scene)
}
const qa = location.search === '?qa'
let previous = performance.now()
function frame(now) {
  update(Math.min(0.08, (now - previous) / 1000))
  previous = now
  if (!qa && !document.hidden) draw()
  requestAnimationFrame(frame)
}
get('load').remove()
frame(previous)
for (const room of neighbors) await loadRoom(room)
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
    actions,
    sound,
    slider,
    update,
    draw,
    input,
    luminance() {
      draw()
      const gl = view.gl.getContext(),
        pixels = new Uint8Array(canvas.width * canvas.height * 4)
      gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels)
      let sum = 0
      for (let i = 0; i < pixels.length; i += 4)
        sum += 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2]
      return (sum * 4) / pixels.length
    },
  }
}
