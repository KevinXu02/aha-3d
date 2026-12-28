import { chromium } from 'playwright-core'
import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { resolve, extname, sep } from 'node:path'
import assert from 'node:assert/strict'
import { ratedPower } from '../../../aha3d-showcase-visual/scripts/runtime/time.js'
import { roomAt } from '../../../aha3d-showcase-interaction/scripts/runtime/polygons.js'

const root = resolve(process.argv[2] ?? 'site'),
  prefix = '/test/demo/'
const cfg = JSON.parse(await readFile(resolve(root, 'showcase_manifest.json'), 'utf8'))
const server = createServer(async (req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://localhost').pathname)
  const shared = path.startsWith('/test/assets/audio/')
  const dir = shared ? resolve(root, '../assets/audio') : root
  const file = resolve(dir, path.slice(shared ? '/test/assets/audio/'.length : prefix.length) || 'index.html')
  try {
    if ((!shared && !path.startsWith(prefix)) || !file.startsWith(dir + sep)) throw Error()
    const body = await readFile(file)
    res.setHeader(
      'Content-Type',
      {
        '.html': 'text/html',
        '.css': 'text/css',
        '.wasm': 'application/wasm',
        '.js': 'text/javascript',
        '.json': 'application/json',
        '.webp': 'image/webp',
      }[extname(file)] ?? 'application/octet-stream',
    )
    res.end(body)
  } catch {
    res.writeHead(404).end()
  }
})
await new Promise((done) => server.listen(0, '127.0.0.1', done))
const base = 'http://127.0.0.1:' + server.address().port + prefix
let browser
try {
  browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
  })
  for (const mobile of [false, true]) {
    const errors = []
    const tracks = (cfg.audio.playlists ?? []).flatMap(p => p.tracks).map(({ url }) => new URL(url, base).href)
    const musicRequests = [], sharedAudio = new URL('../assets/audio/', base).href
    const page = await browser.newPage({
      isMobile: mobile,
      hasTouch: mobile,
      viewport: mobile ? { width: 390, height: 844 } : { width: 960, height: 640 },
    })
    const fail = (e) => {
      errors.push(String(e))
      console.error(e)
    }
    page.on('console', (m) => {
      if (m.type() === 'error') fail(m.text())
    })
    page.on('pageerror', fail)
    page.on('requestfailed', (r) => fail(r.url()))
    page.on('response', (r) => {
      if (r.status() >= 400) fail(r.url())
    })
    await page.route('**/*', (route) => {
      const url = route.request().url()
      if (tracks.includes(url)) musicRequests.push(url)
      if (!url.startsWith(base) && !url.startsWith(sharedAudio) && /^https?:/.test(url)) {
        fail(url)
        return route.abort()
      }
      return route.continue()
    })
    await page.goto(base + '?qa')
    await page.waitForFunction(() => window.demo, {}, { timeout: 90000 })
    assert(await page.evaluate(() => !!document.querySelector('canvas').getContext('webgl2')))
    const graphics = await page.evaluate(() => {
      const { view, resident } = demo
      const canvas = view.gl.domElement
      return { rooms: resident.size, gtao: view.settings.gtao, samples: view.samples,
        textureBytes: view.textureBytes(), pixels: canvas.width * canvas.height }
    })
    assert.equal(graphics.rooms, cfg.rooms.length)
    assert(graphics.pixels <= (cfg.pixelBudget ?? 3300000))
    assert(graphics.samples <= 4)
    const yaw = await page.evaluate(() => {
      const initial = demo.player.yaw
      document.addEventListener(
        'pointerlockchange',
        () => {
          for (const movementX of [50, 50, 160])
            document.dispatchEvent(new MouseEvent('mousemove', { movementX }))
        },
        { once: true },
      )
      return initial
    })
    if (mobile) {
      await page.locator('#torch').tap()
      assert(await page.locator('#stick').isVisible())
    } else {
      await page.mouse.click(0, 0)
      await page.waitForFunction(() => !!document.pointerLockElement)
    }
    await page.waitForTimeout(300)
    assert.equal(await page.evaluate(() => demo.player.yaw), yaw)
    if (!mobile) await page.evaluate(() => document.exitPointerLock())
    else await page.locator('#torch').tap()
    await page.waitForFunction(() => demo.sound.state().irLoaded)
    assert.deepEqual(musicRequests, [], 'Music requested before playback')
    if (tracks.length) {
      const press = (id) => mobile ? page.locator(id).tap() : page.locator(id).click()
      await press('#playMusic')
      await page.waitForFunction(() => demo.sound.state().voices.some(v => v.key === 'music' && v.gain > 0))
      assert.equal(musicRequests[0], tracks[0])
      const pose = () => page.evaluate(() => [demo.player.yaw, demo.player.pitch, demo.input.x, demo.input.z])
      const before = await pose()
      const box = await page.locator('#pillVolume').boundingBox()
      const y = box.y + box.height / 2
      if (mobile) {
        const session = await page.context().newCDPSession(page)
        for (const [type, x] of [['touchStart', 0.75], ['touchMove', 0.26], ['touchEnd']])
          await session.send('Input.dispatchTouchEvent', {
            type, touchPoints: x ? [{ x: box.x + box.width * x, y }] : [],
          })
        await session.detach()
      } else {
        await page.mouse.click(box.x + box.width * 0.26, y)
      }
      await page.waitForFunction(() => {
        const s = demo.sound.state()
        const value = +document.querySelector('#pillVolume').value
        return value < 0.5 && value === +document.querySelector('#musicVolume').value &&
          s.musicVolume === value && Math.abs(s.musicGain - value / 0.8) < 0.01 &&
          Math.abs(s.masterGain - 0.72) < 0.01
      })
      assert.deepEqual(await pose(), before)
      await press('#playMusic')
      await page.waitForFunction(() => !demo.sound.musicState().playing)
    }
    const [x, , z] = cfg.qa.audio.listener
    const footstepSend = roomAt(cfg, { x, z }).irSends[0]
    const results = await page.evaluate(async ({ footstepSend, ratedPower }) => {
      const { cfg, player, parts, lights, actions, sound, slider, update, luminance } = demo
      const check = (v, label) => {
        if (!v) throw Error(label)
      }
      const settle = () => {
        for (let i = 0; i < 36; i++) update(0.05)
      }
      // Simulation steps settle the parts, but mirror refresh uses wall time.
      const hz = demo.view.quality.current.hz
      const mirrors = hz && cfg.rooms.some(room => room.mirrors?.length)
      async function measure(...args) {
        if (mirrors) await new Promise(resolve => setTimeout(resolve, Math.ceil(1000 / hz)))
        return luminance(...args)
      }
      const deltas = {}
      for (const { id, emitters, intensity, gain = 1, glow = 3 } of cfg.fixtures) {
        const v = cfg.qa.views[id]
        player.place(v.position, v.yaw, v.pitch)
        slider.value = 1
        const f = lights.fixtures[id]
        f.override = null
        settle()
        const rated = ratedPower * gain
        check(Math.abs(f.power.value - rated) < 1e-6, 'Evening power ' + id)
        const controls = cfg.props.filter(p => p.fixture === id)
        if (!controls.length) controls.push(null)
        check(emitters.length && emitters.every(name => f.bulbs.some(m => m.name === name)), 'Emitter binding ' + id)
        const lit = m => m.isMeshBasicMaterial ? m.color.getHex() > 0 : m.emissiveIntensity > 0
        for (const control of controls) {
          const toggle = () => control ? actions.activate(control) : lights.toggle(id)
          const key = control?.id ?? id
          deltas[key] = {}
          f.override = 0
          for (const [t, scale] of [[0, 0.24], [0.5, 0.62], [1, 1]]) {
            const label = key + ' at ' + t
            slider.value = t
            settle()
            const off = await measure()
            toggle()
            settle()
            const expected = rated * scale
            check(Math.abs(f.power.value - expected) < 1e-6 &&
              Math.abs(f.point.intensity - expected * intensity) < 1e-6, 'Switch power ' + label)
            check(f.bulbs.every(lit) && Math.abs(f.glow - rated * glow) < 1e-6, 'Emitter ON ' + label)
            const on = await measure()
            deltas[key][t] = on - off
            check(on - off > (v.minimum ?? 0.05), 'No luminance increase ' + label)
            toggle()
            // Sample the emitter change before GI and point lights fade.
            lights.update(t, 0)
            check(!f.bulbs.some(lit) && on > luminance(), 'Emitter OFF or obscured ' + label)
            settle()
            check(f.power.value === 0 && f.point.intensity === 0, 'Switch OFF ' + label)
          }
        }
        f.override = null
      }
      const motion = {}
      for (const [id, v] of Object.entries(cfg.qa.motion ?? {})) {
        const part = parts.get(id)
        player.place(v.position, v.yaw, v.pitch)
        motion[id] = {}
        for (const t of [0, 0.5, 1]) {
          slider.value = t
          const samples = motion[id][t] = []
          for (const target of [0, 0.25, 0.5, 0.75, 1, 0.5, 0]) {
            part.target = target
            settle()
            check(Math.abs(part.value - target) < 0.001, 'Travel ' + id + ' at ' + target)
            samples.push(await measure())
          }
          check(Math.abs(samples[0] - samples[6]) < 1 && Math.abs(samples[2] - samples[5]) < 1,
            'Lighting reversal ' + id + ' at ' + t + ' ' + samples)
        }
      }
      for (const d of cfg.props.filter((p) => p.rooms)) {
        const { from, to } = cfg.qa.routes.find((r) => r.door === d.id)
        const q = parts.get(d.id)
        player.place(from)
        q.target = 0
        settle()
        function cross(a, b) {
          player.move(b[0] - a[0], b[2] - a[2])
          return Math.hypot(player.pos.x - b[0], player.pos.z - b[2]) < 0.02
        }
        check(!cross(from, to), 'Closed door passable ' + d.id)
        player.place(from)
        actions.activate(d)
        settle()
        check(cross(from, to) && cross(to, from), 'Door return ' + d.id)
      }
      const daytime = {}, sunset = {}, evening = {}
      const fixtures = Object.values(lights.fixtures)
      for (const f of fixtures) f.override = null
      function capture(t, shadow) {
        slider.value = t
        settle()
        return measure(true, shadow)
      }
      for (const room of cfg.rooms) {
        const id = room.id, v = cfg.qa.rooms?.[id]
        check(v, 'Missing qa.rooms view for ' + id)
        player.place(v.position, v.yaw, v.pitch)
        const day = daytime[id] = await capture(0)
        check(lights.state.auto === 0 && fixtures.every(f => f.power.value === 0), 'Daytime lamps ' + id)
        check(day.clipped <= 0.0015, 'Daytime clipping ' + id + ' ' + day.clipped)
        if (v.photoP50 != null) {
          day.delta = day.median - v.photoP50
          check(Math.abs(day.delta) <= 8, 'Daytime photo delta ' + id + ' ' + day.delta)
        }

        // Sunset anti-brown / contrast. Sample a known shaded neutral wall in display sRGB.
        const shadow = demo.view.isTouchDevice ? v.mobileShadow ?? v.shadow : v.shadow
        check(shadow, 'Missing sunset shadow rectangle for ' + id)
        const dusk = sunset[id] = await capture(0.5, shadow)
        const { tint, direction, sun, auto } = lights.state
        const elevation = Math.asin(direction.y) * 180 / Math.PI
        check(tint.r >= 0.3 && tint.b >= 0.3 && tint.r / tint.b <= 1.5 && tint.b / tint.r <= 1.5, 'Sunset skylight ' + id)
        check(elevation >= 12 - 1e-6 && elevation <= 16 + 1e-6, 'Sunset elevation ' + elevation)
        check(sun.r === 1 && sun.g === 0.74 && sun.b === 0.40, 'Sunset sun color ' + id)
        check(auto <= 0.28 && fixtures.every(f => f.power.value <= 0.28), 'Sunset lamps ' + id)
        check(dusk.maxRB <= 32, 'Sunset shadow |R-B| ' + id + ' ' + dusk.maxRB)
        check(dusk.clipped <= 0.0015, 'Sunset clipping ' + id + ' ' + dusk.clipped)

        const night = evening[id] = await capture(1)
        check(night.clipped === 0, 'Evening clipping ' + id + ' ' + night.clipped)
        const blocked = demo.blockedWindows(room)
        check(!blocked.length, 'Evening window obstruction ' + id + ' ' + blocked.join(', '))
      }
      const medians = Object.values(evening).map(r => r.median)
      const spread = Math.max(...medians) - Math.min(...medians)
      check(spread <= 12, 'Evening luma spread ' + spread + ' ' + JSON.stringify(evening))
      for (const seat of cfg.seats) {
        player.place(seat.exitPos)
        actions.activate(seat)
        settle()
        check(player.seat === seat && !player.moving, 'Sit ' + seat.id)
        player.sit(null)
        settle()
        check(
          !player.seat &&
            player.allowed(player.pos) &&
            player.pos.toArray().every((x, i) => Math.abs(x - seat.exitPos[i]) < 0.01),
          'Exit ' + seat.id,
        )
      }
      const a = cfg.qa.audio
      player.place(a.listener)
      const door = parts.get(a.door)
      if (a.door) check(door?.p.rooms, 'Missing audio door ' + a.door)
      if (door) door.target = 0
      settle()
      const voice = await sound.play(a.clip, null, player.pos.clone().fromArray(a.position), {
        loop: true,
      })
      check(voice, 'Audio unlock or decode failed')
      const sample = async () => {
        let rms = 0
        for (let i = 0; i < 10; i++) {
          await new Promise((resolve) => setTimeout(resolve, 60))
          rms = Math.max(rms, sound.state().rms)
        }
        const state = sound.state().voices.find((v) => v.key === a.clip)
        check(state && rms > 1e-7 && state.high > 0 && state.low > state.high, 'Audio meter')
        check(
          state.position.every((x, i) => Math.abs(x - a.position[i]) < 0.01),
          'HRTF anchor',
        )
        return { ...state, rms }
      }
      const closed = await sample()
      if (door) {
        door.target = 1
        settle()
      }
      const open = await sample()
      if (door) check(open.low > closed.low && open.high < closed.high, 'Door filters')
      voice.source.stop()
      const feet = player.pos.clone()
      feet.y -= cfg.eye
      const foot = await sound.play(a.clip, null, feet, { loop: true, foot: true })
      check(foot, 'Footstep decode failed')
      await new Promise((resolve) => setTimeout(resolve, 300))
      const step = sound.state().voices.find((v) => v.foot)
      check(
        step &&
          step.low <= 221 &&
          Math.abs(step.send - footstepSend) < 0.001 &&
          step.position.every((x, i) => Math.abs(x - feet.toArray()[i]) < 0.01),
        'Footstep filter or position',
      )
      foot.source.stop()
      const windows = cfg.rooms.flatMap((r) => r.windows)
      for (const [t, key] of [[0, 'exterior_day'], [1, 'exterior_night']]) {
        slider.value = t
        update(0.05)
        await new Promise((done) => setTimeout(done, 450))
        const sources = sound.state().voices.filter((v) => v.key === key)
        check(sources.length === windows.length && windows.every((w) =>
          sources.some((v) => v.gain > 0 && w.center.every((x, i) => Math.abs(x - v.position[i]) < 0.01))),
          'Window sources ' + key)
      }
      check(!sound.state().errors.length, sound.state().errors.join(', '))
      demo.draw()
      const gl = demo.view.gl.getContext()
      check(gl.getError() === gl.NO_ERROR, 'WebGL error')
      return { deltas, motion, closed, open, daytime, sunset, evening, spread }
    }, { footstepSend, ratedPower })
    console.dir({ mobile, graphics, initialMusicRequests: 0, ...results }, { depth: null })
    if (process.argv[3])
      await page.screenshot({ path: resolve(process.argv[3], mobile ? 'mobile.png' : 'desktop.png') })
    assert.deepEqual(errors, [])
    await page.close()
  }
} finally {
  await browser?.close()
  server.close()
}
