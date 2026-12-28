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

const { clips, ir, musicIr, playlists = [], instruments = {} } = cfg.audio
const tracks = playlists.flatMap(p => p.tracks.map(t => t.url))
const recordings = [...new Set([...Object.values(clips).flat(), ir, musicIr, ...tracks,
  ...Object.values(instruments).flat().map(s => s.url)].filter(Boolean))]
const absolute = url => new URL(url, base).href
const audioUrls = new Set(recordings.map(absolute)), musicUrls = tracks.map(absolute)

async function checkLights(page, mobile, press) {
  const rooms = cfg.rooms.filter(r => cfg.fixtures.some(f => f.room === r.id))
  const row = id => page.locator(`#lightRows [data-room="${id}"]`)
  const overrides = () => page.evaluate(() => demo.cfg.fixtures.map(f => demo.lights.fixtures[f.id].override))
  const initial = cfg.fixtures.map(() => null)
  for (const on of [true, false]) {
    if (mobile) await press('#torch')
    else await page.keyboard.press('l')
    assert.equal(await page.evaluate(() => demo.flash.visible), on)
    assert.deepEqual(await overrides(), initial)
  }
  await press('#menu')
  assert.equal(await page.locator('#lightRows [role=group]').count(), rooms.length)
  for (const room of rooms) {
    const buttons = row(room.id)
    for (const mode of ['On', 'Off', 'Auto']) {
      await press(buttons.getByRole('button', { name: mode, exact: true }))
      assert.deepEqual(await buttons.locator('[aria-pressed=true]').allTextContents(), [mode])
      // Scrub while the override is in force, including groups with different gains.
      await page.evaluate(({ room, mode, ratedPower }) => {
        const { cfg, lights, slider, update } = demo
        for (const [t, scale] of [[0, 0.24], [0.5, 0.62], [1, 1]]) {
          slider.value = t
          for (let i = 0; i < 36; i++) update(0.05)
          for (const { id, room: owner, gain = 1 } of cfg.fixtures) {
            const f = lights.fixtures[id]
            const expected = room !== owner || mode === 'Auto' ? null : mode === 'On' ? ratedPower * gain : 0
            const power = expected == null ? lights.state.fixturePower(gain) : expected * scale
            if (f.override !== expected || Math.abs(f.power.value - power) > 1e-6)
              throw Error(`Room ${room} ${mode} at ${t}, unexpected power on ${id}`)
          }
        }
      }, { room: room.id, mode, ratedPower })
    }
  }
  await press('#sheet form button')
  const controls = cfg.props.filter(p => p.fixture)
  const { width, height } = page.viewportSize()
  for (const { id, fixture } of controls) {
    const pose = cfg.qa.controls?.[id] ?? cfg.qa.views[fixture]
    const group = cfg.fixtures.find(f => f.id === fixture)
    for (const t of [0, 0.5, 1]) {
      const picked = await page.evaluate(({ pose, fixture, t }) => {
        const { player, actions, lights, slider, update } = demo
        player.place(pose.position, pose.yaw, pose.pitch)
        slider.value = t
        lights.setMode(fixture, 'Off')
        for (let i = 0; i < 36; i++) update(0.05)
        return player.allowed(player.pos) && actions.pick()?.id
      }, { pose, fixture, t })
      assert.equal(picked, id, 'Check reachable qa.controls pose for ' + id)
      if (mobile) await page.touchscreen.tap(width / 2, height / 2)
      else await page.keyboard.press('f')
      assert.deepEqual(await overrides(), cfg.fixtures.map(f => f.id === fixture ? ratedPower * (f.gain ?? 1) : null))
      await page.waitForFunction(() => document.querySelector('#action').textContent.includes('Turn off'))
      if (mobile) await press('#action')
      else await page.mouse.click(width / 2, height / 2)
      assert.deepEqual(await overrides(), cfg.fixtures.map(f => f.id === fixture ? 0 : null))
    }
    await press('#menu')
    const owner = row(group.room)
    if (cfg.fixtures.filter(f => f.room === group.room).length > 1) {
      assert(await owner.getByText('Mixed').isVisible())
      assert.equal(await owner.locator('[aria-pressed=true]').count(), 0)
    } else assert.equal(await owner.locator('[aria-pressed=true]').textContent(), 'Off')
    await press('#auto')
    assert.deepEqual(await overrides(), initial)
    await press('#sheet form button')
  }
  return { rooms: rooms.length, controls: controls.length }
}

async function checkRecordings(urls) {
  const { audio, props } = demo.cfg
  const { clips, ir, musicIr, hums = [] } = audio
  const loops = new Set(['room_tone', 'exterior_day', 'exterior_night', audio.player?.motor,
    ...props.map(p => p.loop), ...hums.map(h => h.clip)].flatMap(key => clips[key] ?? []))
  const context = new OfflineAudioContext(2, 1, 48000)
  const joins = {}
  for (const url of urls) {
    const buffer = await context.decodeAudioData(await (await fetch(url)).arrayBuffer())
    if ((url === ir || url === musicIr) && buffer.numberOfChannels !== 2) throw Error('Expected stereo IR ' + url)
    for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
      const pcm = buffer.getChannelData(ch)
      let energy = 0, maxStep = 0
      for (let i = 0; i < pcm.length; i++) {
        energy += pcm[i] * pcm[i]
        if (i) maxStep = Math.max(maxStep, Math.abs(pcm[i] - pcm[i - 1]))
      }
      if (!Number.isFinite(energy) || !energy) throw Error('Invalid or silent recording ' + url)
      if (loops.has(url)) {
        const jump = Math.abs(pcm[0] - pcm.at(-1))
        if (jump > maxStep) throw Error('Loop discontinuity ' + url)
        joins[url] = Math.max(joins[url] ?? 0, jump)
      }
    }
  }
  return { decoded: urls.length, joins }
}

let browser
try {
  browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
  })
  for (const mobile of [false, true]) {
    const errors = []
    const audioRequests = [], musicRequests = [], sharedAudio = new URL('../assets/audio/', base).href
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
      if (audioUrls.has(url) || url.includes('/assets/audio/')) audioRequests.push(url)
      if (musicUrls.includes(url)) musicRequests.push(url)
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
    assert.deepEqual(audioRequests, [], 'Audio requested before gesture')
    const press = target => {
      const button = typeof target === 'string' ? page.locator(target) : target
      return mobile ? button.tap() : button.click()
    }
    if (mobile) assert(await page.locator('#stick').isVisible())
    else {
      await page.keyboard.down('w')
      await page.mouse.click(0, 0)
      await page.waitForFunction(() => document.pointerLockElement === demo.view.gl.domElement)
      const moving = () => page.evaluate(() => {
        const { player, update } = demo
        const { x, z } = player.pos
        update(0.05)
        return player.pos.x !== x || player.pos.z !== z
      })
      assert(await moving(), 'W lost on lock acquisition')
      assert.equal(await page.evaluate(() => demo.player.yaw), yaw)
      await page.evaluate(() => document.exitPointerLock())
      await page.waitForFunction(() => !document.pointerLockElement)
      assert(!await moving(), 'Movement continued after unlock')
      await page.keyboard.up('w')
      await page.keyboard.down('w')
      assert(await moving())
      await page.evaluate(() => window.dispatchEvent(new Event('blur')))
      assert(!await moving(), 'Movement continued after blur')
      await page.keyboard.up('w')
    }
    await press('#mute')
    await page.waitForFunction(() => {
      const s = demo.sound.state()
      return s.errors.length || (s.irLoaded && s.muted && s.masterGain < 0.001)
    })
    assert.deepEqual(await page.evaluate(() => demo.sound.state().errors), [])
    await press('#mute')
    await page.waitForFunction(() => {
      const s = demo.sound.state()
      return !s.muted && Math.abs(s.masterGain - s.volume) < 0.001
    })
    assert.deepEqual(musicRequests, [], 'Music requested before playback')
    if (tracks.length) {
      await press('#playMusic')
      await page.waitForFunction(() => demo.sound.state().voices.some(v => v.key === 'music' && v.gain > 0))
      assert.equal(musicRequests[0], musicUrls[0])
      const send = await page.evaluate(() => demo.sound.state().voices.find(v => v.key === 'music').send)
      assert.equal(send > 0, !!musicIr)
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
    const audio = await page.evaluate(checkRecordings, recordings)
    const lighting = await checkLights(page, mobile, press)
    const [x, , z] = cfg.qa.audio.listener
    const footstepSend = cfg.audio.ir ? roomAt(cfg, { x, z }).irSends[0] : 0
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
        lights.setMode(id, 'Auto')
        settle()
        const rated = ratedPower * gain
        check(Math.abs(f.power.value - rated) < 1e-6, 'Evening power ' + id)
        check(emitters.length && emitters.every(name => f.bulbs.some(m => m.name === name)), 'Emitter binding ' + id)
        const lit = m => m.isMeshBasicMaterial ? m.color.getHex() > 0 : m.emissiveIntensity > 0
        deltas[id] = {}
        lights.setMode(id, 'Off')
        for (const [t, scale] of [[0, 0.24], [0.5, 0.62], [1, 1]]) {
          const label = id + ' at ' + t
          slider.value = t
          settle()
          const off = await measure()
          lights.toggle(id)
          settle()
          const expected = rated * scale
          check(Math.abs(f.power.value - expected) < 1e-6 &&
            Math.abs(f.point.intensity - expected * intensity) < 1e-6, 'Switch power ' + label)
          check(f.bulbs.every(lit) && Math.abs(f.glow - rated * glow) < 1e-6, 'Emitter ON ' + label)
          const on = await measure()
          deltas[id][t] = on - off
          check(on - off > (v.minimum ?? 0.05), 'No luminance increase ' + label)
          lights.toggle(id)
          // Sample the emitter change before GI and point lights fade.
          lights.update(t, 0)
          check(!f.bulbs.some(lit) && on > luminance(), 'Emitter OFF or obscured ' + label)
          settle()
          check(f.power.value === 0 && f.point.intensity === 0, 'Switch OFF ' + label)
        }
        lights.setMode(id, 'Auto')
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
      for (const { id } of cfg.fixtures) lights.setMode(id, 'Auto')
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
    console.dir({ mobile, graphics, initialAudioRequests: 0, audio, lighting, ...results }, { depth: null })
    if (process.argv[3])
      await page.screenshot({ path: resolve(process.argv[3], mobile ? 'mobile.png' : 'desktop.png') })
    assert.deepEqual(errors, [])
    await page.close()
  }
} finally {
  await browser?.close()
  server.close()
}
