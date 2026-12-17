import { chromium } from 'playwright-core'
import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { resolve, extname, sep } from 'node:path'
import assert from 'node:assert/strict'
import { roomAt } from '../../../aha3d-showcase-interaction/scripts/runtime/walk.js'

const root = resolve(process.argv[2] ?? 'site'),
  prefix = '/test/demo/'
const cfg = JSON.parse(await readFile(resolve(root, 'showcase_manifest.json'), 'utf8'))
const server = createServer(async (req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://localhost').pathname)
  const file = resolve(root, path.slice(prefix.length) || 'index.html')
  try {
    if (!path.startsWith(prefix) || !file.startsWith(root + sep)) throw Error()
    const body = await readFile(file)
    res.setHeader(
      'Content-Type',
      {
        '.html': 'text/html',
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
    const tracks = cfg.audio.playlist.map(({ url }) => new URL(url, base).href)
    const musicRequests = []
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
      if (!url.startsWith(base) && /^https?:/.test(url)) {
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
    assert.equal(graphics.gtao, !mobile)
    if (mobile) {
      assert(graphics.pixels <= 960000 && graphics.textureBytes <= 136000000)
      assert(graphics.samples <= 2)
    }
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
    const results = await page.evaluate(async (footstepSend) => {
      const { cfg, player, parts, lights, actions, sound, slider, update, luminance } = demo
      const check = (v, label) => {
        if (!v) throw Error(label)
      }
      const settle = () => {
        for (let i = 0; i < 36; i++) update(0.05)
      }
      const deltas = {}
      for (const id in lights.fixtures) {
        const v = cfg.qa.views[id]
        player.place(v.position, v.yaw, v.pitch)
        slider.value = 1
        const f = lights.fixtures[id]
        f.override = null
        settle()
        const rated = f.power.value
        f.override = 0
        settle()
        const off = luminance()
        const control = cfg.props.find((p) => p.fixture === id)
        if (control) actions.activate(control)
        else lights.toggle(id)
        settle()
        check(f.override === null && Math.abs(f.power.value - rated) < 1e-6, 'Switch power ' + id)
        deltas[id] = luminance() - off
        check(deltas[id] > (v.minimum ?? 0.05), 'No luminance increase ' + id + ' ' + deltas[id])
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
        check(rms > 1e-7 && state.high > 0 && state.low > state.high, 'Audio meter')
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
      return { deltas, closed, open }
    }, footstepSend)
    console.log({ mobile, graphics, initialMusicRequests: 0, ...results })
    if (process.argv[3])
      await page.screenshot({ path: resolve(process.argv[3], mobile ? 'mobile.png' : 'desktop.png') })
    assert.deepEqual(errors, [])
    await page.close()
  }
} finally {
  await browser?.close()
  server.close()
}
