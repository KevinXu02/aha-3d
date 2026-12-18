import { Vector3, MathUtils as M } from 'three'
import { inside, roomAt } from '../../../aha3d-showcase-interaction/scripts/runtime/walk.js'

// Carry the clearest path through the door graph. A pair of doors leaves
// some indirect transmission even when just one leaf is open.
function paths(parts, room) {
  const routes = new Map([[room, { gain: 1, through: 1, hops: 0 }]])
  const queue = [room]
  while (queue.length) {
    const id = queue.shift()
    const prev = routes.get(id)
    for (const { p, open } of parts.values()) {
      if (!p.rooms?.includes(id)) continue
      const to = p.rooms.find((r) => r !== id)
      const hops = prev.hops + 1
      const through = hops === 1 ? open : 0.2 * (prev.through + open) + 0.6 * prev.through * open
      const gain = hops === 1 ? 0.30 + 0.38 * open : (0.18 + 0.24 * through) * 0.6 ** (hops - 2)
      if (gain > (routes.get(to)?.gain ?? 0)) {
        routes.set(to, { gain, through, hops })
        queue.push(to)
      }
    }
  }
  return routes
}

export function audio(cfg, parts, isTouchDevice) {
  const { clips, ir, musicIr, stride, player, playlist } = cfg.audio
  const musicReference = 0.8
  let masterLevel = 0.72, ambienceVolume = 1
  const accents = cfg.audio.ambience?.accents
  const panes = [], calls = []
  let ambienceGain, accentGain, nextAccent, callIndex = 0
  const buffers = new Map(), last = new Map(), voices = new Set(), motors = new Map()
  const queue = [], errors = [], listener = new Vector3(...cfg.start)
  let ctx, master, meter, reverb, musicReverb, contactFilter, delay, inline, routes, room, partCount
  let irSends = roomAt(cfg, listener).irSends
  let decoding = 0, muted = false, groundDistance = 0, night = cfg.time
  let musicVolume = cfg.audio.musicVolume, track = 0, playing = false
  let revision = 0, offset = 0, music, detail

  function pump() {
    while (decoding < (isTouchDevice ? 2 : 4) && queue.length) {
      const { url, request, buf, resolve, reject } = queue.shift()
      if (buffers.get(url) !== request) {
        resolve()
        continue
      }
      decoding++
      new Promise((ok, fail) => ctx.decodeAudioData(buf.slice(0), ok, fail))
        .then(resolve, reject).finally(() => {
          decoding--
          pump()
        })
    }
  }
  function load(url, priority = true) {
    if (!buffers.has(url)) {
      const request = fetch(url).then((r) => {
        if (!r.ok) throw Error(r.statusText)
        return r.arrayBuffer()
      }).then((buf) => new Promise((resolve, reject) => {
        const job = { url, request, buf, resolve, reject }
        if (priority) queue.unshift(job)
        else queue.push(job)
        pump()
      })).catch((e) => {
        if (buffers.get(url) !== request) return
        errors.push(url + ': ' + e)
        buffers.delete(url)
      })
      buffers.set(url, request)
    }
    return buffers.get(url)
  }

  function recover() {
    if (!document.hidden && ['suspended', 'interrupted'].includes(ctx.state))
      ctx.resume().catch(() => {})
  }
  function unlock(event) {
    try {
      if (navigator.audioSession) navigator.audioSession.type = 'playback'
    } catch {}
    if (isTouchDevice && navigator.audioSession?.type !== 'playback' && !inline &&
        ['touchstart', 'touchend', 'click'].includes(event.type)) {
      try {
        inline = new Audio('data:audio/wav;base64,UklGRnQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YVAAAACAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgA==')
        inline.setAttribute('playsinline', '')
        inline.play()?.catch(() => { inline = null })
      } catch {}
    }
    if (ctx?.state === 'running') return
    try {
      const Context = window.AudioContext || window.webkitAudioContext
      ctx ??= new Context({ latencyHint: 'interactive' })
      ctx.resume().catch(() => {})
      const prime = ctx.createBufferSource()
      prime.buffer = ctx.createBuffer(1, 1, ctx.sampleRate)
      prime.connect(ctx.destination)
      prime.start()
      if (master) return
      ctx.addEventListener('statechange', recover)
      document.addEventListener('visibilitychange', recover)
      master = ctx.createGain()
      master.gain.value = muted ? 0 : masterLevel
      ambienceGain = ctx.createGain()
      ambienceGain.gain.value = ambienceVolume
      ambienceGain.connect(master)
      meter = ctx.createAnalyser()
      master.connect(meter).connect(ctx.destination)
      reverb = ctx.createConvolver()
      reverb.connect(master)
      contactFilter = ctx.createBiquadFilter()
      contactFilter.type = 'lowpass'
      contactFilter.frequency.value = 4500
      contactFilter.connect(reverb)
      musicReverb = ctx.createConvolver()
      musicReverb.connect(master)
      delay = ctx.createDelay(0.1)
      delay.delayTime.value = 0.024
      const warmth = ctx.createBiquadFilter()
      warmth.type = 'highshelf'
      warmth.frequency.value = 3800
      warmth.gain.value = -3
      delay.connect(warmth).connect(musicReverb)
      load(musicIr).then((b) => { if (b) musicReverb.buffer = b })
      load(ir).then((b) => { if (b) reverb.buffer = b })
      for (const [key, urls] of Object.entries(clips))
        urls.forEach((url, i) => load(url, i < 2 && ['hard', 'soft'].includes(key)))
      ambience()
    } catch (e) {
      errors.push(String(e))
    }
  }
  for (const name of ['touchstart', 'touchend', 'click', 'pointerdown', 'pointerup', 'keydown'])
    addEventListener(name, unlock, { capture: true, passive: true })

  function spatial(v) {
    const { group, anchor, pan, lp, hp, level, foot, key, send } = v
    const p = group ? group.localToWorld(anchor.clone()) : anchor
    const dest = foot ? room : v.room ?? roomAt(cfg, p)?.id
    routes ??= paths(parts, room)
    const { gain, through, hops } = routes.get(dest) ?? { gain: 0.12, through: 0, hops: 2 }
    const d = listener.distanceTo(p)
    const far = M.clamp((d - 1) / 4.5, 0, 1)
    const now = ctx.currentTime
    pan.positionX.value = p.x
    pan.positionY.value = p.y
    pan.positionZ.value = p.z
    let low = hops === 0 ? 18000 - 6000 * far :
      hops === 1 ? 900 + 3300 * through : 520 + 1080 * through
    const high = hops === 0 ? 32 + 38 * far :
      hops === 1 ? 65 + 10 * far + 10 * (1 - through) : 105 + 10 * far + 15 * (1 - through)
    let volume = gain * v.volume
    if (v.window) {
      low = hops ? 420 + 240 * through : 1050 - 300 * far
      v.trim.gain.setTargetAtTime(key === 'exterior_day' ? 1 - night : night, now, 0.15)
    }
    if (v.detail) volume *= 1 - M.smoothstep(d, 0.6, 2.5)
    if (v.music) {
      const wet = Math.min(0.56, 0.34 + 0.18 * Math.min(1, d / 5.5) + 0.14 * (1 - gain))
      send.gain.setTargetAtTime(wet, now, 0.08)
    }
    if (!foot) lp.frequency.setTargetAtTime(low, now, 0.08)
    hp.frequency.setTargetAtTime(high, now, 0.08)
    level.gain.setTargetAtTime(volume, now, v.window ? 0.15 : v.detail ? 0.045 : 0.08)
  }

  async function play(key, group, anchor, options = {}) {
    if (!master) return
    const { loop = false, foot = false, volume = 0.5 } = options
    const takes = options.music ? [playlist[track].url] : clips[key]
    if (!takes?.length) return
    let i = Math.floor(Math.random() * takes.length)
    if (last.get(key) === i) i = (i + 1) % takes.length
    last.set(key, i)
    const buffer = await load(takes[i])
    if (!buffer || (options.id != null && options.id !== revision)) return
    const source = ctx.createBufferSource(), lp = ctx.createBiquadFilter(), hp = ctx.createBiquadFilter()
    const pan = ctx.createPanner(), level = ctx.createGain(), send = ctx.createGain()
    source.buffer = buffer
    source.loop = loop
    if (foot) source.playbackRate.value = 0.96 + 0.08 * Math.random()
    lp.type = 'lowpass'
    lp.frequency.value = options.window ? 1050 : foot ? (key === 'soft' ? 170 : 220) : 18000
    lp.Q.value = foot ? 0.6 : 0.707
    hp.type = 'highpass'
    hp.frequency.value = 32
    pan.panningModel = 'HRTF'
    pan.distanceModel = 'inverse'
    pan.refDistance = options.detail ? 0.35 : 1.1
    pan.rolloffFactor = 1.3
    const contact = !options.window && !options.detail && !options.music
    send.gain.value = contact ? irSends[foot ? 0 : 1] : options.detail ? 0.04 : 0.34
    level.gain.value = loop || options.music ? 0 : volume
    const trim = ctx.createGain()
    trim.gain.value = options.window ? 0 : options.music ? musicVolume / musicReference : 1
    source.connect(trim).connect(hp).connect(lp).connect(level).connect(pan)
    pan.connect(options.window ? ambienceGain : master)
    if (options.music) level.connect(send).connect(delay)
    else if (!options.window) pan.connect(send).connect(contact ? contactFilter : reverb)
    const v = { ...options, contact, trim, source, pan, lp, hp, level, group, anchor, foot, volume, key, send, started: ctx.currentTime }
    spatial(v)
    voices.add(v)
    source.onended = () => {
      voices.delete(v)
      pan.disconnect()
      send.disconnect()
      if (music === v) {
        music = null
        onMusicControl('next')
      }
    }
    source.start(0, (options.offset ?? 0) % buffer.duration)
    return v
  }

  async function ambience() {
    if (accents)
      for (const url of clips[accents.clip])
        load(url).then((buffer) => { if (buffer) calls.push(buffer) })
    let index = 0
    for (const r of cfg.rooms) {
      for (const w of r.windows) {
        const p = new Vector3(...w.center)
        const opts = { loop: true, window: true, volume: 0.15, room: r.id, offset: index++ * 3.71 }
        play('exterior_day', null, p, opts).then((v) => {
          // Enter after the day crossfade, before glass, transmission and HRTF.
          if (v && accents) panes.push(v.hp)
        })
        play('exterior_night', null, p, opts)
      }
    }
    const buffer = await load(clips.room_tone[0])
    if (!buffer) return
    const air = ctx.createGain(), source = ctx.createBufferSource()
    air.gain.value = 0
    source.buffer = buffer
    source.loop = true
    source.connect(air).connect(ambienceGain)
    source.start()
    air.gain.setTargetAtTime(0.055, ctx.currentTime, 0.15)
  }

  function accentLevel() {
    return 1 - M.smoothstep(night, accents.fadeStart, accents.fadeEnd)
  }
  function updateAccents() {
    if (!panes.length || !calls.length || !accentLevel()) return
    const now = ctx.currentTime
    nextAccent ??= now + 9 + Math.random() * 9
    if (now < nextAccent || accentGain) return
    nextAccent = null
    const source = ctx.createBufferSource()
    source.buffer = calls[callIndex++ % calls.length]
    accentGain = ctx.createGain()
    accentGain.gain.value = accentLevel()
    source.connect(accentGain).connect(panes[Math.floor(Math.random() * panes.length)])
    source.onended = () => {
      accentGain.disconnect()
      accentGain = null
    }
    source.start()
  }

  function fade(v) {
    if (!v) return
    voices.delete(v)
    v.level.gain.setTargetAtTime(0, ctx.currentTime, 0.025)
    v.source.stop(ctx.currentTime + 0.15)
  }
  async function onMusicControl(command) {
    if (!master || !playlist.length) return
    const id = ++revision
    if (command === 'toggle') {
      playing = !playing
      if (music) offset = ctx.currentTime - music.started + music.offset
    } else {
      buffers.delete(playlist[track].url)
      track = Number.isInteger(command) ? command :
        (track + (command === 'next' ? 1 : -1) + playlist.length) % playlist.length
      playing = true
      offset = 0
    }
    fade(music)
    fade(detail)
    music = detail = null
    if (!playing) return
    const p = new Vector3(...player.position)
    const v = await play('music', null, p, { id, music: true, offset, volume: 0.68, room: player.room })
    if (revision !== id) return
    music = v
    playing = !!v
    if (!playing) return
    const motor = await play(player.motor, null, p, { id, detail: true, loop: true, volume: 0.54, room: player.room })
    if (revision === id) detail = motor
  }
  function onMusicVolume(value) {
    musicVolume = M.clamp(value, 0, 1)
    music?.trim.gain.setTargetAtTime(musicVolume / musicReference, ctx.currentTime, 0.04)
  }
  function setAmbienceVolume(v) {
    ambienceVolume = M.clamp(v, 0, 1)
    ambienceGain?.gain.setTargetAtTime(ambienceVolume, ctx.currentTime, 0.04)
  }
  function setVolume(v) {
    masterLevel = M.clamp(v, 0, 1)
    if (!muted) master?.gain.setTargetAtTime(masterLevel, ctx.currentTime, 0.025)
  }
  function onMute() {
    muted = !muted
    master?.gain.setTargetAtTime(muted ? 0 : masterLevel, ctx.currentTime, 0.025)
    return muted
  }
  function onStep(p, room, d) {
    groundDistance += d
    if (groundDistance < stride || !room) return
    groundDistance %= stride
    const zone = room.zones?.find((z) => inside([p.x, p.z], z.polygon))
    const key = zone?.surface ?? room.surface
    play(key, null, new Vector3(p.x, (room.floor ?? 0) + 0.04, p.z), {
      foot: true, volume: key === 'soft' ? 0.095 : 0.145,
    })
  }
  function onInteract(key, group, p) {
    return play(key, group, new Vector3(...(p.anchor ?? [0, 0, 0])), { room: p.room })
  }
  function motor(p, group, speed) {
    if (!p.loop || !master) return
    if (!motors.has(p.id) && speed > 0.01) {
      motors.set(p.id, null)
      play(p.loop, group, new Vector3(...(p.anchor ?? [0, 0, 0])), {
        loop: true, detail: true, volume: 0, room: p.room,
      }).then((v) => motors.set(p.id, v))
    }
    const v = motors.get(p.id)
    if (!v) return
    v.source.playbackRate.setTargetAtTime(0.4 + 0.6 * speed, ctx.currentTime, 0.07)
    v.volume = speed * 0.45
    if (speed === 0) {
      fade(v)
      motors.delete(p.id)
    }
  }
  function onDoorAngle(id, radians) {
    // The interaction owner has already projected the angle into part.open.
    routes = null
  }
  function onTimeChange(t) {
    night = t
    if (accents && !accentLevel()) nextAccent = null
    if (accentGain) {
      const gain = accentGain.gain
      gain.cancelScheduledValues(ctx.currentTime)
      gain.setValueAtTime(gain.value, ctx.currentTime)
      gain.linearRampToValueAtTime(accentLevel(), ctx.currentTime + 0.04)
    }
  }
  function update(camera) {
    listener.copy(camera.position)
    const currentRoom = roomAt(cfg, listener)
    const current = currentRoom?.id
    if (currentRoom && current !== room) {
      irSends = currentRoom.irSends
      for (const v of voices)
        if (v.contact) v.send.gain.setTargetAtTime(irSends[v.foot ? 0 : 1], ctx.currentTime, 0.08)
    }
    if (current !== room || parts.size !== partCount) {
      room = current
      partCount = parts.size
      routes = null
    }
    if (!master) return
    if (accents) updateAccents()
    const forward = camera.getWorldDirection(new Vector3())
    const up = camera.up.clone().applyQuaternion(camera.quaternion)
    for (const [key, p] of Object.entries({ position: listener, forward, up }))
      for (const axis of 'XYZ') ctx.listener[key + axis].value = p[axis.toLowerCase()]
    for (const v of voices) spatial(v)
  }
  function musicState() {
    return { track, playing, volume: masterLevel, musicVolume, ambienceVolume, muted }
  }
  function state() {
    const data = new Float32Array(meter?.fftSize ?? 1)
    meter?.getFloatTimeDomainData(data)
    return {
      ...musicState(), musicGain: music?.trim.gain.value ?? 0,
      irLoaded: !!reverb?.buffer && !!musicReverb?.buffer, errors, context: ctx?.state ?? 'inactive',
      masterGain: master?.gain.value ?? (muted ? 0 : masterLevel),
      rms: Math.sqrt(data.reduce((s, x) => s + x * x, 0) / data.length),
      voices: [...voices].map((v) => ({
        low: v.lp.frequency.value, high: v.hp.frequency.value,
        position: ['X', 'Y', 'Z'].map((k) => v.pan['position' + k].value),
        gain: v.level.gain.value * (v.window ? v.trim.gain.value : 1), send: v.window ? 0 : v.send.gain.value,
        foot: v.foot, key: v.key,
      })),
    }
  }
  return { onMute, onInteract, motor, onStep, onTimeChange, onDoorAngle,
    setVolume, setAmbienceVolume, onMusicVolume, onMusicControl, musicState, update, state, play }
}
