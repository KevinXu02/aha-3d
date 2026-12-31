import { Vector3, MathUtils as M } from 'three'
import { contains, roomAt } from '../../../aha3d-showcase-interaction/scripts/runtime/polygons.js'

// Only metadata is needed to populate the HUD before audio unlock.
export async function prepareAudio({ sceneId, audio }, read = async url => {
  const response = await fetch(url)
  if (response.ok) return response.json()
  // Finish the failed fetch so Chromium doesn't also report an aborted request.
  await response.text()
  return null
}) {
  if (!sceneId || !audio.player) return
  const base = audio.library ?? 'assets/audio/'
  async function catalog(file) {
    try {
      return await read(base + file)
    } catch (error) {
      if (file === 'scene_playlists.json' && error.code === 'ENOENT') return
      console.warn(file, error)
    }
  }
  const scene = (await catalog('scene_playlists.json'))?.[sceneId]
  const rows = scene?.length ? scene : await catalog('playlist.json')
  if (!rows?.length) return
  const tracks = rows.map(t => ({ title: t.label ?? t.title, url: t.url ?? base + t.filename }))
  const tapes = (audio.playlists ?? []).filter(list => list.id !== 'classical')
  audio.playlists = [{ id: 'classical', title: 'Classical piano', tracks }, ...tapes]
  return base + (scene?.length ? 'scene_playlists.json' : 'playlist.json')
}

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
  const { clips, ir, musicIr, stride = 0.64, player, instruments, playlists = [], hums = [] } = cfg.audio
  let playlist = playlists[0], download, musicGain
  const forward = new Vector3(), up = new Vector3(), point = new Vector3()
  const musicReference = 0.8
  let masterLevel = 0.72, ambienceVolume = cfg.audio.ambienceVolume ?? 1
  const accents = cfg.audio.ambience?.accents
  const panes = [], calls = []
  let ambienceGain, accentGain, nextAccent, callIndex = 0
  const buffers = new Map(), last = new Map(), voices = new Set(), motors = new Map()
  const queue = [], errors = [], listener = new Vector3(...cfg.start)
  let ctx, master, meter, reverb, musicReverb, contactFilter, delay, inline, routes, room, partCount
  const initialRoom = roomAt(cfg, listener)
  room = initialRoom.id
  let irSends = initialRoom.irSends
  let decoding = 0, muted = false, groundDistance = 0, night = cfg.time
  let musicVolume = cfg.audio.musicVolume ?? musicReference, track = 0, playing = false
  let revision = 0, offset = 0, music, detail
  const preload = new Map()
  for (const p of cfg.props) {
    if (p.kind !== 'key') continue
    if (!preload.has(p.room)) preload.set(p.room, new Set())
    preload.get(p.room).add(instruments[p.instrument])
  }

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
  function load(url, priority = true, signal) {
    if (!buffers.has(url)) {
      const request = fetch(url, { signal }).then((r) => {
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

  function impulse(url, output) {
    const convolver = ctx.createConvolver()
    convolver.connect(output)
    load(url).then((buffer) => {
      if (!buffer) return
      if (buffer.numberOfChannels !== 2) errors.push(url + ': expected a stereo impulse response')
      else convolver.buffer = buffer
    })
    return convolver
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
      ctx ??= new AudioContext({ latencyHint: 'interactive' })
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
      musicGain = ctx.createGain()
      musicGain.gain.value = musicVolume / musicReference
      musicGain.connect(master)
      ambienceGain = ctx.createGain()
      ambienceGain.gain.value = ambienceVolume
      ambienceGain.connect(master)
      meter = ctx.createAnalyser()
      master.connect(meter).connect(ctx.destination)
      if (ir) {
        reverb = impulse(ir, master)
        contactFilter = ctx.createBiquadFilter()
        contactFilter.type = 'lowpass'
        contactFilter.frequency.value = 4500
        contactFilter.connect(reverb)
      }
      if (musicIr) {
        musicReverb = impulse(musicIr, musicGain)
        delay = ctx.createDelay(0.1)
        delay.delayTime.value = 0.018
        const warmth = ctx.createBiquadFilter()
        warmth.type = 'highshelf'
        warmth.frequency.value = 3800
        warmth.gain.value = -3
        delay.connect(warmth).connect(musicReverb)
      }
      for (const [key, urls] of Object.entries(clips))
        urls.forEach((url, i) => load(url, i < 2 && ['hard', 'soft'].includes(key)))
      ambience()
    } catch (e) {
      errors.push(String(e))
    }
  }
  for (const name of ['touchstart', 'touchend', 'click', 'pointerdown', 'pointerup', 'keydown'])
    addEventListener(name, unlock, { capture: true, passive: true })

  function spatial(v, start = false) {
    const { group, anchor, pan, lp, hp, level, foot, key, send } = v
    const p = group ? group.localToWorld(point.copy(anchor)) : anchor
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
    let high = hops === 0 ? 32 + 38 * far :
      hops === 1 ? 65 + 10 * far + 10 * (1 - through) : 105 + 10 * far + 15 * (1 - through)
    let volume = gain * v.volume
    if (v.sample) {
      low = Math.min(low, v.cutoff)
      if (!hops) high = 20
    }
    if (v.window) {
      low = hops ? 420 + 240 * through : 1050 - 300 * far
      v.trim.gain.setTargetAtTime(key === 'exterior_day' ? 1 - night : night, now, 0.15)
    }
    if (v.detail) volume *= 1 - M.smoothstep(d, 0.6, 2.5)
    if (v.music) {
      if (!hops) {
        low = 18000
        high = 22
      } else if (hops === 1) low = 1050 + 7150 * through
      const wet = 0.105 + 0.055 * far + 0.06 * (1 - gain)
      send?.gain.setTargetAtTime(wet, now, 0.08)
    }
    if (start && v.sample) {
      lp.frequency.value = low
      hp.frequency.value = high
      level.gain.value = volume
      return
    }
    if (!foot) lp.frequency.setTargetAtTime(low, now, 0.08)
    hp.frequency.setTargetAtTime(high, now, 0.08)
    level.gain.setTargetAtTime(volume, now, v.window ? 0.15 : v.detail ? 0.045 : 0.08)
  }

  function take(key) {
    const takes = clips[key]
    if (!takes?.length) return
    let i = Math.floor(Math.random() * takes.length)
    if (last.get(key) === i) i = (i + 1) % takes.length
    last.set(key, i)
    return takes[i]
  }
  async function play(key, group, anchor, options = {}) {
    if (!master) return
    const { loop = false, foot = false, volume = 0.5, sample } = options
    const url = options.music ? playlist.tracks[track].url : sample?.url ?? take(key)
    if (!url) return
    const buffer = await load(url, true, options.signal)
    if (!buffer || (options.id != null && options.id !== revision)) return
    const source = ctx.createBufferSource(), lp = ctx.createBiquadFilter(), hp = ctx.createBiquadFilter()
    const pan = ctx.createPanner(), level = ctx.createGain()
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
    pan.rolloffFactor = options.music ? 0.62 : 1.3
    const contact = !options.window && !options.detail && !options.music && !sample
    level.gain.value = loop || options.music ? 0 : volume
    const trim = ctx.createGain()
    trim.gain.value = options.window ? 0 : 1
    let body
    if (sample) {
      const notes = [...voices].filter(v => v.sample)
      if (notes.length >= 16) fade(notes[0], 0.007)
      source.playbackRate.value = 2 ** ((options.midi - sample.midi) / 12)
      body = ctx.createBiquadFilter()
      body.type = 'peaking'
      body.frequency.value = 235
      body.Q.value = 0.76
      body.gain.value = 1.65
      source.connect(body).connect(trim)
    } else source.connect(trim)
    trim.connect(hp).connect(lp).connect(level).connect(pan)
    pan.connect(options.window ? ambienceGain : options.music ? musicGain : master)
    const wet = options.window ? null : options.music ? delay : contact ? contactFilter : reverb
    let send
    if (wet) {
      send = (options.music ? level : pan).connect(ctx.createGain())
      send.gain.value = contact ? irSends[foot ? 0 : 1] : options.detail ? 0.04 : sample ? 0.17 : 0.105
      send.connect(wet)
    }
    const v = { ...options, contact, trim, source, pan, lp, hp, level, group, anchor, foot, volume, key, send, started: ctx.currentTime }
    spatial(v, true)
    voices.add(v)
    source.onended = () => {
      // The dry and reverb branches belong to this voice. Disconnect each
      // owned node once, leaving shared buses and their tails intact.
      source.onended = null
      voices.delete(v)
      for (const node of [source, body, trim, hp, lp, level, pan, send]) node?.disconnect()
      if (music === v && v.id === revision) {
        music = null
        onMusicControl('next')
      }
    }
    source.start(0, (options.offset ?? 0) % buffer.duration)
    return v
  }

  async function ambience() {
    for (const h of hums)
      play(h.clip, null, new Vector3(...h.position), {
        loop: true, detail: true, volume: h.volume ?? 0.15, room: h.room,
      })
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
    if (!clips.room_tone?.length) return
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

  function fade(v, seconds = 0.025) {
    if (!voices.delete(v)) return
    v.level.gain.setTargetAtTime(0, ctx.currentTime, seconds)
    v.source.stop(ctx.currentTime + 6 * seconds)
  }
  function release(v, hold = 0) {
    if (!voices.has(v)) return
    const start = Math.max(ctx.currentTime, v.started + Math.max(0.085, hold))
    const tail = M.lerp(0.24, 0.09, v.midi / 127)
    v.trim.gain.setTargetAtTime(0, start, tail)
    v.source.stop(start + 8 * tail)
  }
  async function note(p, velocity = p.velocity ?? 0.8, held = false) {
    const { midi, room, instrument } = p
    const distance = sample => Math.abs(midi - sample.midi)
    const sample = instruments[instrument].reduce((a, b) => distance(a) <= distance(b) ? a : b)
    if (distance(sample) > 1 || velocity <= 0) return
    velocity = Math.min(velocity, 1)
    const anchor = new Vector3(...p.pivot)
    if (p.anchor) anchor.add(new Vector3(...p.anchor))
    const v = await play(instrument, null, anchor, {
      room, sample, midi, cutoff: M.lerp(1800, 14000, velocity ** 1.5), volume: 0.89 * velocity ** 1.3,
    })
    if (!held) release(v, 1.15)
    return v
  }
  function selectPlaylist(id) {
    const selected = playlists.find((item) => item.id === id)
    if (selected) return onMusicControl(0, selected)
  }
  async function onMusicControl(command, selected = playlist) {
    if (!master || !selected?.tracks.length) return
    const id = ++revision
    const previous = playlist.tracks[track].url
    download?.abort()
    if (download || command !== 'toggle') buffers.delete(previous)
    download = null
    if (command === 'toggle') {
      playing = !playing
      if (music) offset = ctx.currentTime - music.started + music.offset
    } else {
      playlist = selected
      const count = playlist.tracks.length
      track = Number.isInteger(command) ? command :
        (track + (command === 'next' ? 1 : -1) + count) % count
      playing = true
      offset = 0
    }
    fade(music)
    fade(detail)
    music = detail = null
    if (!playing) return
    const p = new Vector3(...player.position)
    download = new AbortController()
    const v = await play('music', null, p, {
      id, music: true, offset, volume: 0.68, room: player.room, signal: download.signal,
    })
    if (revision !== id) return fade(v)
    download = null
    music = v
    playing = !!v
    if (!playing) return
    const motor = await play(player.motor, null, p, { id, detail: true, loop: true, volume: 0.022, room: player.room })
    if (revision === id) detail = motor
    else fade(motor)
  }
  function onMusicVolume(value) {
    musicVolume = M.clamp(value, 0, 1)
    musicGain?.gain.setTargetAtTime(musicVolume / musicReference, ctx.currentTime, 0.04)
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
    const zone = room.zones?.find((z) => contains(p.x, p.z, z.polygon))
    const key = zone?.surface ?? room.surface
    play(key, null, new Vector3(p.x, (room.floor ?? 0) + 0.04, p.z), {
      foot: true, volume: key === 'soft' ? 0.095 : 0.145,
    })
  }
  function onInteract(key, group, p) {
    const anchor = new Vector3(...(p.anchor ?? [0, 0, 0]))
    if (p.eye) anchor.add(new Vector3(...p.eye))
    return play(key, p.eye ? null : group, anchor, { room: p.room })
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
  function update(camera, seatedRoom) {
    listener.copy(camera.position)
    const currentRoom = seatedRoom ? cfg.rooms.find(r => r.id === seatedRoom) : roomAt(cfg, listener)
    const current = currentRoom?.id
    if (currentRoom && current !== room) {
      irSends = currentRoom.irSends
      for (const v of voices)
        if (v.contact) v.send?.gain.setTargetAtTime(irSends[v.foot ? 0 : 1], ctx.currentTime, 0.08)
    }
    if (current !== room || parts.size !== partCount) {
      room = current
      partCount = parts.size
      routes = null
    }
    if (!master) return
    if (preload.has(room) && ctx.state === 'running') {
      for (const bank of preload.get(room))
        for (const sample of bank) if (sample.preload) load(sample.url, false)
      preload.delete(room)
    }
    if (accents) updateAccents()
    camera.getWorldDirection(forward)
    up.copy(camera.up).applyQuaternion(camera.quaternion)
    const ears = ctx.listener
    ears.positionX.value = listener.x
    ears.positionY.value = listener.y
    ears.positionZ.value = listener.z
    ears.forwardX.value = forward.x
    ears.forwardY.value = forward.y
    ears.forwardZ.value = forward.z
    ears.upX.value = up.x
    ears.upY.value = up.y
    ears.upZ.value = up.z
    for (const v of voices) spatial(v)
  }
  // Reuse the HUD snapshot between state changes.
  let snapshot
  function musicState() {
    if (!snapshot || snapshot.track !== track || snapshot.playlist !== playlist?.id ||
        snapshot.playing !== playing || snapshot.muted !== muted || snapshot.volume !== masterLevel ||
        snapshot.musicVolume !== musicVolume || snapshot.ambienceVolume !== ambienceVolume)
      snapshot = { playlist: playlist?.id, track, playing, volume: masterLevel, musicVolume, ambienceVolume, muted }
    return snapshot
  }
  function state() {
    const data = new Float32Array(meter?.fftSize ?? 1)
    meter?.getFloatTimeDomainData(data)
    return {
      ...musicState(), musicGain: musicGain?.gain.value ?? 0,
      irLoaded: ctx?.state === 'running' && (!ir || !!reverb?.buffer) && (!musicIr || !!musicReverb?.buffer),
      errors, context: ctx?.state ?? 'inactive',
      masterGain: master?.gain.value ?? (muted ? 0 : masterLevel),
      rms: Math.sqrt(data.reduce((s, x) => s + x * x, 0) / data.length),
      voices: [...voices].map((v) => ({
        low: v.lp.frequency.value, high: v.hp.frequency.value,
        position: ['X', 'Y', 'Z'].map((k) => v.pan['position' + k].value),
        gain: v.level.gain.value * (v.window ? v.trim.gain.value : 1), send: v.send?.gain.value ?? 0,
        foot: v.foot, key: v.key,
        ...(v.sample && { midi: v.midi, sample: v.sample.url, rate: v.source.playbackRate.value }),
      })),
    }
  }
  return { onMute, onInteract, motor, note, release, onStep, onTimeChange, onDoorAngle,
    setVolume, setAmbienceVolume, onMusicVolume, onMusicControl, selectPlaylist, musicState, update, state, play }
}
