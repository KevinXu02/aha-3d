export function roomLights(get, cfg, lights) {
  const rows = get('lightRows')
  const refresh = []
  function apply(fixtures, mode) {
    for (const f of fixtures) lights.setMode(f.id, mode)
    sync()
  }
  function sync() {
    for (const update of refresh) update()
  }
  for (const room of cfg.rooms) {
    const fixtures = cfg.fixtures.filter(f => f.room === room.id)
    if (!fixtures.length) continue
    const row = document.createElement('div')
    const label = document.createElement('span'), mixed = document.createElement('small')
    label.textContent = room.label ?? room.id.replace(/[_-]/g, ' ').replace(/^./, c => c.toUpperCase())
    row.setAttribute('role', 'group')
    row.setAttribute('aria-label', label.textContent)
    row.dataset.room = room.id
    mixed.textContent = 'Mixed'
    label.append(mixed)
    row.append(label)
    const buttons = ['On', 'Off', 'Auto'].map(mode => {
      const button = document.createElement('button')
      button.textContent = mode
      button.onclick = () => apply(fixtures, mode)
      row.append(button)
      return button
    })
    rows.append(row)
    refresh.push(() => {
      const mode = lights.mode(fixtures[0].id)
      mixed.hidden = fixtures.every(f => lights.mode(f.id) === mode)
      for (const button of buttons)
        button.setAttribute('aria-pressed', String(mixed.hidden && button.textContent === mode))
    })
  }
  get('roomLights').hidden = !refresh.length
  get('auto').onclick = () => apply(cfg.fixtures, 'Auto')
  get('menu').addEventListener('click', sync)
  sync()
}

export function hud(cfg, view, sound, flash) {
  const get = (id) => document.getElementById(id)
  const sheet = get('sheet'), quality = get('quality')
  document.body.classList.toggle('touch', view.isTouchDevice)
  get('time').value = cfg.time
  get('menu').onclick = () => {
    show(false)
    sheet.showModal()
  }
  function syncQuality() {
    quality.value = view.quality.mode
    const canvas = view.gl.domElement
    const prefix = quality.value === 'Auto' ? view.quality.current.name + ' · ' : ''
    get('tier').value = prefix + canvas.width + '×' + canvas.height
    for (const key of ['gtao', 'bloom']) get(key).checked = view.settings[key]
  }
  quality.onchange = () => {
    view.quality.choose(quality.value)
    syncQuality()
  }
  for (const key of ['grain', 'vignette']) {
    const uniform = view.settings[key]
    get(key).value = uniform.value
    get(key).oninput = (e) => (uniform.value = +e.target.value)
  }
  for (const key of ['gtao', 'bloom'])
    get(key).onchange = (e) => (view.settings[key] = e.target.checked)
  get('mute').onclick = () => sound.onMute()
  get('torch').onclick = () => {
    flash.visible = !flash.visible
    get('torch').setAttribute('aria-pressed', String(flash.visible))
  }

  const transport = get('nowPlaying'), drawer = get('playlist'), trigger = get('playlistToggle')
  const tape = get('tape'), picker = get('picker')
  const playlists = cfg.audio.playlists ?? []
  transport.hidden = get('trackKeys').hidden = picker.parentElement.hidden =
    get('musicVolume').parentElement.hidden = !playlists.length
  tape.parentElement.hidden = playlists.length < 2
  for (const list of playlists) tape.add(new Option(list.title, list.id))
  tape.onchange = () => {
    sound.selectPlaylist(tape.value)
    get.sync(sound.musicState())
  }
  picker.onchange = () => sound.onMusicControl(picker.selectedIndex)
  for (const [id, command] of Object.entries({ prevMusic: 'prev', playMusic: 'toggle', nextMusic: 'next' }))
    get(id).onclick = () => sound.onMusicControl(command)

  function reveal() {
    if (!drawer.hidden) drawer.children[picker.selectedIndex]?.scrollIntoView({ block: 'nearest' })
  }
  function show(open) {
    drawer.hidden = !open
    trigger.setAttribute('aria-expanded', String(open))
    reveal()
  }
  trigger.onclick = () => show(drawer.hidden)
  function loadTape(id) {
    tape.value = id
    drawer.replaceChildren()
    picker.replaceChildren()
    playlists[tape.selectedIndex].tracks.forEach(({ title }, index) => {
      picker.add(new Option(title))
      const row = document.createElement('button')
      row.textContent = title
      row.onclick = () => {
        sound.onMusicControl(index)
        show(false)
        trigger.focus({ preventScroll: true })
      }
      drawer.append(row)
    })
  }

  for (const panel of [transport, sheet, get('quick')])
    for (const type of ['wheel', 'pointerdown', 'pointermove', 'pointerup', 'touchstart', 'touchmove', 'touchend'])
      panel.addEventListener(type, (e) => e.stopPropagation(), { passive: true })
  function outside(e) {
    if (!drawer.hidden && !transport.contains(e.target)) show(false)
  }
  document.addEventListener('pointerdown', outside, true)
  document.addEventListener('click', outside, true)
  document.addEventListener('pointerlockchange', () => {
    if (document.pointerLockElement) show(false)
  })

  const volumes = ['volume', 'ambienceVolume', 'musicVolume']
  function syncVolume(key, value) {
    const slider = get(key)
    slider.value = value
    slider.previousElementSibling.value = Math.round(value * 100) + '%'
    if (key === 'musicVolume') get('pillVolume').value = value
  }
  for (const [key, set] of Object.entries({
    volume: sound.setVolume, ambienceVolume: sound.setAmbienceVolume, musicVolume: sound.onMusicVolume,
  })) {
    get(key).oninput = (e) => {
      set(+e.target.value)
      syncVolume(key, +e.target.value)
    }
  }
  get('pillVolume').oninput = get('musicVolume').oninput

  let previous = {}, tier, width, height
  get.sync = (state) => {
    const canvas = view.gl.domElement
    if (tier !== view.quality.current || width !== canvas.width || height !== canvas.height) {
      width = canvas.width
      height = canvas.height
      tier = view.quality.current
      syncQuality()
    }
    const { playlist, track, playing, muted } = state
    if (playlist !== previous.playlist) loadTape(playlist)
    if (playlists.length && (playlist !== previous.playlist || track !== previous.track)) {
      picker.selectedIndex = track
      get('piece').textContent = picker.options[track].text
      drawer.children[previous.track]?.removeAttribute('aria-current')
      drawer.children[track].setAttribute('aria-current', 'true')
      reveal()
    }
    for (const key of volumes) if (state[key] !== previous[key]) syncVolume(key, state[key])
    if (playing !== previous.playing) {
      get('playMusic').textContent = playing ? '❚❚' : '▶'
      get('playMusic').setAttribute('aria-label', playing ? 'Pause music' : 'Play music')
    }
    if (muted !== previous.muted) get('mute').textContent = muted ? 'Unmute' : 'Mute'
    previous = state
  }

  const shortcuts = { KeyM: 'mute', KeyL: 'torch' }
  if (playlists.length) Object.assign(shortcuts, { KeyJ: 'prevMusic', KeyK: 'nextMusic', KeyN: 'nextMusic' })
  addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.repeat || e.altKey || e.ctrlKey || e.metaKey ||
        document.querySelector('dialog[open]') || e.target.isContentEditable) return
    if (e.code === 'Escape' && !drawer.hidden) {
      show(false)
      trigger.focus({ preventScroll: true })
    }
    if (shortcuts[e.code]) get(shortcuts[e.code]).click()
  })
  return get
}
