export function hud(cfg, view, sound, flash, player) {
  const get = (id) => document.getElementById(id)
  const sheet = get('settings'), quality = get('quality'), canvas = get('room')
  document.body.classList.toggle('touch', view.isTouchDevice)
  const slider = get('time'), icons = [...get('presets').querySelectorAll('button')]
  let tween
  slider.value = cfg.time
  slider.oninput = () => { tween = null }
  const moods = icons.map((icon, i) => {
    const button = document.createElement('button')
    button.textContent = icon.title
    icon.onclick = button.onclick = () => { tween = { from: +slider.value, to: i / 2, elapsed: 0 } }
    get('moods').append(button)
    return button
  })
  function step(direction) {
    const x = (tween?.to ?? +slider.value) * 2
    const i = (direction > 0 ? Math.floor(x) : Math.ceil(x)) + direction
    moods[(i + 3) % 3].click()
  }
  let displayed
  get.updateMood = dt => {
    if (tween) {
      const u = Math.min(1, (tween.elapsed += dt) / 0.65)
      slider.value = tween.from + (tween.to - tween.from) * u * u * (3 - 2 * u)
      if (u === 1) tween = null
    }
    const t = +slider.value
    if (displayed !== t) {
      displayed = t
      icons.forEach((icon, i) => {
        for (const button of [icon, moods[i]]) button.setAttribute('aria-pressed', t === i / 2)
      })
    }
    return t
  }
  const modes = [...get('modes').children]
  for (const button of modes) button.onclick = () => {
    player.setMode(button.id)
    sheet.close()
  }
  player.viewpoints.forEach(({ title }, i) => {
    const button = document.createElement('button')
    button.textContent = (i + 1) + ' · ' + title
    button.onclick = () => {
      if (player.visit(i)) {
        player.setMode('walk')
        sheet.close()
      }
    }
    get('views').append(button)
  })
  function focusRoom() {
    if (!document.querySelector('dialog[open], body.screenFocus')) canvas.focus({ preventScroll: true })
  }
  sheet.onclose = () => {
    get('menu').setAttribute('aria-expanded', false)
    focusRoom()
  }
  get('menu').onclick = () => {
    show(false)
    get('menu').setAttribute('aria-expanded', true)
    for (const button of modes) button.setAttribute('aria-pressed', button.id === player.mode)
    sheet.showModal()
  }
  function syncQuality() {
    quality.value = view.quality.mode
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
  get('gtao').onchange = e => { view.settings.gtao = view.settings.contactOverride = e.target.checked }
  get('bloom').onchange = e => { view.settings.bloom = e.target.checked }
  get('mute').onclick = () => sound.onMute()
  get('flash').onclick = get('torch').onclick = () => {
    flash.visible = !flash.visible
    for (const id of ['flash', 'torch']) get(id).setAttribute('aria-pressed', flash.visible)
  }

  const transport = get('nowPlaying'), drawer = get('playlist'), trigger = get('playlistToggle')
  const tape = get('tape'), picker = get('picker')
  const playlists = cfg.audio.playlists ?? []
  transport.hidden = get('musicSettings').hidden =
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
        focusRoom()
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
    if (muted !== previous.muted) {
      get('mute').setAttribute('aria-pressed', muted)
      get('mute').title = muted ? 'Unmute (M)' : 'Mute (M)'
    }
    previous = state
  }

  // Pointer controls must release Space to the room. Preserve keyboard navigation.
  document.addEventListener('click', e => {
    if (e.detail && e.target.closest?.('#quick, #nowPlaying, #action, #torch')) focusRoom()
  })
  const shortcuts = { KeyM: 'mute', KeyR: 'flash', KeyF: 'action' }
  if (playlists.length) Object.assign(shortcuts, { KeyJ: 'prevMusic', KeyK: 'nextMusic', KeyN: 'nextMusic' })
  addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.isComposing || e.repeat || e.altKey || e.ctrlKey || e.metaKey ||
        document.querySelector('dialog[open], body.screenFocus, #loader') ||
        e.target.isContentEditable || e.target.matches?.('input,select,textarea')) return
    if (e.code === 'KeyQ' || e.code === 'KeyE') step(e.code === 'KeyE' ? 1 : -1)
    if (e.code === 'KeyH') {
      show(false)
      document.body.classList.toggle('nohud')
    }
    if (e.code === 'KeyT') get(player.mode === 'tour' ? 'walk' : 'tour').click()
    if (/^Digit[1-7]$/.test(e.code)) get('views').children[+e.code.at(-1) - 1]?.click()
    if (e.code === 'Escape' && drawer.hidden && player.mode !== 'walk') player.setMode('walk')
    if (e.code === 'Escape' && !drawer.hidden) {
      show(false)
      focusRoom()
    }
    if (shortcuts[e.code]) get(shortcuts[e.code]).click()
  })
  return get
}
