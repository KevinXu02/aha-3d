export function hud(cfg, view, events, flash) {
  const get = (id) => document.getElementById(id)
  document.body.classList.toggle('touch', view.isTouchDevice)
  get('time').value = cfg.time
  for (const key of ['grain', 'vignette']) {
    const uniform = view.settings[key]
    get(key).value = uniform.value
    get(key).oninput = (e) => (uniform.value = +e.target.value)
  }
  get('gtao').checked = view.settings.gtao
  get('gtao').onchange = (e) => (view.settings.gtao = e.target.checked)
  get('menu').onclick = () => get('sheet').toggleAttribute('hidden')
  get('mute').onclick = () => events.onMute()
  get('torch').onclick = () => (flash.visible = !flash.visible)
  for (const [id, command] of Object.entries({ prevMusic: 'prev', playMusic: 'toggle', nextMusic: 'next' }))
    get(id).onclick = () => events.onMusicControl(command)

  const sliders = [get('pillVolume'), get('musicVolume')]
  for (const slider of sliders) {
    slider.oninput = () => {
      for (const other of sliders) other.value = slider.value
      events.onMusicVolume(+slider.value)
    }
  }
  get('volume').oninput = (e) => events.setVolume(+e.target.value)
  get('ambienceVolume').oninput = (e) => events.setAmbienceVolume(+e.target.value)

  const playlist = cfg.audio.playlist
  const pill = get('nowPlaying'), drawer = get('playlist'), trigger = get('playlistToggle')
  const picker = get('picker')
  pill.hidden = picker.parentElement.hidden = get('musicVolume').parentElement.hidden = !playlist.length
  function reveal() {
    if (!drawer.hidden) drawer.children[picker.selectedIndex]?.scrollIntoView({ block: 'nearest' })
  }
  function show(open) {
    drawer.hidden = !open
    trigger.setAttribute('aria-expanded', String(open))
    if (open) get('sheet').hidden = true
    reveal()
  }
  trigger.onclick = () => show(drawer.hidden)
  picker.onchange = () => events.onMusicControl(picker.selectedIndex)
  playlist.forEach(({ title }, index) => {
    picker.add(new Option(title))
    const row = document.createElement('button')
    row.textContent = title
    row.onclick = () => {
      events.onMusicControl(index)
      show(false)
      trigger.focus({ preventScroll: true })
    }
    drawer.append(row)
  })
  for (const panel of [pill, get('sheet')])
    for (const type of ['wheel', 'pointerdown', 'pointermove', 'pointerup', 'touchstart', 'touchmove', 'touchend'])
      panel.addEventListener(type, (e) => e.stopPropagation(), { passive: true })
  function outside(e) {
    if (!drawer.hidden && !pill.contains(e.target)) show(false)
  }
  document.addEventListener('pointerdown', outside, true)
  document.addEventListener('click', outside, true)
  document.addEventListener('pointerlockchange', () => {
    if (document.pointerLockElement) show(false)
  })
  let previous = {}
  get.sync = (state) => {
    const { track, playing, musicVolume, muted } = state
    if (playlist.length && track !== previous.track) {
      get('piece').textContent = playlist[track].title
      picker.selectedIndex = track
      drawer.children[previous.track]?.removeAttribute('aria-current')
      drawer.children[track].setAttribute('aria-current', 'true')
      reveal()
    }
    if (state.volume !== previous.volume) get('volume').value = state.volume
    if (state.ambienceVolume !== previous.ambienceVolume) {
      get('ambienceVolume').value = state.ambienceVolume
      get('ambiencePercent').value = Math.round(state.ambienceVolume * 100) + '%'
    }
    if (playing !== previous.playing) {
      get('playMusic').textContent = playing ? '❚❚' : '▶'
      get('playMusic').setAttribute('aria-label', playing ? 'Pause music' : 'Play music')
    }
    if (musicVolume !== previous.musicVolume)
      for (const slider of sliders) slider.value = musicVolume
    if (muted !== previous.muted) get('mute').textContent = muted ? 'Unmute' : 'Mute'
    previous = state
  }
  addEventListener('keydown', (e) => {
    if (e.repeat || e.altKey || e.ctrlKey || e.metaKey) return
    if (e.code === 'Escape') {
      get('sheet').hidden = true
      if (!drawer.hidden) {
        show(false)
        trigger.focus({ preventScroll: true })
      }
    }
    if (e.code === 'KeyM') get('mute').click()
    if (e.code === 'KeyL') get('torch').click()
    if (e.code === 'KeyN' && playlist.length) get('nextMusic').click()
  })
  return get
}
