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
    for (const type of ['pointerdown', 'pointermove', 'pointerup', 'touchstart', 'touchmove', 'touchend'])
      slider.addEventListener(type, (e) => e.stopPropagation(), { passive: true })
  }

  const playlist = cfg.audio.playlist
  get('nowPlaying').hidden = !playlist.length
  get('musicVolume').parentElement.hidden = !playlist.length
  let previous = {}
  get.sync = (state) => {
    const { track, playing, musicVolume, muted } = state
    if (track !== previous.track) get('piece').textContent = playlist[track]?.title ?? ''
    if (playing !== previous.playing) {
      get('playMusic').textContent = playing ? '❚❚' : '▶'
      get('playMusic').setAttribute('aria-label', playing ? 'Pause music' : 'Play music')
    }
    if (musicVolume !== previous.musicVolume)
      for (const slider of sliders) slider.value = musicVolume
    if (muted !== previous.muted) get('mute').textContent = muted ? 'Unmute' : 'Mute'
    previous = state
  }
  get.sync(events.musicState())
  addEventListener('keydown', (e) => {
    if (e.repeat || e.altKey || e.ctrlKey || e.metaKey) return
    if (e.code === 'Escape') get('sheet').hidden = true
    if (e.code === 'KeyM') get('mute').click()
    if (e.code === 'KeyL') get('torch').click()
    if (e.code === 'KeyN' && playlist.length) get('nextMusic').click()
  })
  return get
}
