function modal(name, label, markup) {
  const dialog = document.createElement('dialog')
  dialog.className = name
  dialog.setAttribute('aria-label', label)
  dialog.innerHTML = markup
  dialog.addEventListener('close', () => document.getElementById('room').focus({ preventScroll: true }))
  document.body.append(dialog)
  return dialog
}

function walkthrough(cfg, get, touch) {
  const music = !get('nowPlaying').hidden
  const steps = [
    ['Move and look', null, touch ? 'Walk with your left thumb. Drag on the right to look around.'
      : 'Click the view to look around. Walk with WASD. Escape releases the cursor.',
      'M12 8h136v64H12Z M80 8v64 M45 22v36m-18-18h36 M35 32l10-10 10 10 M96 51q8-28 38-22l-8-9m8 9-10 7'],
    ['Light', 'time', touch ? 'Drag the time slider from day to night.'
      : 'Q and E step through Afternoon, Golden Hour and Evening. R toggles the flashlight.',
      'M30 12v6m0 22v6M13 29h6m22 0h6 M22 29a8 8 0 1 0 16 0 8 8 0 1 0-16 0 M126 14a15 15 0 1 0 17 21 15 15 0 0 1-17-21Z M15 61h59m12 0h59 M74 61a6 6 0 1 0 12 0 6 6 0 1 0-12 0'],
    ['Interact', touch ? 'menu' : 'keys', touch ? 'Tap a nearby object to use it. Drag to rotate an inspected object.'
      : 'Click or aim and press F. Space stands up. T starts a tour, 1–7 select views and H hides the HUD.',
      'M55 23l25-14 25 14v29L80 66 55 52Z M55 23l25 14 25-14M80 37v29 M46 37c-66 42 135 42 68 0l3 10m-3-10 11 1'],
    ['Sound', music ? 'nowPlaying' : 'menu', music
      ? (touch ? 'Tap the track title for the playlist. Adjust levels in Settings.'
        : 'Open the track title for the playlist. J goes back, K or N skips ahead and M mutes.')
      : 'Open Menu to balance the master volume and ambience.',
      'M38 30h14l20-17v54L52 50H38Z M84 31q10 9 0 18 M94 23q19 17 0 34 M104 15q28 25 0 50'],
  ]
  const guide = modal('tour', 'Walkthrough', `
    <div inert></div><section>
      <svg viewBox="0 0 160 80" aria-hidden="true"><path/></svg>
      <div aria-live="polite"><h2></h2><p></p></div>
      <button>Back</button> <button autofocus>Next</button> <button>Close</button>
    </section>`)
  const [back, next, close] = guide.querySelectorAll('button')
  const spot = guide.firstElementChild
  let index
  function position() {
    const id = steps[index][1]
    let rect = id && get(id).getBoundingClientRect()
    if (id && !rect.width) rect = get('menu').getBoundingClientRect()
    spot.hidden = !rect?.width
    if (spot.hidden) return
    Object.assign(spot.style, {
      left: rect.left - 6 + 'px', top: rect.top - 6 + 'px',
      width: rect.width + 12 + 'px', height: rect.height + 12 + 'px',
    })
    guide.classList.toggle('above', rect.top > innerHeight / 2)
  }
  function show(i) {
    if (i === steps.length) return guide.close()
    index = Math.max(0, i)
    const [title, , text, path] = steps[index]
    guide.querySelector('path').setAttribute('d', path)
    guide.querySelector('h2').textContent = title + ' · ' + (index + 1) + ' / ' + steps.length
    guide.querySelector('p').textContent = cfg.guide?.[index] ?? text
    back.disabled = !index
    next.textContent = index === steps.length - 1 ? 'Done' : 'Next'
    position()
  }
  back.onclick = () => show(index - 1)
  next.onclick = () => show(index + 1)
  close.onclick = () => guide.close()
  guide.onkeydown = e => {
    if (e.key === 'ArrowLeft') back.click()
    if (e.key === 'ArrowRight') next.click()
  }
  guide.onclose = () => removeEventListener('resize', position)
  return () => {
    get('settings').close()
    if (document.pointerLockElement) document.exitPointerLock()
    guide.showModal()
    show(0)
    addEventListener('resize', position)
  }
}

export function switcher(cfg, get, touch) {
  get('guideBtn').onclick = walkthrough(cfg, get, touch)
  addEventListener('keydown', e => {
    if (e.key === '?' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey &&
        !document.querySelector('dialog[open], body.screenFocus, #loader') &&
        !e.target.isContentEditable && !e.target.matches?.('input,textarea,select')) get('guideBtn').click()
  })
  const scenes = cfg.scenes
  if (!scenes?.length) return
  const picker = modal('spaces', 'Choose a scene', `
    <img alt="" inert>
    <section>
      <div><h1>Choose a scene</h1><div role="group" aria-label="Scenes"></div></div>
      <div><div aria-live="polite"><h2></h2><p></p></div>
        <button>Enter scene →</button> <button>Close</button>
      </div>
    </section>`)
  const list = picker.querySelector('[role=group]')
  const [enter, close] = picker.querySelectorAll('button')
  const here = location.pathname.replace(/index\.html$/, '')
  const paths = scenes.map(item => new URL(item.path, document.baseURI))
  const home = paths.findIndex(url => url.pathname.replace(/index\.html$/, '') === here)
  let selected
  function preview(i) {
    const scene = scenes[i], previous = selected
    list.children[selected]?.setAttribute('aria-pressed', 'false')
    list.children[i].setAttribute('aria-pressed', 'true')
    selected = i
    if (selected !== previous) picker.querySelector('img').src = scene.preview
    picker.querySelector('h2').textContent = scene.title
    picker.querySelector('p').textContent = scene.highlights ?? ''
  }
  scenes.forEach((item, i) => {
    const button = document.createElement('button')
    button.textContent = item.title
    button.setAttribute('aria-pressed', 'false')
    button.onfocus = button.onclick = () => preview(i)
    button.onpointerenter = e => { if (e.pointerType === 'mouse') preview(i) }
    list.append(button)
  })
  picker.onkeydown = e => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
    e.preventDefault()
    preview((selected + (e.key === 'ArrowDown' ? 1 : -1) + scenes.length) % scenes.length)
    list.children[selected].focus()
  }
  enter.onclick = () => {
    if (selected === home) return picker.close()
    const url = paths[selected]
    if (url.protocol !== 'https:' && url.protocol !== 'http:') return
    url.searchParams.set('enter', '1')
    location.assign(url)
  }
  close.onclick = () => picker.close()
  picker.id = 'sceneSwitcher'
  picker.onclose = () => get('scenesBtn').setAttribute('aria-expanded', false)
  get('scenesBtn').hidden = false
  get('scenesBtn').onclick = () => {
    get('settings').close()
    preview(Math.max(0, home))
    get('scenesBtn').setAttribute('aria-expanded', true)
    picker.showModal()
    list.children[selected].focus()
  }
  const query = new URLSearchParams(location.search)
  if (!query.has('enter') && !query.has('qa')) get('scenesBtn').click()
}
