import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'

// Reuse geometry and textures. Only the stage owns the new materials and optional AO.
function studioMaterial(source, ao) {
  const m = source.isMeshStandardMaterial ? source.clone() : new T.MeshStandardMaterial({
    color: source.color, map: source.map, side: source.side, vertexColors: source.vertexColors,
  })
  if (!m.map && source.lightMap) {
    m.map = source.lightMap
    m.color.set(0xffffff)
  }
  m.lightMap = null
  m.envMapIntensity = 0.65
  m.emissiveIntensity = 1
  if (ao) m.aoMap = ao
  return m
}

export function inspection(gl, room, sound) {
  const dialog = document.createElement('dialog')
  dialog.className = 'studio'
  dialog.innerHTML = `
    <div tabindex="0" role="group" aria-label="Orbit with arrow keys. Zoom with plus and minus."></div>
    <section><h2></h2><p></p>
      <button>Insert and play</button> <button autofocus>Close</button>
    </section>`
  document.body.append(dialog)
  const orbit = dialog.firstElementChild
  const [insert, close] = dialog.querySelectorAll('button')
  const stage = new T.Scene(), pivot = new T.Group(), camera = new T.PerspectiveCamera(36, 1, 0.01, 30)
  stage.background = new T.Color(0x29292c)
  const key = new T.DirectionalLight(0xfff3df, 2.2)
  const rim = new T.DirectionalLight(0xdae8ff, 1.1)
  const fill = new T.DirectionalLight(0xf2f0eb, 0.5)
  key.position.set(-2, 3, 3)
  rim.position.set(3, 2, -3)
  fill.position.set(2, -1, 2)
  key.castShadow = true
  key.shadow.mapSize.set(1024, 1024)
  Object.assign(key.shadow.camera, { left: -1.05, right: 1.05, top: 1.05, bottom: -1.05, near: 3, far: 6 })
  key.shadow.camera.updateProjectionMatrix()
  Object.assign(key.shadow, { bias: -0.0003, normalBias: 0.002 })
  stage.add(pivot, key, rim, fill, new T.HemisphereLight(0xffffff, 0x626167, 0.6))

  let controls, ao, dirty, width, height, shadowDirty
  const invalidate = () => { dirty = true }
  function open(group, p) {
    if (dialog.open) return
    const title = p.title ?? p.id
    dialog.setAttribute('aria-label', title)
    dialog.querySelector('h2').textContent = title
    dialog.querySelector('p').textContent = p.caption ?? ''
    insert.hidden = !p.playlist
    insert.onclick = () => {
      if (p.clip) sound.onInteract(p.clip, group, p)
      sound.selectPlaylist(p.playlist)
      dialog.close()
    }
    if (p.aoMap) {
      ao = new T.TextureLoader().load(p.aoMap, invalidate)
      ao.flipY = false
      ao.channel = 1
    }
    stage.environment = room.environment
    group.updateWorldMatrix(true, true)
    const model = new T.Group()
    group.traverseVisible(node => {
      if (!node.isMesh) return
      const make = m => studioMaterial(m, ao)
      const m = Array.isArray(node.material) ? node.material.map(make) : make(node.material)
      const mesh = new T.Mesh(node.geometry, m)
      mesh.matrixAutoUpdate = false
      mesh.matrix.copy(node.matrixWorld)
      mesh.castShadow = mesh.receiveShadow = true
      model.add(mesh)
    })
    const sphere = new T.Box3().setFromObject(model).getBoundingSphere(new T.Sphere())
    model.position.copy(sphere.center).negate()
    pivot.scale.setScalar(1 / Math.max(sphere.radius, 1e-6))
    pivot.add(model)
    if (document.pointerLockElement) document.exitPointerLock()
    dialog.showModal()
    camera.position.set(0, 0.5, 3.8)
    controls = new OrbitControls(camera, orbit)
    Object.assign(controls, {
      enablePan: false, enableDamping: true, dampingFactor: 0.14, minDistance: 1.3, maxDistance: 9,
    })
    controls.addEventListener('change', invalidate)
    dirty = shadowDirty = true
  }
  close.onclick = () => dialog.close()
  dialog.onclose = () => {
    controls.dispose()
    pivot.traverse(o => {
      if (o.isMesh) for (const m of [o.material].flat()) m.dispose()
    })
    pivot.clear()
    ao?.dispose()
    ao = null
    if (document.activeElement === document.body) gl.domElement.focus({ preventScroll: true })
  }
  dialog.onkeydown = e => {
    const angle = new T.Spherical().setFromVector3(camera.position)
    switch (e.key) {
      case 'ArrowLeft': angle.theta -= 0.15; break
      case 'ArrowRight': angle.theta += 0.15; break
      case 'ArrowUp': angle.phi -= 0.15; break
      case 'ArrowDown': angle.phi += 0.15; break
      case '+': case '=': angle.radius *= 0.9; break
      case '-': angle.radius *= 1.1; break
      default: return
    }
    e.preventDefault()
    camera.position.setFromSpherical(angle.makeSafe())
    controls.update()
  }

  const viewport = new T.Vector4()
  function draw(dt) {
    if (!dialog.open) return
    controls.update(dt)
    const canvas = gl.domElement
    const h = Math.round(canvas.height * orbit.clientHeight / canvas.clientHeight)
    if (!dirty && width === canvas.width && height === h) return
    dirty = false
    width = canvas.width
    height = h
    camera.aspect = width / height
    camera.zoom = Math.min(1, camera.aspect)
    camera.updateProjectionMatrix()
    const { toneMapping, toneMappingExposure, shadowMap } = gl
    const { enabled, autoUpdate, needsUpdate } = shadowMap
    gl.getViewport(viewport)
    const ratio = gl.getPixelRatio()
    try {
      gl.setViewport(0, (canvas.height - h) / ratio, width / ratio, h / ratio)
      gl.toneMapping = T.AgXToneMapping
      gl.toneMappingExposure = 1
      Object.assign(shadowMap, { enabled: true, autoUpdate: false, needsUpdate: shadowDirty })
      gl.render(stage, camera)
      shadowDirty = false
    } finally {
      gl.setViewport(viewport)
      Object.assign(shadowMap, { enabled, autoUpdate, needsUpdate })
      Object.assign(gl, { toneMapping, toneMappingExposure })
    }
  }
  return { open, draw, get active() { return dialog.open } }
}
