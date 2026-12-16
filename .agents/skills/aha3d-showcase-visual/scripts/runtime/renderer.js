import * as T from 'three'
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js'
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js'
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js'

// Three r180 restores this cache immediately after its depth and normal pass.
class ContactAO extends GTAOPass {
  _overrideVisibility() {
    this.scene.traverseVisible((o) => {
      const m = o.material
      if (o.isPoints || o.isLine || o.isLine2 || o.userData.exterior ||
          (o.isMesh && (o.userData.glass || m.transparent || m.transmission ||
            !m.depthWrite || !o.geometry.hasAttribute('normal')))) {
        this._visibilityCache.push(o)
        o.visible = false
      }
    })
  }
}

export function renderer(canvas, camera, cfg) {
  const isAppleTouch = /iP(hone|ad|od)/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
  const isTouchDevice = isAppleTouch || matchMedia('(pointer: coarse)').matches ||
    /Android/i.test(navigator.userAgent)
  const gl = new T.WebGLRenderer({ canvas, powerPreference: isTouchDevice ? 'default' : 'high-performance' })
  gl.toneMapping = T.AgXToneMapping
  gl.shadowMap.enabled = true
  gl.shadowMap.type = T.PCFSoftShadowMap
  gl.shadowMap.autoUpdate = false
  gl.shadowMap.needsUpdate = true

  const ctx = gl.getContext()
  const supported = ctx.getInternalformatParameter(ctx.RENDERBUFFER, ctx.RGBA16F, ctx.SAMPLES)
  const samples = !isTouchDevice && supported.includes(4) ? 4 : supported.includes(2) ? 2 : 0
  const target = new T.WebGLRenderTarget(1, 1, { samples, type: T.HalfFloatType })
  const shaded = new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType, depthBuffer: false })
  const bloom = new UnrealBloomPass(new T.Vector2(1, 1), 0.13, 0.4, 1.22)
  const grain = { value: 0.009 }, vignette = { value: 0.16 }
  const settings = { grain, vignette, gtao: !isTouchDevice }
  const frame = { value: target.texture }
  const quad = new FullScreenQuad(
    new T.ShaderMaterial({
      uniforms: { grain, vignette, frame },
      vertexShader: 'varying vec2 v; void main(){v=uv;gl_Position=vec4(position.xy,0.,1.);}',
      fragmentShader: `
 varying vec2 v;
 uniform sampler2D frame;
 uniform float grain,vignette;
 void main(){
 vec2 d=v-.5;
 gl_FragColor=vec4(texture2D(frame,v).rgb*(1.-vignette*dot(d,d)),1.);
 #include <tonemapping_fragment>
 #include <colorspace_fragment>
 gl_FragColor.rgb+=grain*(fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))))-.5);
 }`,
    }),
  )

  let ao
  function passSize() {
    const divisor = isTouchDevice ? 2 : 1
    return [Math.ceil(canvas.width / divisor), Math.ceil(canvas.height / divisor)]
  }
  function resize() {
    const w = innerWidth
    const h = innerHeight
    const budget = isTouchDevice ? 960000 : (cfg.pixelBudget ?? 5500000)
    const maxDpr = isTouchDevice ? 1.5 : 2
    gl.setPixelRatio(Math.min(devicePixelRatio, maxDpr, Math.sqrt(budget / (w * h))))
    gl.setSize(w, h, false)
    target.setSize(canvas.width, canvas.height)
    shaded.setSize(canvas.width, canvas.height)
    bloom.setSize(...passSize())
    ao?.setSize(...passSize())
    camera.aspect = w / h
    camera.updateProjectionMatrix()
  }
  resize()
  let resizeTimer
  addEventListener('resize', () => {
    if (!isTouchDevice) return resize()
    clearTimeout(resizeTimer)
    resizeTimer = setTimeout(resize, 160)
  })

  // Reserve the resident probes first. Share the remaining mip budget across streamed rooms.
  const budgetPerRoom = 136000000 / cfg.rooms.length
  let probeBytes = 0, surfaceBytes = 0
  function fitProbe(hdr) {
    if (!isTouchDevice) return
    // Reserve at most a quarter for the 3×4 half-float PMREM layout.
    const image = hdr.image
    while (image.width > 64 &&
           3 * Math.max(image.width / 4, 112) * image.width * 8 > budgetPerRoom / 4) {
      const width = Math.floor(image.width / 2), height = Math.floor(image.height / 2)
      const data = new image.data.constructor(width * height * 4)
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const src = (y * image.width + x) * 8
          const dst = (y * width + x) * 4
          for (let c = 0; c < 4; c++) data[dst + c] = image.data[src + c]
        }
      }
      Object.assign(image, { data, width, height })
    }
  }
  function countProbe(map) {
    probeBytes += map.image.width * map.image.height * 8
  }
  function fitRoom(textures) {
    const limits = new Map()
    let estimate = 0
    for (const [tex, mobileCap] of textures) {
      const { width, height } = tex.image
      const cap = Math.min(gl.capabilities.maxTextureSize, isTouchDevice ? mobileCap : Infinity)
      const ratio = Math.min(1, cap / Math.max(width, height))
      limits.set(tex, ratio)
      estimate += width * height * ratio ** 2 * 4 * 4 / 3
    }
    const share = budgetPerRoom - probeBytes / cfg.rooms.length
    const scale = isTouchDevice ? Math.min(1, Math.sqrt(Math.max(0, share) / estimate)) : 1
    for (const [tex, ratio] of limits) {
      const { width, height } = tex.image
      const factor = ratio * scale
      if (factor < 1) {
        const c = document.createElement('canvas')
        c.width = Math.max(1, Math.floor(width * factor))
        c.height = Math.max(1, Math.floor(height * factor))
        c.getContext('2d').drawImage(tex.image, 0, 0, c.width, c.height)
        tex.image = c
      }
      tex.anisotropy = Math.min(isTouchDevice ? 4 : 16, gl.capabilities.getMaxAnisotropy())
      surfaceBytes += tex.image.width * tex.image.height * 4 * 4 / 3
    }
  }

  function render(scene) {
    gl.setRenderTarget(target)
    gl.render(scene, camera)
    if (settings.gtao) {
      if (!ao) {
        ao = new ContactAO(scene, camera, ...passSize())
        ao.output = GTAOPass.OUTPUT.Default
        ao.blendIntensity = 0.4
        const samples = isTouchDevice ? 8 : 16
        ao.updateGtaoMaterial({ radius: 0.26, distanceExponent: 1.9, thickness: 0.5,
          scale: 1, distanceFallOff: 1, screenSpaceRadius: false, samples })
        ao.updatePdMaterial({ lumaPhi: 9, depthPhi: 2, normalPhi: 3,
          radius: isTouchDevice ? 4 : 7, rings: 2, samples })
      }
      ao.render(gl, shaded, target)
    }
    const output = settings.gtao ? shaded : target
    bloom.render(gl, null, output)
    frame.value = output.texture
    gl.setRenderTarget(null)
    quad.render(gl)
  }
  return { gl, settings, render, fitProbe, countProbe, fitRoom, isTouchDevice, isAppleTouch,
    samples, textureBytes: () => Math.ceil(probeBytes + surfaceBytes) }
}
