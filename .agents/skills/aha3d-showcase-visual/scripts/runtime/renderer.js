import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js'
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js'
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'
import { adaptiveQuality } from '../../../aha3d-showcase-perf/scripts/runtime/adaptive_quality.js'
import { upscaleGLSL, upscaleSharpness } from '../../../aha3d-showcase-perf/scripts/runtime/render_perf.js'
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js'
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js'

// Three r180 restores this cache immediately after its depth and normal pass.
class ContactAO extends GTAOPass {
  _overrideVisibility() {
    this.scene.traverseVisible((o) => {
      const m = o.material
      if (o.isReflector || o.isPoints || o.isLine || o.isLine2 || o.userData.exterior ||
          (o.isMesh && (o.userData.glass || m.transparent || m.transmission ||
            !m.depthWrite || !o.geometry.hasAttribute('normal')))) {
        this._visibilityCache.push(o)
        o.visible = false
      }
    })
  }
}

const vertexShader = 'varying vec2 v; void main(){v=uv;gl_Position=vec4(position.xy,0.,1.);}'

// Threshold in linear HDR, then gather five radii from the hardware mip chain.
function mipBloom(strength) {
  const hdr = { type: T.HalfFloatType, depthBuffer: false }
  const bright = new T.WebGLRenderTarget(1, 1, {
    ...hdr, generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter,
  })
  const glow = new T.WebGLRenderTarget(1, 1, hdr)
  const source = { value: null }
  const extract = new FullScreenQuad(new T.ShaderMaterial({
    vertexShader, uniforms: { source },
    fragmentShader: `
      varying vec2 v;
      uniform sampler2D source;
      void main(){
        vec3 c=texture2D(source,v).rgb;
        gl_FragColor=vec4(c*smoothstep(1.22,1.23,luminance(c)),1.);
      }`,
  }))
  const scatter = new FullScreenQuad(new T.ShaderMaterial({
    vertexShader, uniforms: { pyramid: { value: bright.texture }, strength: { value: strength } },
    fragmentShader: `
      varying vec2 v;
      uniform sampler2D pyramid;
      uniform float strength;
      vec3 tent(float lod){
        vec2 t=.5*exp2(lod)/vec2(textureSize(pyramid,0));
        vec2 u=vec2(t.x,-t.y);
        return .25*(textureLod(pyramid,v+t,lod).rgb+textureLod(pyramid,v-t,lod).rgb+
                    textureLod(pyramid,v+u,lod).rgb+textureLod(pyramid,v-u,lod).rgb);
      }
      void main(){
        vec3 sum=.68*tent(1.)+.64*tent(2.8)+.60*tent(4.3)+.56*tent(5.6)+.52*tent(6.9);
        gl_FragColor=vec4(strength*sum,1.);
      }`,
  }))
  return (gl, frame) => {
    bright.setSize(Math.ceil(frame.width / 4), Math.ceil(frame.height / 4))
    glow.setSize(bright.width, bright.height)
    source.value = frame.texture
    gl.setRenderTarget(bright)
    extract.render(gl)
    gl.setRenderTarget(glow)
    scatter.render(gl)
    return glow.texture
  }
}

export function renderer(canvas, camera, cfg) {
  const isAppleTouch = /iP(hone|ad|od)/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
  const isTouchDevice = isAppleTouch || matchMedia('(pointer: coarse)').matches ||
    /Android/i.test(navigator.userAgent)
  const gl = new T.WebGLRenderer({ canvas, powerPreference: isTouchDevice ? 'default' : 'high-performance' })
  // Layer 1 is visible to the player but excluded from virtual mirror cameras.
  camera.layers.enable(1)
  gl.toneMapping = T.AgXToneMapping
  gl.shadowMap.enabled = true
  gl.shadowMap.type = T.PCFSoftShadowMap
  gl.shadowMap.autoUpdate = false
  gl.shadowMap.needsUpdate = true

  const ktx = new KTX2Loader().setTranscoderPath('assets/basis/').detectSupport(gl)
  const draco = new DRACOLoader().setDecoderPath('assets/draco/')
  const loader = new GLTFLoader().setKTX2Loader(ktx).setDRACOLoader(draco)
    .setMeshoptDecoder(MeshoptDecoder)
  function disposeLoaders() {
    draco.dispose()
    ktx.dispose()
  }

  const ctx = gl.getContext()
  const supported = ctx.getInternalformatParameter(ctx.RENDERBUFFER, ctx.RGBA16F, ctx.SAMPLES)
  const quality = adaptiveQuality(gl, isTouchDevice, cfg, resize, isAppleTouch)
  const target = new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType })
  const shaded = new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType, depthBuffer: false })
  const bloom = mipBloom(cfg.bloom ?? 0.012), glow = { value: null }
  const grain = { value: 0.009 }, vignette = { value: 0.16 }
  const texSize = { value: new T.Vector2(1, 1) }, sharpness = { value: 0 }
  const settings = { grain, vignette, gtao: false, bloom: true }
  const frame = { value: target.texture }
  const quad = new FullScreenQuad(
    new T.ShaderMaterial({
      uniforms: { grain, vignette, frame, glow, texSize, sharpness }, vertexShader,
      fragmentShader: `
 varying vec2 v;
 uniform sampler2D frame,glow;
 uniform vec2 texSize;
 uniform float grain,vignette,sharpness;
 ${upscaleGLSL}
 void main(){
 vec2 d=v-.5;
 vec3 rgb=sampleUpscaled(frame,v,texSize,sharpness)+texture2D(glow,v).rgb;
 gl_FragColor=vec4(rgb*(1.-vignette*dot(d,d)),1.);
 #include <tonemapping_fragment>
 #include <colorspace_fragment>
 gl_FragColor.rgb+=grain*(fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))))-.5);
 }`,
    }),
  )

  let ao
  function passSize() {
    const divisor = tier === 'Ultra' && !isTouchDevice ? 1 : 2
    return [Math.ceil(target.width / divisor), Math.ceil(target.height / divisor)]
  }
  let tier
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight
    if (!w || !h) return
    const next = quality.current
    if (next.name !== tier) {
      tier = next.name
      // Every room loads baked GI. Keep an explicit Contact AO choice across tier changes.
      const bakedAO = cfg.bakedAO ?? true
      settings.gtao = settings.contactOverride ?? (!!next.ao && !bakedAO)
      settings.bloom = next.bloom
      ao?.dispose()
      ao = null
    }
    const msaa = tier === 'Medium' && quality.scaled ? 0 : next.msaa
    const samples = [4, 2].find(n => n <= msaa && supported.includes(n)) ?? 0
    if (target.samples !== samples) {
      target.dispose()
      target.samples = samples
    }
    const r = quality.ratio(w, h), rw = Math.max(1, Math.round(w * r)), rh = Math.max(1, Math.round(h * r))
    gl.setDrawingBufferSize(w, h, quality.outputRatio(w, h))
    target.setSize(rw, rh)
    shaded.setSize(rw, rh)
    texSize.value.set(rw, rh)
    sharpness.value = upscaleSharpness(canvas.width, rw)
    ao?.setSize(...passSize())
    camera.aspect = w / h
    camera.updateProjectionMatrix()
  }
  resize()
  let resizeTimer
  new ResizeObserver(() => {
    clearTimeout(resizeTimer)
    resizeTimer = setTimeout(resize, isTouchDevice ? 160 : 0)
  }).observe(canvas)

  // Reserve the resident probes first. Share the remaining mip budget across streamed rooms.
  const budget = cfg.textureBudget ?? (isTouchDevice ? 136000000 : 640000000)
  const budgetPerRoom = budget / cfg.rooms.length
  // All neighboring cube UV maps share the shader's mip layout.
  const probeCount = cfg.rooms.reduce((n, room) => n + (room.probeFixture ? 2 : 1), 0)
  const high = quality.current.aniso >= 8
  const bptc = gl.extensions.has('EXT_texture_compression_bptc')
  // Both room atlases arrive as decoded WebP. Budget full RGBA mip chains even on BC7 devices.
  const caps = isTouchDevice ? { base: 1024, day: 1024, detail: 1024, light: 512, pbr: 512 }
    : { base: 2048, day: high ? 3072 : 2048, detail: 1024, light: 768, pbr: high ? (bptc ? 2048 : 1536) : 1280 }
  let probeBytes = 0, surfaceBytes = 0
  function fitProbe(hdr) {
    // Reserve at most a quarter for the 3×4 half-float PMREM layout.
    const image = hdr.image
    while (image.width > 64 &&
           3 * Math.max(image.width / 4, 112) * image.width * 8 > budget / (4 * probeCount)) {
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
    let estimate = 0, compressed = 0
    for (const [tex, role] of textures) {
      const cap = Math.min(gl.capabilities.maxTextureSize, caps[role])
      if (tex.isCompressedTexture) {
        if (role === 'detail') {
          while (tex.mipmaps.length > 1 && Math.max(tex.image.width, tex.image.height) > cap) {
            tex.mipmaps.shift()
            const { width, height } = tex.mipmaps[0]
            tex.image = { width, height }
          }
        }
        compressed += tex.mipmaps.reduce((n, mip) => n + mip.data.byteLength, 0)
        continue
      }
      const { width, height } = tex.image
      const ratio = Math.min(1, cap / Math.max(width, height))
      limits.set(tex, ratio)
      estimate += width * height * ratio ** 2 * 4 * 4 / 3
    }
    surfaceBytes += compressed
    const share = budgetPerRoom - compressed - probeBytes / cfg.rooms.length
    const scale = Math.min(1, Math.sqrt(Math.max(0, share) / Math.max(1, estimate)))
    for (const [tex, ratio] of limits) {
      const { width, height } = tex.image
      const factor = ratio * scale
      if (factor < 1) {
        const c = document.createElement('canvas')
        c.width = Math.max(1, Math.floor(width * factor))
        c.height = Math.max(1, Math.floor(height * factor))
        const context = c.getContext('2d')
        context.imageSmoothingQuality = 'high'
        context.drawImage(tex.image, 0, 0, c.width, c.height)
        tex.image = c
      }
      tex.anisotropy = Math.min(quality.current.aniso, gl.capabilities.getMaxAnisotropy())
      surfaceBytes += tex.image.width * tex.image.height * 4 * 4 / 3
    }
  }

  function compileRoom(scene) {
    const previous = gl.getRenderTarget()
    gl.setRenderTarget(target)
    try {
      return gl.compileAsync(scene, camera)
    } finally {
      gl.setRenderTarget(previous)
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
        const samples = quality.current.ao || 8
        ao.updateGtaoMaterial({ radius: 0.26, distanceExponent: 1.9, thickness: 0.5,
          scale: 1, distanceFallOff: 1, screenSpaceRadius: false, samples })
        ao.updatePdMaterial({ lumaPhi: 9, depthPhi: 2, normalPhi: 3,
          radius: isTouchDevice ? 4 : 7, rings: 2, samples })
      }
      view.lod.auxiliary(() => ao.render(gl, shaded, target), false)
    }
    const output = settings.gtao ? shaded : target
    glow.value = settings.bloom ? bloom(gl, output) : null
    frame.value = output.texture
    gl.setRenderTarget(null)
    quad.render(gl)
  }
  const view = { gl, settings, render, compileRoom, reflectionVersion: 0, fitProbe, countProbe, fitRoom, isTouchDevice, isAppleTouch,
    quality, resize, loader, disposeLoaders, get samples() { return target.samples },
    textureBytes: () => Math.ceil(probeBytes + surfaceBytes) }
  return view
}
