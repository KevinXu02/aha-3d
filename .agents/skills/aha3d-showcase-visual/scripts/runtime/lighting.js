import * as T from 'three'
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js'
import { addMirror } from './reflection.js'
import { atmosphere } from './time.js'

const vec = (a) => new T.Vector3(...a)
const literal = (a) => 'vec3(' + a.map((x) => x.toFixed(7)).join(',') + ')'
const uniform = (value) => ({ value })
// Intersect a world-space reflection ray with the room box.
const projection = `
vec3 boxRay(vec3 ray,vec3 lo,vec3 hi,vec3 center){
 vec3 p=clamp(worldAt,lo,hi);
 vec3 t=(mix(lo,hi,step(vec3(0.),ray))-p)/(ray+vec3(1.e-7));
 return normalize(p+ray*min(t.x,min(t.y,t.z))-center);
}
float aperture(vec3 c,vec3 n,vec2 halfSize){
 float facing=dot(n,solar);
 float d=dot(c-worldAt,n)/max(facing,.00001);
 vec3 hit=worldAt+solar*d-c;
 vec2 edge=abs(vec2(dot(hit,cross(n,vec3(0.,1.,0.))),hit.y))-halfSize;
 return step(.001,facing)*step(0.,d)*(1.-smoothstep(-.015,.015,max(edge.x,edge.y)));
}
`
// All fixture and spill layers of one atlas share a single fragment sampler.
function fixtureArray(layers, textures) {
  const { width, height } = layers[0].image
  const pixels = new Uint8Array(width * height * 4 * layers.length)
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  layers.forEach((tex, i) => {
    ctx.drawImage(tex.image, 0, 0)
    pixels.set(ctx.getImageData(0, 0, width, height).data, i * width * height * 4)
    textures.delete(tex)
  })
  const map = new T.DataArrayTexture(pixels, width, height, layers.length)
  layers.length = 0
  map.generateMipmaps = true
  map.minFilter = T.LinearMipmapLinearFilter
  map.magFilter = T.LinearFilter
  map.needsUpdate = true
  textures.set(map, 'light')
  return map
}

// Use the same linear sources for metal, glass and detached diffuse receivers.
const dualProbe = `
vec4 probeLight(sampler2D dayMap,sampler2D lampMap,float power,vec3 ray,float roughness){
 vec3 color=tint*textureCubeUV(dayMap,ray,roughness).rgb;
 if(power>0.) color+=power*textureCubeUV(lampMap,ray,roughness).rgb;
 return vec4(color,1.);
}
`
function environment(dual, specular) {
  let chunk = T.ShaderChunk.envmap_physical_pars_fragment
  if (specular) chunk = chunk
    .replace('vec4 envMapColor = textureCubeUV( envMap, envMapRotation * reflectVec, roughness );', specular)
    .replace('return envMapColor.rgb * envMapIntensity;', 'return result*envMapIntensity;')
  return dual ? chunk.replaceAll('textureCubeUV( envMap,', 'probeLight(envMap,envMapLamp,envMapPower,') : chunk
}

// Screen-space transmission triggers another opaque scene capture in r180.
function thinGlass(source, probe, uniforms) {
  const m = new T.MeshStandardMaterial({
    name: source.name, color: source.color, roughness: source.roughness ?? 0.12,
    envMap: probe?.map ?? null, side: T.DoubleSide, transparent: true, forceSinglePass: true,
    opacity: 0.075, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
  })
  m.customProgramCacheKey = () => 'glass/' + !!probe?.fixture
  m.onBeforeCompile = shader => {
    if (probe?.fixture) {
      const { tint, envMapLamp, envMapPower } = uniforms
      Object.assign(shader.uniforms, { tint, envMapLamp, envMapPower })
      shader.fragmentShader = shader.fragmentShader.replace('#include <envmap_physical_pars_fragment>',
        'uniform vec3 tint; uniform sampler2D envMapLamp; uniform float envMapPower;\n' + dualProbe + environment(true))
    }
    shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
      float facing=clamp(abs(dot(normal,normalize(vViewPosition))),0.,1.);
      diffuseColor.a=mix(opacity,1.,pow(1.-facing,5.));
      #include <opaque_fragment>`)
  }
  return m
}

export async function lighting(scene, view, cfg, parts, visibility) {
  const { gl, fitRoom, countProbe, isTouchDevice } = view
  const pm = new T.PMREMGenerator(gl),
    probes = {}
  for (const r of cfg.rooms) {
    const path = 'assets/' + r.id
    const box = await (await fetch(path + '.json')).json()
    async function capture(suffix) {
      const hdr = await new HDRLoader().loadAsync(path + suffix + '.hdr')
      view.fitProbe(hdr)
      const map = pm.fromEquirectangular(hdr).texture
      countProbe(map)
      hdr.dispose()
      return map
    }
    probes[r.id] = {
      map: await capture(''),
      fixture: r.probeFixture && await capture('-fixture'),
      source: r.probeFixture,
      center: vec(box.center),
      bounds: new T.Box3(vec(box.min), vec(box.max)),
      args: [box.min, box.max, box.center].map(literal).join(','),
    }
  }
  pm.dispose()
  const sun = new T.DirectionalLight()
  sun.castShadow = true
  sun.shadow.mapSize.setScalar(isTouchDevice ? 1024 : 2048)
  const radius = cfg.shadowRadius ?? 20
  sun.target.position.fromArray(cfg.start)
  Object.assign(sun.shadow.camera, {
    left: -radius,
    right: radius,
    bottom: -radius,
    top: radius,
    near: 0.1,
    far: 4 * radius,
  })
  sun.shadow.camera.updateProjectionMatrix()
  sun.shadow.normalBias = 0.012
  scene.add(sun, sun.target)
  const tint = uniform(new T.Color()),
    solar = uniform(new T.Vector3())
  const fixtures = {}
  for (const f of cfg.fixtures) {
    const point = new T.PointLight(f.color, 0)
    point.position.fromArray(f.position)
    scene.add(point)
    fixtures[f.id] = { f, point, power: uniform(0), glow: 0, override: null, bulbs: [] }
  }
  const weights = [], materials = []
  function travel(open) {
    const u = uniform(0), owners = Object.entries(open)
    weights.push(() => {
      u.value = 0
      for (const [id, amount] of owners)
        u.value = Math.max(u.value, Math.min(1, (parts.get(id)?.value ?? 0) / amount))
    })
    return u
  }
  const lifts = new Map()
  for (const p of cfg.props) {
    if ((p.angle != null || p.displacement) && !p.fixture && !['motor', 'player'].includes(p.kind)) {
      lifts.set(p.id, { id: p.id, door: p.kind === 'door', travel: travel({ [p.id]: 1 }) })
      continue
    }
    if (!p.dynamicLift) continue
    // Freely detached props have no normalized endpoint.
    const pivot = vec(p.pivot), uDynamicLift = uniform(0)
    let radius
    function updateLift() {
      const group = parts.get(p.id)?.group
      if (!group) return
      if (radius === undefined) {
        const sphere = new T.Box3().setFromObject(group).getBoundingSphere(new T.Sphere())
        radius = sphere.radius + sphere.center.distanceTo(group.position)
      }
      const { x, y, z } = group.quaternion
      const displacement = group.position.distanceTo(pivot) + 2 * radius * Math.hypot(x, y, z)
      uDynamicLift.value = T.MathUtils.smoothstep(displacement, 0, 0.25)
    }
    lifts.set(p.id, { uDynamicLift, updateLift })
  }
  const rich = () => view.quality.current.name === 'High' || view.quality.current.name === 'Ultra'
  let high = rich()
  const sky = uniform(new T.Color())
  const reflection = uniform(1)
  // Project an exterior at depth through each measured aperture, with camera parallax.
  const exterior = new T.ShaderMaterial({
    side: T.DoubleSide,
    uniforms: { sky, tint },
    vertexShader: `
      varying vec3 at;
      void main(){
        at=(modelMatrix*vec4(position,1.)).xyz;
        gl_Position=projectionMatrix*viewMatrix*vec4(at,1.);
      }`,
    fragmentShader: `
      varying vec3 at;
      uniform vec3 sky,tint;
      void main(){
        vec3 dir=normalize(at-cameraPosition);
        vec3 horizon=mix(sky,sky*vec3(.36,.6,1.),smoothstep(0.,.65,dir.y));
        vec3 farPoint=at+dir*22.;
        vec2 facade=vec2(farPoint.x+farPoint.z,farPoint.y)/3.;
        vec2 cell=fract(facade);
        float windows=step(.26,cell.x)*step(cell.x,.74)*step(.2,cell.y)*step(cell.y,.8);
        float lit=step(.64,fract(sin(dot(floor(facade),vec2(13.,71.)))*43.));
        vec3 wall=mix(tint*.45,tint*.16+lit*(1.-tint.r)*vec3(1.,.63,.29),windows);
        gl_FragColor=vec4(mix(wall,horizon,smoothstep(4.9,5.,facade.y)),1.);
      }`,
  })
  const panes = []
  const alternate = cfg.exterior && (await view.loader.loadAsync(cfg.exterior)).scene
  if (alternate) {
    scene.add(alternate)
    alternate.userData.exterior = true
    alternate.traverse(node => {
      node.layers.set(1)
      if (node.material?.transmission > 0) node.material = thinGlass(node.material)
    })
    visibility.registerExterior(alternate)
  }
  function setExterior(enabled) {
    if (!alternate) return
    alternate.visible = enabled
    for (const pane of panes) pane.visible = !enabled
  }
  if (alternate) addEventListener('keydown', e => {
    if (e.code !== 'KeyX' || e.repeat || e.ctrlKey || e.altKey || e.metaKey ||
        document.querySelector('dialog[open]') || e.target.matches?.('input,textarea,select,[contenteditable]')) return
    setExterior(!alternate.visible)
  })
  async function patch(room, root) {
    const textures = new Map(), arrays = []
    const liners = (room.enclosures ?? []).map(e => ({ travel: travel(e.open) }))
    await bindAtlas(room, root, room.id, textures, arrays, liners)
    for (const pack of room.propPacks ?? []) {
      const model = await view.lod.load(room, pack.id)
      await bindAtlas(room, model, pack.id, textures, arrays, liners, pack.exterior)
      root.add(model)
    }
    fitRoom(textures)
    for (const build of arrays) build()
    for (const mirror of room.mirrors ?? []) addMirror(root, mirror, probes[room.id].bounds, view)

    for (const w of room.windows) {
      if (w.exterior) continue
      const pane = new T.Mesh(new T.PlaneGeometry(...w.size), exterior)
      const normal = vec(w.normal)
      pane.position.fromArray(w.center).addScaledVector(normal, 0.015)
      pane.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), normal)
      pane.userData.exterior = true
      pane.layers.set(1)
      pane.renderOrder = 1
      if (w.exterior !== false) {
        panes.push(pane)
        pane.visible = !alternate?.visible
      }
      root.attach(pane)
    }
    return textures.keys()
  }
  async function bindAtlas(room, root, atlas, textures, arrays, liners, outside = false) {
    const probe = probes[room.id]
    const receivers = new Map(), frames = new Map()
    for (const d of cfg.props) {
      if (!d.frame?.length || !d.rooms?.includes(room.id)) continue
      // Orient the closed slab toward the atlas owner, independent of swing direction.
      const normal = new T.Vector3(d.leaf[1], 0, -d.leaf[0]).normalize()
      const center = vec(d.slabCenter ?? d.pivot)
      if (normal.dot(probe.center.clone().sub(center)) < 0) normal.negate()
      const frameOpen = uniform(0)
      weights.push(() => (frameOpen.value = parts.get(d.id)?.open ?? 0))
      frames.set(d.id, {
        framePlane: uniform(new T.Vector4(...normal.toArray(), -normal.dot(center))),
        frameOpen,
        farSide: uniform(Float32Array.from(cfg.fixtures, f => Number(room.spill?.[f.id] === d.id))),
      })
    }
    root.traverse(obj => {
      if (!obj.isMesh) return
      let lift, liner
      for (let n = obj; n; n = n.parent) {
        if (n.userData.joinery) lift = { fixedDoor: true }
        if (frames.has(n.userData.frame)) lift = { id: n.userData.frame, frame: frames.get(n.userData.frame) }
        lift ??= lifts.get(n.userData.part)
        if (n.userData.enclosure != null) {
          liner = liners[n.userData.enclosure]
          obj.layers.set(1)
        }
      }
      receivers.set(obj, liner && !lift?.travel ? { ...liner, ...lift } : lift)
    })
    const posed = [...receivers.values()].some(lift => lift?.travel)
    const maps = [], layers = []
    async function load(name) {
      const tex = await new T.TextureLoader().loadAsync('assets/' + atlas + '-' + name + '.webp')
      textures.set(tex, name === 'base' || name === 'day' ? name : 'light')
      tex.flipY = false
      tex.channel = 1
      return tex
    }
    const base = await load('base')
    base.colorSpace = T.SRGBColorSpace
    const uniforms = { solar, tint, reflection, dayGI: uniform(await load('day')) }
    let declarations = 'uniform vec3 solar,tint; uniform float reflection; uniform sampler2D dayGI; varying vec3 worldAt;\n'
    const layer = i => `decodeGI(texture(lampGI,vec3(vLightMapUv,${i}.0)).rgb)`
    let gi = 'tint*decodeGI(texture2D(dayGI,vLightMapUv).rgb)', openGI = 'tint*' + layer(0)
    if (posed) layers.push(await load('open.day'))
    // Unshadowed point lights keep scene insertion order in r180.
    const reach = new Float32Array(cfg.fixtures.length)
    uniforms.fixtureReach = uniform(reach)
    const spill = []
    for (const [index, f] of cfg.fixtures.entries()) {
      const item = fixtures[f.id], door = room.spill?.[f.id]
      if (!door && f.room !== room.id) continue
      reach[index] = 1
      const power = 'power' + maps.length
      maps.push(item)
      uniforms[power] = door ? uniform(0) : item.power
      if (door) {
        spill.push({ door, index, power, item })
        weights.push(() => {
          reach[index] = parts.get(door)?.open ?? 0
          uniforms[power].value = item.power.value * reach[index]
        })
      }
      declarations += `uniform float ${power};\n`
      const term = () => `+(${power}>0. ? fixtureGate(${index})*${power}*${layer(layers.length)} : vec3(0.))`
      gi += term()
      layers.push(await load(f.id))
      if (posed) {
        openGI += term()
        layers.push(await load('open.' + f.id))
      }
    }
    const hasLayers = layers.length > 0
    if (hasLayers) {
      declarations += 'uniform highp sampler2DArray lampGI;\n'
      arrays.push(() => { uniforms.lampGI = uniform(fixtureArray(layers, textures)) })
    }
    // A connecting leaf receives the adjacent source even with the aperture shut.
    const leafUniforms = new Map()
    for (const { door, power, item } of spill) {
      if (!leafUniforms.has(door)) {
        const local = reach.slice()
        leafUniforms.set(door, { fixtureReach: uniform(local) })
        weights.push(() => {
          for (const src of spill) local[src.index] = src.door === door ? 1 : reach[src.index]
        })
      }
      leafUniforms.get(door)[power] = item.power
    }
    function sampleProbe(p, name) {
      const ray = `boxRay(reflectVec,${p.args})`
      if (!p.fixture) return `textureCubeUV(${name},${ray},roughness).rgb*reflection`
      uniforms[name + 'Lamp'] = uniform(p.fixture)
      uniforms[name + 'Power'] = fixtures[p.source].power
      declarations += `uniform sampler2D ${name}Lamp; uniform float ${name}Power;\n`
      return `probeLight(${name},${name}Lamp,${name}Power,${ray},roughness).rgb`
    }
    const probeBody = `vec3 result=${sampleProbe(probe, 'envMap')};`
    const neighbors = []
    let samplers = 0
    for (const [i, d] of cfg.props.filter((p) => p.rooms?.includes(room.id)).entries()) {
      const other = probes[d.rooms.find((id) => id !== room.id)]
      const center = vec(d.pivot).add(new T.Vector3(d.leaf[0], 0, d.leaf[1]).multiplyScalar(0.5))
      uniforms['neighbor' + i] = uniform(other.map)
      uniforms['opened' + i] = uniform(0)
      weights.push(() => (uniforms['opened' + i].value = parts.get(d.id)?.open ?? 0))
      samplers += other.fixture ? 2 : 1
      neighbors.push({ samplers, code: `
        if(opened${i}>.005 && roughness<.72){
          float d=distance(worldAt.xz,${literal(center.toArray())}.xz);
          if(d<1.25) result=mix(result,${sampleProbe(other, 'neighbor' + i)},
            .5*opened${i}*(1.-smoothstep(.0,1.25,d)));
        }` })
    }
    const mask = outside ? '1.' :
      room.windows
        .map(
          (w) =>
            `aperture(${literal(w.center)},${literal(w.normal)},vec2(${w.size.map((x) => (x / 2).toFixed(6)).join(',')}))`,
        )
        .join('+') || '0.'
    const direct = fill => T.ShaderChunk.lights_fragment_begin
      .replace('IncidentLight directLight;', 'IncidentLight directLight; vec3 beforePoint;')
      .replace('RE_Direct( directLight', `directLight.color*=fixtureReach[ i ]*fixtureGate(UNROLLED_LOOP_INDEX);
        beforePoint=reflectedLight.directDiffuse; RE_Direct( directLight`)
      .replace('reflectedLight );', fill
        ? `reflectedLight ); reflectedLight.directDiffuse=mix(beforePoint,reflectedLight.directDiffuse,${fill});`
        : 'reflectedLight ); reflectedLight.directDiffuse=beforePoint;')
      .replace(
        'getDirectionalLightInfo( directionalLight, directLight );',
        `getDirectionalLightInfo( directionalLight, directLight );directLight.color*=min(1.,${mask});`,
      )
    const variants = new Map()
    function variant(count, mode) {
      const key = count + '/' + mode
      if (variants.has(key)) return variants.get(key)
      const extra = neighbors.slice(0, count)
      let header = extra.map((_, i) => `uniform sampler2D neighbor${i}; uniform float opened${i};\n`).join('')
      const detached = mode === 'free' || mode === 'stored'
      const moving = mode === 'leaf' || mode === 'door'
      const articulated = moving || mode === 'liner' || mode === 'stored'
      if (detached) header += 'uniform float uDynamicLift;\n'
      if (articulated) header += 'uniform float travel;\n'
      header += `
        #if NUM_POINT_LIGHTS > 0
          uniform float fixtureReach[NUM_POINT_LIGHTS];
        #endif
      `
      // The spill bake removes the leaf for stationary jambs. Restore the
      // occlusion per fragment on both the GI layer and its point highlight.
      header += mode === 'frame' && cfg.fixtures.length ? `
        uniform vec4 framePlane;
        uniform float frameOpen, farSide[NUM_POINT_LIGHTS];
        float fixtureGate(int i) {
          float here=smoothstep(-.018,.018,dot(framePlane,vec4(worldAt,1.)));
          return mix(mix(here,1.-here,farSide[i]),1.,frameOpen);
        }
      ` : '\n#define fixtureGate(i) 1.0\n'
      const env = dualProbe + environment(probe.fixture, probeBody + extra.map(n => n.code).join(''))
      let diffuse = articulated ? `mix(${gi},${openGI},travel)` : gi
      let fill = moving ? '.12*4.*travel*(1.-travel)' : null
      if (detached) {
        fill = 'uDynamicLift'
        const live = probe.fixture ? '' : 'tint*'
        diffuse = `mix(${diffuse},${live}getIBLIrradiance(geometryNormal)*RECIPROCAL_PI,uDynamicLift)`
      }
      const joinery = mode === 'frame' || mode === 'door' || mode === 'joinery'
      const hook = lightmapHook(uniforms, declarations + header, env, direct(fill), diffuse, cfg.range ?? 4, joinery)
      variants.set(key, hook)
      return hook
    }
    for (const [obj, lift] of receivers) {
      obj.castShadow = obj.receiveShadow = true
      obj.material = Array.isArray(obj.material)
        ? obj.material.map(m => bindMaterial(obj, m.clone(), lift))
        : bindMaterial(obj, obj.material.clone(), lift)
    }
    function bindMaterial(obj, m, lift) {
      const bulb = maps.find((x) => x.f.emitters.includes(m.name))
      if (cfg.transmissive?.includes(m.name) || m.transmission > 0) {
        obj.userData.glass = true
        obj.castShadow = false
        m = thinGlass(m, probe, uniforms)
        if (bulb) {
          bulb.bulbs.push(m)
          m.emissive.set(bulb.f.color)
        }
        return m
      }
      // Reserve base, daylight, PMREM, sun shadow and the fixture array on Medium.
      const slots = Object.keys(m).filter(k => m[k]?.isTexture)
      const fixed = 4 + Number(hasLayers) + Number(!!probe.fixture)
      for (const key of slots.splice(13 - fixed)) m[key] = null
      for (const key of slots) textures.set(m[key], key === 'map' ? 'detail' : 'pbr')
      if (!m.isMeshStandardMaterial) {
        if (bulb && m.isMeshBasicMaterial) {
          const color = m.color.clone()
          bulb.bulbs.push(m)
          weights.push(() => m.color.copy(color).multiplyScalar(bulb.glow))
        }
        return m
      }
      if (bulb) {
        bulb.bulbs.push(m)
        if (!m.emissive.getHex()) m.emissive.set(bulb.f.color)
      }
      m.envMap = probe.map
      m.envMapIntensity = room.reflection ?? 1
      m.lightMap = base
      const limit = Math.min(16, gl.capabilities.maxTextures) - fixed - slots.length
      const permitted = neighbors.filter(n => n.samplers <= limit).length
      const count = () => high ? permitted : 0
      const mode = lift?.frame ? 'frame' : lift?.fixedDoor ? 'joinery' : lift?.door ? 'door'
        : lift?.updateLift ? (lift.travel ? 'stored' : 'free')
        : lift?.id ? 'leaf' : lift ? 'liner' : 'static'
      if (lift?.updateLift) m.onBeforeRender = lift.updateLift
      m.customProgramCacheKey = () => atlas + '/' + count() + '/' + mode
      m.onBeforeCompile = shader => {
        variant(count(), mode)(shader)
        if (lift?.travel) shader.uniforms.travel = lift.travel
        if (lift?.frame || lift?.travel) Object.assign(shader.uniforms, leafUniforms.get(lift.id), lift.frame)
        if (lift?.uDynamicLift) shader.uniforms.uDynamicLift = lift.uDynamicLift
      }
      if (neighbors.length) materials.push(m)
      return m
    }
  }
  const groups = Object.values(fixtures)
  const sample = atmosphere(cfg.day)
  const state = sample(cfg.time)
  function setMode(id, mode) {
    const x = fixtures[id]
    x.override = mode === 'Auto' ? null : mode === 'On' ? state.eveningPower(x.f.gain) : 0
  }
  function isOn(id) {
    const x = fixtures[id]
    return x.override == null ? state.fixturePower(x.f.gain) >= 0.1 : x.override > 0
  }
  function toggle(id) {
    setMode(id, isOn(id) ? 'Off' : 'On')
  }
  function setTime(t) {
    view.reflectionVersion++
    const a = sample(t)
    solar.value.copy(a.direction)
    tint.value.copy(a.tint)
    sun.position.copy(sun.target.position).addScaledVector(a.direction, 2 * radius)
    sun.color.copy(a.sun)
    sun.intensity = a.strength
    scene.background = a.sky
    sky.value.copy(a.sky)
    reflection.value = a.reflection
    gl.toneMappingExposure = a.exposure
    gl.shadowMap.needsUpdate = true
  }
  function update(dt) {
    if (high !== rich()) {
      high = rich()
      for (const m of materials) m.needsUpdate = true
      view.reflectionVersion++
    }
    for (const x of groups) {
      const target = x.override == null ? state.fixturePower(x.f.gain) : x.override * state.manualScale
      const power = T.MathUtils.damp(x.power.value, target, 9, dt)
      const next = Math.abs(power - target) < (target ? 0.0001 : 0.005) ? target : power
      const glow = (x.override ?? next) * (x.f.glow ?? 3)
      if (x.power.value !== next || x.glow !== glow) view.reflectionVersion++
      x.glow = glow
      x.power.value = next
      x.point.intensity = next * x.f.intensity
      for (const m of x.bulbs) if (m.isMeshStandardMaterial) m.emissiveIntensity = glow
    }
    for (const fn of weights) fn()
  }
  return { patch, setTime, update, setMode, isOn, toggle, fixtures, state, setExterior }
}

// r180 shader chunk boundary. Keep PMREM specular and replace diffuse IBL with baked GI.
function lightmapHook(uniforms, declarations, env, direct, gi, range, joinery) {
  return (s) => {
    Object.assign(s.uniforms, uniforms)
    s.vertexShader =
      'varying vec3 worldAt;\n' +
      s.vertexShader.replace(
        '#include <project_vertex>',
        '#include <project_vertex>\nworldAt=(modelMatrix*vec4(transformed,1.)).xyz;',
      )
    s.fragmentShader =
      declarations +
      s.fragmentShader
        .replace('#include <envmap_physical_pars_fragment>', projection + env)
        .replace(
          '#include <map_fragment>',
          `#ifdef USE_MAP
            #include <map_fragment>
          #else
            diffuseColor.rgb=texture2D(lightMap,vLightMapUv).rgb;
          #endif`,
        )
        .replace('#include <lights_fragment_begin>', direct)
        .replace(
          '#include <lights_fragment_maps>',
          T.ShaderChunk.lights_fragment_maps.slice(
            T.ShaderChunk.lights_fragment_maps.indexOf(
              '#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular )',
            ),
          ),
        )
        .replace(
          'void main() {',
          `vec3 decodeGI(vec3 x){return ${range.toFixed(6)}*x*x;}\nvoid main() {`,
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>\nvec3 bakedLight=${gi};
          reflectedLight.indirectDiffuse+=material.diffuseColor*bakedLight;
          // Keep the sky probe from adding a constant glow to unlit joinery.
          ${joinery ? 'reflectedLight.indirectSpecular*=smoothstep(0.,.08,luminance(bakedLight));' : ''}`,
        )
  }
}
