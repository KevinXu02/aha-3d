import * as T from 'three'
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js'
import { atmosphere, ratedPower } from './time.js'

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
export async function lighting(scene, view, cfg, parts) {
  const { gl, fitRoom, countProbe, isTouchDevice } = view
  const pm = new T.PMREMGenerator(gl),
    probes = {}
  for (const r of cfg.rooms) {
    const path = 'assets/' + r.id
    const box = await (await fetch(path + '.json')).json()
    const hdr = await new HDRLoader().loadAsync(path + '.hdr')
    view.fitProbe(hdr)
    probes[r.id] = {
      map: pm.fromEquirectangular(hdr).texture,
      args: [box.min, box.max, box.center].map(literal).join(','),
    }
    countProbe(probes[r.id].map)
    hdr.dispose()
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
    fixtures[f.id] = { f, point, power: uniform(0), override: null, bulbs: [] }
  }
  const weights = []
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
  async function patch(room, root) {
    for (const w of room.windows) {
      const pane = new T.Mesh(new T.PlaneGeometry(...w.size), exterior)
      const normal = vec(w.normal)
      pane.position.fromArray(w.center).addScaledVector(normal, 0.015)
      pane.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), normal)
      pane.userData.exterior = true
      scene.add(pane)
    }
    const maps = [], textures = new Map()
    async function load(name) {
      const tex = await new T.TextureLoader().loadAsync('assets/' + room.id + '-' + name + '.webp')
      textures.set(tex, name === 'base' ? 2048 : name === 'day' ? 1280 : 512)
      tex.flipY = false
      tex.channel = 1
      return tex
    }
    const base = await load('base')
    base.colorSpace = T.SRGBColorSpace
    const uniforms = { solar, tint, reflection, dayGI: uniform(await load('day')) }
    let declarations = 'uniform vec3 solar,tint; uniform float reflection; uniform sampler2D dayGI; varying vec3 worldAt;\n'
    let gi = 'tint*decodeGI(dayGI)'
    for (const item of Object.values(fixtures)) {
      const f = item.f,
        door = room.spill?.[f.id]
      if (!door && f.room !== room.id) continue
      const i = maps.length
      maps.push(item)
      uniforms['mapGI' + i] = uniform(await load(f.id))
      uniforms['power' + i] = door ? uniform(0) : item.power
      if (door)
        weights.push(() => (uniforms['power' + i].value = item.power.value * (parts.get(door)?.open ?? 0)))
      declarations += `uniform sampler2D mapGI${i}; uniform float power${i};\n`
      gi += `+power${i}*decodeGI(mapGI${i})`
    }
    let probeBody = `vec4 result=textureCubeUV(envMap,boxRay(reflectVec,${probes[room.id].args}),roughness);`
    for (const [i, d] of cfg.props.filter((p) => p.rooms?.includes(room.id)).entries()) {
      const other = probes[d.rooms.find((id) => id !== room.id)]
      const center = vec(d.pivot).add(new T.Vector3(d.leaf[0], 0, d.leaf[1]).multiplyScalar(0.5))
      declarations += `uniform sampler2D neighbor${i}; uniform float opened${i};\n`
      uniforms['neighbor' + i] = uniform(other.map)
      uniforms['opened' + i] = uniform(0)
      weights.push(() => (uniforms['opened' + i].value = parts.get(d.id)?.open ?? 0))
      probeBody += `result=mix(result,textureCubeUV(neighbor${i},boxRay(reflectVec,${other.args}),roughness),.5*opened${i}*(1.-smoothstep(.0,1.25,distance(worldAt.xz,${literal(center.toArray())}.xz))));`
    }
    const mask =
      room.windows
        .map(
          (w) =>
            `aperture(${literal(w.center)},${literal(w.normal)},vec2(${w.size.map((x) => (x / 2).toFixed(6)).join(',')}))`,
        )
        .join('+') || '0.'
    const env = T.ShaderChunk.envmap_physical_pars_fragment.replace(
      'return envMapColor.rgb * envMapIntensity;',
      probeBody + 'return result.rgb*envMapIntensity*reflection;',
    )
    const direct = T.ShaderChunk.lights_fragment_begin
      .replace('IncidentLight directLight;', 'IncidentLight directLight; vec3 beforePoint;')
      .replace(
        'RE_Direct( directLight',
        'beforePoint=reflectedLight.directDiffuse; RE_Direct( directLight',
      )
      .replace('reflectedLight );', 'reflectedLight ); reflectedLight.directDiffuse=beforePoint;')
      .replace(
        'getDirectionalLightInfo( directionalLight, directLight );',
        `getDirectionalLightInfo( directionalLight, directLight );directLight.color*=min(1.,${mask});`,
      )
    root.traverse((obj) => {
      if (!obj.isMesh) return
      obj.castShadow = obj.receiveShadow = true
      const m = (obj.material = obj.material.clone())
      const glass = cfg.transmissive?.includes(m.name)
      if (m.isMeshStandardMaterial && !glass && !m.transparent && !m.alphaTest) m.map = null
      for (const tex of Object.values(m)) if (tex?.isTexture) textures.set(tex, 512)
      if (glass) {
        obj.userData.glass = true
        obj.castShadow = false
        return
      }
      const bulb = maps.find((x) => x.f.emitters.includes(m.name))
      if (!m.isMeshStandardMaterial) {
        if (bulb && m.isMeshBasicMaterial) {
          const color = m.color.clone()
          weights.push(() => m.color.copy(color).multiplyScalar(bulb.power.value * (bulb.f.glow ?? 3)))
        }
        return
      }
      if (bulb) {
        bulb.bulbs.push(m)
        if (!m.emissive.getHex()) m.emissive.set(bulb.f.color)
      }
      m.envMap = probes[room.id].map
      m.envMapIntensity = room.reflection ?? 1
      m.lightMap = base
      m.customProgramCacheKey = () => room.id
      m.onBeforeCompile = (s) => {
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
              '#include <map_fragment>\ndiffuseColor.rgb=texture2D(lightMap,vLightMapUv).rgb;',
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
              `vec3 decodeGI(sampler2D tex){vec3 x=texture2D(tex,vLightMapUv).rgb;return ${(cfg.range ?? 4).toFixed(6)}*x*x;}\nvoid main() {`,
            )
            .replace(
              '#include <lights_fragment_end>',
              `#include <lights_fragment_end>\nreflectedLight.indirectDiffuse+=material.diffuseColor*(${gi});`,
            )
      }
    })
    fitRoom(textures)
  }
  let last, auto = atmosphere(cfg.time, cfg.day).auto
  function toggle(id) {
    const x = fixtures[id]
    const lit = (x.override ?? auto) >= 0.1
    x.override = lit ? 0 : auto >= 0.1 ? null : ratedPower
  }
  function update(t, dt) {
    const a = atmosphere(t, cfg.day)
    if (t !== last) {
      last = t
      auto = a.auto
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
    for (const x of Object.values(fixtures)) {
      x.power.value = T.MathUtils.damp(x.power.value, x.override ?? a.auto, 9, dt)
      x.point.intensity = x.power.value * x.f.intensity
      for (const m of x.bulbs) m.emissiveIntensity = x.power.value * (x.f.glow ?? 3)
    }
    for (const fn of weights) fn()
  }
  return { patch, update, toggle, fixtures }
}
