import * as T from 'three'
import { Reflector } from 'three/addons/objects/Reflector.js'
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js'

function diffuser() {
  const stage = () => new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType, depthBuffer: false })
  const h = stage(), v = stage()
  const uniforms = { source: { value: null }, stepUV: { value: new T.Vector2() } }
  const quad = new FullScreenQuad(new T.ShaderMaterial({
    uniforms,
    vertexShader: 'varying vec2 at; void main(){at=uv;gl_Position=vec4(position.xy,0.,1.);}',
    fragmentShader: `
      varying vec2 at;
      uniform sampler2D source;
      uniform vec2 stepUV;
      void main(){
        vec3 sum=vec3(0.);
        float total=0.;
        for(int i=-6;i<=6;i++){
          float x=float(i), w=exp(-x*x/8.);
          sum+=w*texture2D(source,at+x*stepUV).rgb;
          total+=w;
        }
        gl_FragColor=vec4(sum/total,1.);
      }`,
  }))
  return (gl, target, radius) => {
    const previous = gl.getRenderTarget()
    h.setSize(Math.ceil(target.width / 2), Math.ceil(target.height / 2))
    v.setSize(h.width, h.height)
    uniforms.source.value = target.texture
    uniforms.stepUV.value.set(radius / target.width, 0)
    gl.setRenderTarget(h)
    quad.render(gl)
    uniforms.source.value = h.texture
    uniforms.stepUV.value.set(0, radius / target.height)
    gl.setRenderTarget(v)
    quad.render(gl)
    gl.setRenderTarget(previous)
    return v.texture
  }
}

// Tinted glass stays visible when the tier or room bounds suspend reflections.
const surface = {
  uniforms: {
    ...Reflector.ReflectorShader.uniforms,
    live: { value: false }, reflectance: { value: 1 },
  },
  vertexShader: `
    uniform mat4 textureMatrix;
    varying vec4 projected;
    varying vec3 eye, facing;
    void main(){
      vec4 p=modelViewMatrix*vec4(position,1.);
      projected=textureMatrix*vec4(position,1.);
      eye=-p.xyz;
      facing=normalMatrix*normal;
      gl_Position=projectionMatrix*p;
    }`,
  fragmentShader: `
    uniform sampler2D tDiffuse;
    uniform vec3 color;
    uniform bool live;
    uniform float reflectance;
    varying vec4 projected;
    varying vec3 eye, facing;
    void main(){
      float edge=pow(1.-clamp(dot(normalize(facing),normalize(eye)),0.,1.),5.);
      vec3 base=color*(.08+.18*edge);
      vec3 reflection=live ? texture2DProj(tDiffuse,projected).rgb*color : base;
      gl_FragColor=vec4(mix(base,reflection,mix(reflectance,1.,edge)),1.);
    }`,
}

// Three handles front-face rejection, reflected pose and oblique near-plane clipping.
export function addMirror(root, spec, bounds, view) {
  const mirror = new Reflector(new T.PlaneGeometry(...spec.size), {
    shader: surface, clipBias: 0.003, color: spec.color ?? 0xffffff, multisample: 0,
  })
  mirror.position.fromArray(spec.center)
  mirror.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), new T.Vector3(...spec.normal))
  mirror.layers.set(1)
  root.attach(mirror)
  const draw = mirror.onBeforeRender
  const target = mirror.getRenderTarget()
  const { live, reflectance, tDiffuse } = mirror.material.uniforms
  reflectance.value = spec.reflectance ?? (spec.blur ? 0.2 : 1)
  const blur = spec.blur && diffuser()
  // Frame the plane from the reflected eye. Turning in place leaves this projection unchanged.
  const eye = new T.Vector3(), center = new T.Vector3(...spec.center)
  const normal = new T.Vector3(...spec.normal), offset = new T.Vector3()
  const right = new T.Vector3(1, 0, 0).applyQuaternion(mirror.quaternion)
  const up = new T.Vector3(0, 1, 0).applyQuaternion(mirror.quaternion)
  const source = new T.PerspectiveCamera()
  source.quaternion.copy(mirror.quaternion)
  let last = -Infinity, version
  mirror.onBeforeRender = function (gl, scene, camera) {
    const { mirror: width, hz } = view.quality.current
    offset.subVectors(camera.position, center)
    const distance = offset.dot(normal)
    if (!width || distance <= 0 || !bounds.containsPoint(camera.position)) {
      live.value = false
      last = -Infinity
      return
    }
    const now = performance.now()
    if (now - last < 1000 / hz) return
    const tolerance = width <= 384 ? 0.05 : 0.02
    const [w, h] = spec.size
    const scale = width / Math.max(w, h)
    if (live.value && target.width === Math.round(w * scale) && version === view.reflectionVersion &&
        eye.distanceToSquared(camera.position) < tolerance ** 2) return
    last = now
    version = view.reflectionVersion
    eye.copy(camera.position)
    target.setSize(Math.round(w * scale), Math.round(h * scale))
    source.position.copy(eye)
    source.updateMatrixWorld()
    source.far = camera.far
    const x = offset.dot(right), y = -offset.dot(up), k = camera.near / distance
    source.projectionMatrix.makePerspective((x - w / 2) * k, (x + w / 2) * k,
      (y + h / 2) * k, (y - h / 2) * k, camera.near, camera.far)
    view.lod.auxiliary(() => draw.call(this, gl, scene, source))
    live.value = true
    tDiffuse.value = blur ? blur(gl, target, spec.blur) : target.texture
  }
}
