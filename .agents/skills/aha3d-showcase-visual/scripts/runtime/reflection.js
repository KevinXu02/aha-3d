import * as T from 'three'
import { Reflector } from 'three/addons/objects/Reflector.js'

// Tinted glass stays visible when the tier or room bounds suspend reflections.
const surface = {
  uniforms: {
    ...Reflector.ReflectorShader.uniforms,
    live: { value: false }, reflectance: { value: 1 }, blur: { value: 0 },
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
    uniform float reflectance, blur;
    vec3 row(vec2 uv, vec2 dx, float side) {
      return (1.-2.*side)*texture2D(tDiffuse,uv).rgb
        + side*(texture2D(tDiffuse,uv-dx).rgb + texture2D(tDiffuse,uv+dx).rgb);
    }
    vec3 reflected(vec2 uv) {
      vec2 texel = 1. / vec2(textureSize(tDiffuse,0));
      if (blur == 0.) {
        // Clear mirror: fold (1,6,1)/8 into four bilinear fetches.
        vec2 d = .25 * texel;
        return .25 * (texture2D(tDiffuse,uv+d).rgb + texture2D(tDiffuse,uv-d).rgb
          + texture2D(tDiffuse,uv+vec2(d.x,-d.y)).rgb
          + texture2D(tDiffuse,uv+vec2(-d.x,d.y)).rgb);
      }
      // Broaden the separable Gaussian by changing weights, never skipping texels.
      float side = mix(.125, .30, blur);
      vec2 dx = vec2(texel.x,0.), dy = vec2(0.,texel.y);
      return (1.-2.*side)*row(uv,dx,side)
        + side*(row(uv-dy,dx,side) + row(uv+dy,dx,side));
    }
    varying vec4 projected;
    varying vec3 eye, facing;
    void main(){
      float edge=pow(1.-clamp(dot(normalize(facing),normalize(eye)),0.,1.),5.);
      vec3 base=color*(.08+.18*edge);
      vec3 reflection=live ? reflected(projected.xy/projected.w).rgb*color : base;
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
  mirror.material.uniforms.blur.value = T.MathUtils.clamp(spec.blur ?? 0, 0, 1)
  const frustum = new T.Frustum(), clip = new T.Matrix4()
  mirror.geometry.computeBoundingBox()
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
    if (!width || distance <= 0.001 || !bounds.containsPoint(camera.position)) {
      live.value = false
      last = -Infinity
      return
    }
    // Reject bounding-sphere false positives against the actual rectangular plane.
    clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(mirror.matrixWorld)
    if (!frustum.setFromProjectionMatrix(clip).intersectsBox(mirror.geometry.boundingBox)) return
    const [w, h] = spec.size
    const scale = width / Math.max(w, h), now = performance.now()
    if (live.value && Math.max(target.width, target.height) === width) {
      const shift = eye.distanceToSquared(camera.position)
      if (version === view.reflectionVersion && shift < 0.005 ** 2) return
      if (now - last < 1000 / hz && shift < 0.25 ** 2) return
    }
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
    tDiffuse.value = target.texture
  }
}
