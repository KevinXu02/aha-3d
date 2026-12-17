import { Color, Vector3, MathUtils as M } from 'three'

export const ratedPower = 0.88

export function atmosphere(value, day) {
  const t = M.clamp(value, 0, 1)
  const dusk = M.smoothstep(t, 0, 0.5), night = M.smoothstep(t, 0.5, 1)
  const mix = (a, b, c) => M.lerp(M.lerp(a, b, dusk), c, night)
  const rgb = (a, b, c) => new Color(...a).lerp(new Color(...b), dusk).lerp(new Color(...c), night)
  const az = day.azimuth + t * day.sweep
  const el = M.degToRad(mix(32, 14, 5))
  return {
    direction: new Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)),
    sun: rgb([1, 0.82, 0.58], [1, 0.71, 0.36], [1, 0.48, 0.25]),
    strength: (day.intensity ?? 1.75) * mix(1, 4.8, 0),
    sky: rgb([2.72, 2.89, 3.22], [4.1, 3.26, 1.84], [0.037, 0.107, 0.26]),
    tint: rgb([0.97, 0.97, 0.93], [0.28, 0.38, 0.61], [0.032, 0.071, 0.175]),
    reflection: mix(0.67, 0.34, 0.114),
    exposure: mix(1.18, 1.12, 1.21),
    auto: mix(0, 0.2, ratedPower),
  }
}
