import { Color, Vector3, MathUtils as M } from 'three'

export const ratedPower = 0.88

// Reuse linear colors and vectors while scrubbing between the three keyframes.
export function atmosphere(day) {
  const direction = new Vector3(), sky = new Color(), tint = new Color(), sun = new Color()
  const state = { direction, sky, tint, sun }
  const elevation = day.elevation ?? [32, 14, 5]
  const exposure = day.exposure ?? [1.18, 1.12, 1.21]
  let dusk, night
  const mix = (a, b, c) => M.lerp(M.lerp(a, b, dusk), c, night)
  state.eveningPower = (gain = 1) => ratedPower * gain
  state.fixturePower = (gain = 1) => mix(0, Math.min(0.28, 0.2 * gain), state.eveningPower(gain))
  return value => {
    const t = M.clamp(value, 0, 1)
    state.manualScale = 0.24 + 0.76 * M.smoothstep(t, 0, 1)
    dusk = M.smoothstep(t, 0, 0.5)
    night = M.smoothstep(t, 0.5, 1)
    const az = day.azimuth + t * day.sweep
    const el = M.degToRad(mix(...elevation))
    direction.set(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el))
    sun.setRGB(1, mix(0.82, 0.74, 0.48), mix(0.58, 0.40, 0.25))
    sky.setRGB(mix(2.72, 4.1, 0.037), mix(2.89, 3.26, 0.107), mix(3.22, 1.84, 0.26))
    tint.setRGB(mix(0.97, 0.477, 0.032), mix(0.97, 0.424, 0.071), mix(0.93, 0.364, 0.175))
    state.strength = (day.intensity ?? 1.75) * mix(1, 4.8, 0)
    state.reflection = mix(0.67, 0.34, 0.114)
    state.exposure = mix(...exposure)
    state.auto = state.fixturePower()
    return state
  }
}
