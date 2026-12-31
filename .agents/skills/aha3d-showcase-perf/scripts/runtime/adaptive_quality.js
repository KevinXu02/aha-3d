export const tiers = [
  { name: 'Low', pixels: 850000, dpr: 1, msaa: 0, ao: 0, mirror: 0, hz: 0, aniso: 2, bloom: false },
  { name: 'Medium', pixels: 1450000, dpr: 1.25, msaa: 2, ao: 8, mirror: 256, hz: 20, aniso: 4, bloom: true },
  { name: 'High', pixels: 2200000, dpr: 1.5, msaa: 4, ao: 12, mirror: 320, hz: 24, aniso: 8, bloom: true },
  { name: 'Ultra', pixels: 3300000, dpr: 2, msaa: 4, ao: 16, mirror: 384, hz: 30, aniso: 16, bloom: true },
]
const scales = [1, 0.85, 0.72, 0.62]

function profile(gl, touch, apple) {
  const ctx = gl.getContext(), info = ctx.getExtension('WEBGL_debug_renderer_info')
  const gpu = info ? ctx.getParameter(info.UNMASKED_RENDERER_WEBGL) : ''
  const cores = navigator.hardwareConcurrency ?? 6
  const dense = innerWidth * innerHeight * devicePixelRatio ** 2 > 3000000
  if (navigator.deviceMemory <= 3 || cores <= 2 || gl.capabilities.maxTextureSize < 4096 ||
      /swiftshader|llvmpipe|software/i.test(gpu)) return 0
  if (touch) return !apple && (cores < 6 || (dense && navigator.deviceMemory <= 4)) ? 0 : 1
  if (dense && /UHD|Vega|Intel.*HD Graphics/i.test(gpu)) return 0
  if (/Apple|Intel|Iris|Vega|UHD|integrated/i.test(gpu)) return 1
  if (/GeForce|RTX|Radeon (RX|Pro)/i.test(gpu)) return 2
  return dense && cores <= 4 ? 0 : 1
}

export function adaptiveQuality(gl, touch, cfg, resize, apple = /iP(hone|ad|od)/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)) {
  const initial = profile(gl, touch, apple)
  const frames = new Float32Array(1024), times = new Float64Array(1024)
  const sorted = new Float32Array(1024)
  let mode, tier, step, head, count, ema, start, next, fast
  let probeUntil, recovery

  function reset(now = performance.now()) {
    head = count = ema = fast = 0
    start = now + 120
    next = start + 300
  }
  function choose(name, notify = true) {
    mode = name
    tier = mode === 'Auto' ? initial : tiers.findIndex(t => t.name === mode)
    step = 0
    probeUntil = 0
    recovery = 6000
    reset()
    if (notify) resize()
  }
  choose(cfg.quality ?? 'Auto', false)
  document.addEventListener('visibilitychange', () => reset())

  function sample(now, ms) {
    if (mode !== 'Auto' || document.hidden || ms <= 0 || now < start) return false
    // Keep slow frames in the window so sustained stalls can still lower quality.
    ms = Math.min(ms, 200)
    ema += (ms - ema) * (ema ? 1 - Math.exp(-ms / 1400) : 1)
    // Retain at least the previous frame even at less than 0.5 FPS.
    while (count > 1 && (count === frames.length || now - times[head] > 2000)) {
      head = (head + 1) % frames.length
      count--
    }
    const i = (head + count++) % frames.length
    frames[i] = ms
    times[i] = now
    if (now < next || count < 2) return false
    next = now + 250
    if (probeUntil && now >= probeUntil) {
      recovery = 6000
      probeUntil = 0
    }
    const overloaded = tier > 0 && ema > 32
    if (!overloaded && now - start < 750) return false
    sorted.fill(Infinity, count)
    let total = 0
    for (let j = 0; j < count; j++) {
      sorted[j] = frames[(head + j) % frames.length]
      total += sorted[j]
    }
    const p95 = sorted.sort()[Math.ceil(count * 0.95) - 1]
    // Stalls below the 95th-percentile cutoff can still dominate the budget.
    if (ema > 20 && (p95 > 24 || total / count > 20)) {
      fast = 0
      // Require two slow frames, even when one pause dominates the EMA.
      if (sorted[count - 2] <= 24) return false
      if (!overloaded && step < scales.length - 1) step++
      else if (tier > 0) tier--
      else return false
      // A fast lower tier can be display-limited. Space out failed probes
      // but still retry when a load drop is invisible at that frame rate.
      recovery = probeUntil ? (recovery === 6000 ? 30000 : 60000) : 6000
      probeUntil = 0
    } else {
      if (ema >= 18 || p95 >= 21) fast = 0
      else fast ||= now
      if (!fast || now - fast < recovery) return false
      if (tier < initial) tier++
      else if (step) step--
      else return false
      probeUntil = now + 3000
    }
    reset(now)
    resize()
    return true
  }
  function ratio(w, h) {
    const t = tiers[tier], pixels = Math.min(t.pixels, cfg.pixelBudget ?? Infinity)
    const dprCap = touch ? Math.max(t.dpr, tier === 0 ? 1.5 : 2.25) : t.dpr
    return scales[step] * Math.min(devicePixelRatio, dprCap, Math.sqrt(pixels / (w * h)),
      gl.capabilities.maxTextureSize / Math.max(w, h))
  }
  function outputRatio(w, h) {
    const cap = Math.min(devicePixelRatio, touch ? 2.5 : devicePixelRatio,
      gl.capabilities.maxTextureSize / Math.max(w, h))
    return Math.max(ratio(w, h), cap)
  }
  return { choose, sample, reset, ratio, outputRatio,
    get current() { return tiers[tier] }, get mode() { return mode }, get scaled() { return step > 0 } }
}
