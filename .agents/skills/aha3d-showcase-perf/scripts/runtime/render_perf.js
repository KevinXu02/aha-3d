// Warm a detached root against the resident lights before making it visible.
export async function warmRoom(gl, root, camera, scene, textures) {
  for (const texture of textures) {
    await new Promise(requestAnimationFrame)
    gl.initTexture(texture)
  }
  await gl.compileAsync(root, camera, scene)
}

export function shadowRefresh(gl) {
  let active = false, last = -Infinity
  return (moving, now = performance.now()) => {
    if (active !== moving || (moving && now - last >= 100)) {
      gl.shadowMap.needsUpdate = true
      last = now
    }
    active = moving
  }
}
