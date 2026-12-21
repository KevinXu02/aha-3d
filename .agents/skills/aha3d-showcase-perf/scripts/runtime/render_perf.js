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

// Single-pass 5-tap bilinear Catmull-Rom + Reinhard-space AMD FidelityFX CAS upscaler for the final screen pass.
export const upscaleGLSL = `
vec3 _sdr(vec3 x){x=max(x,vec3(0.));return x/(1.+x);}
vec3 sampleUpscaled(sampler2D src,vec2 uv,vec2 texSize,float sharpness){
 if(sharpness<=.001)return texture2D(src,uv).rgb;
 vec2 inv=1./texSize,p=uv*texSize,tc=floor(p-.5)+.5,f=p-tc,f2=f*f,f3=f2*f;
 vec2 w0=f2-.5*(f3+f),w1=1.5*f3-2.5*f2+1.,w3=.5*(f3-f2),w2=1.-w0-w1-w3;
 vec2 w12=w1+w2,t0=(tc-1.)*inv,t3=(tc+2.)*inv,t12=(tc+w2/w12)*inv;
 vec3 c=max(texture2D(src,vec2(t12.x,t12.y)).rgb,vec3(0.));
 vec3 l=max(texture2D(src,vec2(t0.x,t12.y)).rgb,vec3(0.));
 vec3 r=max(texture2D(src,vec2(t3.x,t12.y)).rgb,vec3(0.));
 vec3 u=max(texture2D(src,vec2(t12.x,t0.y)).rgb,vec3(0.));
 vec3 d=max(texture2D(src,vec2(t12.x,t3.y)).rgb,vec3(0.));
 float sw=w12.x*w12.y+(w0.x+w3.x)*w12.y+w12.x*(w0.y+w3.y);
 vec3 bic=(c*w12.x*w12.y+l*w0.x*w12.y+r*w3.x*w12.y+u*w12.x*w0.y+d*w12.x*w3.y)/sw;
 vec3 mnH=min(c,min(min(l,r),min(u,d))),mxH=max(c,max(max(l,r),max(u,d)));
 bic=clamp(bic,mnH,mxH);
 vec3 sc=_sdr(bic),sl=_sdr(l),sr=_sdr(r),su=_sdr(u),sd=_sdr(d);
 vec3 mn=min(sc,min(min(sl,sr),min(su,sd))),mx=max(sc,max(max(sl,sr),max(su,sd)));
 vec3 amp=sqrt(clamp(min(mn,1.-mx)/max(mx,vec3(1e-5)),0.,1.));
 vec3 k=amp*(-1./mix(8.5,5.2,sharpness));
 vec3 outS=clamp((sc+(sl+sr+su+sd)*k)/(1.+4.*k),mn,mx);
 return outS/max(1.-outS,vec3(1e-4));
}`

export function upscaleSharpness(canvasWidth, renderWidth) {
  return canvasWidth > renderWidth * 1.02 ? Math.min(0.78, Math.max(0.22, (canvasWidth / renderWidth - 1) * 1.15)) : 0
}
