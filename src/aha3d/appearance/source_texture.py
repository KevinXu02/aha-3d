"""Source photo color conversion and sampling."""


def blend_srgb_with_linear_base(source, base, strength, source_is_srgb=True):
    """Blend source pixels and Principled's linear constant, return sRGB texture pixels."""
    import numpy as np
    source=np.asarray(source)
    linear=np.where(source<=.04045,source/12.92,((source+.055)/1.055)**2.4) if source_is_srgb else source
    mixed=np.maximum(0,strength*linear+(1-strength)*np.asarray(base))
    return np.where(mixed<=.0031308,12.92*mixed,1.055*mixed**(1/2.4)-.055)


def bilinear(pixels,x,y):
    """Sample HxWxC pixels at float pixel-centre coordinates (x right, y = row index), clamped."""
    import numpy as np
    h,w=pixels.shape[:2]
    x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
    x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    fx=(x-x0)[...,None];fy=(y-y0)[...,None]
    top=pixels[y0,x0]*(1-fx)+pixels[y0,x1]*fx;bottom=pixels[y1,x0]*(1-fx)+pixels[y1,x1]*fx
    return top*(1-fy)+bottom*fy
