"""On-demand de-lighting for a rectified surface crop."""
import numpy as np
from PIL import Image

from aha3d.appearance.delight import default_radius, delight
from aha3d.workflow.appearance_fit import delight_gate


def run(spec, out):
    with Image.open(spec['source']) as image:
        pixels = np.asarray(image.convert('RGBA'), dtype=np.float32) / 255
    mask = pixels[..., 3] > 0
    if spec.get('mask'):
        with Image.open(spec['mask']) as image:
            mask &= np.asarray(image.convert('L')) > 127
    gate = None
    if spec.get('render'):
        with Image.open(spec['render']) as image:
            render = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
        gate = delight_gate(pixels[..., :3], render, mask)
    report = None
    if gate is None or gate['apply']:
        pixels, report = delight(pixels, mask, spec.get('radius', default_radius(mask)))
    path = out / 'texture.png'
    Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(path)
    return dict(texture=str(path), applied=report is not None, shading_check=gate, correction=report)
