"""Photographed window glass and shade cloth masks with SAM3 (run in the SAM3 environment on one GPU).

python -I window_glass_sam3.py JOBS_JSON CHECKPOINT
JOBS_JSON: [{"photo": PATH, "out": NPZ}]. For every photo, writes NPZ with two boolean masks in the
photo raster: `glass` and `shade`, plus NPZ.json with every instance and whether it was kept.
`glass` is the finest decomposition of the instances SAM3 finds for GLASS_PROMPTS: "window pane"
cuts each pane without frames, muntins or objects in front, but SAM3 also returns parent instances
(a whole sash, the whole window) that include the muntins. Instances are taken smallest first and a
larger one is dropped when more than PARENT_OVERLAP of it is already covered by smaller ones.
`shade` is the plain union of the SHADE_PROMPTS instances. The masks are automatic evidence for
window_screens.py, which uses them only inside one modelled pane; they are not ground truth. Standalone: imports only SAM3, torch, numpy, PIL.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

GLASS_PROMPTS = ('window pane', 'window glass')
SHADE_PROMPTS = ('roller shade', 'window shade')
CONFIDENCE = 0.3
PARENT_OVERLAP = 0.3


def instances(processor, state, prompts):
    found = []
    for prompt in prompts:
        processor.reset_all_prompts(state)
        result = processor.set_text_prompt(prompt=prompt, state=state)
        masks = result['masks'].detach().float().cpu().numpy()
        scores = result['scores'].detach().float().cpu().numpy().reshape(-1)
        for m, score in zip(masks, scores):
            m = np.squeeze(m) > .5
            if m.any():
                found.append(dict(prompt=prompt, score=round(float(score), 3), pixels=int(m.sum()), mask=m))
    return found


def finest(found, shape):
    """Union of instances, smallest first, without parents that mostly cover smaller instances."""
    mask = np.zeros(shape, bool)
    for item in sorted(found, key=lambda f: f['pixels']):
        covered = float((item['mask'] & mask).sum()) / item['pixels']
        item['kept'] = covered <= PARENT_OVERLAP
        item['covered_by_smaller'] = round(covered, 3)
        if item['kept']:
            mask |= item['mask']
    return mask


def union(found, shape):
    mask = np.zeros(shape, bool)
    for item in found:
        mask |= item['mask']; item['kept'] = True
    return mask


def record(found):
    return [{k: v for k, v in f.items() if k != 'mask'} for f in found]


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    model = build_sam3_image_model(checkpoint_path=sys.argv[2], load_from_HF=False, device='cuda', compile=False)
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for job in jobs:
            out = Path(job['out'])
            if out.exists() and out.with_suffix('.json').exists():
                continue
            image = Image.open(job['photo']).convert('RGB')
            shape = (image.height, image.width)
            state = processor.set_image(image)
            glass_found = instances(processor, state, GLASS_PROMPTS); glass = finest(glass_found, shape)
            shade_found = instances(processor, state, SHADE_PROMPTS); shade = union(shade_found, shape)
            np.savez_compressed(out, glass=glass, shade=shade)
            out.with_suffix('.json').write_text(json.dumps(dict(
                photo=job['photo'], size=[image.width, image.height], confidence=CONFIDENCE,
                glass_prompts=list(GLASS_PROMPTS), shade_prompts=list(SHADE_PROMPTS), parent_overlap=PARENT_OVERLAP,
                glass=record(glass_found), shade=record(shade_found)), indent=1))
            print('MASKS', Path(job['photo']).name, len(glass_found), len(shade_found), flush=True)


if __name__ == '__main__':
    main()
