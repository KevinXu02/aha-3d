"""Per-object photo masks with SAM3 for the geometry review (run in the SAM3 environment on one GPU).

python object_masks.py PHOTO OBJECTS_JSON CHECKPOINT OUT_NPZ
OBJECTS_JSON: [{"id", "phrases": [...], "bbox_xyxy": [x0, y0, x1, y1]}] (the model's declared photo boxes).

Each phrase is a text prompt; every instance SAM3 finds is scored by its box IoU with the declared box (the same
instance found by two phrases counts once). The best instance is accepted only when its IoU is at least MIN_IOU,
it beats the runner-up instance by at least MARGIN and a box prompt with the declared
box finds the same instance (mask IoU at least AGREE). Otherwise the object gets no mask and the report says why.
Writes one boolean mask per accepted id (photo raster) to OUT_NPZ and the report to OUT_NPZ with suffix .json.
The masks are automatic review evidence, not ground truth.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

MIN_IOU, MARGIN, SAME_INSTANCE, AGREE = 0.25, 0.15, 0.8, 0.5


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def mask_iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def instances(result):
    masks = result['masks'].detach().float().cpu().numpy()
    scores = result['scores'].detach().float().cpu().numpy().reshape(-1)
    for mask, score in zip(masks, scores):
        mask = np.squeeze(mask) > .5
        ys, xs = np.nonzero(mask)
        if len(xs):
            yield mask, float(score), [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def run(photo, objects_path, checkpoint, out, model=None):
    """Keep the single-photo selector unchanged; a batch can reuse its loaded model."""
    objects = json.loads(Path(objects_path).read_text())
    image = Image.open(photo).convert('RGB')
    width, height = image.size
    if model is None:
        model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False, device='cuda', compile=False)
    processor = Sam3Processor(model, confidence_threshold=0.3)
    masks, report = {}, []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        state = processor.set_image(image)
        for obj in objects:
            declared = obj['bbox_xyxy']
            found = []
            for phrase in obj['phrases']:
                processor.reset_all_prompts(state)
                for mask, score, box in instances(processor.set_text_prompt(prompt=phrase, state=state)):
                    fit = box_iou(box, declared)
                    twin = next((f for f in found if mask_iou(f['mask'], mask) > SAME_INSTANCE), None)
                    if twin is None:
                        found.append(dict(mask=mask, fit=fit, score=score, phrase=phrase, box=box))
                    elif score > twin['score']:
                        twin.update(mask=mask, fit=fit, score=score, phrase=phrase, box=box)
            ranked = sorted(found, key=lambda f: (f['fit'], f['score']), reverse=True)
            best = ranked[0] if ranked else None
            second = ranked[1]['fit'] if len(ranked) > 1 else 0.0
            row = dict(id=obj['id'], phrases=obj['phrases'], instances=len(ranked),
                       best_iou=round(best['fit'], 3) if best else None, second_iou=round(second, 3),
                       phrase=best['phrase'] if best else None, score=round(best['score'], 3) if best else None)
            agree = None
            if best is not None and best['fit'] >= MIN_IOU and best['fit'] - second >= MARGIN:
                # Box prompt with the declared box (SAM3 takes [cx, cy, w, h] normalized): the instance nearest to
                # the box must be the text-prompt instance.
                processor.reset_all_prompts(state)
                x0, y0, x1, y1 = declared
                prompt = [(x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height]
                boxed = sorted(instances(processor.add_geometric_prompt(prompt, True, state)),
                               key=lambda f: box_iou(f[2], declared), reverse=True)
                agree = round(mask_iou(boxed[0][0], best['mask']), 3) if boxed else 0.0
                row['box_prompt_iou'] = agree
            if best is None:
                row['decision'] = 'no mask: SAM3 found nothing for the phrases'
            elif best['fit'] < MIN_IOU:
                row['decision'] = 'no mask: best IoU with the declared box below %.2f' % MIN_IOU
            elif best['fit'] - second < MARGIN:
                row['decision'] = 'uncertain: best and runner-up differ by less than %.2f' % MARGIN
            elif agree < AGREE:
                row['decision'] = 'uncertain: the box prompt found a different instance (mask IoU %.2f)' % agree
            else:
                row['decision'] = 'accepted'
                masks[obj['id']] = best['mask']
                row.update(box=best['box'], pixels=int(best['mask'].sum()))
            report.append(row)
            print(json.dumps(row), flush=True)
    np.savez_compressed(out, **masks)
    Path(out).with_suffix('.json').write_text(json.dumps(dict(photo=photo, size=[width, height], rule=dict(
        min_iou=MIN_IOU, margin=MARGIN, same_instance=SAME_INSTANCE, box_prompt_agreement=AGREE), objects=report), indent=1))


def main():
    if sys.argv[1] == '--batch':
        jobs = json.loads(Path(sys.argv[2]).read_text())
        if not jobs:
            raise ValueError('SAM3 batch must contain source frames')
        checkpoints = {j['checkpoint'] for j in jobs}
        if len(checkpoints) != 1:
            raise ValueError('A SAM3 batch must use one checkpoint')
        checkpoint = checkpoints.pop()
        model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False, device='cuda', compile=False)
        for job in jobs:
            run(job['photo'], job['objects'], checkpoint, job['out'], model=model)
    else:
        run(*sys.argv[1:5])


if __name__ == '__main__':
    main()
