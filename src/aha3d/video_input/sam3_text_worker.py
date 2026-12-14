"""Text-prompt mask unions in native photo coordinates, run by the SAM3 interpreter."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch


def main(request, checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError('sam3_measure requires a visible CUDA GPU in runtime.sam3.python')
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False, device='cuda', compile=False)
    processor = Sam3Processor(model, confidence_threshold=request['confidence'])
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for job in request['jobs']:
            image = Image.open(job['photo']).convert('RGB')
            state = processor.set_image(image)
            for item in job['items']:
                processor.reset_all_prompts(state)
                result = processor.set_text_prompt(prompt=item['prompt'], state=state)
                mask = np.zeros((image.height, image.width), bool)
                for instance in result['masks']:
                    mask |= instance.squeeze().float().cpu().numpy() > .5
                np.savez_compressed(item['path'], mask=mask)


if __name__ == '__main__':
    main(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
