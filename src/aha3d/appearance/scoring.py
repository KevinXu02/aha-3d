"""Image-pair metrics used by appearance refinement.

Each metric is split into a CPU input step (`*_input`, safe to run in worker threads) and a model step
(`*_score`); `clip_similarity` and `lpips_distance` are the two steps in sequence.
"""
from functools import cache

SCORER = 'open_clip:ViT-B-32-quickgelu/openai+lpips:alex/v0.1'
CLIP_BATCH_SIZE = 64


@cache
def _clip():
    import open_clip
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32-quickgelu', pretrained='openai', device=device)
    return model.eval(), preprocess, device


def load():
    """Load both models (once per process)."""
    _clip()
    _lpips()


def clip_input(source, candidate):
    import torch

    _, preprocess, _ = _clip()
    return torch.stack([preprocess(source), preprocess(candidate)])


def clip_score(images):
    import torch

    model, _, device = _clip()
    with torch.inference_mode():
        features = model.encode_image(images.to(device))
        return torch.nn.functional.cosine_similarity(features[0], features[1], dim=0).item()


def clip_similarity(source, candidate):
    return clip_score(clip_input(source, candidate))


def clip_image_input(image):
    """Prepare one image on the CPU, with the model already loaded."""
    _, preprocess, _ = _clip()
    return preprocess(image)


def clip_encode_batch(tensors, batch_size=CLIP_BATCH_SIZE):
    """Encode preprocessed images in order and keep their features on the model device."""
    import torch

    if len(tensors) == 0:
        return torch.empty((0, 0), device='cpu')

    model, _, device = _clip()
    with torch.inference_mode():
        features = [model.encode_image(torch.stack(tensors[start:start + batch_size]).to(device))
                    for start in range(0, len(tensors), batch_size)]
        return torch.cat(features) if len(features) > 1 else features[0]


def clip_cosine_batch(source_features, candidate_features):
    """Return one cosine similarity for each aligned pair of features."""
    import torch

    return torch.nn.functional.cosine_similarity(source_features, candidate_features, dim=-1).tolist()


@cache
def _lpips():
    import lpips
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return lpips.LPIPS(net='alex', version='0.1').eval().to(device), device


def lpips_input(source, candidate):
    import numpy as np
    import torch

    return torch.from_numpy(np.stack((source, candidate))).permute(0, 3, 1, 2)


def lpips_score(pair):
    import torch

    model, device = _lpips()
    with torch.inference_mode():
        a, b = pair.to(device, dtype=torch.float32).div_(255).split(1)
        return model(a, b, normalize=True).item()


def lpips_distance(source, candidate):
    return lpips_score(lpips_input(source, candidate))
