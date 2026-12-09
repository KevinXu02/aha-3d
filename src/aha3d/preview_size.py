"""Calibrated dimensions for agent reference renders."""


def preview_size(width, height, max_edge=None):
    """Limit the short side to 720, or fit a tile to its specified long edge."""
    scale = min(1., 720 / min(width, height) if max_edge is None else max_edge / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def blender_preview_size(width, height, max_edge=None):
    """Fit the reference render before rasterization, respecting Blender's four-pixel minimum."""
    w, h = preview_size(width, height)
    if max_edge is not None and max(w, h) > max_edge:
        w, h = preview_size(width, height, max_edge)
    return max(4, w), max(4, h)
