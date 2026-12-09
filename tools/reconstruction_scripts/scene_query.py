"""Parameter-driven scene queries; import scene_queries for custom combinations."""
def run(spec, out):
    from aha3d.video_input.scene_queries import query
    return query(**spec)
