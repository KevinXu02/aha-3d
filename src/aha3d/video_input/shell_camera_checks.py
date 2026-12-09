"""Check known source camera origins against finite authored shell solids.

Positions are transformed using the frozen baseline transform before generation.
This uses source camera calibration only, never depth/mesh evaluation GT.
"""
import numpy as np


def clearance(config, layout):
    collisions = []
    for camera in config.get('capture_camera_positions', []):
        xyz = np.asarray(camera['position_native'], dtype=float)
        for part in layout['parts']:
            if part['kind'] != 'wall': continue
            a, b = np.asarray(part['xy'], dtype=float)
            delta = b - a; length = np.linalg.norm(delta)
            tangent = delta / length
            # Ordered endpoints put the room on the left; thickness extends outward.
            normal = np.asarray(part.get('normal', [-tangent[1], tangent[0]]), dtype=float)
            along = float((xyz[:2] - a) @ tangent)
            signed = float((xyz[:2] - a) @ normal)
            if (0 <= along <= length and part['z'][0] <= xyz[2] <= part['z'][1]
                    and -part['thickness'] <= signed <= 0):
                collisions.append(dict(root_id=part['id'], source_frame=camera['source_frame'],
                    position_native=camera['position_native'], signed_inner_face_distance=signed,
                    thickness=part['thickness'], status='camera_inside_wall'))
    return dict(status='blocked' if collisions else 'passed', collisions=collisions,
        camera_count=len(config.get('capture_camera_positions', [])),
        policy='Fixed source capture poses and baseline transform; never move/re-align cameras to pass')
