"""Check known source camera origins against finite authored shell solids.

Positions are transformed using the frozen baseline transform before generation.
This uses source camera calibration only, never depth/mesh evaluation GT.
"""
import numpy as np

from aha3d.video_input import wall_geometry


def clearance(config, layout):
    collisions = []
    for camera in config.get('capture_camera_positions', []):
        xyz = np.asarray(camera['position_native'], dtype=float)
        for part in layout['parts']:
            if part['kind'] != 'wall': continue
            if not part['z'][0] <= xyz[2] <= part['z'][1]:
                continue
            p = np.asarray(part['xy'])
            q = wall_geometry.exterior(p, part['thickness'], normal=part.get('normal'))
            for i, n in enumerate(wall_geometry.inward_normals(p, part.get('normal'))):
                quad = np.array([p[i], p[i+1], q[i+1], q[i]])
                side = wall_geometry.cross(np.roll(quad, -1, axis=0) - quad, xyz[:2] - quad)
                if np.all(side >= -1e-10) or np.all(side <= 1e-10):
                    signed = float((xyz[:2] - p[i]) @ n)
                    collisions.append(dict(root_id=part['id'], source_frame=camera['source_frame'],
                        position_native=camera['position_native'], signed_inner_face_distance=signed,
                        thickness=part['thickness'], status='camera_inside_wall'))
                    break
    return dict(status='blocked' if collisions else 'passed', collisions=collisions,
        camera_count=len(config.get('capture_camera_positions', [])),
        policy='Fixed source capture poses and baseline transform; never move/re-align cameras to pass')
