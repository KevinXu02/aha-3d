"""Check known source camera origins against finite authored shell solids.

Calibrated poses already include the frozen world alignment. Only shell parts
with a separate structural frame need a coordinate conversion.
This uses source camera calibration only, never depth/mesh evaluation GT.
"""
import numpy as np

from aha3d.video_input import wall_geometry


def clearance(data, layout):
    collisions = []
    structural = layout.get('structural_frame') or {}
    parts_from_world = np.linalg.inv(structural.get('world_from_parts', np.eye(4)))
    for slot, frame in enumerate(data.frames):
        origin = data.pose(slot)[:, 3]
        xyz = (parts_from_world @ origin)[:3]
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
                    collisions.append(dict(root_id=part['id'], source_frame=frame['source_frame'],
                        position_native=origin[:3].tolist(), signed_inner_face_distance=signed,
                        thickness=part['thickness'], status='camera_inside_wall'))
                    break
    return dict(status='blocked' if collisions else 'passed', collisions=collisions,
        camera_count=len(data.frames),
        policy='Fixed source capture poses and baseline transform; never move/re-align cameras to pass')
