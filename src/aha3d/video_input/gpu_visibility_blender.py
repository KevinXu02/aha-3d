"""NVIDIA GPU diagnostic raster: optical Z and exact numeric object IDs, no AA."""
import numpy as np
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix


class Raster:
    def __init__(self, vertices, triangle_ids):
        interface = gpu.types.GPUStageInterfaceInfo('diagnostic_visibility')
        interface.smooth('FLOAT', 'optical_z')
        interface.flat('FLOAT', 'identity')
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', 'world_to_camera')
        info.push_constant('MAT4', 'projection')
        info.vertex_in(0, 'VEC3', 'position')
        info.vertex_in(1, 'FLOAT', 'object_id')
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC2', 'visibility')
        info.vertex_source('void main(){vec4 p=world_to_camera*vec4(position,1.0); gl_Position=projection*p; optical_z=p.z; identity=object_id;}')
        info.fragment_source('void main(){visibility=vec2(optical_z,identity);}')
        self.shader = gpu.shader.create_from_info(info)
        self.vertices = np.asarray(vertices, np.float32).reshape(-1, 3)
        self.ids = np.repeat(np.asarray(triangle_ids, np.float32) + 1, 3)
        if len(triangle_ids) and np.max(triangle_ids) >= 2**24-1:
            raise ValueError('Object IDs exceed exact float32 integer representation')
        self.full = self.batch(None)

    def batch(self, ids):
        selected = np.ones(len(self.ids), bool) if ids is None else np.isin(self.ids, np.asarray(list(ids))+1)
        if not selected.any(): return None
        return batch_for_shader(self.shader, 'TRIS', {'position':self.vertices[selected], 'object_id':self.ids[selected]})

    def draw(self, batch, K, pose, size, near, far):
        width, height = map(int, size)
        # OpenCV +Z forward/+Y down -> clip space. Pixel centers are (x+.5,y+.5).
        K = np.asarray(K)
        projection = np.array([[2*K[0,0]/width, 2*K[0,1]/width, 2*K[0,2]/width-1, 0],
            [-2*K[1,0]/height, -2*K[1,1]/height, 1-2*K[1,2]/height, 0],
            [0,0,(far+near)/(far-near),-2*far*near/(far-near)], [0,0,1,0]], np.float32)
        color = gpu.types.GPUTexture((width,height), format='RG32F')
        depth = gpu.types.GPUTexture((width,height), format='DEPTH_COMPONENT32F')
        framebuffer = gpu.types.GPUFrameBuffer(color_slots=color, depth_slot=depth)
        viewport = gpu.state.viewport_get()
        try:
            with framebuffer.bind():
                gpu.state.viewport_set(0,0,width,height)
                gpu.state.depth_mask_set(True)
                framebuffer.clear(color=(0,0,0,0), depth=1.0)
                gpu.state.depth_test_set('LESS_EQUAL')
                gpu.state.face_culling_set('NONE'); gpu.state.blend_set('NONE')
                if batch is not None:
                    self.shader.bind()
                    self.shader.uniform_float('world_to_camera', Matrix(np.linalg.inv(pose).tolist()))
                    self.shader.uniform_float('projection', Matrix(projection.tolist()))
                    batch.draw(self.shader)
                result = np.asarray(framebuffer.read_color(0,0,width,height,2,0,'FLOAT')).reshape(height,width,2)[::-1].copy()
        finally:
            gpu.state.depth_test_set('NONE'); gpu.state.depth_mask_set(False)
            gpu.state.viewport_set(*viewport)
        return result[...,0], result[...,1].astype(np.int32)-1


def renderer():
    return dict(engine='GPU_DEPTH_OBJECT_ID', graphics_renderer=gpu.platform.renderer_get(),
        graphics_vendor=gpu.platform.vendor_get(), graphics_backend=gpu.platform.backend_type_get(),
        depth='optical_axis_float32', id_filter='nearest_no_AA', raster='native_camera',
        occlusion='approximate_depth_lookup; all feature edges retained')
