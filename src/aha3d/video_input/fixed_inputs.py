"""Validated RGB/camera observations shared by the fixed video stages."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from aha3d.io import file_key, file_record, read
from aha3d.preview_size import blender_preview_size
from aha3d.video_input.frames import source_intrinsics


class Inputs:
    def __init__(self, frames, cameras):
        self.frames_path, self.cameras_path = Path(frames).resolve(), Path(cameras).resolve()
        self.manifest, self.cameras = read(self.frames_path), read(self.cameras_path)
        self.frames = [dict(f) for f in self.manifest['frames']]
        self.size = tuple(self.manifest['size_wh'])
        if len(self.size) != 2 or any(type(x) is not int or x <= 0 for x in self.size):
            raise ValueError('Invalid source raster')
        if not self.frames or len(self.frames) != len(self.cameras['frames']):
            raise ValueError('Empty or mismatched frame/camera counts')
        ids, timelines, images = [], [], []
        for slot, (frame, camera) in enumerate(zip(self.frames, self.cameras['frames'])):
            identity = frame['source_frame']
            if type(identity) is not int or identity < 0 or frame.get('slot', slot) != slot or camera['source_frame'] != identity:
                raise ValueError('Source frame identity/order differs from camera frame identity')
            ids.append(identity)
            timeline = frame.get('timeline_frame', identity + 1)
            if type(timeline) is not int or timeline <= 0:
                raise ValueError('Invalid timeline frame identity')
            timelines.append(timeline)
            frame.update(slot=slot, timeline_frame=timeline)
            path = Path(frame['path'])
            path = path if path.is_absolute() else self.frames_path.parent / path
            path = path.resolve()
            with Image.open(path) as image:
                if image.size != self.size:
                    raise ValueError('Source frame raster differs: ' + str(path))
            actual = file_record(path)
            if frame.get('file') and frame['file'] != actual:
                raise ValueError('Source image metadata differs: ' + str(path))
            frame.update(path=str(path), file=actual)
            images.append(dict(slot=slot, source_frame=identity, file=actual))
            pose = self.pose(slot)
            if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                    not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5) or
                    not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4) or
                    not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)):
                raise ValueError('Invalid rigid camera pose at slot %d' % slot)
            k = self.K(slot)
            if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0 or
                    not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1]) > 1e-6 or abs(k[1, 0]) > 1e-6):
                raise ValueError('Invalid supported camera intrinsics at slot %d' % slot)
        if ids != sorted(set(ids)) or timelines != sorted(set(timelines)):
            raise ValueError('Duplicate or unordered frame identity')
        self.binding = dict(frames_file=file_record(self.frames_path), cameras_file=file_record(self.cameras_path), images=images)

    def K(self, slot):
        return np.asarray(source_intrinsics(self.cameras, self.size, slot), float)

    def pose(self, slot):
        return np.asarray(self.cameras['frames'][slot]['c2w'], float)


def load_inputs(frames, cameras):
    return Inputs(frames, cameras)


def diagnostic_scale(size):
    """Diagnostic raster (short side at most 720 px) and its per-axis factor from the source."""
    capped = blender_preview_size(*size)
    return capped, (capped[0] / size[0], capped[1] / size[1])


def scale_box(box, scale):
    return [box[0] * scale[0], box[1] * scale[1], box[2] * scale[0], box[3] * scale[1]]


def diagnostic_frame_directory(directory, size):
    return Path(directory) / ('%dx%d' % size)


def diagnostic_frame_path(frame, directory):
    return directory / ('%06d_%s.png' % (frame['source_frame'], file_key(frame['path'])))


class DiagnosticFrames:
    """Resize a source frame when a diagnostic first asks for its slot."""

    def __init__(self, frames, size, directory):
        self.source = frames
        self.size = size
        self.directory = directory
        self.cache = {}
        directory.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, slot):
        if isinstance(slot, slice):
            return [self[i] for i in range(*slot.indices(len(self)))]
        if slot in self.cache:
            return self.cache[slot]
        frame = self.source[slot]
        path = diagnostic_frame_path(frame, self.directory)
        if not path.exists():
            with NamedTemporaryFile(dir=self.directory, suffix='.png', delete=False) as stream:
                partial = Path(stream.name)
            try:
                with Image.open(frame['path']) as image:
                    image.draft('RGB', self.size)
                    image.convert('RGB').resize(self.size, Image.Resampling.LANCZOS, reducing_gap=2).save(partial, compress_level=1)
                try:
                    path.hardlink_to(partial)
                except FileExistsError:
                    pass  # A concurrent request published the same frame first.
            finally:
                partial.unlink(missing_ok=True)
        resized = dict(frame, path=str(path), file=file_record(path), native_path=frame['path'])
        self.cache[slot] = resized
        return resized


class DiagnosticInputs:
    """Same observations and binding; frames and K resampled to the diagnostic raster."""

    def __init__(self, data, directory):
        self.native = data
        self.size, self.scale = diagnostic_scale(data.size)
        for name in ('frames_path', 'cameras_path', 'manifest', 'cameras', 'binding'):
            setattr(self, name, getattr(data, name))
        folder = diagnostic_frame_directory(directory, self.size)
        self.frames = DiagnosticFrames(data.frames, self.size, folder)

    def K(self, slot):
        return np.diag([*self.scale, 1.]) @ self.native.K(slot)

    def pose(self, slot):
        return self.native.pose(slot)


def diagnostic_inputs(data, directory):
    """Create a bounded calibrated copy on first use of each diagnostic frame."""
    return data if diagnostic_scale(data.size)[0] == tuple(data.size) else DiagnosticInputs(data, directory)
