"""Upright source derivatives with jointly transformed OpenCV calibration.

JPEG quarter-turns use libturbojpeg's coefficient transform (PERFECT, no crop or
recompression). Metadata is removed to avoid stale EXIF orientation/thumbnails.
Original images/cameras remain immutable and are explicitly bound in the manifest.
"""
import copy
import ctypes as ct
import ctypes.util
import io
from pathlib import Path

import numpy as np
from PIL import Image

from aha3d.io import file_record, now, read, write


def rotate_camera(K, c2w, size, clockwise_quarters):
    if type(clockwise_quarters) is not int or clockwise_quarters not in range(4):
        raise ValueError('Use integer clockwise quarter-turns 0..3')
    K, pose = np.array(K, float, copy=True), np.array(c2w, float, copy=True)
    w,h = map(int,size)
    if K.shape!=(3,3) or pose.shape!=(4,4) or min(w,h)<=0:
        raise ValueError('Expected calibrated K/c2w and positive source dimensions')
    affine=np.eye(3)
    S=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    for _ in range(clockwise_quarters):
        A=np.array([[0.,-1,h-1],[1,0,0],[0,0,1]])
        fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
        K=np.array([[fy,0,h-1-cy],[0,fx,cx],[0,0,1.]])
        pose[:3,:3]=pose[:3,:3]@S.T
        affine=A@affine
        w,h=h,w
    return K,pose,(w,h),affine


def upright_turns(poses, world_up=(0,0,1)):
    """One sequence-wide vote: make projected world-up point toward image -y."""
    S=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    values=[]
    for pose in poses:
        up=np.asarray(pose,float)[:3,:3].T@np.asarray(world_up,float)
        if np.linalg.norm(up[:2])<.1:
            continue
        values.append([-float((np.linalg.matrix_power(S,k)@up)[1])/np.linalg.norm(up[:2]) for k in range(4)])
    if not values:
        raise ValueError('No reliable projected gravity direction to choose an upright quarter-turn')
    return int(np.argmax(np.median(values,axis=0)))


class _Region(ct.Structure):
    _fields_=[('x',ct.c_int),('y',ct.c_int),('w',ct.c_int),('h',ct.c_int)]


class _Transform(ct.Structure):
    _fields_=[('r',_Region),('op',ct.c_int),('options',ct.c_int),('data',ct.c_void_p),('customFilter',ct.c_void_p)]


def _rotate_bytes(payload, turns):
    library=ctypes.util.find_library('turbojpeg')
    if not library:
        raise RuntimeError('Configured runtime needs installed libturbojpeg for coefficient-lossless JPEG rotation')
    lib=ct.CDLL(library); byte=ct.POINTER(ct.c_ubyte)
    lib.tjInitTransform.restype=ct.c_void_p
    lib.tjTransform.argtypes=[ct.c_void_p,byte,ct.c_ulong,ct.c_int,ct.POINTER(byte),ct.POINTER(ct.c_ulong),ct.POINTER(_Transform),ct.c_int]
    lib.tjTransform.restype=ct.c_int
    lib.tjGetErrorStr2.argtypes=[ct.c_void_p];lib.tjGetErrorStr2.restype=ct.c_char_p
    lib.tjFree.argtypes=[byte];lib.tjDestroy.argtypes=[ct.c_void_p]
    handle=lib.tjInitTransform(); target=byte(); length=ct.c_ulong()
    if not handle:
        raise RuntimeError('Cannot initialize libturbojpeg transform')
    try:
        source=(ct.c_ubyte*len(payload)).from_buffer_copy(payload)
        # Stable legacy TurboJPEG ABI: NONE=0, ROT90=5, ROT180=6, ROT270=7.
        transform=_Transform(op=(0,5,6,7)[turns],options=1|64)
        if lib.tjTransform(handle,source,len(payload),1,ct.byref(target),ct.byref(length),ct.byref(transform),0):
            raise ValueError('Lossless JPEG quarter-turn refused: '+lib.tjGetErrorStr2(handle).decode(errors='replace'))
        return ct.string_at(target,length.value)
    finally:
        if target:lib.tjFree(target)
        lib.tjDestroy(handle)


def rotate_jpeg(source, out, clockwise_quarters):
    source,out=Path(source).resolve(),Path(out).resolve()
    if source==out or out.exists():
        raise ValueError('Preserve the original JPEG and use a distinct new output')
    if type(clockwise_quarters) is not int or clockwise_quarters not in range(4):
        raise ValueError('Use integer clockwise quarter-turns 0..3')
    with Image.open(source) as im:
        if im.format!='JPEG':raise ValueError('Coefficient rotation requires a JPEG source')
        old_size=im.size
    payload=_rotate_bytes(source.read_bytes(),clockwise_quarters)
    with Image.open(io.BytesIO(payload)) as im:
        expected=old_size[::-1] if clockwise_quarters%2 else old_size
        if im.format!='JPEG' or im.size!=expected:raise ValueError('Unexpected transformed JPEG raster')
        im.load()
    out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(payload)
    return str(out)


def prepare_sequence(source_manifest, out, clockwise_quarters=None):
    from aha3d.video_input.fixed_inputs import load_inputs
    source_manifest,out=Path(source_manifest).resolve(),Path(out).resolve()
    if out.exists():raise ValueError('Upright input directory exists; use a new derivative output')
    original=read(source_manifest);data=load_inputs(source_manifest,original['cameras'])
    turns=upright_turns([data.pose(i) for i in range(len(data.frames))]) if clockwise_quarters is None else clockwise_quarters
    out.mkdir(parents=True)
    frames, cameras, errors=[],[],[]
    for slot,frame in enumerate(data.frames):
        target=out/'images'/('frame_%06d.jpg'%frame['source_frame'])
        rotate_jpeg(frame['path'],target,turns)
        K,pose,size,A=rotate_camera(data.K(slot),data.pose(slot),data.size,turns)
        with Image.open(frame['path']) as a,Image.open(target) as b:
            expected=np.rot90(np.asarray(a.convert('RGB')),-turns)
            delta=abs(expected.astype(np.int16)-np.asarray(b.convert('RGB')).astype(np.int16))
            error=dict(max=int(delta.max()),mean=float(delta.mean()))
        errors.append(error)
        frames.append(dict(frame,path=str(target),file=file_record(target),original_path=frame['path'],
                           original_file=frame['file'],decoded_rotation_error=error))
        row=copy.deepcopy(data.cameras['frames'][slot])
        row.update(c2w=pose.tolist(),intrinsics=K.tolist(),intrinsics_source=K.tolist(),
                   original_c2w=data.pose(slot).tolist(),original_intrinsics_source=data.K(slot).tolist())
        cameras.append(row)
    orientation=dict(clockwise_quarters=turns,source_manifest=str(source_manifest),
        source_manifest_file=file_record(source_manifest),source_cameras=str(data.cameras_path),
        source_cameras_file=data.binding['cameras_file'],pixel_affine=A.tolist(),
        pixel_convention='OpenCV integer pixel centres; clockwise u_new=H-1-v, v_new=u',
        jpeg_transform='libturbojpeg coefficient-lossless PERFECT quarter-turn; no crop/recompression; EXIF markers removed',
        decoded_rgb_error_max=max(e['max'] for e in errors),decoded_rgb_error_mean=float(np.mean([e['mean'] for e in errors])),
        world_policy='Camera centres, forward vectors, world frame, scale and timestamps unchanged; local right/down axes rotate')
    camera_data=dict(data.cameras,processed_size_wh=list(size),frames=cameras,orientation=orientation)
    write(out/'cameras.json',camera_data)
    manifest=dict(original,frames=frames,cameras=str(out/'cameras.json'),size_wh=list(size),orientation=orientation,
                  source=str(source_manifest),source_file=file_record(source_manifest),created_at=now(),
                  policy='Upright JPEG derivative with jointly transformed calibration; originals and capture timing preserved')
    write(out/'manifest.json',manifest)
    # Re-open all derivatives through the actual pipeline's input contract.
    load_inputs(out/'manifest.json',out/'cameras.json')
    return manifest
