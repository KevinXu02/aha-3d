"""Generate visual meshes and compound ring colliders inside Isaac Sim."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade


def expand_rings(spec):
    """Approximate vertical annuli with tangent boxes, keeping the bore clear."""
    segments = 40
    for obj in spec["objects"]:
        parts = []
        for part in obj["parts"]:
            if part.get("shape") != "ring":
                parts.append(part)
                continue
            inner, outer = part["inner"], part["outer"]
            if part.get("role") != "collision" or not 0 < inner < outer or any(part.get("rotation", [])):
                raise ValueError("Use upright collision rings with 0 < inner < outer")
            for i in range(segments):
                angle = i * 2 * np.pi / segments
                radial = np.array([np.cos(angle), np.sin(angle), 0])
                center = np.asarray(part["center"]) + (inner + outer) / 2 * radial
                parts.append(
                    dict(
                        part,
                        id=f"{part['id']}_{i}",
                        shape="box",
                        center=center.tolist(),
                        rotation=[0, 0, i * 360 / segments],
                        size=[outer - inner, 2 * outer * np.tan(np.pi / segments), part["height"]],
                    )
                )
        obj["parts"] = parts


def sections(part):
    """Return a grid of rings in metres. Profile and sweep rows use millimetres."""
    lathe = part["shape"] == "lathe"
    angle = np.linspace(0, 2 * np.pi, 192 if lathe else 40, endpoint=False)
    rows = []
    if lathe:
        for radius, z, *fluting in part["profile"]:
            if len(fluting) > 1 or radius <= abs(fluting[0] if fluting else 0):
                raise ValueError("Lathe radius must exceed flute amplitude")
            r = radius + (fluting[0] if fluting else 0) * np.cos(36 * angle)
            rows.append(np.stack((r * np.cos(angle), r * np.sin(angle), np.full_like(angle, z)), axis=1))
    else:
        points = np.asarray(part["path"], dtype=float)
        tangents = np.gradient(points[:, :2], axis=0)
        lengths = np.linalg.norm(tangents, axis=1)
        if np.any(lengths == 0) or np.any(points[:, 2:] <= 0):
            raise ValueError("Sweep needs distinct points and positive section dimensions")
        # Rounded rectangular section in the plane perpendicular to the path.
        a, b = np.cos(angle), np.sin(angle)
        a, b = np.sign(a) * abs(a) ** 0.72, np.sign(b) * abs(b) ** 0.72
        for (x, z, width, height), (dx, dz) in zip(points, tangents / lengths[:, None]):
            rows.append(np.stack((x - dz * b * height, width * a, z + dx * b * height), axis=1))
    if len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("A surface needs at least two finite sections")
    return np.asarray(rows) * 0.001


def surface(stage, path, part, center, mat):
    points = sections(part)
    n = points.shape[1]
    vertices = points.reshape(-1, 3)
    grid = np.arange(len(vertices)).reshape(-1, n)
    next_col = np.roll(grid, -1, axis=1)
    faces = np.stack((grid[:-1], next_col[:-1], next_col[1:], grid[1:]), axis=-1)
    counts = [4] * (faces.size // 4)
    indices = faces.ravel().tolist()
    # Closed sleeve profiles already return to the first ring.
    if not np.array_equal(points[0], points[-1]):
        counts.extend([n, n])
        indices.extend(grid[0, ::-1].tolist())
        indices.extend(grid[-1].tolist())
    tangent = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    normals = np.cross(tangent, np.gradient(points, axis=0)).reshape(-1, 3)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-15)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(vertices.tolist())
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateNormalsAttr(normals.tolist())
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateExtentAttr([Gf.Vec3f(*vertices.min(0)), Gf.Vec3f(*vertices.max(0))])
    mesh.AddTranslateOp().Set(Gf.Vec3d(*center))
    mesh.AddRotateXYZOp().Set(Gf.Vec3f(*part.get("rotation", [0, 0, 0])))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    if part.get("texture"):
        z = vertices[:, 2]
        if not np.ptp(z):
            raise ValueError("A textured sleeve needs positive height")
        u = (np.arange(len(z)) / n + 0.75) % 1
        uv = np.column_stack((u, (z - z.min()) / np.ptp(z)))[indices]
        # Split UVs along the back seam so no face spans the entire label.
        sides = uv[: faces.size, 0].reshape(-1, 4)
        sides[(np.ptp(sides, axis=1) > 0.5)[:, None] & (sides < 0.5)] += 1
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        ).Set(uv.tolist())


def project_label(photo, camera, obj, part):
    """Sample a vertical cylinder from the first view. Unseen texels stay neutral."""
    if (
        photo is None
        or part.get("shape") != "lathe"
        or part.get("role") != "visual"
        or any(part.get("rotation", [0, 0, 0])[:2])
        or "offsets" in part
    ):
        raise ValueError("A label requires a reference and a single upright visual lathe")
    profile = np.asarray([row[:2] for row in part["profile"]]) * 0.001
    angle, z = np.meshgrid(
        np.linspace(-np.pi, np.pi, 1280), np.linspace(profile[:, 1].max(), profile[:, 1].min(), 384)
    )
    yaw = np.radians(obj.get("yaw", 0))
    center = np.array(part["center"], dtype=float)
    center[:2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]] @ center[:2]
    angle += yaw + np.radians(part.get("rotation", [0, 0, 0])[2])
    radial = np.stack((np.sin(angle), -np.cos(angle), np.zeros_like(angle)), axis=-1)
    points = center + np.asarray(obj.get("position", [0, 0, 0])) + profile[:, 0].max() * radial
    points[:, :, 2] += z
    w, h = camera["resolution"]
    if "c2w" in camera:
        pose = np.asarray(camera["c2w"])
        eye, axes, intrinsics = pose[:3, 3], pose[:3, :3], np.asarray(camera["K"])
    else:
        eye = np.asarray(camera["eye"])
        forward = np.asarray(camera["target"]) - eye
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, camera.get("up", [0, 0, 1]))
        right /= np.linalg.norm(right)
        axes = np.column_stack((right, np.cross(forward, right), forward))
        f = camera["focal_mm"] * w / 36
        intrinsics = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    q = (points - eye) @ axes @ intrinsics.T
    x, y = np.rint(q[:, :, :2] / np.maximum(q[:, :, 2:], 1e-9)).transpose(2, 0, 1)
    facing = np.sum(radial * (eye - points), axis=2) / np.linalg.norm(eye - points, axis=2)
    visible = (q[:, :, 2] > 0) & (x >= 0) & (y >= 0) & (x < w) & (y < h) & (facing > 0)
    tex = np.full((*z.shape, 3), 230, dtype=np.uint8)
    weight = np.clip(facing[visible] / 0.15, 0, 1)[:, None]
    samples = np.asarray(photo)[y[visible].astype(int), x[visible].astype(int)]
    tex[visible] = weight * samples + (1 - weight) * 230
    return Image.fromarray(tex)


def bind_label(stage, mat, label):
    root = Path(stage.GetRootLayer().realPath)
    filename = f"{root.stem}-{mat.GetPrim().GetName()}.png"
    label.save(root.parent / filename)
    reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    texture = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Print"))
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + filename))
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    shader = UsdShade.Shader.Get(stage, mat.GetPath().AppendChild("Surface"))
    shader.GetInput("diffuseColor").ConnectToSource(texture.ConnectableAPI(), "rgb")
