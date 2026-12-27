"""Native metric USD assets and assembly. Loaded by the running Kit worker."""
from pathlib import Path
import numpy as np
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from surfaces import bind_label, expand_rings, project_label, surface


def identifier(value):
    if not isinstance(value, str) or not Sdf.Path.IsValidIdentifier(value):
        raise ValueError(f"Invalid USD identifier: {value!r}")
    return value


def vector(value, n=3):
    v = np.asarray(value, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"Expected {n} finite values: {value}")
    return v


def layer(path, name):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/" + name)
    stage.SetDefaultPrim(root.GetPrim())
    return stage


def material(stage, name, spec):
    path = "/Asset/Looks/" + identifier(name)
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*vector(spec["color"])))
    for prop, default in (("roughness", 0.5), ("metallic", 0.0)):
        shader.CreateInput(prop, Sdf.ValueTypeNames.Float).Set(float(spec.get(prop, default)))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if "friction" in spec:
        static, dynamic = vector(spec["friction"], 2)
        physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physics.CreateStaticFrictionAttr(float(static))
        physics.CreateDynamicFrictionAttr(float(dynamic))
    return mat


def shape(stage, path, part, center, mat, collision):
    if part.get("shape") in ("lathe", "sweep"):
        if collision or stage.GetPrimAtPath(path):
            raise ValueError(f"Expected a unique visual mesh with separate collision proxies: {path}")
        return surface(stage, path, part, center, mat)
    size = vector(part["size"])
    if min(size) <= 0 or stage.GetPrimAtPath(path):
        raise ValueError(f"Duplicate part or nonpositive size: {path}")
    kind = part.get("shape", "box")
    if kind == "box":
        obj = UsdGeom.Cube.Define(stage, path)
        obj.CreateSizeAttr(1.0)
    elif kind == "cylinder" and size[0] == size[1]:
        obj = UsdGeom.Cylinder.Define(stage, path)
        obj.CreateRadiusAttr(0.5)
        obj.CreateHeightAttr(1.0)
    else:
        raise ValueError("Use box or cylinder (equal X/Y diameters)")
    obj.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
    obj.AddTranslateOp().Set(Gf.Vec3d(*center))
    obj.AddRotateXYZOp().Set(Gf.Vec3f(*vector(part.get("rotation", [0]*3))))
    obj.AddScaleOp().Set(Gf.Vec3f(*size))
    binding = UsdShade.MaterialBindingAPI.Apply(obj.GetPrim())
    if collision:
        obj.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim()).CreateCollisionEnabledAttr(True)
        if mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            binding.Bind(mat, materialPurpose="physics")
    else:
        binding.Bind(mat)


def asset(path, obj, materials, camera, photo):
    stage = layer(path, "Asset")
    root = stage.GetDefaultPrim()
    root.SetCustomDataByKey("semantic_class", obj["class"])
    if "mass_kg" in obj:
        mass = float(obj["mass_kg"])
        if not 0 < mass < float("inf"):
            raise ValueError("Dynamic objects require a positive mass")
        UsdPhysics.RigidBodyAPI.Apply(root)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
    looks = {}
    for role in ("Visual", "Collision"):
        UsdGeom.Scope.Define(stage, "/Asset/" + role)
    for part in obj["parts"]:
        key = part["material"]
        if key not in looks:
            looks[key] = material(stage, key, materials[key])
        if part.get("texture"):
            if sum(p["material"] == key for p in obj["parts"]) != 1:
                raise ValueError("Use a dedicated material for each label")
            bind_label(stage, looks[key], project_label(photo, camera, obj, part))
        role = part.get("role", "both")
        if role not in ("both", "visual", "collision"):
            raise ValueError(f"Invalid part role {role}")
        offsets = part.get("offsets", [[0]*3])
        for i, offset in enumerate(offsets):
            name = identifier(part["id"]) + (f"_{i}" if len(offsets) > 1 else "")
            center = vector(part["center"]) + vector(offset)
            for branch in ("Visual", "Collision"):
                if role in ("both", branch.lower()):
                    shape(stage, f"/Asset/{branch}/{name}", part, center, looks[key], branch == "Collision")
    stage.GetRootLayer().Save()


def build(out: Path, spec, photo=None):
    expand_rings(spec)
    (out / "assets").mkdir()
    stage = layer(out / "scene.usda", "World")
    stage.SetTimeCodesPerSecond(60)
    stage.SetEndTimeCode(600)
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(480)
    scene.CreateGravityDirectionAttr((0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    UsdGeom.Xform.Define(stage, "/World/Objects")
    for obj in spec["objects"]:
        name = identifier(obj["id"])
        path = out / "assets" / (name + ".usdc")
        if path.exists():
            raise ValueError(f"Duplicate object {name}")
        asset(path, obj, spec["materials"], spec["camera"], photo)
        item = UsdGeom.Xform.Define(stage, "/World/Objects/" + name)
        root = item.GetPrim()
        root.GetReferences().AddReference("./assets/" + path.name)
        root.SetCustomDataByKey("instance_id", name)
        if "support" in obj:
            root.SetCustomDataByKey("support_id", identifier(obj["support"]))
        item.AddTranslateOp().Set(Gf.Vec3d(*vector(obj.get("position", [0]*3))))
        item.AddRotateZOp().Set(float(obj.get("yaw", 0)))
        if "joint" in obj:
            joint = obj["joint"]
            if "mass_kg" not in obj or obj.get("yaw", 0) != 0:
                raise ValueError("World joints require a dynamic object with zero initial yaw")
            kind = {"hinge": UsdPhysics.RevoluteJoint, "slider": UsdPhysics.PrismaticJoint}[joint["type"]]
            link = kind.Define(stage, "/World/Joints/" + name)
            link.CreateBody1Rel().SetTargets([root.GetPath()])
            anchor = vector(joint["anchor"])
            link.CreateLocalPos0Attr(Gf.Vec3f(*(anchor + vector(obj.get("position", [0]*3)))))
            link.CreateLocalPos1Attr(Gf.Vec3f(*anchor))
            if joint["axis"] not in ("X", "Y", "Z"):
                raise ValueError("Unknown joint axis")
            link.CreateAxisAttr(joint["axis"])
            low, high = vector(joint["limits"], 2)
            if not low <= 0 <= high or low == high:
                raise ValueError("Joint limits must allow the initial pose")
            link.CreateLowerLimitAttr(float(low))
            link.CreateUpperLimitAttr(float(high))

    camera = spec["camera"]
    width, height = camera["resolution"]
    if any(type(n) is not int or not 1 <= n <= 8192 for n in (width, height)):
        raise ValueError("Expected integral camera resolution within 8192 pixels per side")
    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    # USD camera lengths are tenths of a stage unit. Use a 36 mm sensor.
    cam.CreateHorizontalApertureAttr(0.36)
    cam.CreateClippingRangeAttr((0.01, 1000))
    if "c2w" in camera:
        k = np.asarray(camera["K"])
        focal = 0.36 * k[0, 0] / width
        cam.CreateVerticalApertureAttr(float(focal * height / k[1, 1]))
        cam.CreateHorizontalApertureOffsetAttr(float(0.36 * (0.5 - k[0, 2] / width)))
        cam.CreateVerticalApertureOffsetAttr(float(focal * (k[1, 2] - height / 2) / k[1, 1]))
        pose = np.asarray(camera["c2w"]) @ np.diag([1, -1, -1, 1])
        matrix = Gf.Matrix4d(*pose.T.astype(float).ravel().tolist())
    else:
        focal = float(camera["focal_mm"]) / 100
        cam.CreateVerticalApertureAttr(0.36 * height / width)
        eye, target = (Gf.Vec3d(*vector(camera[k])) for k in ("eye", "target"))
        up = Gf.Vec3d(*vector(camera.get("up", [0, 0, 1])))
        if Gf.Cross(target - eye, up).GetLength() < 1e-8:
            raise ValueError("Degenerate camera view")
        matrix = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
    cam.CreateFocalLengthAttr(float(focal))
    cam.AddTransformOp().Set(matrix)
    UsdLux.DomeLight.Define(stage, "/World/Fill").CreateIntensityAttr(float(spec.get("fill", 260)))
    light = UsdLux.DistantLight.Define(stage, "/World/Key")
    light.CreateIntensityAttr(float(spec.get("key", 1700)))
    lights = spec.get("area", [])
    light.CreateAngleAttr(32 if lights else 12)
    light.AddRotateXYZOp().Set((32, 32, 0) if lights else (28, -32, -18))
    for i, (position, size, power) in enumerate(lights):
        rect = UsdLux.RectLight.Define(stage, f"/World/Area{i}")
        rect.CreateWidthAttr(size[0])
        rect.CreateHeightAttr(size[1])
        rect.CreateIntensityAttr(power)
        direction = Gf.Vec3d(*vector(position))
        up = Gf.Vec3d(0, 0, 1) if direction[0] or direction[1] else Gf.Vec3d(0, 1, 0)
        rect.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(direction, Gf.Vec3d(0, 0, .04), up).GetInverse())
    stage.GetRootLayer().Save()
