"""Reopen the output and test actual PhysX collision paths and support."""
import numpy as np
import omni.timeline
import omni.usd
from omni.physx import get_physx_interface, get_physx_scene_query_interface, get_physx_simulation_interface
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdShade

from author import vector


def reopen(app, path, spec):
    context = omni.usd.get_context()
    if not context.open_stage(str(path)):
        raise RuntimeError(f"Cannot reopen {path}")
    app.update()
    stage = context.get_stage()
    if (stage.GetDefaultPrim().GetPath() != "/World" or UsdGeom.GetStageMetersPerUnit(stage) != 1
            or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z):
        raise ValueError("Unexpected root, units or up axis")
    counts = {}
    for obj in spec["objects"]:
        name = obj["id"]
        root = stage.GetPrimAtPath("/World/Objects/" + name)
        counts[name] = {}
        for branch in ("Visual", "Collision"):
            parts = root.GetChild(branch).GetChildren()
            expected = sum(len(p.get("offsets", [None])) for p in obj["parts"]
                           if p.get("role", "both") in ("both", branch.lower()))
            if len(parts) != expected or (not parts and branch == "Visual"):
                raise ValueError(f"Incomplete {name}/{branch} geometry")
            for prim in parts:
                collider = prim.HasAPI(UsdPhysics.CollisionAPI)
                hidden = UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
                if collider != (branch == "Collision") or hidden != collider:
                    raise ValueError(f"Invalid collision or visibility: {prim}")
                if not collider and not UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]:
                    raise ValueError(f"Missing material: {prim}")
            counts[name][branch] = len(parts)
    return stage, counts


def raycast(test):
    origin = vector(test["from"])
    delta = vector(test["to"]) - origin
    distance = float(np.linalg.norm(delta))
    if distance == 0:
        raise ValueError("Zero-length ray")
    hit = get_physx_scene_query_interface().raycast_closest(tuple(origin), tuple(delta / distance), distance)
    path = hit["collision"] if hit["hit"] else None
    height = float(hit["position"][2]) if path else None
    expected = test["hit"]
    ok = path is None if expected is None else bool(path and path.startswith(f"/World/Objects/{expected}/Collision/"))
    if "height" in test:
        ok = ok and height is not None and abs(height - test["height"]) < 0.002
    return dict(test=test, path=path, height=height, passed=ok)


def joint_test(app, stage, spec):
    tests = [obj for obj in spec["objects"] if "test_target" in obj.get("joint", {})]
    if not tests:
        return []
    timeline = omni.timeline.get_timeline_interface()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.RemovePrim("/Probe")
        for obj in tests:
            joint = obj["joint"]
            link = stage.GetPrimAtPath("/World/Joints/" + obj["id"])
            mode = "linear" if joint["type"] == "slider" else "angular"
            drive = UsdPhysics.DriveAPI.Apply(link, mode)
            drive.CreateTypeAttr("acceleration")
            drive.CreateStiffnessAttr(100)
            drive.CreateDampingAttr(20)
            drive.CreateTargetPositionAttr(float(joint["test_target"]))
    timeline.play()
    app.update()
    SimulationManager.step(steps=round(2 / SimulationManager.get_physics_dt()))
    results = []
    for obj in tests:
        joint = obj["joint"]
        axis = "XYZ".index(joint["axis"])
        pose = get_physx_interface().get_rigidbody_transformation("/World/Objects/" + obj["id"])
        if not pose["ret_val"]:
            raise RuntimeError(f"Missing joint body: {obj['id']}")
        if joint["type"] == "slider":
            actual = pose["position"][axis] - obj.get("position", [0]*3)[axis]
            tolerance = 0.005
        else:
            q = pose["rotation"]
            actual = float(np.degrees(2 * np.arctan2(q[axis], q[3])))
            tolerance = 1.0
        target = float(joint["test_target"])
        results.append(dict(id=obj["id"], target=target, actual=actual, passed=abs(actual - target) < tolerance))
    timeline.stop()
    app.update()
    return results


def simulate(app, stage, spec):
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    app.update()
    SimulationManager.step()
    rays = [raycast(test) for test in spec["rays"]]
    timeline.stop()
    app.update()
    if not rays:
        raise ValueError("Provide collision ray tests")

    test = spec["drop"]
    edge, center = float(test["edge"]), vector(test["center"])
    expected = float(test["surface_z"]) + edge / 2
    if edge <= 0 or center[2] <= expected + 0.01:
        # Preserve the preview and ray results for the next photo round.
        error = "The probe needs a positive edge and more than 10 mm of clearance below its bottom face."
        drop = dict(test=test, passed=False, executed=False, error=error)
        return dict(rays=rays, drop=drop, joints=[], passed=False)
    # Temporary probe is never authored into the delivered layer.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        cube = UsdGeom.Cube.Define(stage, "/Probe")
        cube.CreateSizeAttr(edge)
        cube.CreateExtentAttr([Gf.Vec3f(-edge / 2), Gf.Vec3f(edge / 2)])
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.1)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
    contacts = set()

    def record(headers, data):
        for h in headers:
            paths = {str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0, h.collider1)}
            if "/Probe" in paths:
                contacts.update(paths - {"/Probe"})

    subscription = get_physx_simulation_interface().subscribe_contact_report_events(record)
    timeline.play()
    app.update()
    dt = SimulationManager.get_physics_dt()
    heights = []
    for _ in range(round(2 / dt)):
        SimulationManager.step()
        pose = get_physx_interface().get_rigidbody_transformation("/Probe")
        if not pose["ret_val"]:
            raise RuntimeError("No PhysX transform for drop probe")
        heights.append(float(pose["position"][2]))
    timeline.stop()
    app.update()
    del subscription
    stable = heights[-max(2, round(0.25 / dt)):]
    prefix = f"/World/Objects/{test['support']}/Collision/"
    penetration = max(0, expected - min(heights))
    ok = (bool(contacts) and all(p.startswith(prefix) for p in contacts)
          and max(abs(z - expected) for z in stable) < 0.005 and penetration < 0.005)
    drop = dict(test=test, mass_kg=0.1, steps=len(heights), dt=dt, contacts=sorted(contacts),
                expected_z=expected, final_z=heights[-1], min_z=min(heights), max_penetration=penetration, passed=ok)
    joints = joint_test(app, stage, spec)
    return dict(rays=rays, drop=drop, joints=joints, passed=ok and all(r["passed"] for r in rays + joints))
