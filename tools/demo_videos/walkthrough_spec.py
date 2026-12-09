"""Plan an eased entry shot on a captured floor and measure major-object visibility.

    blender -b ROOM.blend --python walkthrough_spec.py -- CAMERAS.json OUT_SPEC.json --room NAME [--seconds 10]

The source poses are OpenCV camera-to-world in room coordinates. The first pose
suggests the entry edge. The planner assumes a metric room with its floor near Z=0.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict, deque
from heapq import heappop, heappush
from itertools import product
import json
import math
from pathlib import Path
import re
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import convex_hull_2d
from mathutils.kdtree import KDTree

CELL = .05
SLAB = (.10, 1.90)
SAMPLE_COUNT = 40
BOX_IN_FRAME = .50
OBJECT_RANGE = (.60, 5.0)
ROOM_MARGIN = .60
MAX_YAW = 150.0
MAX_YAW_RATE = 20.0
MAX_YAW_PER_M = 45.0
MIN_PITCH, MAX_PITCH = -15.0, -8.0
HEIGHT = 1.50
NEAR_STATIC_SPEED = .05
MAX_NEAR_STATIC_SECONDS = 1.5
YAW_STEP = 15
PITCHES = (-25, -15, -5, 5)
BOX_CORNERS = tuple(product((0, 1), repeat=3))
BOX_EDGES = [(i, j) for i, a in enumerate(BOX_CORNERS)
             for j, b in enumerate(BOX_CORNERS) if i < j and sum(x != y for x, y in zip(a, b)) == 1]
HOLD_FRAMES = 6
MAX_SPEED = 0.60
MAX_TURN = 45.0
MIN_SECONDS = 9.0
MAX_SECONDS = 12.0
SIGHT_TOLERANCE = 0.015
STRUCTURE = re.compile(
    r"^(?:(?:hall|bath|background|room|shell)[_. -])*"
    r"(?:walls?|floor(?![_. -](?:box|packing|stack|plant|lamp|mirror)(?:$|[_. -]))|ceiling|structure|"
    r"baseboards?|crown|cornice|windows?|doorway|frame|casing|jamb|soffit|pier|column|breast|"
    r"upper_trim|windowshade|shades?|beams?|cross_return|opening|passage_visible_finish)"
    r"(?:$|[_. -])", re.I
)
RAY_DIRECTIONS = [
    tuple(sign if i == axis else 0 for i in range(3))
    for axis in range(3) for sign in (-1, 1)
] + list(product((-1, 1), repeat=3))
NEIGHBOURS = [
    (i, j, math.hypot(i, j))
    for i, j in product((-1, 0, 1), repeat=2) if i or j
]


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_cameras", type=Path)
    parser.add_argument("out_spec", type=Path)
    parser.add_argument("--room", required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args(argv)
    if not MIN_SECONDS <= args.seconds <= MAX_SECONDS:
        parser.error("--seconds must be between 9 and 12")
    return args


def root_id(obj):
    while obj.parent and not obj.get("instance_id"):
        obj = obj.parent
    return obj.get("instance_id", obj.name)


def grown_hull(hull, grid):
    """An exact Euclidean 1 m offset, including rounded hull corners."""
    inside = np.ones(grid.shape[:2], dtype=bool)
    nearby = np.zeros_like(inside)
    following = np.roll(hull, -1, axis=0)
    winding = np.sign(hull[:, 0] @ following[:, 1] - hull[:, 1] @ following[:, 0])
    for a, b in zip(hull, following):
        edge = b - a
        delta = grid - a
        inside &= winding * (edge[0] * delta[..., 1] - edge[1] * delta[..., 0]) >= 0
        nearest = a + np.clip((delta @ edge) / (edge @ edge), 0, 1)[..., None] * edge
        nearby |= ((grid - nearest) ** 2).sum(axis=-1) <= 1.0
    return inside | nearby


def clip_z(polygon, height, sign):
    """Clip a triangle/polygon against one horizontal half-space."""
    result = []
    for a, b in zip(polygon, [*polygon[1:], polygon[0]]):
        da, db = sign * (a[2] - height), sign * (b[2] - height)
        if da >= 0:
            result.append(a)
        if (da < 0 < db) or (db < 0 < da):
            result.append(a + (b - a) * (da / (da - db)))
    return result


def raster_polygon(polygon, occupied, origin):
    """Mark every grid square touched by the projected convex polygon."""
    xy = np.asarray(polygon)[:, :2]
    lo = np.maximum(0, np.floor((xy.min(axis=0) - origin) / CELL).astype(int))
    hi = np.minimum(occupied.shape, np.floor((xy.max(axis=0) - origin) / CELL).astype(int) + 1)
    if np.any(hi <= lo):
        return
    centres = np.stack(np.meshgrid(*(origin[i] + CELL * (np.arange(lo[i], hi[i]) + 0.5)
                                    for i in range(2)), indexing="ij"), axis=-1)
    hit = np.ones(centres.shape[:2], dtype=bool)
    for edge in np.roll(xy, -1, axis=0) - xy:
        normal = np.array([-edge[1], edge[0]])
        extent = CELL / 2 * np.abs(normal).sum()
        bounds = xy @ normal
        centre = centres @ normal
        hit &= (centre + extent >= bounds.min() - 1e-9) & (centre - extent <= bounds.max() + 1e-9)
    occupied[lo[0]:hi[0], lo[1]:hi[1]] |= hit


def raster_mesh(triangles, occupied, origin):
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    intersects = (low[:, 2] < SLAB[1]) & (high[:, 2] > SLAB[0])
    clipped = intersects & ((low[:, 2] < SLAB[0]) | (high[:, 2] > SLAB[1]))
    for triangle in triangles[clipped]:
        polygon = clip_z(list(triangle), SLAB[0], 1)
        if polygon:
            polygon = clip_z(polygon, SLAB[1], -1)
        if polygon:
            raster_polygon(polygon, occupied, origin)

    triangles, low, high = (values[intersects & ~clipped] for values in (triangles, low, high))
    start = np.floor((low[:, :2] - origin) / CELL).astype(int)
    stop = np.floor((high[:, :2] - origin) / CELL).astype(int)
    single = (start == stop).all(axis=1)
    valid = single & (start >= 0).all(axis=1) & (start < occupied.shape).all(axis=1)
    occupied[tuple(start[valid].T)] = True
    for triangle in triangles[~single]:
        raster_polygon(triangle, occupied, origin)


def world_mesh(obj, mesh):
    vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices)
    matrix = np.asarray(obj.matrix_world)
    vertices = vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    mesh.calc_loop_triangles()
    triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    return vertices, triangles.reshape(-1, 3)


def fill_slab_crossing_solid(mesh, vertices, triangles, grid, low, high, occupied):
    """Fill interiors of closed meshes whose top and bottom both miss the slab."""
    edges = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", edges)
    if not np.all(np.bincount(edges, minlength=len(mesh.edges)) == 2):
        return
    mask = ((grid >= low[:2]) & (grid <= high[:2])).all(axis=-1) & ~occupied
    if not mask.any():
        return

    tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    up = Vector((0, 0, 1))
    for i, j in zip(*np.where(mask)):
        start = Vector((*grid[i, j], SLAB[1]))
        crossings = 0
        while True:
            hit, _, _, _ = tree.ray_cast(start, up)
            if hit is None:
                break
            crossings += 1
            start = hit + 0.0001 * up
        occupied[i, j] = crossings % 2 == 1


def mesh_occupancy(floors, graph, grid, origin):
    occupied = np.zeros(grid.shape[:2], dtype=bool)
    floor = np.zeros_like(occupied)
    for obj in graph.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(graph)
        corners = np.asarray([evaluated.matrix_world @ Vector(co) for co in evaluated.bound_box])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        is_floor = root_id(obj) in floors
        if np.any(hi[:2] < origin) or np.any(lo[:2] > origin + CELL * np.asarray(occupied.shape)):
            continue
        if not is_floor and (hi[2] <= SLAB[0] or lo[2] >= SLAB[1]):
            continue
        mesh = evaluated.to_mesh()
        try:
            vertices, triangles = world_mesh(evaluated, mesh)
            if is_floor:
                tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
                for i, j in zip(*np.where(~floor)):
                    hit, _, _, _ = tree.ray_cast((*grid[i, j], SLAB[0]), (0, 0, -1), 0.35)
                    floor[i, j] = hit is not None
            else:
                raster_mesh(vertices[triangles], occupied, origin)
                if lo[2] < SLAB[0] and hi[2] > SLAB[1]:
                    fill_slab_crossing_solid(mesh, vertices, triangles, grid, lo, hi, occupied)
        finally:
            evaluated.to_mesh_clear()

    return occupied, floor


def largest_region(mask):
    remaining = set(zip(*np.where(mask)))
    largest = []
    while remaining:
        queue = deque([min(remaining)])
        remaining.remove(queue[0])
        region = []
        while queue:
            i, j = queue.popleft()
            region.append((i, j))
            for neighbour in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    queue.append(neighbour)
        if len(region) > len(largest):
            largest = region
    result = np.zeros_like(mask)
    if largest:
        result[tuple(zip(*largest))] = True
    return result


class ArcSpline:
    """The same endpoint and arc-length sampling as build_demo.arc_spline."""

    STEPS = 64

    def __init__(self, points):
        self.points = [Vector(point) for point in points]
        self.lengths = [0.0]
        previous = self.points[0]
        for j in range(1, (len(self.points) - 1) * self.STEPS + 1):
            point = self.sample(j / self.STEPS)
            self.lengths.append(self.lengths[-1] + (point - previous).length)
            previous = point

    def sample(self, t):
        points = self.points
        i = min(int(t), len(points) - 2)
        u = t - i
        a, b, c, d = (points[max(0, i - 1)], points[i], points[i + 1],
                      points[min(i + 2, len(points) - 1)])
        if len(points) == 2:
            return b.lerp(c, u)
        return b + 0.5 * u * ((c - a) + u * ((2 * a - 5 * b + 4 * c - d)
                                             + u * (-a + 3 * b - 3 * c + d)))

    @property
    def length(self):
        return self.lengths[-1]

    def at(self, fraction):
        distance = fraction * self.length
        j = bisect_right(self.lengths, distance)
        if j == len(self.lengths):
            return self.points[-1]
        u = (distance - self.lengths[j - 1]) / (self.lengths[j] - self.lengths[j - 1])
        return self.sample((j - 1 + u) / self.STEPS)



def eased_fraction(index, frames):
    u = index / max(1, frames - 1)
    return u * u * (3 - 2 * u)


def source_positions(source):
    return [tuple(frame["c2w"][axis][3] for axis in (0, 1))
            for frame in source["frames"] if not frame.get("cut")]


def capture_area(source):
    xy = source_positions(source)
    if not xy:
        raise ValueError("No usable aligned source camera poses")
    xy = sorted(set(xy))
    hull = np.asarray(xy)[convex_hull_2d([Vector(p) for p in xy])]
    cell = CELL
    origin = np.floor((hull.min(axis=0) - 1.1) / cell) * cell
    count = np.ceil((hull.max(axis=0) + 1.1 - origin) / cell).astype(int)
    grid = np.stack(np.meshgrid(*(origin[i] + (np.arange(count[i]) + .5) * cell
                                  for i in range(2)), indexing="ij"), axis=-1)
    if len(hull) >= 3:
        captured = grown_hull(hull, grid)
    else:
        start, end = hull[0], hull[-1]
        edge = end - start
        nearest = start
        if np.any(edge):
            nearest = start + np.clip((grid - start) @ edge / (edge @ edge), 0, 1)[..., None] * edge
        captured = ((grid - nearest) ** 2).sum(axis=-1) <= 1.0
    return origin, grid, captured


def top_root(obj):
    while obj.parent is not None:
        obj = obj.parent
    return obj


def floor_meshes(graph):
    for obj in graph.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        name = root_id(obj)
        if re.search(r"(?:^|[_. -])floor(?:$|[_. -])", str(name), re.I):
            height = max((obj.matrix_world @ Vector(p)).z for p in obj.bound_box)
            if -.25 <= height <= SLAB[0]:
                yield name, obj


def grid_tree(points):
    tree = KDTree(len(points))
    for i, xy in enumerate(points):
        tree.insert((*xy, 0), i)
    tree.balance()
    return tree


def floor_component(mask, grid, source):
    """Select the four-connected authored floor hosting the most source poses."""
    cells = np.argwhere(mask)
    if not len(cells):
        raise ValueError("No room floor under the source-camera region")
    xy = grid[mask]
    tree = grid_tree(xy)
    votes = np.zeros(len(cells), dtype=int)
    for point in source_positions(source):
        _, nearest, _ = tree.find((*point, 0))
        votes[nearest] += 1
    labels = {tuple(cell): i for i, cell in enumerate(cells)}
    unvisited = set(labels)
    winner = []
    most_votes = (-1, -1)
    while unvisited:
        start = unvisited.pop()
        pending = [start]
        component = [start]
        for i, j in pending:
            for neighbour in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if neighbour in unvisited:
                    unvisited.remove(neighbour)
                    pending.append(neighbour)
                    component.append(neighbour)
        rank = (sum(int(votes[labels[cell]]) for cell in component), len(component))
        if rank > most_votes:
            winner, most_votes = component, rank
    result = np.zeros_like(mask)
    result[tuple(np.asarray(winner).T)] = True
    return result


def free_space(graph, origin, grid, captured, source):
    floors = {name for name, _ in floor_meshes(graph)}
    occupied, floor = mesh_occupancy(floors, graph, grid, origin)
    if not floors:
        tree = scene_bvh(graph)
        for i, j in zip(*np.where(captured)):
            _, normal, _, _ = tree.ray_cast((*grid[i, j], SLAB[0]), (0, 0, -1), .35)
            floor[i, j] = normal is not None and abs(normal.z) >= .8
    # Use the connected room floor itself for membership. Furniture covers the
    # floor without removing it from the room; it still blocks the camera route.
    room_floor = floor_component(captured & floor, grid, source)
    usable = room_floor & ~occupied
    clearance = np.zeros(captured.shape)
    sites = grid[occupied]
    if len(sites):
        tree = grid_tree(sites)
        for i, j in zip(*np.where(usable)):
            _, _, distance = tree.find((*grid[i, j], 0))
            clearance[i, j] = distance - CELL / math.sqrt(2)
    else:
        clearance[usable] = math.inf
    return clearance, room_floor


def major_objects(graph, grid, room_floor, free_xy):
    groups = defaultdict(list)
    for obj in graph.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        root = top_root(obj)
        name = str(root.get("instance_id") or "")
        if name and not (STRUCTURE.search(name) or STRUCTURE.search(root.name)):
            groups[name].append(obj)

    footprint = grid_tree(grid[room_floor])
    rng = np.random.default_rng(11)
    names, centers, boxes, samples, weights, excluded = [], [], [], [], [], []
    for name, objects in sorted(groups.items()):
        evaluated = [obj.evaluated_get(graph) for obj in objects]
        bounds = np.asarray([obj.matrix_world @ Vector(corner)
                             for obj in evaluated for corner in obj.bound_box])
        low, high = bounds.min(axis=0), bounds.max(axis=0)
        size = high - low
        area = size[0] * size[1]
        volume = area * size[2]
        if area < .15 and size[2] < .8 and volume < .08:
            continue
        center = (low + high) / 2
        _, _, distance = footprint.find((*center[:2], 0))
        if distance > ROOM_MARGIN + 1e-6:
            excluded.append(name)
            continue
        vertices, faces = combined_mesh(evaluated)
        if not len(faces):
            continue
        points = sample_surfaces(vertices, faces, center, free_xy, rng)
        if points is None:
            continue
        names.append(name)
        centers.append(center)
        boxes.append(low + np.asarray(BOX_CORNERS) * size)
        samples.append(points)
        weights.append(max(math.sqrt(area), size[2], volume ** (1 / 3)))
    return names, np.asarray(centers), np.asarray(boxes), np.asarray(samples), np.asarray(weights), excluded


def unit(values):
    return values / np.linalg.norm(values, axis=-1, keepdims=True).clip(1e-9)


def combined_mesh(evaluated_objects):
    vertices, triangles = [], []
    offset = 0
    for obj in evaluated_objects:
        mesh = obj.to_mesh()
        try:
            points, faces = world_mesh(obj, mesh)
            vertices.append(points)
            triangles.append(faces + offset)
            offset += len(points)
        finally:
            obj.to_mesh_clear()
    return np.concatenate(vertices), np.concatenate(triangles)


def sample_surfaces(vertices, faces, center, free_xy, rng):
    """Sample exposed assembly surfaces, then test scene occlusion during playback."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    cumulative = np.cumsum(areas)
    if not cumulative[-1]:
        return None
    pool_size = SAMPLE_COUNT * 8
    picks = np.searchsorted(cumulative, (np.arange(pool_size) + rng.random(pool_size))
                            * cumulative[-1] / pool_size)
    uv = rng.random((pool_size, 2))
    uv = np.where(uv.sum(axis=1)[:, None] > 1, 1 - uv, uv)
    u, v = uv.T[:, :, None]
    points = a[picks] + u * (b[picks] - a[picks]) + v * (c[picks] - a[picks])

    locations = np.column_stack((free_xy, np.full(len(free_xy), 1.475)))
    vectors = locations - center
    distances = np.linalg.norm(vectors, axis=1)
    in_range = (distances >= OBJECT_RANGE[0]) & (distances <= OBJECT_RANGE[1])
    sectors = np.floor((np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi) / (np.pi / 8))
    tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
    exposed = np.zeros(len(points), dtype=bool)
    for sector in np.unique(sectors[in_range]):
        indices = np.flatnonzero(in_range & (sectors == sector))
        nearest = indices[np.argmin(distances[indices])]
        eye = Vector(locations[nearest])
        for i in np.flatnonzero(~exposed):
            ray = Vector(points[i]) - eye
            length = ray.length
            if length > SIGHT_TOLERANCE:
                hit = tree.ray_cast(eye, ray / length, length - SIGHT_TOLERANCE)[0]
                exposed[i] = hit is None
    # Keep the distribution over exposed triangle area, including small surfaces.
    eligible = points[exposed] if exposed.sum() >= SAMPLE_COUNT else points
    return eligible[rng.choice(len(eligible), SAMPLE_COUNT, replace=False)]


def scene_bvh(graph):
    """Cache frame-one renderable geometry for repeated visibility casts."""
    vertices, triangles = combined_mesh(
        obj.evaluated_get(graph) for obj in graph.scene.objects if obj.type == "MESH" and not obj.hide_render
    )
    return BVHTree.FromPolygons(vertices, triangles, all_triangles=True)


def camera_frame(scene):
    camera = scene.camera.data
    if camera.type != "PERSP":
        raise ValueError("The source camera must be perspective")
    return np.asarray(camera.view_frame(scene=scene))


class Visibility:
    def __init__(self, scene, graph, centers, boxes, samples, projection=None):
        self.tree = scene_bvh(graph)
        self.centers = centers
        self.boxes = boxes
        self.samples = samples
        self.sample_thresholds = None
        corners = camera_frame(scene) if projection is None else projection
        slopes = corners[:, :2] / -corners[:, 2, None]
        self.low, self.high = slopes.min(axis=0), slopes.max(axis=0)
        self.rays = [Vector(direction).normalized() for direction in RAY_DIRECTIONS]

    def cast(self, position, direction, limit):
        _, _, _, distance = self.tree.ray_cast(position, direction, limit)
        return distance if distance is not None else math.inf

    def unoccluded(self, origin, delta):
        ray = Vector(delta)
        distance = ray.length
        return distance > SIGHT_TOLERANCE and self.cast(
            origin, ray / distance, distance - SIGHT_TOLERANCE) == math.inf

    def rays_to_samples(self, position, deltas, eligible):
        visible = np.zeros(eligible.shape, dtype=bool)
        origin = Vector(position)
        for i, j in zip(*np.where(eligible)):
            visible[i, j] = self.unoccluded(origin, deltas[i, j])
        return visible

    def range_mask(self, position):
        distance = np.linalg.norm(self.centers - position, axis=1)
        return (distance >= OBJECT_RANGE[0]) & (distance <= OBJECT_RANGE[1])

    def project_coordinates(self, deltas, forwards):
        right = unit(np.cross(forwards, (0, 0, 1)))
        up = np.cross(right, forwards)
        return deltas @ right.T, deltas @ up.T, deltas @ forwards.T

    def in_frame(self, deltas, forwards):
        horizontal, vertical, depth = self.project_coordinates(deltas, forwards)
        return ((depth > .001) & (horizontal >= self.low[0] * depth)
                & (horizontal <= self.high[0] * depth) & (vertical >= self.low[1] * depth)
                & (vertical <= self.high[1] * depth))

    def framed_boxes(self, position, forwards):
        """Test the image overlap of the projected world AABB, clipped at the near plane."""
        horizontal, vertical, depth = self.project_coordinates(self.boxes - position, forwards)
        front = depth > .001
        center_front = depth.mean(axis=1) > .001
        with np.errstate(invalid="ignore"):
            u = horizontal / depth.clip(.001)
            v = vertical / depth.clip(.001)
            left = np.where(front, u, np.inf).min(axis=1)
            right = np.where(front, u, -np.inf).max(axis=1)
            bottom = np.where(front, v, np.inf).min(axis=1)
            top = np.where(front, v, -np.inf).max(axis=1)
        # A box can cross the camera plane even when its centre is in front.
        # Include the intersections of its edges with that plane.
        partial = np.where(center_front & ~front.all(axis=1))
        if len(partial[0]):
            x = horizontal.transpose(0, 2, 1)[partial]
            y = vertical.transpose(0, 2, 1)[partial]
            z = depth.transpose(0, 2, 1)[partial]
            first, last = np.asarray(BOX_EDGES).T
            crosses = (z[:, first] > .001) != (z[:, last] > .001)
            dz = z[:, last] - z[:, first]
            t = np.divide(.001 - z[:, first], dz, out=np.zeros_like(dz), where=crosses)
            edge_u = (x[:, first] + t * (x[:, last] - x[:, first])) / .001
            edge_v = (y[:, first] + t * (y[:, last] - y[:, first])) / .001
            left[partial] = np.minimum(left[partial], np.where(crosses, edge_u, np.inf).min(axis=1))
            right[partial] = np.maximum(right[partial], np.where(crosses, edge_u, -np.inf).max(axis=1))
            bottom[partial] = np.minimum(bottom[partial], np.where(crosses, edge_v, np.inf).min(axis=1))
            top[partial] = np.maximum(top[partial], np.where(crosses, edge_v, -np.inf).max(axis=1))
        width = np.minimum(self.high[0], right) - np.maximum(self.low[0], left)
        height = np.minimum(self.high[1], top) - np.maximum(self.low[1], bottom)
        box_width, box_height = right - left, top - bottom
        valid = center_front & (box_width > 0) & (box_height > 0)
        with np.errstate(invalid="ignore"):
            return valid & (width > 0) & (height > 0) & (
                width * height >= BOX_IN_FRAME * box_width * box_height)

    def frame_seen(self, position, forward, active):
        active = active & self.range_mask(position) & self.framed_boxes(position, forward[None])[:, 0]
        seen = np.zeros(len(active), dtype=bool)
        if not active.any():
            return seen
        deltas = self.samples - position
        eligible = self.in_frame(deltas, forward[None])[:, :, 0]
        origin = Vector(position)
        for i in np.flatnonzero(active & (eligible.sum(axis=1) >= self.sample_thresholds)):
            available = np.flatnonzero(eligible[i])
            visible = 0
            threshold = self.sample_thresholds[i]
            for tested, j in enumerate(available, 1):
                visible += self.unoccluded(origin, deltas[i, j])
                if visible >= threshold:
                    seen[i] = True
                    break
                if visible + len(available) - tested < threshold:
                    break
        return seen

    def clearance(self, position):
        return min(self.cast(position, direction, 3.0) for direction in self.rays)


def directions(yaw, pitch):
    yaw, pitch = np.broadcast_arrays(np.radians(yaw), np.radians(pitch))
    return np.stack((np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)), axis=-1)


def candidate_views(visibility, grid, region, heights):
    """Calibrate against every generated candidate before selecting a route."""
    yaw_bins = np.arange(0, 360, YAW_STEP)
    uniform = directions(yaw_bins[:, None], np.array(PITCHES)[None]).reshape(-1, 3)
    best = np.zeros(len(visibility.centers), dtype=int)
    framed_best = best.copy()
    in_range = np.zeros_like(best, dtype=bool)
    framed = in_range.copy()
    cells = np.argwhere(region)
    regular = cells[np.all(cells % 3 == 1, axis=1)]
    if len(regular) and len(regular) >= min(12, len(cells) // 4):
        # Include narrow boundary cells that would otherwise be isolated from
        # sampled poses on the regular 15 cm grid.
        tree = grid_tree(grid[tuple(regular.T)])
        extra = [tuple(cell) for cell in cells
                 if tree.find((*grid[tuple(cell)], 0))[2] > .14]
        cells = np.concatenate((regular, np.asarray(extra).reshape(-1, 2))).astype(int)
    for height in heights:
        for i, j in cells:
            position = np.array((*grid[i, j], height))
            eligible = visibility.range_mask(position)
            if visibility.clearance(Vector(position)) < .25:
                continue
            in_range |= eligible
            deltas = visibility.samples - position
            clear = visibility.rays_to_samples(position, deltas,
                                               np.broadcast_to(eligible[:, None], deltas.shape[:2]))
            aim = visibility.centers[eligible] - position
            yaw = np.degrees(np.arctan2(aim[:, 1], aim[:, 0]))
            pitch = np.degrees(np.arctan2(aim[:, 2], np.linalg.norm(aim[:, :2], axis=1)))
            targeted = directions(yaw[:, None] + np.array([-15, 0, 15]), pitch[:, None]).reshape(-1, 3)
            forwards = np.concatenate((uniform, targeted))
            origin = Vector(position)
            safe = np.array([abs(aim[2]) < .94 and visibility.cast(origin, Vector(aim), .30) >= .30
                             for aim in forwards], dtype=bool)
            boxes = visibility.framed_boxes(position, forwards) & eligible[:, None] & safe
            center_front = (visibility.centers - position) @ forwards.T > .001
            counts = ((visibility.in_frame(deltas, forwards) & clear[:, :, None]).sum(axis=1)
                      * safe * center_front)
            best = np.maximum(best, counts.max(axis=1))
            framed_best = np.maximum(framed_best, np.where(boxes, counts, 0).max(axis=1))
            framed |= boxes.any(axis=1)
        print(f"Calibrated visible samples at {len(cells)} grid positions, {height:.2f} m eye height", flush=True)

    visibility.sample_thresholds = np.maximum(3, (best + 1) // 2)
    return best, framed_best, in_range, framed



class FloorRoutes:
    def __init__(self, origin, region):
        self.origin = origin
        self.region = region
        self.cells = set(map(tuple, np.argwhere(region)))
        self.paths = {}

    def on_path(self, points):
        cells = np.floor((points[:, :2] - self.origin) / CELL).astype(int)
        return bool((cells >= 0).all() and (cells < self.region.shape).all()
                    and self.region[tuple(cells.T)].all())

    def direct(self, a, b):
        steps = max(1, math.ceil(np.linalg.norm(b - a) / (CELL / 3)))
        cells = np.floor((np.linspace(a, b, steps + 1) - self.origin) / CELL).astype(int)
        return bool((cells >= 0).all() and (cells < self.region.shape).all()
                    and self.region[tuple(cells.T)].all())

    def xy(self, cell):
        return self.origin + (np.asarray(cell) + .5) * CELL

    def shortest(self, start, goal):
        if (start, goal) in self.paths:
            return self.paths[start, goal]
        a, b = self.xy(start), self.xy(goal)
        if self.direct(a, b):
            return [a, b]
        queue = [(math.dist(start, goal), 0.0, start)]
        costs = {start: 0.0}
        previous = {}
        while queue:
            _, distance, cell = heappop(queue)
            if cell == goal:
                break
            if distance > costs[cell]:
                continue
            for dx, dy, step in NEIGHBOURS:
                x, y = cell
                other = x + dx, y + dy
                if other not in self.cells:
                    continue
                if dx and dy and ((x + dx, y) not in self.cells or (x, y + dy) not in self.cells):
                    continue
                cost = distance + step
                if cost < costs.get(other, math.inf):
                    costs[other] = cost
                    previous[other] = cell
                    heappush(queue, (cost + math.dist(other, goal), cost, other))
        if goal not in previous:
            self.paths[start, goal] = self.paths[goal, start] = None
            return None
        cells = [goal]
        while cells[-1] != start:
            cells.append(previous[cells[-1]])
        raw = [self.xy(cell) for cell in reversed(cells)]
        route = [raw[0]]
        index = 0
        while index < len(raw) - 1:
            next_index = len(raw) - 1
            while next_index > index + 1 and not self.direct(raw[index], raw[next_index]):
                next_index -= 1
            route.append(raw[next_index])
            index = next_index
        self.paths[start, goal] = route
        self.paths[goal, start] = route[::-1]
        return route


def polyline_fractions(points):
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return lengths / lengths[-1]


def interpolate(fractions, points, query):
    return np.stack([np.interp(query, fractions, axis) for axis in points.T], axis=-1)


def entry_portal(room_xy, source):
    approach = np.asarray(source_positions(source)[0])
    lower, upper = room_xy.min(axis=0), room_xy.max(axis=0)
    boundary = ((room_xy <= lower + CELL) | (room_xy >= upper - CELL)).any(axis=1)
    edges = room_xy[boundary]
    point = edges[np.argmin(np.linalg.norm(edges - approach, axis=1))]
    return point, unit(room_xy.mean(axis=0) - point)


def rounded_route(route, corner):
    points = [route[0]]
    for before, bend, after in zip(route, route[1:], route[2:]):
        trim = min(corner, .42 * np.linalg.norm(bend - before), .42 * np.linalg.norm(after - bend))
        a = bend + trim * unit(before - bend)
        b = bend + trim * unit(after - bend)
        u = np.linspace(0, 1, 7)[:, None]
        points.extend((1-u)**2 * a + 2*(1-u)*u * bend + u**2 * b)
    return np.asarray([*points, route[-1]])


def path_candidates(floor, entry, inward, min_length, fps):
    cells = np.array(sorted(floor.cells))
    if not len(cells):
        return
    xy = floor.origin + (cells + .5) * CELL
    distances = np.linalg.norm(xy - entry, axis=1)
    near = np.argsort(distances)
    starts = []
    for i in near:
        if distances[i] > distances[near[0]] + .55:
            break
        if all(np.linalg.norm(xy[i] - xy[j]) >= .095 for j in starts):
            starts.append(i)
            if len(starts) == 12:
                break
    step = 2 if min_length == 2.0 else 4
    sampled = np.flatnonzero(np.all(cells % step == 0, axis=1))
    # Keep extremal points as the available aisle can be close to the length floor.
    extremal = np.argsort((xy - entry) @ inward)[-16:]
    endpoint_ids = np.unique(np.r_[sampled, extremal])
    max_length = MAX_SPEED * (MAX_SECONDS - 1/fps) / 1.5
    for start in starts:
        delta = xy[endpoint_ids] - xy[start]
        span = np.linalg.norm(delta, axis=1)
        progress = delta @ inward
        possible = (span >= .65 * min_length) & (span <= max_length) & (progress >= .70)
        end_ids = endpoint_ids[possible]
        # Sample endpoint positions evenly so the far wall does not dominate.
        if len(end_ids) > 95:
            order = np.argsort(span[possible])
            end_ids = end_ids[order[np.linspace(0, len(order) - 1, 95).round().astype(int)]]
        for end in end_ids:
            route = floor.shortest(tuple(cells[start]), tuple(cells[end]))
            if route is None:
                continue
            direction = unit(xy[end] - xy[start])
            if len(route) == 2:
                normal = np.array((-direction[1], direction[0]))
                u = np.linspace(0, 1, 13)[:, None]
                a, b = route
                alternatives = [(1-u)*a + u*b + np.sin(np.pi*u)*depth*normal
                                for depth in (0., .18, -.18)]
            else:
                alternatives = [rounded_route(route, corner) for corner in (.65, .35, .15)]
            for curve in alternatives:
                points = np.column_stack((curve, np.full(len(curve), HEIGHT)))
                length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                if not min_length - .025 <= length <= max_length + .025:
                    continue
                knots = interpolate(polyline_fractions(points), points, np.linspace(0, 1, 12)).round(5).tolist()
                path = ArcSpline(knots)
                if not min_length <= path.length <= max_length:
                    continue
                steps = max(2, math.ceil(path.length / .02))
                positions = np.asarray([path.at(i / steps) for i in range(steps + 1)])
                if not floor.on_path(positions):
                    continue
                tangents = unit(np.diff(positions[:, :2], axis=0))
                if (tangents @ direction < .03).any() or (tangents[:4] @ inward).mean() < .12:
                    continue
                yaw = np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))
                variation = np.abs(np.diff(yaw)).sum()
                peak_bend = np.abs(np.diff(yaw)).max() / (path.length / steps)
                if variation > math.radians(135):
                    continue
                rank = (distances[start] + .22 * variation + .035 * peak_bend, -path.length)
                yield rank, knots, path, positions, yaw


def heading_profiles(path, positions, tangent_yaw, centers, weights, interior, seconds):
    arc = np.linspace(0, 1, len(positions))
    fractions = (arc[1:] + arc[:-1]) / 2
    forward = directions(np.degrees(tangent_yaw), 0)[:, :2]
    mids = (positions[1:, :2] + positions[:-1, :2]) / 2
    delta = centers[None, :, :2] - mids[:, None, :]
    distance = np.linalg.norm(delta, axis=2)
    useful = (distance >= .65) & (distance < 4.0) & (np.einsum('nki,ni->nk', delta, forward) > 0)
    furniture = (delta * (useful * weights / np.maximum(distance, .65)**2)[:, :, None]).sum(axis=1)
    target = unit(unit(furniture) + .40 * unit(interior - mids))
    target_yaw = np.arctan2(target[:, 1], target[:, 0])
    bias = np.degrees((target_yaw - tangent_yaw + np.pi) % (2*np.pi) - np.pi).clip(-30, 30)
    limit = min(MAX_YAW, MAX_YAW_PER_M * path.length, MAX_YAW_RATE * seconds / 1.5) * .87
    models = set()
    for feather in (.0, .4, .8):
        angle = np.degrees(tangent_yaw) + feather * bias
        for slope_factor in (.65, 1.0):
            slope, _ = np.polyfit(fractions, angle, 1)
            sweep = float(np.clip(slope_factor * slope, -limit, limit))
            center = float(np.mean(angle - sweep * (fractions - .5)))
            for offset in (0, -17, 17):
                models.add((round(center + offset, 2), round(sweep, 2)))
    for center, sweep in sorted(models):
        heading = center + (fractions - .5) * sweep
        error = np.abs((heading - np.degrees(tangent_yaw) + 180) % 360 - 180)
        if error.max() <= 72 and error.mean() <= 40:
            yield center, sweep, float(error.mean())


def focus_dolly(path, center, sweep, pitch, count):
    if abs(sweep) < .01:
        offset = 12.0 * directions(center, pitch)
        return [(np.asarray(point) + offset).round(5).tolist() for point in path.points]
    fractions = np.linspace(0, 1, 64)
    eye = np.asarray([path.at(float(u)) for u in fractions])
    focus = eye + 12.0 * directions(center + (fractions - .5)*sweep, pitch)
    return interpolate(polyline_fractions(focus), focus, np.linspace(0, 1, count)).round(5).tolist()


def playback(path, focus, frames):
    fractions = [eased_fraction(i, frames) for i in range(frames)]
    positions = np.asarray([path.at(u) for u in fractions])
    aims = np.asarray([focus.at(u) for u in fractions])
    return positions, unit(aims - positions)


def motion(positions, forwards, fps):
    speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) * fps
    right = unit(np.cross(forwards, (0, 0, 1)))
    up = np.cross(right, forwards)
    trace = sum((axis[1:] * axis[:-1]).sum(axis=1) for axis in (right, up, forwards))
    turn = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))) * fps
    return float(speed.max()), float(turn.max())


def dolly_metrics(positions, forwards, fps):
    steps = np.diff(positions[:, :2], axis=0)
    distance = np.linalg.norm(steps, axis=1)
    heading = np.unwrap(np.arctan2(forwards[:, 1], forwards[:, 0]))
    yaw = np.abs(np.degrees(np.diff(heading)))
    pitch = np.degrees(np.arcsin(np.clip(forwards[:, 2], -1, 1)))
    mid_direction = unit(forwards[1:, :2] + forwards[:-1, :2])
    alignment = np.degrees(np.arccos(np.clip((unit(steps) * mid_direction).sum(axis=1), -1, 1)))
    moving = np.flatnonzero(distance * fps >= NEAR_STATIC_SPEED)
    if not len(moving) or (distance[moving[0]:moving[-1]+1] * fps < NEAR_STATIC_SPEED).any():
        return None
    speed, turn = motion(positions, forwards, fps)
    return {
        "yaw_total_deg": float(yaw.sum()),
        "max_yaw_rate_deg_s": float(yaw.max()*fps),
        "max_yaw_per_m_deg": float((yaw / np.maximum(distance, 1e-9)).max()),
        "yaw_per_m_deg": float(yaw.sum() / distance.sum()),
        "pitch_min_deg": float(pitch.min()), "pitch_max_deg": float(pitch.max()),
        "max_heading_error_deg": float(alignment.max()),
        "mean_heading_error_deg": float(np.average(alignment, weights=distance)),
        "longest_near_static_s": max(moving[0], len(steps)-1-moving[-1]) / fps,
        "max_speed_m_s": speed, "max_turn_deg_s": turn,
    }


def fit_duration(path, focus, seconds, fps):
    minimum = 1 + math.ceil(1.5 * path.length * fps / MAX_SPEED)
    frames = max(minimum, round(seconds * fps))
    while frames <= round(MAX_SECONDS * fps):
        positions, forwards = playback(path, focus, frames)
        stats = dolly_metrics(positions, forwards, fps)
        if stats is None:
            return None
        if (stats["yaw_total_deg"] > MAX_YAW or stats["max_yaw_per_m_deg"] > MAX_YAW_PER_M
                or stats["pitch_min_deg"] < MIN_PITCH or stats["pitch_max_deg"] > MAX_PITCH
                or stats["max_heading_error_deg"] > 75 or stats["mean_heading_error_deg"] > 42
                or stats["longest_near_static_s"] > MAX_NEAR_STATIC_SECONDS):
            return None
        ratio = max(stats["max_speed_m_s"] / MAX_SPEED, stats["max_turn_deg_s"] / MAX_TURN,
                    stats["max_yaw_rate_deg_s"] / MAX_YAW_RATE)
        if ratio <= 1:
            return positions, forwards, stats
        frames = max(frames + 1, 1 + math.ceil((frames - 1) * ratio))
    return None


def check_clearance(visibility, positions, forwards):
    minimum = math.inf
    for i in sorted(set(range(0, len(positions), 4)) | {len(positions) - 1}):
        point, forward = Vector(positions[i]), Vector(forwards[i])
        minimum = min(minimum, visibility.clearance(point))
        if minimum < .25 or visibility.cast(point, forward, .30) < .30:
            return None
    return minimum


def measure_coverage(visibility, positions, forwards, indices, hold_limit=None):
    longest = np.zeros(len(visibility.centers), dtype=int)
    run = longest.copy()
    active = np.ones(len(longest), dtype=bool)
    for i in indices:
        seen = visibility.frame_seen(positions[i], forwards[i], active)
        run = (run + 1) * seen
        longest = np.maximum(longest, run)
        if hold_limit is not None:
            active = longest < hold_limit
            if not active.any():
                break
    return longest


def search(visibility, floor, entry, inward, interior, min_length, weights, seconds, fps):
    paths = sorted(path_candidates(floor, entry, inward, min_length, fps), key=lambda item: item[0])
    selected_paths = []
    occupied_bins = defaultdict(int)
    for item in paths:
        _, _, _, positions, _ = item
        key = (tuple(np.floor(positions[0, :2]/.25).astype(int)),
               tuple(np.floor(positions[-1, :2]/.36).astype(int)))
        if occupied_bins[key] < 2:
            selected_paths.append(item)
            occupied_bins[key] += 1
            if len(selected_paths) >= 42:
                break
    print(f"{len(paths)} progressive paths, {len(selected_paths)} spatial finalists at "
          f"{min_length:.1f} m minimum length", flush=True)

    finalists = []
    for geometry, points, path, dense, tangent_yaw in selected_paths:
        profiles = sorted(heading_profiles(path, dense, tangent_yaw, visibility.centers,
                                           weights, interior, seconds), key=lambda item: item[2])
        for center, sweep, error in profiles[:10]:
            focus = focus_dolly(path, center, sweep, -11.5, len(points))
            result = fit_duration(path, ArcSpline(focus), seconds, fps)
            if result is None:
                continue
            positions, forwards, stats = result
            clearance = check_clearance(visibility, positions, forwards)
            if clearance is None:
                continue
            indices = np.linspace(0, len(positions)-1, 11).round().astype(int)
            active = np.ones(len(weights), dtype=bool)
            present = np.asarray([visibility.frame_seen(positions[i], forwards[i], active)
                                  for i in indices])
            seen = present.any(axis=0)
            quality = (-stats["yaw_total_deg"], -stats["mean_heading_error_deg"],
                       -geometry[0], -abs(len(positions)/fps-seconds))
            score = (*quality, int(present.any(axis=1).sum()), int(seen.sum()), float(seen @ weights))
            finalists.append((score, points, focus, path.length, positions, forwards, clearance, stats))
    print(f"{len(finalists)} dollies meet position, heading, motion and clearance", flush=True)

    best = None
    ranks = set()
    for coarse, *route in sorted(finalists, key=lambda item: item[0], reverse=True):
        points, _, _, positions, forwards, _, _ = route
        key = (tuple(np.floor(np.array(points)[[0,-1], :2].ravel()/.30).astype(int)),
               round(math.degrees(math.atan2(forwards[0,1], forwards[0,0])) / 12))
        if key in ranks:
            continue
        ranks.add(key)
        holds = measure_coverage(visibility, positions, forwards, range(len(positions)), HOLD_FRAMES)
        seen = holds >= HOLD_FRAMES
        rank = (*coarse[:4], int(seen.sum()), float(seen @ weights))
        if best is None or rank > best[0]:
            best = rank, route
        if len(ranks) >= 16:
            break
    if best is None:
        return None
    rank, route = best
    points, focus, length, positions, forwards, clearance, stats = route
    longest = measure_coverage(visibility, positions, forwards, range(len(positions)))
    return rank, (points, focus, length, positions, clearance, stats, longest)


def explain_uncovered(names, longest, best, framed_best, near, framed, thresholds):
    reasons = {}
    for name, run, count, framed_count, in_range, has_box, need in zip(
            names, longest, best, framed_best, near, framed, thresholds):
        if run >= HOLD_FRAMES:
            continue
        if not in_range:
            reasons[name] = "No sampled free camera position at 0.6–5 m."
        elif not has_box:
            reasons[name] = "No candidate framed at least 50% of the projected bounding box."
        elif framed_count < need:
            reasons[name] = (f"At most {framed_count} visible samples with 50% box framing; "
                             f"{need} required from a candidate maximum of {count}.")
        else:
            reasons[name] = (f"Candidate views met the rule; the selected route held it for "
                             f"{run}/{HOLD_FRAMES} consecutive frames.")
    return reasons


def generate(args):
    scene = bpy.context.scene
    # The demo builder copies source intrinsics before setting frame one.
    projection = camera_frame(scene)
    scene.frame_set(1)
    graph = bpy.context.evaluated_depsgraph_get()
    spec = {"room": args.room, "scene": bpy.data.filepath, "fps": 24}
    fps = spec["fps"]
    source = json.loads(args.source_cameras.read_text())
    origin, grid, captured = capture_area(source)
    clearance, room_floor = free_space(graph, origin, grid, captured, source)
    usable_area = largest_region(clearance >= .30).sum() * CELL ** 2
    tiny = usable_area < 1.0
    min_length = 2.0 if tiny else 3.0
    thresholds = (.30, .25) if usable_area < 4.0 else (.30,)
    entry, inward = entry_portal(grid[room_floor], source)
    interior = grid[room_floor].mean(axis=0)
    names, centers, boxes, samples, weights, excluded = major_objects(
        graph, grid, room_floor, grid[clearance >= thresholds[-1]])
    if not names:
        raise ValueError("No major instance_id objects inside the room footprint")
    print(f"{args.room}: entry {entry}, {usable_area:.2f} m² usable clearance, "
          f"{len(names)} major room objects", flush=True)
    visibility = Visibility(scene, graph, centers, boxes, samples, projection)
    best_counts, framed_best, in_range, framed = candidate_views(
        visibility, grid, clearance >= thresholds[-1], (1.45, 1.58, 1.35))
    best = None
    for threshold in thresholds:
        region = clearance >= threshold
        route = search(visibility, FloorRoutes(origin, region), entry, inward, interior,
                       min_length, weights, args.seconds, fps)
        if route is not None:
            rank, result = route
            if best is None or rank > best[0]:
                best = rank, result, threshold
    if best is None:
        raise ValueError(f"No {min_length:.1f} m entry dolly meets the heading, movement and clearance limits")
    _, route, threshold = best
    points, focus, length, positions, minimum, stats, longest = route
    covered = [name for name, run in zip(names, longest) if run >= HOLD_FRAMES]
    reasons = explain_uncovered(names, longest, best_counts, framed_best, in_range, framed,
                                visibility.sample_thresholds)
    frames = len(positions)
    seconds = frames / fps
    report = {
        "trajectory_style": "walk_in_dolly",
        "objects": names, "covered": covered, "uncovered": list(reasons),
        "uncovered_reasons": reasons, "excluded_objects": excluded,
        "coverage": len(covered) / len(names),
        "entry_xy": entry.tolist(),
        "start_distance_from_entry_m": round(float(np.linalg.norm(positions[0,:2] - entry)), 5),
        "inward_travel_m": round(float((positions[-1,:2]-positions[0,:2]) @ inward), 5),
        "min_clearance_m": round(minimum, 5) if math.isfinite(minimum) else None,
        "grid_clearance_threshold_m": threshold, "path_length_m": round(length, 5),
        "min_path_length_m": min_length, "duration_s": seconds,
        "eye_height_m": HEIGHT, "usable_area_at_30cm_m2": round(usable_area, 5),
        "room_footprint_dilation_m": ROOM_MARGIN, "near_static_speed_m_s": NEAR_STATIC_SPEED,
        "best_candidate_visible_samples": dict(zip(names, map(int, best_counts))),
        "required_visible_samples": dict(zip(names, map(int, visibility.sample_thresholds))),
        "longest_visible_run_frames": dict(zip(names, map(int, longest))),
        **{key: round(value, 5) for key, value in stats.items()},
    }
    spec.update(seconds=seconds, camera={"type": "path", "points": points, "focus_points": focus,
                                        "ease": True}, actions=[], walk_report=report)
    if frames > round(args.seconds * fps):
        print(f"Extended to {seconds:.2f} s to fit the eased camera motion", flush=True)
    print("walk_report:", json.dumps(report, ensure_ascii=False), flush=True)
    args.out_spec.parent.mkdir(parents=True, exist_ok=True)
    args.out_spec.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    generate(arguments(sys.argv[sys.argv.index("--") + 1:]))
