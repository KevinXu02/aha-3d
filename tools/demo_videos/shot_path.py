"""Time-parametrised camera for highlight reels: one Catmull-Rom spline through every shot's start/end pose.

Knots are placed at their times, so velocity is continuous everywhere: slow inside shots (short distance over
long time) and smoothly faster in the transitions, with no jolts at shot boundaries.
"""
from bisect import bisect_right
import math

from mathutils import Vector


def shot_keys(c):
    keys, t = [], 0.
    for i, s in enumerate(c['shots']):
        if i:
            t += c.get('transition_s', 1.3)
        keys.append((t, Vector(s['from']), Vector(s['focus_from'])))
        t += s['seconds']
        keys.append((t, Vector(s['to']), Vector(s['focus_to'])))
    return keys


def _spline(times, pts, now):
    n = len(pts)
    j = 0
    while j < n - 2 and now > times[j + 1]:
        j += 1
    t0, t1 = times[j], times[j + 1]
    h = t1 - t0
    u = min(1., max(0., (now - t0) / h))

    def tangent(i):  # finite-difference velocity in time; zero at the ends (start and stop at rest)
        if i == 0 or i == n - 1:
            return Vector((0, 0, 0))
        return (pts[i + 1] - pts[i - 1]) / (times[i + 1] - times[i - 1])

    m0, m1 = tangent(j) * h, tangent(j + 1) * h
    u2, u3 = u * u, u * u * u
    return (pts[j] * (2 * u3 - 3 * u2 + 1) + m0 * (u3 - 2 * u2 + u) + pts[j + 1] * (-2 * u3 + 3 * u2)
            + m1 * (u3 - u2))


MAX_DOWN = math.radians(12)  # steepest downward pitch allowed in the middle of a transition


def shot_pose(keys, now):
    times = [k[0] for k in keys]
    pos, focus = _spline(times, [k[1] for k in keys], now), _spline(times, [k[2] for k in keys], now)
    # Transitions (odd key segments) keep the camera near level so it never swings down to the floor; the limit
    # fades in and out with sin(pi*u), so shots themselves are unchanged and the hand-over is smooth.
    j = max(0, min(len(times) - 2, bisect_right(times, now) - 1))
    if j % 2 == 1:
        u = (now - times[j]) / (times[j + 1] - times[j])
        d = focus - pos
        flat = math.hypot(d.x, d.y)
        pitch = math.atan2(d.z, flat)
        if pitch < -MAX_DOWN and flat > 1e-6:
            pitch += (-MAX_DOWN - pitch) * math.sin(math.pi * u)
            focus = Vector((focus.x, focus.y, pos.z + math.tan(pitch) * flat))
    return pos, focus
