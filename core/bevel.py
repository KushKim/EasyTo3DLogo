"""Contour offset and bevel strip generation for extruded logo meshes."""

from __future__ import annotations

import math

import numpy as np
import pyclipper

from core.triangulator import LogoShape, _as_ring, _ring_area


CLIP_SCALE = 100.0


def _to_clip(ring: np.ndarray) -> list[tuple[int, int]]:
    return [
        (int(round(float(x) * CLIP_SCALE)), int(round(float(y) * CLIP_SCALE)))
        for x, y in ring
    ]


def _from_clip(path) -> np.ndarray:
    pts = np.array([(p[0] / CLIP_SCALE, p[1] / CLIP_SCALE) for p in path], dtype=np.float64)
    return _as_ring(pts)


def offset_ring(ring: np.ndarray, delta: float) -> np.ndarray | None:
    """Offset a closed ring. Positive delta expands, negative shrinks."""
    ring = _as_ring(ring)
    if len(ring) < 3 or abs(delta) < 1e-4:
        return ring
    pco = pyclipper.PyclipperOffset(miter_limit=2.0, arc_tolerance=0.25 * CLIP_SCALE)
    pco.AddPath(_to_clip(ring), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    solution = pco.Execute(float(delta) * CLIP_SCALE)
    if not solution:
        return None
    # Keep the largest resulting contour if the offset splits.
    best = max(solution, key=lambda path: abs(pyclipper.Area(path)))
    out = _from_clip(best)
    if len(out) < 3 or abs(_ring_area(out)) < 2.0:
        return None
    return out


def inset_shape(shape: LogoShape, width: float) -> LogoShape | None:
    """Inset the solid region: shrink outer ring and expand holes."""
    if width <= 0.05:
        return shape
    outer = offset_ring(shape.outer, -width)
    if outer is None:
        return None
    holes = []
    for hole in shape.holes:
        expanded = offset_ring(hole, width)
        if expanded is None:
            return None
        holes.append(expanded)
    return LogoShape(outer=outer, holes=holes)


def resample_ring(ring: np.ndarray, count: int) -> np.ndarray:
    ring = _as_ring(ring)
    if len(ring) < 3:
        return ring
    closed = np.vstack([ring, ring[0]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-6:
        return ring
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    samples = []
    for i in range(count):
        target = (i / count) * total
        idx = int(np.searchsorted(cumulative, target, side="right") - 1)
        idx = min(max(idx, 0), len(seg) - 1)
        span = max(seg[idx], 1e-8)
        t = (target - cumulative[idx]) / span
        p = closed[idx] * (1.0 - t) + closed[idx + 1] * t
        samples.append(p)
    return np.asarray(samples, dtype=np.float64)


def match_rings(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = max(len(a), len(b), 12)
    count = min(count, 256)
    return resample_ring(a, count), resample_ring(b, count)


def bevel_profile_point(t: float, profile: str) -> tuple[float, float]:
    """Return (radial_factor, z_factor) for t in [0, 1].

    t=0 is the outer/side edge, t=1 is the inset/front edge.
    radial_factor 1 = original contour, 0 = fully inset.
    z_factor 1 = bevel start depth, 0 = front face.
    """
    t = min(1.0, max(0.0, float(t)))
    name = (profile or "linear").lower()
    if name in ("round", "convex"):
        angle = t * math.pi * 0.5
        return math.cos(angle), math.sin(angle)
    if name in ("concave",):
        angle = t * math.pi * 0.5
        return 1.0 - math.sin(angle), 1.0 - math.cos(angle)
    return 1.0 - t, 1.0 - t
