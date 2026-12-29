"""Contour extraction and polygon triangulation with holes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import mapbox_earcut as earcut
except ImportError as exc:  # pragma: no cover - packaging/runtime guard
    raise ImportError(
        "mapbox-earcut이 설치되어 있지 않습니다. "
        "python -m pip install mapbox-earcut 를 실행하세요."
    ) from exc


MIN_CONTOUR_ARC = 5.0
MIN_SHAPE_AREA = 8.0
MIN_HOLE_AREA = 4.0


@dataclass
class LogoShape:
    """One filled island: outer ring plus zero or more hole rings, in pixel space."""

    outer: np.ndarray
    holes: list[np.ndarray]


def _as_ring(contour: np.ndarray) -> np.ndarray:
    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(pts) >= 2 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return pts
    cleaned = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) >= 0.15:
            cleaned.append(p)
    if len(cleaned) >= 2 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < 0.15:
        cleaned = cleaned[:-1]
    return np.asarray(cleaned, dtype=np.float64)


def _ring_area(ring: np.ndarray) -> float:
    if len(ring) < 3:
        return 0.0
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _ensure_winding(ring: np.ndarray, clockwise: bool) -> np.ndarray:
    area = _ring_area(ring)
    is_clockwise = area < 0.0
    if is_clockwise != clockwise:
        return ring[::-1].copy()
    return ring


def simplify_ring(ring: np.ndarray, epsilon: float) -> np.ndarray:
    if len(ring) < 3:
        return ring
    contour = ring.reshape(-1, 1, 2).astype(np.float32)
    approx = cv2.approxPolyDP(contour, max(0.05, float(epsilon)), True)
    simplified = _as_ring(approx)
    if len(simplified) < 3:
        return ring
    return simplified


def extract_logo_shapes(
    alpha: np.ndarray,
    threshold: int = 48,
    epsilon: float | None = None,
    max_vertices: int = 180000,
) -> list[LogoShape]:
    """Extract filled islands and holes from a logo alpha mask.

    Uses OpenCV RETR_CCOMP so outer contours and interior holes stay paired.
    Nested islands inside holes become separate top-level shapes.
    """
    if alpha.ndim != 2:
        raise ValueError("알파 마스크는 2차원 배열이어야 합니다.")

    h, w = alpha.shape
    mask = (alpha >= int(threshold)).astype(np.uint8) * 255
    # Cover anti-aliased fringe pixels so the mesh does not clip soft edges.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return []

    if epsilon is None:
        epsilon = max(0.25, min(w, h) * 0.00035)

    hier = hierarchy[0]
    raw_shapes: list[tuple[np.ndarray, list[np.ndarray]]] = []
    for i, info in enumerate(hier):
        _nxt, _prv, child, parent = (int(v) for v in info)
        if parent != -1:
            continue
        outer = _as_ring(contours[i])
        if len(outer) < 3 or cv2.arcLength(outer.astype(np.float32).reshape(-1, 1, 2), True) < MIN_CONTOUR_ARC:
            continue
        if abs(_ring_area(outer)) < MIN_SHAPE_AREA:
            continue
        holes: list[np.ndarray] = []
        hole_idx = child
        while hole_idx != -1:
            hole = _as_ring(contours[hole_idx])
            if (
                len(hole) >= 3
                and cv2.arcLength(hole.astype(np.float32).reshape(-1, 1, 2), True) >= MIN_CONTOUR_ARC
                and abs(_ring_area(hole)) >= MIN_HOLE_AREA
            ):
                holes.append(hole)
            hole_idx = int(hier[hole_idx][0])
        raw_shapes.append((outer, holes))

    shapes: list[LogoShape] = []
    current_eps = float(epsilon)
    for _attempt in range(8):
        shapes = []
        vertex_est = 0
        for outer, holes in raw_shapes:
            outer_s = simplify_ring(outer, current_eps)
            holes_s = [simplify_ring(hole, current_eps) for hole in holes]
            holes_s = [hole for hole in holes_s if len(hole) >= 3]
            if len(outer_s) < 3:
                continue
            shapes.append(LogoShape(outer=outer_s, holes=holes_s))
            vertex_est += len(outer_s) + sum(len(hole) for hole in holes_s)
        if vertex_est * 8 <= max_vertices:
            break
        current_eps *= 1.55

    return shapes


def triangulate_shape(shape: LogoShape) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate one outer ring with holes.

    Returns (vertices Nx2 float64 pixel coords, indices Mx3 uint32).
    """
    outer = _ensure_winding(_as_ring(shape.outer), clockwise=False)
    holes = [_ensure_winding(_as_ring(hole), clockwise=True) for hole in shape.holes]
    holes = [hole for hole in holes if len(hole) >= 3]
    if len(outer) < 3:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 3), dtype=np.uint32)

    rings = [outer] + holes
    vertices = np.vstack(rings).astype(np.float64)
    ring_ends = np.cumsum([len(ring) for ring in rings], dtype=np.uint32)

    try:
        indices = earcut.triangulate_float64(vertices, ring_ends)
    except Exception as exc:
        raise RuntimeError("로고 윤곽 삼각분할에 실패했습니다.") from exc

    indices = np.asarray(indices, dtype=np.uint32).reshape(-1, 3)
    if indices.size == 0:
        raise RuntimeError("로고 윤곽을 삼각형으로 분할하지 못했습니다.")

    # Drop degenerate triangles that earcut can emit on nearly collinear edges.
    kept = []
    for tri in indices:
        a, b, c = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        area = abs(_ring_area(np.vstack([a, b, c])))
        if area >= 1e-4:
            kept.append(tri)
    if not kept:
        raise RuntimeError("유효한 로고 삼각형이 생성되지 않았습니다.")
    return vertices, np.asarray(kept, dtype=np.uint32)


def rasterize_triangles(
    width: int,
    height: int,
    vertices: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Rasterize pixel-space triangles into a binary mask for tests."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(indices) == 0:
        return mask
    for tri in indices:
        pts = np.round(vertices[tri]).astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 255)
    return mask
