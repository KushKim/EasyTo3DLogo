"""Build cached 3D logo meshes: front, back, side walls, and optional bevel."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.bevel import bevel_profile_point, inset_shape, match_rings
from core.triangulator import LogoShape, extract_logo_shapes, triangulate_shape


FACE_STRIDE = 8  # x, y, z, u, v, nx, ny, nz
SIDE_STRIDE = 6  # x, y, z, nx, ny, nz


@dataclass
class MeshPart:
    vertices: np.ndarray
    indices: np.ndarray
    stride: int

    @property
    def vertex_count(self) -> int:
        return 0 if self.vertices.size == 0 else int(self.vertices.shape[0])

    @property
    def index_count(self) -> int:
        return 0 if self.indices.size == 0 else int(self.indices.size)

    @property
    def empty(self) -> bool:
        return self.vertex_count == 0 or self.index_count == 0


@dataclass
class LogoMesh:
    width: int
    height: int
    front: MeshPart
    back: MeshPart
    side: MeshPart
    bevel: MeshPart
    shapes: list[LogoShape] = field(default_factory=list)
    cache_key: tuple = ()

    @property
    def has_geometry(self) -> bool:
        return not self.front.empty


def empty_mesh(width: int = 1, height: int = 1) -> LogoMesh:
    empty_face = MeshPart(
        vertices=np.zeros((0, FACE_STRIDE), dtype=np.float32),
        indices=np.zeros((0,), dtype=np.uint32),
        stride=FACE_STRIDE,
    )
    empty_side = MeshPart(
        vertices=np.zeros((0, SIDE_STRIDE), dtype=np.float32),
        indices=np.zeros((0,), dtype=np.uint32),
        stride=SIDE_STRIDE,
    )
    return LogoMesh(
        width=width,
        height=height,
        front=empty_face,
        back=empty_face,
        side=empty_side,
        bevel=empty_side,
    )


def pixel_to_local(px: float, py: float, width: int, height: int) -> tuple[float, float]:
    """Convert image pixel coordinates to the renderer's Y-up local space."""
    x = (float(px) + 0.5) / float(width) - 0.5
    y = 0.5 - (float(py) + 0.5) / float(height)
    return x, y


def pixel_to_uv(px: float, py: float, width: int, height: int) -> tuple[float, float]:
    u = (float(px) + 0.5) / float(width)
    v = (float(py) + 0.5) / float(height)
    return u, v


def _build_normal_field(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    pad = 6
    alpha_padded = cv2.copyMakeBorder(
        alpha.astype(np.float32), pad, pad, pad, pad,
        cv2.BORDER_CONSTANT, value=0.0,
    )
    smooth = cv2.GaussianBlur(alpha_padded, (0, 0), 2.2)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=5)
    return grad_x, grad_y, pad


def _sample_outward_normal(
    px: float,
    py: float,
    width: int,
    height: int,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    pad: int,
    fallback: tuple[float, float],
) -> tuple[float, float]:
    ix = min(width - 1, max(0, int(round(px)))) + pad
    iy = min(height - 1, max(0, int(round(py)))) + pad
    # Image gradient points toward opaque pixels; negate X and flip Y for GL space.
    nx = -float(grad_x[iy, ix])
    ny = float(grad_y[iy, ix])
    mag = math.hypot(nx, ny)
    if mag > 1e-4:
        return nx / mag, ny / mag
    return fallback


def _append_face(
    vertices_px: np.ndarray,
    indices: np.ndarray,
    width: int,
    height: int,
    z: float,
    normal: tuple[float, float, float],
    reverse: bool,
) -> tuple[list[float], list[int]]:
    verts: list[float] = []
    for px, py in vertices_px:
        x, y = pixel_to_local(px, py, width, height)
        u, v = pixel_to_uv(px, py, width, height)
        verts.extend((x, y, z, u, v, normal[0], normal[1], normal[2]))
    idx: list[int] = []
    for a, b, c in indices:
        if reverse:
            idx.extend((int(a), int(c), int(b)))
        else:
            idx.extend((int(a), int(b), int(c)))
    return verts, idx


def _build_side_walls(
    shapes: list[LogoShape],
    width: int,
    height: int,
    alpha: np.ndarray,
    z_front: float,
    z_back: float,
) -> tuple[np.ndarray, np.ndarray]:
    grad_x, grad_y, pad = _build_normal_field(alpha)
    verts: list[float] = []
    indices: list[int] = []

    def add_ring(ring: np.ndarray):
        n_pts = len(ring)
        if n_pts < 3:
            return
        normals = []
        for i in range(n_pts):
            px, py = float(ring[i][0]), float(ring[i][1])
            prev_pt = ring[(i - 1) % n_pts]
            next_pt = ring[(i + 1) % n_pts]
            dx = float(next_pt[0]) - float(prev_pt[0])
            dy = float(next_pt[1]) - float(prev_pt[1])
            length = math.hypot(dx, dy)
            # Pixel-space tangent (dx, dy) -> outward fallback in GL space.
            fallback = (dy / length, dx / length) if length > 1e-4 else (0.0, 1.0)
            normals.append(
                _sample_outward_normal(px, py, width, height, grad_x, grad_y, pad, fallback)
            )

        base = len(verts) // SIDE_STRIDE
        for i in range(n_pts):
            px, py = float(ring[i][0]), float(ring[i][1])
            x, y = pixel_to_local(px, py, width, height)
            nx, ny = normals[i]
            verts.extend((x, y, z_front, nx, ny, 0.0))
            verts.extend((x, y, z_back, nx, ny, 0.0))

        for i in range(n_pts):
            j = (i + 1) % n_pts
            p1 = ring[i]
            p2 = ring[j]
            if math.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1])) < 0.2:
                continue
            i0 = base + i * 2
            i1 = base + j * 2
            # front_i, back_i, back_j, front_j
            indices.extend((i0, i0 + 1, i1 + 1, i0, i1 + 1, i1))

    for shape in shapes:
        add_ring(shape.outer)
        for hole in shape.holes:
            add_ring(hole)

    if not verts:
        return (
            np.zeros((0, SIDE_STRIDE), dtype=np.float32),
            np.zeros((0,), dtype=np.uint32),
        )
    return (
        np.asarray(verts, dtype=np.float32).reshape(-1, SIDE_STRIDE),
        np.asarray(indices, dtype=np.uint32),
    )


def _build_bevel_mesh(
    shapes: list[LogoShape],
    inset_shapes: list[LogoShape],
    width: int,
    height: int,
    alpha: np.ndarray,
    bevel_ratio: float,
    segments: int,
    profile: str,
    smoothness: float,
) -> tuple[np.ndarray, np.ndarray]:
    grad_x, grad_y, pad = _build_normal_field(alpha)
    verts: list[float] = []
    indices: list[int] = []
    segments = max(1, int(segments))
    smooth = min(1.0, max(0.0, float(smoothness)))

    def add_strip(outer_ring: np.ndarray, inner_ring: np.ndarray):
        outer_r, inner_r = match_rings(outer_ring, inner_ring)
        n_pts = len(outer_r)
        if n_pts < 3:
            return
        base = len(verts) // SIDE_STRIDE
        for s in range(segments + 1):
            t = s / segments
            radial, z_factor = bevel_profile_point(t, profile)
            z = -float(bevel_ratio) * z_factor
            for i in range(n_pts):
                ox, oy = float(outer_r[i][0]), float(outer_r[i][1])
                ix, iy = float(inner_r[i][0]), float(inner_r[i][1])
                px = ix + (ox - ix) * radial
                py = iy + (oy - iy) * radial
                prev_pt = outer_r[(i - 1) % n_pts]
                next_pt = outer_r[(i + 1) % n_pts]
                dx = float(next_pt[0]) - float(prev_pt[0])
                dy = float(next_pt[1]) - float(prev_pt[1])
                length = math.hypot(dx, dy)
                fallback = (dy / length, dx / length) if length > 1e-4 else (0.0, 1.0)
                nx, ny = _sample_outward_normal(
                    px, py, width, height, grad_x, grad_y, pad, fallback
                )
                # Mix side-facing and front-facing normals across the bevel.
                nz = 1.0 - z_factor
                nx *= z_factor
                ny *= z_factor
                mag = math.sqrt(nx * nx + ny * ny + nz * nz)
                if mag > 1e-6:
                    nx, ny, nz = nx / mag, ny / mag, nz / mag
                if smooth < 0.999:
                    # Lower smoothness keeps a harder edge between bevel bands.
                    nz = nz * smooth + (1.0 if t > 0.5 else 0.0) * (1.0 - smooth)
                    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if mag > 1e-6:
                        nx, ny, nz = nx / mag, ny / mag, nz / mag
                x, y = pixel_to_local(px, py, width, height)
                verts.extend((x, y, z, nx, ny, nz))

        stride = n_pts
        for s in range(segments):
            for i in range(n_pts):
                j = (i + 1) % n_pts
                a = base + s * stride + i
                b = base + s * stride + j
                c = base + (s + 1) * stride + j
                d = base + (s + 1) * stride + i
                indices.extend((a, d, c, a, c, b))

    for shape, inset in zip(shapes, inset_shapes):
        add_strip(shape.outer, inset.outer)
        for hole, inset_hole in zip(shape.holes, inset.holes):
            add_strip(hole, inset_hole)

    if not verts:
        return (
            np.zeros((0, SIDE_STRIDE), dtype=np.float32),
            np.zeros((0,), dtype=np.uint32),
        )
    return (
        np.asarray(verts, dtype=np.float32).reshape(-1, SIDE_STRIDE),
        np.asarray(indices, dtype=np.uint32),
    )


def generate_logo_mesh(
    rgba: np.ndarray,
    max_vertices: int = 180000,
    extrusion: float = 0.0,
    bevel_width: float = 0.0,
    bevel_depth: float = 0.0,
    bevel_segments: int = 3,
    bevel_profile: str = "round",
    bevel_smoothness: float = 0.75,
) -> LogoMesh:
    """Generate a cached 3D mesh from a straight-alpha RGBA logo.

    Front/back caps are triangulated with holes preserved. Side walls use the
    same simplified contours so caps and extrusion stay aligned. Depth is stored
    as unit Z (front=0, back=-1) and scaled later by the extrusion uniform.
    """
    if rgba.ndim != 3 or rgba.shape[2] < 4:
        raise ValueError("로고 메시 생성에는 RGBA 이미지가 필요합니다.")

    height, width = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    shapes = extract_logo_shapes(alpha, max_vertices=max_vertices)
    if not shapes:
        return empty_mesh(width, height)

    extrusion = float(extrusion)
    bevel_width = max(0.0, float(bevel_width))
    bevel_depth = max(0.0, float(bevel_depth))
    use_bevel = extrusion > 0.0 and bevel_width > 0.05 and bevel_depth > 0.05
    bevel_ratio = 0.0
    front_shapes = shapes
    inset_shapes: list[LogoShape] = []

    if use_bevel:
        max_depth = max(0.5, extrusion * 0.85)
        bevel_depth = min(bevel_depth, max_depth)
        bevel_ratio = min(0.85, bevel_depth / extrusion)
        built_front = []
        built_inset = []
        for shape in shapes:
            inset = inset_shape(shape, bevel_width)
            if inset is None:
                built_front.append(shape)
                built_inset.append(shape)
            else:
                built_front.append(inset)
                built_inset.append(inset)
        # If every inset failed, fall back to unbeveled extrusion.
        if all(a is b for a, b in zip(shapes, built_inset)):
            use_bevel = False
            bevel_ratio = 0.0
            front_shapes = shapes
        else:
            front_shapes = built_front
            inset_shapes = built_inset

    front_verts: list[float] = []
    front_idx: list[int] = []
    back_verts: list[float] = []
    back_idx: list[int] = []

    for shape in front_shapes:
        verts_px, indices = triangulate_shape(shape)
        base_front = len(front_verts) // FACE_STRIDE
        fv, fi = _append_face(
            verts_px, indices, width, height, z=0.0, normal=(0.0, 0.0, 1.0), reverse=False
        )
        front_verts.extend(fv)
        front_idx.extend(base_front + i for i in fi)

    for shape in shapes:
        verts_px, indices = triangulate_shape(shape)
        base_back = len(back_verts) // FACE_STRIDE
        bv, bi = _append_face(
            verts_px, indices, width, height, z=-1.0, normal=(0.0, 0.0, -1.0), reverse=True
        )
        back_verts.extend(bv)
        back_idx.extend(base_back + i for i in bi)

    side_front_z = -bevel_ratio if use_bevel else 0.0
    side_verts, side_idx = _build_side_walls(
        shapes, width, height, alpha, z_front=side_front_z, z_back=-1.0
    )

    if use_bevel:
        bevel_verts, bevel_idx = _build_bevel_mesh(
            shapes, inset_shapes, width, height, alpha,
            bevel_ratio=bevel_ratio,
            segments=bevel_segments,
            profile=bevel_profile,
            smoothness=bevel_smoothness,
        )
        bevel = MeshPart(vertices=bevel_verts, indices=bevel_idx, stride=SIDE_STRIDE)
    else:
        bevel = MeshPart(
            vertices=np.zeros((0, SIDE_STRIDE), dtype=np.float32),
            indices=np.zeros((0,), dtype=np.uint32),
            stride=SIDE_STRIDE,
        )

    front = MeshPart(
        vertices=np.asarray(front_verts, dtype=np.float32).reshape(-1, FACE_STRIDE),
        indices=np.asarray(front_idx, dtype=np.uint32),
        stride=FACE_STRIDE,
    )
    back = MeshPart(
        vertices=np.asarray(back_verts, dtype=np.float32).reshape(-1, FACE_STRIDE),
        indices=np.asarray(back_idx, dtype=np.uint32),
        stride=FACE_STRIDE,
    )
    side = MeshPart(vertices=side_verts, indices=side_idx, stride=SIDE_STRIDE)
    return LogoMesh(
        width=width,
        height=height,
        front=front,
        back=back,
        side=side,
        bevel=bevel,
        shapes=shapes,
        cache_key=(
            width, height, int(alpha.sum()), len(shapes),
            round(extrusion, 3), round(bevel_width, 3), round(bevel_depth, 3),
            int(bevel_segments), str(bevel_profile), round(float(bevel_smoothness), 3),
        ),
    )
