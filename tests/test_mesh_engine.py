"""Mesh engine tests: holes, triangulation, and extrusion topology."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.mesh_generator import generate_logo_mesh
from core.triangulator import extract_logo_shapes, rasterize_triangles, triangulate_shape


def _blank(size: int = 256) -> np.ndarray:
    return np.zeros((size, size, 4), dtype=np.uint8)


def make_letter_o(size: int = 256) -> np.ndarray:
    img = _blank(size)
    cv2.circle(img, (size // 2, size // 2), 90, (240, 240, 240, 255), thickness=-1)
    cv2.circle(img, (size // 2, size // 2), 42, (0, 0, 0, 0), thickness=-1)
    return img


def make_letter_a(size: int = 256) -> np.ndarray:
    img = _blank(size)
    pts = np.array([[128, 28], [214, 228], [42, 228]], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, (230, 230, 230, 255))
    hole = np.array([[128, 92], [164, 176], [92, 176]], dtype=np.int32)
    cv2.fillConvexPoly(img, hole, (0, 0, 0, 0))
    cv2.rectangle(img, (78, 168), (178, 196), (230, 230, 230, 255), thickness=-1)
    return img


def make_letter_b(size: int = 256) -> np.ndarray:
    img = _blank(size)
    color = (220, 220, 220, 255)
    cv2.rectangle(img, (52, 28), (96, 228), color, thickness=-1)
    cv2.ellipse(img, (118, 86), (72, 54), 0, 0, 360, color, thickness=-1)
    cv2.ellipse(img, (122, 172), (80, 56), 0, 0, 360, color, thickness=-1)
    cv2.ellipse(img, (122, 86), (32, 24), 0, 0, 360, (0, 0, 0, 0), thickness=-1)
    cv2.ellipse(img, (126, 172), (36, 26), 0, 0, 360, (0, 0, 0, 0), thickness=-1)
    return img


def make_thin_stroke(size: int = 256) -> np.ndarray:
    img = _blank(size)
    cv2.line(img, (40, 40), (216, 216), (255, 255, 255, 255), thickness=3)
    cv2.line(img, (40, 216), (216, 40), (255, 255, 255, 255), thickness=3)
    return img


def _coverage_stats(logo: np.ndarray, mesh) -> dict:
    alpha = logo[:, :, 3]
    mask = (alpha >= 48).astype(np.uint8) * 255
    # Reconstruct pixel-space triangles from local XY is unnecessary; rasterize
    # from the original shapes instead.
    filled = np.zeros(alpha.shape, dtype=np.uint8)
    for shape in mesh.shapes:
        verts, indices = triangulate_shape(shape)
        filled = np.maximum(filled, rasterize_triangles(mesh.width, mesh.height, verts, indices))

    solid_mask = mask > 0
    # Interior holes are empty pixels that cannot be reached from the image border.
    background = (mask == 0).astype(np.uint8)
    flood = background.copy()
    ff_mask = np.zeros((alpha.shape[0] + 2, alpha.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 2)
    interior_holes = flood == 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    solid_eroded = cv2.erode(mask, kernel, iterations=1) > 0
    hole_eroded = cv2.erode(interior_holes.astype(np.uint8) * 255, kernel, iterations=1) > 0

    hole_fill_ratio = float(np.mean(filled[hole_eroded] > 0)) if np.any(hole_eroded) else 0.0
    solid_miss_ratio = float(np.mean(filled[solid_eroded] == 0)) if np.any(solid_eroded) else 1.0
    return {
        "shapes": len(mesh.shapes),
        "holes": sum(len(s.holes) for s in mesh.shapes),
        "front_tris": int(mesh.front.index_count // 3),
        "side_tris": int(mesh.side.index_count // 3),
        "hole_fill_ratio": hole_fill_ratio,
        "solid_miss_ratio": solid_miss_ratio,
        "solid_pixels": int(np.count_nonzero(solid_mask)),
        "hole_pixels": int(np.count_nonzero(interior_holes)),
    }


def _assert(cond: bool, message: str):
    if not cond:
        raise AssertionError(message)


def run() -> None:
    cases = {
        "O": (make_letter_o(), 1),
        "A": (make_letter_a(), 1),
        "B": (make_letter_b(), 2),
        "thin": (make_thin_stroke(), 0),
    }

    test_svg = ROOT / "test.svg"
    if test_svg.exists():
        from PySide6.QtWidgets import QApplication
        from Main import load_logo

        app = QApplication.instance() or QApplication([])
        cases["test.svg"] = (load_logo(str(test_svg), target_width=512), 1)

    for name, (logo, min_holes) in cases.items():
        mesh = generate_logo_mesh(logo)
        _assert(mesh.has_geometry, f"{name}: 메시가 생성되지 않았습니다.")
        stats = _coverage_stats(logo, mesh)
        print(f"{name}: {stats}")
        _assert(stats["holes"] >= min_holes, f"{name}: 내부 구멍이 {min_holes}개 이상이어야 합니다. 실제={stats['holes']}")
        _assert(stats["front_tris"] > 0, f"{name}: 전면 삼각형이 없습니다.")
        _assert(stats["side_tris"] > 0, f"{name}: 측면 삼각형이 없습니다.")
        _assert(stats["hole_fill_ratio"] < 0.08, f"{name}: 구멍이 채워졌습니다. fill={stats['hole_fill_ratio']:.3f}")
        _assert(stats["solid_miss_ratio"] < 0.12, f"{name}: 내부가 비었습니다. miss={stats['solid_miss_ratio']:.3f}")
        _assert(mesh.front.vertices.shape[1] == 8, f"{name}: 전면 정점 포맷이 올바르지 않습니다.")
        _assert(np.allclose(mesh.front.vertices[:, 2], 0.0), f"{name}: 전면 Z가 0이 아닙니다.")
        _assert(np.allclose(mesh.back.vertices[:, 2], -1.0), f"{name}: 후면 Z가 -1이 아닙니다.")

        # UV must stay inside the logo texture.
        uv = mesh.front.vertices[:, 3:5]
        _assert(np.all(uv >= -0.01) and np.all(uv <= 1.01), f"{name}: UV가 텍스처 범위를 벗어났습니다.")

    # Cache identity: same logo produces the same topology counts.
    logo = make_letter_o()
    a = generate_logo_mesh(logo)
    b = generate_logo_mesh(logo)
    _assert(a.front.index_count == b.front.index_count, "동일 로고 메시가 재현되지 않습니다.")
    print("mesh engine tests passed")


if __name__ == "__main__":
    run()
