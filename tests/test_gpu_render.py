"""Headless GPU render checks for mesh extrusion and holes."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Main import FORMAT_PNG, GpuRenderer
from tests.test_mesh_engine import make_letter_a, make_letter_b, make_letter_o


OUT_DIR = ROOT / "tests" / "_render_out"


def default_settings(**overrides):
    s = {
        "output": "",
        "width": 480,
        "height": 270,
        "fps": 30,
        "duration": 2,
        "anim_mode": "spin",
        "axis": "Y",
        "direction": 1,
        "rotation": 360,
        "easing": "Linear",
        "tilt_x": 0.0,
        "tilt_y": 0.0,
        "logo_scale": 1.0,
        "extrusion": 0,
        "bevel_width": 0,
        "bevel_depth": 0,
        "bevel_segments": 3,
        "bevel_profile": "round",
        "bevel_smoothness": 0.75,
        "color_mode": "original",
        "logo_color": (0, 0, 0),
        "side_color_mode": "auto",
        "side_color": (120, 125, 140),
        "side_shininess": 35,
        "light_angle": -35.0,
        "background": (0, 255, 0),
        "background2": (24, 32, 56),
        "gradient_dir": 0,
        "bg_image_path": "",
        "background_mode": "green",
        "format": "MP4 (H.264)",
        "glow": 0,
        "bloom": 0,
        "rgb_split": 0,
        "glow_color": (255, 255, 255),
        "crf": 16,
        "preset": "veryfast",
        "encoder": "x264",
    }
    s.update(overrides)
    return s


def _assert(cond: bool, message: str):
    if not cond:
        raise AssertionError(message)


def _save(name: str, frame: np.ndarray):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    if frame.shape[2] == 4:
        cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGBA2BGRA))
    else:
        cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return path


def _green_ratio_in_center_hole(frame: np.ndarray) -> float:
    rgb = frame[:, :, :3]
    h, w = rgb.shape[:2]
    cy, cx = h // 2, w // 2
    patch = rgb[cy - 8:cy + 8, cx - 8:cx + 8]
    green = (patch[:, :, 1] > 180) & (patch[:, :, 0] < 80) & (patch[:, :, 2] < 80)
    return float(np.mean(green))


def run():
    app = QApplication.instance() or QApplication([])
    renderer = GpuRenderer(480, 270)
    try:
        cases = {
            "O": make_letter_o(512),
            "A": make_letter_a(512),
            "B": make_letter_b(512),
        }
        for name, logo in cases.items():
            flat = renderer.render(logo, default_settings(extrusion=0), 0.0)
            _save(f"{name}_flat.png", flat)
            _assert(flat.shape == (270, 480, 3), f"{name}: 평면 렌더 해상도가 올바르지 않습니다.")
            _assert(float(np.mean(flat[:, :, 1])) > 40.0, f"{name}: 평면 렌더가 비어 있습니다.")

            extruded = renderer.render(
                logo, default_settings(extrusion=48, axis="Y"), 0.18
            )
            _save(f"{name}_extrude_y.png", extruded)
            _assert(extruded.shape == (270, 480, 3), f"{name}: 돌출 렌더 해상도가 올바르지 않습니다.")

            # Same mesh must be reused; a second call should not fail.
            again = renderer.render(
                logo, default_settings(extrusion=80, axis="Y"), 0.32
            )
            _save(f"{name}_extrude_deep.png", again)

        o_flat = renderer.render(cases["O"], default_settings(extrusion=0), 0.0)
        hole_ratio = _green_ratio_in_center_hole(o_flat)
        _save("O_flat_holecheck.png", o_flat)
        _assert(hole_ratio > 0.7, f"O 평면 렌더에서 내부 구멍이 유지되지 않았습니다. green={hole_ratio:.2f}")

        o_rot = renderer.render(cases["O"], default_settings(extrusion=56), 0.22)
        _save("O_rot_holecheck.png", o_rot)

        transparent = renderer.render(
            cases["O"],
            default_settings(
                extrusion=40,
                format="MOV (Alpha)",
                background_mode="transparent",
            ),
            0.0,
        )
        _save("O_alpha.png", transparent)
        _assert(transparent.shape[2] == 4, "투명 출력은 RGBA여야 합니다.")
        alpha = transparent[:, :, 3]
        _assert(int(alpha.max()) > 200, "투명 출력에 불투명 로고가 없습니다.")
        _assert(int(alpha.min()) == 0, "투명 배경 알파가 유지되지 않았습니다.")
        # Center hole of O should remain transparent when facing camera.
        h, w = alpha.shape
        hole_alpha = float(np.mean(alpha[h // 2 - 6:h // 2 + 6, w // 2 - 6:w // 2 + 6]))
        _assert(hole_alpha < 40.0, f"투명 출력에서 O 구멍이 채워졌습니다. alpha={hole_alpha:.1f}")

        svg = ROOT / "test.svg"
        if svg.exists():
            from Main import load_logo
            logo = load_logo(str(svg), target_width=1024)
            frame = renderer.render(logo, default_settings(extrusion=36), 0.2)
            _save("testsvg_extrude.png", frame)
            _assert(float(np.max(frame[:, :, :3])) > 20.0, "test.svg 렌더가 비어 있습니다.")

        bevel = renderer.render(
            cases["O"],
            default_settings(
                extrusion=56,
                bevel_width=8,
                bevel_depth=10,
                bevel_segments=4,
                bevel_profile="round",
            ),
            0.2,
        )
        _save("O_bevel.png", bevel)
        _assert(float(np.max(bevel[:, :, :3])) > 20.0, "베벨 렌더가 비어 있습니다.")

        print("gpu render tests passed")
        print(f"frames saved to {OUT_DIR}")
    finally:
        renderer.release()
        del app


if __name__ == "__main__":
    run()
