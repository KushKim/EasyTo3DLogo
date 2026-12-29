import os
import sys
import json
import math
import shutil
import threading
import subprocess
from pathlib import Path

import numpy as np
import cv2

from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QComboBox, QSpinBox,
    QSlider, QLineEdit, QColorDialog, QProgressBar, QMessageBox,
    QScrollArea, QFrame, QSizePolicy, QSplitter, QTabWidget
)

from core.material import MATERIAL_PRESETS, resolve_material
from core.mesh_generator import generate_logo_mesh


def app_resource_path(*parts: str) -> Path:
    if getattr(sys, "frozen", False):
        base = Path(sys._MEIPASS)
    else:
        base = Path(__file__).resolve().parent
    return base.joinpath(*parts)


def load_app_icon() -> QIcon:
    for name in ("EasyTo3DLogo.ico", "EasyTo3DLogo.icns", "EasyTo3DLogo.png"):
        path = app_resource_path("assets", name)
        if path.is_file():
            icon = QIcon(str(path))
            if not icon.isNull():
                return icon
    return QIcon()

APP_STYLE = """
QMainWindow, QWidget { background:#17191f; color:#eeeeF2; font-family:'Segoe UI', 'Malgun Gothic'; font-size:9.5pt; }
QGroupBox { border:1px solid #363a45; border-radius:8px; margin-top:12px; padding:10px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 5px; color:#c8cad2; }
QLineEdit,QComboBox,QSpinBox { background:#232630; border:1px solid #3c414e; border-radius:5px; padding:5px 7px; color:#f4f4f5; min-height:20px; }
QComboBox QAbstractItemView { background:#232630; color:#f4f4f5; selection-background-color:#3d8062; }
QPushButton { background:#303541; border:1px solid #454b59; border-radius:6px; padding:7px 11px; }
QPushButton:hover { background:#3b4250; }
QPushButton:disabled { color:#777b86; background:#242731; }
QPushButton#primary { background:#168653; border:1px solid #20a66a; color:white; font-weight:700; padding:10px; }
QPushButton#primary:hover { background:#1a9a60; }
QPushButton#danger { background:#8c2d2d; border:1px solid #b53f3f; color:white; font-weight:700; padding:9px; }
QPushButton#danger:hover { background:#a33636; }
QPushButton#danger:disabled { color:#887777; background:#2f2424; border:1px solid #443333; }
QSlider::groove:horizontal { height:5px; background:#414653; border-radius:2px; }
QSlider::handle:horizontal { background:#31bd7b; width:14px; margin:-5px 0; border-radius:7px; }
QProgressBar { background:#292d37; border:0; border-radius:4px; height:10px; text-align:center; }
QProgressBar::chunk { background:#20a66a; border-radius:4px; }
QLabel#muted { color:#9da2af; }
"""

SUPPORTED_IMAGE_EXTS = (".svg", ".png", ".jpg", ".jpeg", ".webp")
MAX_SIDE_VERTICES = 180000

FORMAT_MP4 = "MP4 (H.264)"
FORMAT_MOV = "MOV (Alpha)"
FORMAT_WEBM = "WebM (Alpha)"
FORMAT_PNG = "PNG 시퀀스"

BG_MODES = [
    ("그린스크린", "green"),
    ("블랙", "black"),
    ("단색", "solid"),
    ("그라데이션", "gradient"),
    ("이미지", "image"),
    ("투명 (Alpha)", "transparent"),
]

GRADIENT_DIRS = [
    ("위 → 아래", 0),
    ("왼쪽 → 오른쪽", 1),
    ("대각선", 2),
    ("방사형", 3),
]

SIDE_COLOR_PRESETS = [
    ("자동 (로고 평균)", "auto"),
    ("사용자 지정", "custom"),
    ("골드", "gold"),
    ("실버", "silver"),
    ("다크 메탈", "dark_metal"),
]

SIDE_PRESET_RGB = {
    "gold": (212, 175, 55),
    "silver": (196, 202, 212),
    "dark_metal": (56, 60, 72),
}

ANIM_MODES = [
    ("회전 (Spin)", "spin"),
    ("왕복 (Ping-Pong)", "pingpong"),
    ("흔들림 (Wobble)", "wobble"),
]

ENCODER_OPTIONS = [
    ("자동 (최적 GPU / CPU 폴백)", "auto"),
    ("NVIDIA GPU (h264_nvenc)", "nvenc"),
    ("Intel GPU (h264_qsv)", "qsv"),
    ("CPU (libx264)", "x264"),
]


def load_image_unicode(path: str, flags: int = cv2.IMREAD_UNCHANGED):
    """Load raster image safely on Windows even with non-ASCII (Korean) paths."""
    raw = np.fromfile(path, dtype=np.uint8)
    if not raw.size:
        return None
    return cv2.imdecode(raw, flags)


def load_logo(path: str, target_width: int = 2048) -> np.ndarray:
    """Load SVG or PNG/JPG/WebP as straight-alpha RGBA."""
    ext = Path(path).suffix.lower()
    if ext == ".svg":
        renderer = QSvgRenderer(path)
        if not renderer.isValid():
            raise ValueError("SVG 파일을 읽을 수 없습니다.")
        size = renderer.defaultSize()
        if size.width() <= 0 or size.height() <= 0:
            raise ValueError("SVG의 크기 정보를 확인할 수 없습니다.")
        w = target_width
        h = max(1, round(size.height() * w / size.width()))
        image = QImage(w, h, QImage.Format.Format_RGBA8888)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        # PySide6 6.12 returns a memoryview; memoryview has no setsize().
        return np.frombuffer(image.bits(), dtype=np.uint8).reshape(h, w, 4).copy()
    image = load_image_unicode(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("이미지 파일을 읽을 수 없습니다.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGBA)
    elif image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    h, w = image.shape[:2]
    if w > target_width:
        nh = max(1, round(h * target_width / w))
        image = cv2.resize(image, (target_width, nh), interpolation=cv2.INTER_AREA)
    return image


def load_background_image(path: str, width: int, height: int) -> np.ndarray:
    """Load background image as RGB and center-crop (cover) to width x height."""
    ext = Path(path).suffix.lower()
    if ext == ".svg":
        rgba = load_logo(path, target_width=max(width, height))
        rgb = alpha_over(np.zeros((rgba.shape[0], rgba.shape[1], 3), np.uint8), rgba)
    else:
        img = load_image_unicode(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("배경 이미지 파일을 읽을 수 없습니다.")
        if img.ndim == 2:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 3:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
            rgb = alpha_over(np.zeros((rgba.shape[0], rgba.shape[1], 3), np.uint8), rgba)
    ih, iw = rgb.shape[:2]
    scale = max(width / iw, height / ih)
    nw = max(width, int(round(iw * scale)))
    nh = max(height, int(round(ih * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0 = (nw - width) // 2
    y0 = (nh - height) // 2
    return np.ascontiguousarray(resized[y0:y0 + height, x0:x0 + width], dtype=np.uint8)


def ease_progress(t: float, mode: str) -> float:
    t = min(1.0, max(0.0, t))
    if mode in ("Ease In", "가속 (Ease In)"):
        return t * t
    if mode in ("Ease Out", "감속 (Ease Out)"):
        return 1.0 - (1.0 - t) * (1.0 - t)
    if mode in ("Ease In-Out", "부드럽게 (Ease In-Out)"):
        return 3 * t * t - 2 * t * t * t
    return t


def compute_animation_angle(progress: float, s: dict) -> float:
    t = min(1.0, max(0.0, float(progress)))
    anim_mode = s.get("anim_mode", "spin")
    direction = float(s.get("direction", 1))
    rotation_deg = float(s.get("rotation", 360.0))
    easing = s.get("easing", "Linear")
    if anim_mode == "pingpong":
        tri = t * 2.0 if t <= 0.5 else (2.0 - t * 2.0)
        eased = ease_progress(tri, easing)
        return 2.0 * math.pi * eased * direction * (rotation_deg / 360.0)
    if anim_mode == "wobble":
        # Map 360° -> ±45° smooth sinusoidal wobble, capped at ±90°.
        amp_deg = min(90.0, max(10.0, rotation_deg * 0.125))
        return math.sin(2.0 * math.pi * t) * math.radians(amp_deg) * direction
    eased = ease_progress(t, easing)
    return 2.0 * math.pi * eased * direction * (rotation_deg / 360.0)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def build_rotation_matrix(axis: str, angle: float, tilt_x_deg: float = 0.0,
                          tilt_y_deg: float = 0.0) -> np.ndarray:
    axis_name = str(axis).split()[0].upper()
    if axis_name == "X":
        base = _rot_x(angle)
    elif axis_name == "Z":
        base = _rot_z(angle)
    else:
        base = _rot_y(angle)
    tx = math.radians(float(tilt_x_deg))
    ty = math.radians(float(tilt_y_deg))
    if abs(tx) < 1e-6 and abs(ty) < 1e-6:
        return base
    return _rot_x(tx) @ _rot_y(ty) @ base


def alpha_over(dst: np.ndarray, src_rgba: np.ndarray) -> np.ndarray:
    """Composite straight-alpha RGBA source over RGB destination."""
    a = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(
        src_rgba[:, :, :3].astype(np.float32) * a + dst.astype(np.float32) * (1.0 - a),
        0, 255
    ).astype(np.uint8)


def open_in_file_manager(path: str):
    p = Path(path)
    if os.name == "nt":
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            subprocess.Popen(["explorer", str(p if p.exists() else p.parent)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)] if p.is_file() else ["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p.parent if p.is_file() else p)])


class RenderWorker(QThread):
    progress = Signal(int)
    encoder_selected = Signal(str)
    completed = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, settings, logo):
        super().__init__()
        self.settings = settings
        self.logo = logo
        self._cancel_event = threading.Event()

    def request_cancel(self):
        self._cancel_event.set()

    def _subprocess_kwargs(self) -> dict:
        if os.name == "nt":
            return {"creationflags": subprocess.CREATE_NO_WINDOW}
        return {}

    _encoder_cache = {}

    def _probe_encoder(self, encoder_name: str) -> bool:
        if encoder_name in self._encoder_cache:
            return self._encoder_cache[encoder_name]
        try:
            kwargs = self._subprocess_kwargs()
            enc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-encoders"],
                capture_output=True, text=True, timeout=15, **kwargs
            ).stdout
            if encoder_name not in enc:
                self._encoder_cache[encoder_name] = False
                return False
            # Full FFmpeg builds list hardware encoders even when no matching GPU exists.
            probe = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=256x256:r=1",
                    "-frames:v", "1", "-c:v", encoder_name, "-f", "null", "-"
                ],
                capture_output=True, text=True, timeout=15, **kwargs
            )
            ok = probe.returncode == 0
            self._encoder_cache[encoder_name] = ok
            return ok
        except Exception:
            self._encoder_cache[encoder_name] = False
            return False

    def _choose_h264_encoder(self, requested: str) -> str:
        if requested == "nvenc":
            if self._probe_encoder("h264_nvenc"):
                return "h264_nvenc"
            raise RuntimeError("NVIDIA NVENC(h264_nvenc) 인코더를 사용할 수 없습니다.")
        if requested == "qsv":
            if self._probe_encoder("h264_qsv"):
                return "h264_qsv"
            raise RuntimeError("Intel Quick Sync(h264_qsv) 인코더를 사용할 수 없습니다.")
        if requested == "x264":
            return "libx264"
        # Auto mode: prefer NVIDIA NVENC, then Intel QSV, then CPU x264.
        for candidate in ("h264_nvenc", "h264_qsv"):
            if self._probe_encoder(candidate):
                return candidate
        return "libx264"

    def run(self):
        s = self.settings
        renderer = None
        proc = None
        try:
            fmt = s["format"]
            total = max(1, int(s["fps"]) * int(s["duration"]))
            renderer = GpuRenderer(s["width"], s["height"])

            if fmt == FORMAT_PNG:
                self.encoder_selected.emit("PNG 시퀀스")
                out_dir = Path(s["output"])
                out_dir.mkdir(parents=True, exist_ok=True)
                for i in range(total):
                    if self._cancel_event.is_set():
                        self.cancelled.emit()
                        return
                    frame = renderer.render(self.logo, s, i / total)
                    if frame.shape[2] == 4:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGRA)
                    else:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    if not cv2.imwrite(str(out_dir / f"frame_{i:06d}.png"), frame):
                        raise RuntimeError("PNG 프레임 저장에 실패했습니다.")
                    if i % max(1, total // 100) == 0:
                        self.progress.emit(int((i + 1) * 100 / total))
                self.progress.emit(100)
                self.completed.emit(str(out_dir))
                return

            if shutil.which("ffmpeg") is None:
                raise RuntimeError("FFmpeg를 찾을 수 없습니다. FFmpeg를 설치하고 PATH에 추가해 주세요.")

            alpha = fmt in (FORMAT_MOV, FORMAT_WEBM)
            pix_fmt = "rgba" if alpha else "rgb24"
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", pix_fmt,
                "-s", f'{s["width"]}x{s["height"]}', "-r", str(s["fps"]),
                "-i", "-", "-an"
            ]

            if fmt == FORMAT_MOV:
                if not s["output"].lower().endswith(".mov"):
                    raise RuntimeError("MOV (Alpha) 출력 파일은 .mov 확장자를 사용하세요.")
                cmd += ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"]
                self.encoder_selected.emit("prores_ks (MOV Alpha)")
            elif fmt == FORMAT_WEBM:
                if not s["output"].lower().endswith(".webm"):
                    raise RuntimeError("WebM (Alpha) 출력 파일은 .webm 확장자를 사용하세요.")
                cmd += [
                    "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
                    "-b:v", "0", "-crf", str(s["crf"]),
                    "-row-mt", "1", "-auto-alt-ref", "0"
                ]
                self.encoder_selected.emit("libvpx-vp9 (WebM Alpha)")
            else:
                if not s["output"].lower().endswith(".mp4"):
                    raise RuntimeError("MP4 출력 파일은 .mp4 확장자를 사용하세요.")
                if s["width"] % 2 != 0 or s["height"] % 2 != 0:
                    raise RuntimeError("MP4 (H.264) 출력은 가로/세로 해상도가 모두 짝수여야 합니다.")
                chosen = self._choose_h264_encoder(s.get("encoder", "auto"))
                self.encoder_selected.emit(chosen)
                if chosen == "h264_nvenc":
                    cmd += [
                        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr",
                        "-cq", str(s["crf"]), "-b:v", "0", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart"
                    ]
                elif chosen == "h264_qsv":
                    cmd += [
                        "-c:v", "h264_qsv", "-global_quality", str(s["crf"]),
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart"
                    ]
                else:
                    cmd += [
                        "-c:v", "libx264", "-preset", s["preset"],
                        "-crf", str(s["crf"]), "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart"
                    ]

            Path(s["output"]).parent.mkdir(parents=True, exist_ok=True)
            cmd.append(s["output"])
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                **self._subprocess_kwargs()
            )
            try:
                for i in range(total):
                    if self._cancel_event.is_set():
                        proc.kill()
                        proc.wait()
                        proc = None
                        try:
                            out_file = Path(s["output"])
                            if out_file.exists():
                                out_file.unlink()
                        except OSError:
                            pass
                        self.cancelled.emit()
                        return
                    frame = renderer.render(self.logo, s, i / total)
                    proc.stdin.write(frame.tobytes())
                    if i % max(1, total // 100) == 0:
                        self.progress.emit(int((i + 1) * 100 / total))
                proc.stdin.close()
                proc.stdin = None
            except OSError as exc:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    proc.stdin = None
                stderr = proc.stderr.read().decode("utf-8", errors="replace")
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                if stderr.strip():
                    raise RuntimeError("FFmpeg 인코딩 실패:\n" + stderr[-2500:]) from exc
                raise
            except Exception:
                proc.kill()
                proc.wait()
                raise

            stderr = proc.stderr.read().decode("utf-8", errors="replace")
            code = proc.wait()
            if code != 0:
                raise RuntimeError("FFmpeg 인코딩 실패:\n" + stderr[-2500:])
            self.progress.emit(100)
            self.completed.emit(s["output"])
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            self.failed.emit(str(exc))
        finally:
            if renderer is not None:
                renderer.release()


class GpuRenderer:
    """OpenGL 3.3 renderer. All per-frame transforms and visual effects run on the GPU."""

    VERTEX_SHADER = """
    #version 330
    in vec3 in_pos;
    in vec2 in_uv;
    in vec3 in_normal;
    out vec2 v_uv;
    out vec3 v_normal;
    uniform vec2 u_canvas;
    uniform vec2 u_logo_size;
    uniform float u_logo_scale;
    uniform mat3 u_rot;
    uniform float u_depth;
    uniform vec2 u_shift;
    uniform float u_focal_scale;
    uniform float u_camera_distance;
    uniform int u_ortho;
    out vec3 v_view;
    void main() {
        float fit = min((u_canvas.x * 0.82) / u_logo_size.x,
                        (u_canvas.y * 0.72) / u_logo_size.y) * u_logo_scale;
        vec3 p = vec3(in_pos.xy * u_logo_size * fit, in_pos.z * u_depth);
        vec3 r = u_rot * p;
        r.z -= u_camera_distance;
        float focal = max(u_canvas.x, u_canvas.y) * max(0.35, u_focal_scale);
        float denom = (u_ortho == 1) ? focal : max(100.0, focal - r.z);
        vec2 screen = (u_ortho == 1) ? vec2(r.x, r.y) : vec2(r.x, r.y) * focal / denom;
        screen += u_canvas * 0.5 + u_shift;
        vec2 ndc = vec2(screen.x / u_canvas.x * 2.0 - 1.0,
                         screen.y / u_canvas.y * 2.0 - 1.0);
        const float near_plane = 10.0;
        const float far_plane = 100000.0;
        float clip_z = ((far_plane + near_plane) / (far_plane - near_plane)) * denom
                     - (2.0 * far_plane * near_plane) / (far_plane - near_plane);
        gl_Position = vec4(ndc * denom, clip_z, denom);
        v_uv = in_uv;
        v_normal = normalize(u_rot * in_normal);
        v_view = normalize(vec3(0.0, 0.0, focal) - r);
    }
    """

    LOGO_FRAGMENT_SHADER = """
    #version 330
    uniform sampler2D u_logo;
    uniform int u_color_mode;
    uniform vec3 u_tint;
    uniform float u_rgb_split;
    uniform vec2 u_texel;
    uniform int u_pbr;
    uniform vec3 u_base_color;
    uniform float u_metallic;
    uniform float u_roughness;
    uniform float u_specular;
    uniform float u_emission;
    uniform float u_opacity;
    uniform int u_style;
    uniform vec3 u_light_dir;
    uniform vec3 u_light_color;
    uniform float u_light_intensity;
    uniform vec3 u_fill_dir;
    uniform vec3 u_fill_color;
    uniform float u_fill_intensity;
    uniform vec3 u_rim_dir;
    uniform vec3 u_rim_color;
    uniform float u_rim_intensity;
    uniform float u_ambient;
    in vec2 v_uv;
    in vec3 v_normal;
    in vec3 v_view;
    out vec4 fragColor;
    vec3 apply_light(vec3 N, vec3 V, vec3 albedo, vec3 L, vec3 light_color, float intensity) {
        vec3 H = normalize(L + V);
        float ndl = max(dot(N, L), 0.0);
        float ndh = max(dot(N, H), 0.0);
        float rough = clamp(u_roughness, 0.04, 1.0);
        float spec_power = mix(96.0, 8.0, rough);
        if (u_style == 1) {
            spec_power *= 0.55;
        }
        vec3 F0 = mix(vec3(0.04 * u_specular), albedo, u_metallic);
        vec3 spec = F0 * pow(ndh, spec_power) * intensity;
        vec3 diffuse = albedo * (1.0 - u_metallic) * ndl * intensity;
        return (diffuse + spec) * light_color;
    }
    vec3 shade_pbr(vec3 albedo, float alpha) {
        vec3 N = normalize(v_normal);
        vec3 V = normalize(v_view);
        if (dot(N, V) < 0.0) N = -N;
        if (u_style == 3) {
            float fres = pow(1.0 - max(dot(N, V), 0.0), 2.0);
            albedo = mix(albedo, vec3(albedo.b, albedo.r, albedo.g), fres);
        }
        vec3 color = albedo * u_ambient * mix(1.0, 0.62, u_metallic);
        color += apply_light(N, V, albedo, normalize(u_light_dir), u_light_color, u_light_intensity);
        color += apply_light(N, V, albedo, normalize(u_fill_dir), u_fill_color, u_fill_intensity);
        float rim = pow(1.0 - max(dot(N, V), 0.0), 2.4) * max(dot(N, normalize(u_rim_dir)), 0.0);
        color += u_rim_color * rim * u_rim_intensity;
        vec3 R = reflect(-V, N);
        float env = pow(max(R.z, 0.0), mix(48.0, 6.0, u_roughness));
        color += mix(vec3(0.08), albedo, u_metallic) * env * (1.0 - u_roughness) * mix(0.45, 1.15, u_metallic);
        color += albedo * (0.18 + 0.55 * max(dot(N, V), 0.0)) * u_metallic * (1.0 - u_roughness);
        color += albedo * u_emission;
        return color;
    }
    vec4 sample_logo(vec2 uv) {
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
            return vec4(0.0);
        }
        return texture(u_logo, uv);
    }
    vec3 apply_color_mode(vec3 rgb) {
        if (u_color_mode == 1) {
            return u_tint;
        } else if (u_color_mode == 2) {
            float lum = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
            return u_tint * lum;
        } else if (u_color_mode == 3) {
            return vec3(1.0) - rgb;
        }
        return rgb;
    }
    void main() {
        vec4 base = sample_logo(v_uv);
        if (u_rgb_split > 0.0) {
            vec2 offset = vec2(u_rgb_split * u_texel.x, 0.0);
            vec4 sr = sample_logo(v_uv + offset);
            vec4 sb = sample_logo(v_uv - offset);
            vec3 c_mid = apply_color_mode(base.rgb);
            vec3 c_r = apply_color_mode(sr.rgb);
            vec3 c_b = apply_color_mode(sb.rgb);
            float a = max(base.a, max(sr.a, sb.a));
            if (a <= 0.001) discard;
            vec3 rgb = vec3(
                sr.a > 0.001 ? c_r.r * sr.a : 0.0,
                base.a > 0.001 ? c_mid.g * base.a : 0.0,
                sb.a > 0.001 ? c_b.b * sb.a : 0.0
            );
            if (u_pbr == 1) {
                vec3 lit = shade_pbr(rgb / max(a, 0.001), a);
                fragColor = vec4(lit * a * u_opacity, a * u_opacity);
            } else {
                fragColor = vec4(rgb, a);
            }
        } else {
            if (base.a <= 0.001) discard;
            vec3 rgb = apply_color_mode(base.rgb);
            float alpha = base.a * u_opacity;
            if (u_pbr == 1) {
                vec3 albedo = mix(rgb, u_base_color, 0.85);
                vec3 lit = shade_pbr(albedo, base.a);
                fragColor = vec4(lit * alpha, alpha);
            } else {
                fragColor = vec4(rgb * alpha, alpha);
            }
        }
    }
    """

    SIDE_VERTEX_SHADER = """
    #version 330
    in vec3 in_pos;
    in vec3 in_normal;
    uniform vec2 u_canvas;
    uniform vec2 u_logo_size;
    uniform float u_logo_scale;
    uniform mat3 u_rot;
    uniform float u_depth;
    uniform vec2 u_shift;
    uniform float u_focal_scale;
    uniform float u_camera_distance;
    uniform int u_ortho;
    out vec3 v_normal;
    out vec3 v_view;
    void main() {
        float fit = min((u_canvas.x * 0.82) / u_logo_size.x,
                        (u_canvas.y * 0.72) / u_logo_size.y) * u_logo_scale;
        vec3 p = vec3(in_pos.xy * u_logo_size * fit, in_pos.z * u_depth);
        vec3 r = u_rot * p;
        r.z -= u_camera_distance;
        v_normal = normalize(u_rot * in_normal);
        float focal = max(u_canvas.x, u_canvas.y) * max(0.35, u_focal_scale);
        float denom = (u_ortho == 1) ? focal : max(100.0, focal - r.z);
        vec2 screen = (u_ortho == 1) ? vec2(r.x, r.y) : vec2(r.x, r.y) * focal / denom;
        v_view = normalize(vec3(0.0, 0.0, focal) - r);
        screen += u_canvas * 0.5 + u_shift;
        vec2 ndc = vec2(screen.x / u_canvas.x * 2.0 - 1.0,
                         screen.y / u_canvas.y * 2.0 - 1.0);
        const float near_plane = 10.0;
        const float far_plane = 100000.0;
        float clip_z = ((far_plane + near_plane) / (far_plane - near_plane)) * denom
                     - (2.0 * far_plane * near_plane) / (far_plane - near_plane);
        gl_Position = vec4(ndc * denom, clip_z, denom);
    }
    """

    SIDE_FRAGMENT_SHADER = """
    #version 330
    uniform vec3 u_side_color;
    uniform vec3 u_light_dir;
    uniform vec3 u_light_color;
    uniform float u_light_intensity;
    uniform vec3 u_fill_dir;
    uniform vec3 u_fill_color;
    uniform float u_fill_intensity;
    uniform vec3 u_rim_dir;
    uniform vec3 u_rim_color;
    uniform float u_rim_intensity;
    uniform float u_ambient;
    uniform float u_metallic;
    uniform float u_roughness;
    uniform float u_specular;
    uniform float u_emission;
    uniform float u_opacity;
    uniform int u_style;
    uniform float u_shininess;
    in vec3 v_normal;
    in vec3 v_view;
    out vec4 fragColor;
    vec3 apply_light(vec3 N, vec3 V, vec3 albedo, vec3 L, vec3 light_color, float intensity) {
        vec3 H = normalize(L + V);
        float ndl = max(dot(N, L), 0.0);
        float ndh = max(dot(N, H), 0.0);
        float rough = clamp(u_roughness, 0.04, 1.0);
        float spec_power = mix(96.0, 8.0, rough);
        if (u_style == 1) spec_power *= 0.55;
        vec3 F0 = mix(vec3(0.04 * u_specular), albedo, u_metallic);
        vec3 spec = F0 * pow(ndh, spec_power) * intensity;
        vec3 diffuse = albedo * (1.0 - u_metallic) * ndl * intensity;
        return (diffuse + spec) * light_color;
    }
    void main() {
        vec3 N = normalize(v_normal);
        vec3 V = normalize(v_view);
        if (dot(N, V) < 0.0) N = -N;
        vec3 albedo = u_side_color;
        if (u_style == 3) {
            float fres = pow(1.0 - max(dot(N, V), 0.0), 2.0);
            albedo = mix(albedo, vec3(albedo.b, albedo.r, albedo.g), fres);
        }
        vec3 color = albedo * u_ambient * mix(1.0, 0.62, u_metallic);
        color += apply_light(N, V, albedo, normalize(u_light_dir), u_light_color, u_light_intensity);
        color += apply_light(N, V, albedo, normalize(u_fill_dir), u_fill_color, u_fill_intensity);
        float rim = pow(1.0 - max(dot(N, V), 0.0), 2.4) * max(dot(N, normalize(u_rim_dir)), 0.0);
        color += u_rim_color * rim * u_rim_intensity;
        vec3 R = reflect(-V, N);
        float env = pow(max(R.z, 0.0), mix(48.0, 6.0, u_roughness));
        color += mix(vec3(0.08), albedo, u_metallic) * env * (1.0 - u_roughness) * mix(0.45, 1.15, u_metallic);
        color += albedo * (0.18 + 0.55 * max(dot(N, V), 0.0)) * u_metallic * (1.0 - u_roughness);
        color += albedo * u_emission;
        fragColor = vec4(clamp(color, 0.0, 1.0), u_opacity);
    }
    """

    FULLSCREEN_VERTEX_SHADER = """
    #version 330
    out vec2 v_uv;
    void main() {
        vec2 p = vec2(float((gl_VertexID << 1) & 2),
                      float(gl_VertexID & 2));
        gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
        v_uv = p;
    }
    """

    GRADIENT_FRAGMENT_SHADER = """
    #version 330
    uniform vec3 u_color1;
    uniform vec3 u_color2;
    uniform int u_grad_dir;
    in vec2 v_uv;
    out vec4 fragColor;
    void main() {
        float t = 0.0;
        if (u_grad_dir == 0) {
            t = 1.0 - v_uv.y;
        } else if (u_grad_dir == 1) {
            t = v_uv.x;
        } else if (u_grad_dir == 2) {
            t = (v_uv.x + (1.0 - v_uv.y)) * 0.5;
        } else {
            t = clamp(length(v_uv - vec2(0.5)) * 1.4142135, 0.0, 1.0);
        }
        fragColor = vec4(mix(u_color1, u_color2, clamp(t, 0.0, 1.0)), 1.0);
    }
    """

    BG_IMAGE_FRAGMENT_SHADER = """
    #version 330
    uniform sampler2D u_bg;
    in vec2 v_uv;
    out vec4 fragColor;
    void main() {
        fragColor = vec4(texture(u_bg, vec2(v_uv.x, 1.0 - v_uv.y)).rgb, 1.0);
    }
    """

    COMPOSITE_FRAGMENT_SHADER = """
    #version 330
    uniform sampler2D u_src;
    uniform sampler2D u_dst;
    uniform int u_unpremul;
    in vec2 v_uv;
    out vec4 fragColor;
    void main() {
        vec4 s = texture(u_src, v_uv);
        vec4 d = texture(u_dst, v_uv);
        float a = s.a + d.a * (1.0 - s.a);
        vec3 premul = s.rgb + d.rgb * (1.0 - s.a);
        if (u_unpremul == 1) {
            vec3 rgb = a > 0.000001 ? premul / a : vec3(0.0);
            fragColor = vec4(rgb, a);
        } else {
            fragColor = vec4(premul, a);
        }
    }
    """

    BLUR_FRAGMENT_SHADER = """
    #version 330
    uniform sampler2D u_tex;
    uniform vec2 u_direction;
    uniform vec2 u_texel;
    uniform float u_radius;
    in vec2 v_uv;
    out vec4 fragColor;
    void main() {
        // Sample every texel so a large radius cannot skip pixels and
        // reprint faint copies of the logo around the original.
        vec2 dir = u_direction * u_texel;
        float sigma = max(u_radius, 0.75);
        int extent = int(clamp(ceil(sigma * 2.5), 1.0, 16.0));
        vec4 sum = vec4(0.0);
        float wsum = 0.0;
        for (int i = -16; i <= 16; ++i) {
            if (i < -extent || i > extent) {
                continue;
            }
            float x = float(i);
            float w = exp(-0.5 * (x * x) / (sigma * sigma));
            sum += texture(u_tex, v_uv + dir * x) * w;
            wsum += w;
        }
        fragColor = sum / max(wsum, 1e-5);
    }
    """

    COPY_FRAGMENT_SHADER = """
    #version 330
    uniform sampler2D u_tex;
    in vec2 v_uv;
    out vec4 fragColor;
    void main() {
        fragColor = texture(u_tex, v_uv);
    }
    """

    EFFECT_FRAGMENT_SHADER = """
    #version 330
    uniform sampler2D u_blurred;
    uniform vec3 u_tint;
    uniform float u_strength;
    uniform int u_bloom;
    in vec2 v_uv;
    out vec4 fragColor;
    void main() {
        vec4 b = texture(u_blurred, v_uv);
        float a = clamp(b.a * u_strength, 0.0, 1.0);
        vec3 base_rgb = b.a > 0.0001 ? b.rgb / b.a : vec3(0.0);
        vec3 rgb = u_bloom == 1 ? min(base_rgb * 1.4, vec3(1.0)) :
                    (u_bloom == 2 ? base_rgb * 0.42 : u_tint);
        fragColor = vec4(rgb * a, a);
    }
    """

    def __init__(self, width: int, height: int):
        try:
            import moderngl
        except ImportError as exc:
            raise RuntimeError(
                "ModernGL이 설치되어 있지 않습니다. "
                "python -m pip install moderngl glcontext 를 실행하세요."
            ) from exc

        self.mgl = moderngl
        self.ctx = moderngl.create_standalone_context(require=330)
        self.width = 0
        self.height = 0
        self.logo_texture = None
        self.logo_key = None
        self._logo_ref = None
        self.logo_size = (1, 1)
        self.bg_texture = None
        self.bg_key = None
        self.logo_mesh = None
        self.front_vbo = None
        self.front_ibo = None
        self.front_vao = None
        self.back_vbo = None
        self.back_ibo = None
        self.back_vao = None
        self.side_vbo = None
        self.side_ibo = None
        self.side_vao = None
        self.side_index_count = 0
        self.bevel_vbo = None
        self.bevel_ibo = None
        self.bevel_vao = None
        self.bevel_index_count = 0
        self.mesh_key = None
        self.side_color = (0.12, 0.12, 0.12)
        self._make_programs()
        self._make_geometry()
        self._allocate_targets(width, height)

    def _make_programs(self):
        self.logo_program = self.ctx.program(
            vertex_shader=self.VERTEX_SHADER,
            fragment_shader=self.LOGO_FRAGMENT_SHADER)
        self.side_program = self.ctx.program(
            vertex_shader=self.SIDE_VERTEX_SHADER,
            fragment_shader=self.SIDE_FRAGMENT_SHADER)
        self.composite_program = self.ctx.program(
            vertex_shader=self.FULLSCREEN_VERTEX_SHADER,
            fragment_shader=self.COMPOSITE_FRAGMENT_SHADER)
        self.blur_program = self.ctx.program(
            vertex_shader=self.FULLSCREEN_VERTEX_SHADER,
            fragment_shader=self.BLUR_FRAGMENT_SHADER)
        self.copy_program = self.ctx.program(
            vertex_shader=self.FULLSCREEN_VERTEX_SHADER,
            fragment_shader=self.COPY_FRAGMENT_SHADER)
        self.effect_program = self.ctx.program(
            vertex_shader=self.FULLSCREEN_VERTEX_SHADER,
            fragment_shader=self.EFFECT_FRAGMENT_SHADER)
        self.gradient_program = self.ctx.program(
            vertex_shader=self.FULLSCREEN_VERTEX_SHADER,
            fragment_shader=self.GRADIENT_FRAGMENT_SHADER)
        self.bg_image_program = self.ctx.program(
            vertex_shader=self.FULLSCREEN_VERTEX_SHADER,
            fragment_shader=self.BG_IMAGE_FRAGMENT_SHADER)

    def _make_geometry(self):
        self.vbo = None
        self.ibo = None
        self.logo_vao = None
        self.composite_vao = self.ctx.vertex_array(self.composite_program, [])
        self.blur_vao = self.ctx.vertex_array(self.blur_program, [])
        self.copy_vao = self.ctx.vertex_array(self.copy_program, [])
        self.blur_small_a = None
        self.blur_small_b = None
        self.blur_small_size = (0, 0)
        self.effect_vao = self.ctx.vertex_array(self.effect_program, [])
        self.gradient_vao = self.ctx.vertex_array(self.gradient_program, [])
        self.bg_image_vao = self.ctx.vertex_array(self.bg_image_program, [])

    def _release_mesh_gpu(self):
        for name in (
            "front_vao", "front_vbo", "front_ibo",
            "back_vao", "back_vbo", "back_ibo",
            "side_vao", "side_vbo", "side_ibo",
            "bevel_vao", "bevel_vbo", "bevel_ibo",
        ):
            obj = getattr(self, name, None)
            if obj is not None:
                obj.release()
                setattr(self, name, None)
        self.side_index_count = 0
        self.bevel_index_count = 0
        self.logo_mesh = None
        self.mesh_key = None

    def _upload_face_part(self, part, program):
        if part.empty:
            return None, None, None
        vbo = self.ctx.buffer(np.ascontiguousarray(part.vertices, dtype="f4").tobytes())
        ibo = self.ctx.buffer(np.ascontiguousarray(part.indices, dtype="u4").tobytes())
        vao = self.ctx.vertex_array(
            program, [(vbo, "3f 2f 3f", "in_pos", "in_uv", "in_normal")],
            ibo, index_element_size=4)
        return vao, vbo, ibo

    def _upload_side_part(self, part):
        if part.empty:
            return None, None, None
        vbo = self.ctx.buffer(np.ascontiguousarray(part.vertices, dtype="f4").tobytes())
        ibo = self.ctx.buffer(np.ascontiguousarray(part.indices, dtype="u4").tobytes())
        vao = self.ctx.vertex_array(
            self.side_program, [(vbo, "3f 3f", "in_pos", "in_normal")],
            ibo, index_element_size=4)
        return vao, vbo, ibo

    def _new_target(self, with_depth=False, size=None, dtype="f1"):
        tw, th = size if size is not None else (self.width, self.height)
        tex = self.ctx.texture((int(tw), int(th)), 4, dtype=dtype)
        tex.filter = (self.mgl.LINEAR, self.mgl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        depth = self.ctx.depth_renderbuffer((int(tw), int(th))) if with_depth else None
        fbo = self.ctx.framebuffer(color_attachments=[tex], depth_attachment=depth)
        return tex, fbo, depth

    def _release_target(self, pair):
        if not pair:
            return
        pair[1].release()
        pair[0].release()
        if len(pair) > 2 and pair[2] is not None:
            pair[2].release()

    def _ensure_blur_small(self, width: int, height: int):
        size = (max(2, int(width)), max(2, int(height)))
        if self.blur_small_size == size and self.blur_small_a is not None:
            return
        self._release_target(self.blur_small_a)
        self._release_target(self.blur_small_b)
        # Float targets keep the faint outer glow from vanishing after
        # several blur passes on an 8-bit buffer.
        self.blur_small_a = self._new_target(size=size, dtype="f4")
        self.blur_small_b = self._new_target(size=size, dtype="f4")
        self.blur_small_size = size

    def _allocate_targets(self, width: int, height: int):
        self.width, self.height = int(width), int(height)
        for name in ("canvas_a", "canvas_b", "layer", "blur_a", "blur_b"):
            pair = getattr(self, name, None)
            if pair:
                pair[1].release()
                pair[0].release()
                if len(pair) > 2 and pair[2] is not None:
                    pair[2].release()
        self.canvas_a = self._new_target()
        self.canvas_b = self._new_target()
        self.layer = self._new_target(with_depth=True)
        self.blur_a = self._new_target()
        self.blur_b = self._new_target()
        self.current_canvas = 0
        self.ctx.viewport = (0, 0, self.width, self.height)

    def _ensure_size(self, width, height):
        if self.width != width or self.height != height:
            self._allocate_targets(width, height)

    def _ensure_bg_image(self, path: str):
        if not path:
            return False
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return False
        key = (path, mtime, self.width, self.height)
        if key == self.bg_key and self.bg_texture is not None:
            return True
        rgb = load_background_image(path, self.width, self.height)
        if self.bg_texture is not None:
            self.bg_texture.release()
        self.bg_texture = self.ctx.texture((self.width, self.height), 3, rgb.tobytes(), alignment=1)
        self.bg_texture.filter = (self.mgl.LINEAR, self.mgl.LINEAR)
        self.bg_texture.repeat_x = False
        self.bg_texture.repeat_y = False
        self.bg_key = key
        return True

    def _mesh_params(self, s: dict | None) -> tuple:
        s = s or {}
        extrusion = float(s.get("extrusion", 0.0))
        bevel_width = float(s.get("bevel_width", 0.0))
        bevel_depth = float(s.get("bevel_depth", 0.0))
        bevel_segments = int(s.get("bevel_segments", 3))
        bevel_profile = str(s.get("bevel_profile", "round"))
        bevel_smoothness = float(s.get("bevel_smoothness", 0.75))
        # Extrusion depth is applied as a shader uniform unless bevel geometry
        # depends on the depth/bevel ratio.
        mesh_extrusion = extrusion if (bevel_width > 0.05 and bevel_depth > 0.05) else 0.0
        return (
            round(mesh_extrusion, 3), round(bevel_width, 3), round(bevel_depth, 3),
            bevel_segments, bevel_profile, round(bevel_smoothness, 3),
        )

    def _ensure_logo(self, logo: np.ndarray, s: dict | None = None):
        key = (id(logo), logo.shape, logo.strides)
        mesh_params = self._mesh_params(s)
        rgba = np.ascontiguousarray(logo, dtype=np.uint8)
        if key == self.logo_key and self.logo_texture is not None:
            if mesh_params == self.mesh_key and self.logo_mesh is not None:
                return
        else:
            if self.logo_texture is not None:
                self.logo_texture.release()
            h, w = rgba.shape[:2]
            self.logo_size = (w, h)
            self.logo_texture = self.ctx.texture((w, h), 4, rgba.tobytes(), alignment=1)
            self.logo_texture.filter = (self.mgl.LINEAR, self.mgl.LINEAR)
            self.logo_texture.repeat_x = False
            self.logo_texture.repeat_y = False
            self.logo_key = key
            self._logo_ref = logo

        self._release_mesh_gpu()

        alpha = rgba[:, :, 3]
        mesh = generate_logo_mesh(
            rgba,
            max_vertices=MAX_SIDE_VERTICES,
            extrusion=float((s or {}).get("extrusion", 0.0)),
            bevel_width=float((s or {}).get("bevel_width", 0.0)),
            bevel_depth=float((s or {}).get("bevel_depth", 0.0)),
            bevel_segments=int((s or {}).get("bevel_segments", 3)),
            bevel_profile=str((s or {}).get("bevel_profile", "round")),
            bevel_smoothness=float((s or {}).get("bevel_smoothness", 0.75)),
        )
        self.logo_mesh = mesh
        self.mesh_key = mesh_params
        self.front_vao, self.front_vbo, self.front_ibo = self._upload_face_part(
            mesh.front, self.logo_program)
        self.back_vao, self.back_vbo, self.back_ibo = self._upload_face_part(
            mesh.back, self.logo_program)
        self.side_vao, self.side_vbo, self.side_ibo = self._upload_side_part(mesh.side)
        self.side_index_count = 0 if mesh.side.empty else int(mesh.side.index_count)
        self.bevel_vao, self.bevel_vbo, self.bevel_ibo = self._upload_side_part(mesh.bevel)
        self.bevel_index_count = 0 if mesh.bevel.empty else int(mesh.bevel.index_count)

        visible = rgba[:, :, :3][alpha > 16]
        if visible.size:
            avg = visible.astype(np.float32).mean(axis=0) / 255.0
            self.side_color = tuple(float(v * 0.78) for v in avg)
        else:
            self.side_color = (0.12, 0.12, 0.12)

    def _draw_quad(self, fbo, vao, size=None):
        self.ctx.disable(self.mgl.BLEND)
        self.ctx.disable(self.mgl.DEPTH_TEST)
        self.ctx.disable(self.mgl.CULL_FACE)
        self.ctx.scissor = None
        fbo.use()
        tw, th = size if size is not None else (self.width, self.height)
        self.ctx.viewport = (0, 0, int(tw), int(th))
        vao.render(mode=self.mgl.TRIANGLES, vertices=3)

    def _resolve_side_color(self, s: dict) -> tuple:
        mode = s.get("side_color_mode", "auto")
        if mode in SIDE_PRESET_RGB:
            return tuple(float(v) / 255.0 for v in SIDE_PRESET_RGB[mode])
        if mode == "custom":
            c = s.get("side_color", (120, 125, 140))
            return tuple(float(v) / 255.0 for v in c)
        # auto: follow solid/shade tint or logo average color
        if s.get("color_mode") in ("solid", "shade"):
            tint = s.get("logo_color", (0, 0, 0))
            return tuple(float(v) / 255.0 * 0.78 for v in tint)
        return self.side_color

    def _camera_focal_scale(self, s: dict) -> float:
        fov = float(s.get("camera_fov", 35.0))
        fov = min(80.0, max(12.0, fov))
        return 1.65 * (35.0 / fov)

    def _apply_camera_uniforms(self, program, s: dict):
        if "u_focal_scale" in program:
            program["u_focal_scale"].value = self._camera_focal_scale(s)
        if "u_camera_distance" in program:
            program["u_camera_distance"].value = float(s.get("camera_distance", 0.0))
        if "u_ortho" in program:
            program["u_ortho"].value = 1 if s.get("camera_projection", "perspective") == "orthographic" else 0

    def _light_vectors(self, s: dict) -> dict:
        la = math.radians(float(s.get("light_angle", -35.0)))
        main = np.array([math.sin(la), math.cos(la) * 0.7, 0.85], dtype=np.float32)
        main /= max(1e-5, float(np.linalg.norm(main)))
        fill = np.array([-math.sin(la) * 0.65, 0.25, 0.7], dtype=np.float32)
        fill /= max(1e-5, float(np.linalg.norm(fill)))
        rim = np.array([0.15, 0.35, -0.85], dtype=np.float32)
        rim /= max(1e-5, float(np.linalg.norm(rim)))
        main_color = s.get("light_color", (255, 255, 255))
        fill_color = s.get("fill_color", (180, 196, 220))
        rim_color = s.get("rim_color", (255, 244, 220))
        return {
            "main_dir": tuple(float(v) for v in main),
            "fill_dir": tuple(float(v) for v in fill),
            "rim_dir": tuple(float(v) for v in rim),
            "main_color": tuple(float(v) / 255.0 for v in main_color),
            "fill_color": tuple(float(v) / 255.0 for v in fill_color),
            "rim_color": tuple(float(v) / 255.0 for v in rim_color),
            "main_intensity": float(s.get("light_intensity", 1.0)),
            "fill_intensity": float(s.get("fill_intensity", 0.35)),
            "rim_intensity": float(s.get("rim_intensity", 0.28)),
            "ambient": float(s.get("ambient_light", 0.32)),
        }

    def _apply_light_uniforms(self, program, s: dict):
        lights = self._light_vectors(s)
        mapping = {
            "u_light_dir": lights["main_dir"],
            "u_light_color": lights["main_color"],
            "u_light_intensity": lights["main_intensity"],
            "u_fill_dir": lights["fill_dir"],
            "u_fill_color": lights["fill_color"],
            "u_fill_intensity": lights["fill_intensity"],
            "u_rim_dir": lights["rim_dir"],
            "u_rim_color": lights["rim_color"],
            "u_rim_intensity": lights["rim_intensity"],
            "u_ambient": lights["ambient"],
        }
        for name, value in mapping.items():
            if name in program:
                program[name].value = value

    def _apply_material_uniforms(self, program, material: dict):
        mapping = {
            "u_base_color": material["color"],
            "u_side_color": material["color"],
            "u_metallic": material["metallic"],
            "u_roughness": material["roughness"],
            "u_specular": material["specular"],
            "u_emission": material["emission"],
            "u_opacity": material["opacity"],
            "u_style": material["style"],
            "u_pbr": material["pbr"],
        }
        for name, value in mapping.items():
            if name in program:
                program[name].value = value

    def _render_extrusion_sides(self, s, rot_mat, depth):
        if self.side_vao is None or self.side_index_count <= 0 or depth <= 0:
            return
        fbo = self.layer[1]
        fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        side_mat = resolve_material(s, "side", self._resolve_side_color(s))
        if side_mat["opacity"] < 0.999:
            self.ctx.enable(self.mgl.BLEND)
            self.ctx.blend_func = (self.mgl.SRC_ALPHA, self.mgl.ONE_MINUS_SRC_ALPHA)
        else:
            self.ctx.disable(self.mgl.BLEND)
        self.ctx.disable(self.mgl.CULL_FACE)
        self.ctx.enable(self.mgl.DEPTH_TEST)
        self.ctx.depth_func = "<="
        p = self.side_program
        p["u_canvas"].value = (float(self.width), float(self.height))
        p["u_logo_size"].value = (float(self.logo_size[0]), float(self.logo_size[1]))
        p["u_logo_scale"].value = float(s["logo_scale"])
        p["u_rot"].write(rot_mat.T.astype("f4").tobytes())
        p["u_depth"].value = float(depth)
        p["u_shift"].value = (0.0, 0.0)
        self._apply_camera_uniforms(p, s)
        self._apply_light_uniforms(p, s)
        self._apply_material_uniforms(p, side_mat)
        if "u_shininess" in p:
            p["u_shininess"].value = float(s.get("side_shininess", 30.0)) / 100.0
        self.side_vao.render(mode=self.mgl.TRIANGLES, vertices=self.side_index_count)
        if self.bevel_vao is not None and self.bevel_index_count > 0:
            bevel_mat = resolve_material(s, "bevel", side_mat["color"])
            self._apply_material_uniforms(p, bevel_mat)
            self.bevel_vao.render(mode=self.mgl.TRIANGLES, vertices=self.bevel_index_count)

    def _render_logo_layer(self, s, rot_mat, face="front", shift=(0.0, 0.0),
                           rgb_split=0.0, clear_layer=True, use_depth=False,
                           blend_over=False, depth=0.0):
        vao = self.front_vao if face == "front" else self.back_vao
        if vao is None:
            return
        self.layer[1].use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        if clear_layer:
            self.layer[1].clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        if use_depth:
            self.ctx.enable(self.mgl.DEPTH_TEST)
            self.ctx.depth_func = "<="
        else:
            self.ctx.disable(self.mgl.DEPTH_TEST)
        if blend_over:
            self.ctx.enable(self.mgl.BLEND)
            self.ctx.blend_func = (self.mgl.ONE, self.mgl.ONE_MINUS_SRC_ALPHA)
        else:
            self.ctx.disable(self.mgl.BLEND)
        p = self.logo_program
        p["u_canvas"].value = (float(self.width), float(self.height))
        p["u_logo_size"].value = (float(self.logo_size[0]), float(self.logo_size[1]))
        p["u_logo_scale"].value = float(s["logo_scale"])
        p["u_rot"].write(rot_mat.T.astype("f4").tobytes())
        p["u_depth"].value = float(depth)
        p["u_shift"].value = (float(shift[0]), float(shift[1]))
        self._apply_camera_uniforms(p, s)
        self._apply_light_uniforms(p, s)
        fallback = (1.0, 1.0, 1.0)
        front_mat = resolve_material(s, "front", fallback)
        self._apply_material_uniforms(p, front_mat)
        fit = min((self.width * 0.82) / self.logo_size[0],
                  (self.height * 0.72) / self.logo_size[1]) * float(s["logo_scale"])
        p["u_rgb_split"].value = float(rgb_split) / max(0.001, fit)
        p["u_texel"].value = (1.0 / self.logo_size[0], 1.0 / self.logo_size[1])
        mode = {"original": 0, "solid": 1, "shade": 2, "invert": 3}.get(s.get("color_mode"), 0)
        p["u_color_mode"].value = mode
        tint = s.get("logo_color", (0, 0, 0))
        p["u_tint"].value = tuple(float(v) / 255.0 for v in tint)
        self.logo_texture.use(location=0)
        p["u_logo"].value = 0
        vao.render(mode=self.mgl.TRIANGLES)

    def _composite(self, source_texture, unpremul=False):
        dst = self.canvas_a if self.current_canvas == 0 else self.canvas_b
        out = self.canvas_b if self.current_canvas == 0 else self.canvas_a
        self.composite_program["u_src"].value = 0
        self.composite_program["u_dst"].value = 1
        self.composite_program["u_unpremul"].value = 1 if unpremul else 0
        source_texture.use(location=0)
        dst[0].use(location=1)
        self._draw_quad(out[1], self.composite_vao)
        self.current_canvas = 1 - self.current_canvas

    def _blur(self, source_texture, sigma):
        sigma = max(0.75, float(sigma))
        max_sigma = 5.0
        min_side = 32
        factor = 1
        while sigma / factor > max_sigma:
            next_factor = factor * 2
            if min(self.width, self.height) // next_factor < min_side:
                break
            factor = next_factor
        small_w = max(2, self.width // factor)
        small_h = max(2, self.height // factor)
        target_sigma = max(0.75, sigma / float(factor))
        passes = 1 if target_sigma <= max_sigma else int(math.ceil((target_sigma / max_sigma) ** 2))
        passes = max(1, min(passes, 16))
        pass_sigma = max(0.75, target_sigma / math.sqrt(passes))
        self._ensure_blur_small(small_w, small_h)
        small_size = self.blur_small_size

        self.copy_program["u_tex"].value = 0
        source_texture.use(location=0)
        self._draw_quad(self.blur_small_a[1], self.copy_vao, small_size)

        self.blur_program["u_tex"].value = 0
        self.blur_program["u_texel"].value = (1.0 / small_size[0], 1.0 / small_size[1])
        self.blur_program["u_radius"].value = pass_sigma
        src_is_a = True
        for _ in range(passes):
            self.blur_program["u_direction"].value = (1.0, 0.0)
            (self.blur_small_a[0] if src_is_a else self.blur_small_b[0]).use(location=0)
            self._draw_quad(
                self.blur_small_b[1] if src_is_a else self.blur_small_a[1],
                self.blur_vao, small_size)
            src_is_a = not src_is_a
            self.blur_program["u_direction"].value = (0.0, 1.0)
            (self.blur_small_a[0] if src_is_a else self.blur_small_b[0]).use(location=0)
            self._draw_quad(
                self.blur_small_b[1] if src_is_a else self.blur_small_a[1],
                self.blur_vao, small_size)
            src_is_a = not src_is_a
        return self.blur_small_a[0] if src_is_a else self.blur_small_b[0]

    def _effect(self, blurred, tint, strength, bloom=False):
        p = self.effect_program
        p["u_blurred"].value = 0
        p["u_tint"].value = tuple(float(v) / 255.0 for v in tint)
        p["u_strength"].value = float(strength)
        p["u_bloom"].value = 1 if bloom else 0
        blurred.use(location=0)
        self._draw_quad(self.blur_a[1], self.effect_vao)
        self._composite(self.blur_a[0])

    def _draw_background(self, s: dict, transparent: bool):
        bg = tuple(float(v) / 255.0 for v in s["background"])
        clear_alpha = 0.0 if transparent else 1.0
        for target in (self.canvas_a, self.canvas_b):
            target[1].use()
            target[1].clear(bg[0], bg[1], bg[2], clear_alpha)
        for target in (self.layer, self.blur_a, self.blur_b):
            target[1].use()
            target[1].clear(0.0, 0.0, 0.0, 0.0)
        self.current_canvas = 0
        if transparent:
            return
        bg_mode = s.get("background_mode", "green")
        if bg_mode == "gradient":
            bg2 = tuple(float(v) / 255.0 for v in s.get("background2", (20, 24, 38)))
            self.gradient_program["u_color1"].value = bg
            self.gradient_program["u_color2"].value = bg2
            self.gradient_program["u_grad_dir"].value = int(s.get("gradient_dir", 0))
            self._draw_quad(self.canvas_a[1], self.gradient_vao)
        elif bg_mode == "image" and self._ensure_bg_image(s.get("bg_image_path", "")):
            self.bg_texture.use(location=0)
            self.bg_image_program["u_bg"].value = 0
            self._draw_quad(self.canvas_a[1], self.bg_image_vao)

    def render(self, logo: np.ndarray, s: dict, progress: float,
               preview: bool = False) -> np.ndarray:
        # Final exports use 2x supersampling on HD/QHD frames for cleaner edges.
        # 4K stays at native resolution to keep GPU memory bounded.
        if (
            not preview
            and not s.get("_ss_pass")
            and str(s.get("render_quality", "high")) == "high"
            and max(int(s["width"]), int(s["height"])) <= 2560
        ):
            scale = 2
            ss = dict(s)
            ss["width"] = int(s["width"]) * scale
            ss["height"] = int(s["height"]) * scale
            ss["extrusion"] = float(s.get("extrusion", 0.0)) * scale
            ss["rgb_split"] = float(s.get("rgb_split", 0.0)) * scale
            ss["bevel_width"] = float(s.get("bevel_width", 0.0)) * scale
            ss["bevel_depth"] = float(s.get("bevel_depth", 0.0)) * scale
            ss["effect_scale"] = float(s.get("effect_scale", 1.0)) * scale
            ss["_ss_pass"] = True
            frame = self.render(logo, ss, progress, preview=False)
            return cv2.resize(
                frame, (int(s["width"]), int(s["height"])), interpolation=cv2.INTER_AREA
            )

        self._ensure_size(int(s["width"]), int(s["height"]))
        self._ensure_logo(logo, s)

        angle = compute_animation_angle(progress, s)
        rot_mat = build_rotation_matrix(
            s["axis"], angle, s.get("tilt_x", 0.0), s.get("tilt_y", 0.0)
        )
        cam_x = math.radians(float(s.get("camera_rot_x", 0.0)))
        cam_y = math.radians(float(s.get("camera_rot_y", 0.0)))
        if abs(cam_x) > 1e-6 or abs(cam_y) > 1e-6:
            rot_mat = _rot_x(cam_x) @ _rot_y(cam_y) @ rot_mat

        transparent = (
            s["format"] in (FORMAT_MOV, FORMAT_WEBM)
            or s.get("background_mode") in ("transparent", "Transparent (Alpha)")
        )
        self.ctx.disable(self.mgl.BLEND)
        self.ctx.disable(self.mgl.DEPTH_TEST)
        self.ctx.disable(self.mgl.CULL_FACE)
        self.ctx.scissor = None
        self.ctx.viewport = (0, 0, self.width, self.height)
        self._draw_background(s, transparent)

        depth = float(s["extrusion"])
        rgb_split = float(s["rgb_split"])
        if depth > 0.0 and self.side_index_count > 0:
            self.layer[1].use()
            self.layer[1].clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            self._render_extrusion_sides(s, rot_mat, depth)
            # Draw the farther cap first so blended edges composite correctly.
            back_z = float((rot_mat @ np.array([0.0, 0.0, -depth], dtype=np.float32))[2])
            faces = ["back", "front"] if back_z <= 0.0 else ["front", "back"]
            for face in faces:
                self._render_logo_layer(
                    s, rot_mat, face, (0.0, 0.0), rgb_split,
                    clear_layer=False, use_depth=True, blend_over=True, depth=depth)
            self.ctx.disable(self.mgl.BLEND)
            self.ctx.disable(self.mgl.DEPTH_TEST)
        else:
            self._render_logo_layer(
                s, rot_mat, "front", (0.0, 0.0), rgb_split, depth=0.0)
        front_texture = self.layer[0]

        if s["glow"] > 0 or s["bloom"] > 0:
            effect_scale = float(s.get("effect_scale", 1.0))
            if s["glow"] > 0:
                glow_sigma = max(1.0, (3.0 + float(s["glow"]) * 0.24) * effect_scale)
                blurred = self._blur(front_texture, glow_sigma)
                self._effect(
                    blurred, s["glow_color"],
                    min(1.85, float(s["glow"]) / 100.0 * 1.7), False)
            if s["bloom"] > 0:
                bloom_sigma = max(1.0, (6.0 + float(s["bloom"]) * 0.40) * effect_scale)
                blurred = self._blur(front_texture, bloom_sigma)
                self._effect(
                    blurred, s["glow_color"],
                    min(1.7, float(s["bloom"]) / 100.0 * 1.5), True)

        self._composite(front_texture, unpremul=transparent)
        current = self.canvas_a if self.current_canvas == 0 else self.canvas_b
        raw = current[1].read(components=4, alignment=1)
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 4)
        frame = np.flipud(frame).copy()
        if transparent:
            # Keep fully transparent pixels free of dirty RGB so VJ tools
            # do not show a dark fringe around the logo.
            frame[frame[:, :, 3] == 0, :3] = 0
            return frame
        return frame[:, :, :3].copy()

    def release(self):
        try:
            self._logo_ref = None
            self._release_mesh_gpu()
            if self.logo_texture is not None:
                self.logo_texture.release()
            if self.bg_texture is not None:
                self.bg_texture.release()
            for name in ("canvas_a", "canvas_b", "layer", "blur_a", "blur_b"):
                pair = getattr(self, name, None)
                if pair:
                    pair[1].release()
                    pair[0].release()
                    if len(pair) > 2 and pair[2] is not None:
                        pair[2].release()
            self._release_target(self.blur_small_a)
            self._release_target(self.blur_small_b)
            self.blur_small_a = None
            self.blur_small_b = None
            for name in (
                "logo_vao", "composite_vao", "blur_vao", "copy_vao",
                "effect_vao", "gradient_vao", "bg_image_vao", "vbo", "ibo",
                "logo_program", "side_program", "composite_program",
                "blur_program", "copy_program", "effect_program", "gradient_program", "bg_image_program"
            ):
                obj = getattr(self, name, None)
                if obj is not None:
                    obj.release()
            self.ctx.release()
        except Exception:
            pass


class PreviewWidget(QLabel):
    file_dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(280, 158)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAcceptDrops(True)
        self.setStyleSheet("background:#252a33; border:1px solid #444a55; border-radius:8px;")
        self.setText("SVG / PNG / JPG / WebP 파일을 불러오거나 여기에 끌어다 놓으세요.")
        self._last_frame = None
        self._checker_cache = None
        self._checker_shape = None

    def _get_checkerboard(self, h: int, w: int, tile: int = 12) -> np.ndarray:
        if self._checker_shape != (h, w) or self._checker_cache is None:
            yy = (np.arange(h)[:, None] // tile)
            xx = (np.arange(w)[None, :] // tile)
            mask = ((yy + xx) % 2) == 0
            bg = np.empty((h, w, 3), dtype=np.uint8)
            bg[mask] = (58, 62, 72)
            bg[~mask] = (38, 41, 49)
            self._checker_cache = bg
            self._checker_shape = (h, w)
        return self._checker_cache

    def show_frame(self, frame):
        self._last_frame = frame
        self._update_pixmap()

    def _update_pixmap(self):
        if self._last_frame is None:
            return
        frame = self._last_frame
        h, w = frame.shape[:2]
        if frame.shape[2] == 4:
            rgb = alpha_over(self._get_checkerboard(h, w), frame)
        else:
            rgb = frame
        ch = rgb.shape[2]
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pixmap()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_IMAGE_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTS:
                    self.file_dropped.emit(path)
                    event.acceptProposedAction()
                    return


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EasyTo3DLogo")
        self.setWindowIcon(load_app_icon())
        self.setMinimumSize(720, 520)
        self.setAcceptDrops(True)
        screen = QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(min(1260, max(720, available.width() - 40)),
                        min(880, max(520, available.height() - 60)))
        else:
            self.resize(1260, 880)

        self.logo_path = ""
        self.logo_rgba = None
        self.bg_image_path = ""
        self.preview_progress = 0.0
        self.preview_interval_ms = 50  # 20 fps target for smoother real-time speed
        self.worker = None
        self._preview_logo_cache_key = None
        self._preview_logo_cache = None
        self.preview_renderer = None
        self._scrubbing = False

        self.bg_color = QColor("#00ff00")
        self.bg_color2 = QColor("#182038")
        self.logo_color = QColor("#000000")
        self.side_color = QColor("#5a6274")
        self.glow_color = QColor("#ffffff")

        root = QWidget()
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(16, 14, 16, 14)
        main.setSpacing(10)

        header = QHBoxLayout()
        titlebox = QVBoxLayout()
        title = QLabel("EasyTo3DLogo")
        title.setStyleSheet("font-size:20pt;font-weight:800;letter-spacing:1px;")
        subtitle = QLabel("GPU 3D 로고 모션 · 재질/조명 · 알파 출력 · OpenGL + FFmpeg")
        subtitle.setObjectName("muted")
        titlebox.addWidget(title)
        titlebox.addWidget(subtitle)
        header.addLayout(titlebox)
        header.addStretch()
        self.status = QLabel("준비됨")
        self.status.setStyleSheet("color:#42d392;font-weight:700;")
        header.addWidget(self.status)
        main.addLayout(header)

        self.body_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.body_splitter.setChildrenCollapsible(False)
        self.body_splitter.setHandleWidth(6)
        main.addWidget(self.body_splitter, 1)

        # Left column: preview + timeline + source/output + presets
        left_widget = QWidget()
        left = QVBoxLayout(left_widget)
        left.setContentsMargins(0, 0, 4, 0)
        left.setSpacing(8)

        preview_group = QGroupBox("실시간 미리보기")
        pv = QVBoxLayout(preview_group)
        self.preview = PreviewWidget()
        self.preview.file_dropped.connect(self.load_logo_file)
        pv.addWidget(self.preview, 1)

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_slider.setRange(0, 1000)
        self.timeline_slider.setValue(0)
        self.timeline_slider.sliderPressed.connect(self._on_scrub_start)
        self.timeline_slider.sliderReleased.connect(self._on_scrub_end)
        self.timeline_slider.valueChanged.connect(self._on_timeline_changed)
        pv.addWidget(self.timeline_slider)

        prow = QHBoxLayout()
        self.preview_btn = QPushButton("▶ 재생")
        self.preview_btn.clicked.connect(self.toggle_preview)
        self.reset_time_btn = QPushButton("⏮ 처음으로")
        self.reset_time_btn.clicked.connect(self.reset_preview_time)
        self.time_label = QLabel("00:00.0 / 00:15.0")
        self.time_label.setObjectName("muted")
        prow.addWidget(self.preview_btn)
        prow.addWidget(self.reset_time_btn)
        prow.addStretch()
        prow.addWidget(self.time_label)
        pv.addLayout(prow)
        left.addWidget(preview_group, 1)

        file_group = QGroupBox("원본 / 출력 / 프리셋")
        fg = QGridLayout(file_group)
        self.source_edit = QLineEdit()
        self.source_edit.setReadOnly(True)
        browse = QPushButton("파일 선택…")
        browse.clicked.connect(self.select_source)
        self.output_edit = QLineEdit(os.path.abspath("vj_output.mp4"))
        save = QPushButton("저장 위치…")
        save.clicked.connect(self.select_output)
        preset_row = QHBoxLayout()
        save_preset_btn = QPushButton("프리셋 저장…")
        save_preset_btn.clicked.connect(self.save_preset)
        load_preset_btn = QPushButton("프리셋 불러오기…")
        load_preset_btn.clicked.connect(self.load_preset)
        preset_row.addWidget(save_preset_btn)
        preset_row.addWidget(load_preset_btn)
        fg.addWidget(QLabel("로고 파일"), 0, 0)
        fg.addWidget(self.source_edit, 0, 1)
        fg.addWidget(browse, 0, 2)
        fg.addWidget(QLabel("출력 경로"), 1, 0)
        fg.addWidget(self.output_edit, 1, 1)
        fg.addWidget(save, 1, 2)
        fg.addLayout(preset_row, 2, 0, 1, 3)
        left.addWidget(file_group)
        self.body_splitter.addWidget(left_widget)

        # Right column: tabbed settings, render controls stay visible.
        right_panel = QWidget()
        right_panel_layout = QVBoxLayout(right_panel)
        right_panel_layout.setContentsMargins(0, 0, 0, 0)
        right_panel_layout.setSpacing(8)
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setMinimumWidth(290)
        self.settings_tabs.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        def _make_settings_tab():
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            content = QWidget()
            layout = QVBoxLayout(content)
            layout.setContentsMargins(2, 2, 8, 2)
            layout.setSpacing(10)
            scroll.setWidget(content)
            return scroll, layout

        geo_tab, geo_layout = _make_settings_tab()
        mat_tab, mat_layout = _make_settings_tab()
        light_tab, light_layout = _make_settings_tab()
        fx_tab, fx_layout = _make_settings_tab()
        export_tab, export_layout = _make_settings_tab()
        self.settings_tabs.addTab(geo_tab, "지오메트리")
        self.settings_tabs.addTab(mat_tab, "재질")
        self.settings_tabs.addTab(light_tab, "조명/카메라")
        self.settings_tabs.addTab(fx_tab, "효과")
        self.settings_tabs.addTab(export_tab, "출력")
        right_panel_layout.addWidget(self.settings_tabs, 1)
        self.body_splitter.addWidget(right_panel)
        self.body_splitter.setStretchFactor(0, 3)
        self.body_splitter.setStretchFactor(1, 2)
        right = geo_layout

        # 3D Animation
        anim_group = QGroupBox("3D 애니메이션")
        ag = QGridLayout(anim_group)
        self.anim_mode = QComboBox()
        for label, key in ANIM_MODES:
            self.anim_mode.addItem(label, key)
        self.axis = QComboBox()
        self.axis.addItem("Y축 (좌우 회전)", "Y")
        self.axis.addItem("X축 (상하 회전)", "X")
        self.axis.addItem("Z축 (평면 회전)", "Z")
        self.direction = QComboBox()
        self.direction.addItems(["시계 방향", "반시계 방향"])
        self.duration = QSpinBox()
        self.duration.setRange(1, 600)
        self.duration.setValue(15)
        self.duration.setSuffix(" 초")
        self.rotation = QSpinBox()
        self.rotation.setRange(30, 2880)
        self.rotation.setSingleStep(90)
        self.rotation.setValue(360)
        self.rotation.setSuffix("°")
        self.easing = QComboBox()
        self.easing.addItem("일정하게 (Linear)", "Linear")
        self.easing.addItem("가속 (Ease In)", "Ease In")
        self.easing.addItem("감속 (Ease Out)", "Ease Out")
        self.easing.addItem("부드럽게 (Ease In-Out)", "Ease In-Out")
        self.tilt_x = QSlider(Qt.Orientation.Horizontal)
        self.tilt_x.setRange(-60, 60)
        self.tilt_x.setValue(0)
        self.tilt_y = QSlider(Qt.Orientation.Horizontal)
        self.tilt_y.setRange(-60, 60)
        self.tilt_y.setValue(0)
        self.logo_scale = QSlider(Qt.Orientation.Horizontal)
        self.logo_scale.setRange(40, 140)
        self.logo_scale.setValue(82)
        self.extrusion = QSpinBox()
        self.extrusion.setRange(0, 200)
        self.extrusion.setValue(0)
        self.extrusion.setSuffix(" px")
        self.bevel_width = QSpinBox()
        self.bevel_width.setRange(0, 40)
        self.bevel_width.setValue(0)
        self.bevel_width.setSuffix(" px")
        self.bevel_depth = QSpinBox()
        self.bevel_depth.setRange(0, 80)
        self.bevel_depth.setValue(0)
        self.bevel_depth.setSuffix(" px")
        self.bevel_segments = QSpinBox()
        self.bevel_segments.setRange(1, 8)
        self.bevel_segments.setValue(3)
        self.bevel_profile = QComboBox()
        self.bevel_profile.addItem("라운드", "round")
        self.bevel_profile.addItem("직선", "linear")
        self.bevel_profile.addItem("오목", "concave")
        self.bevel_smoothness = QSlider(Qt.Orientation.Horizontal)
        self.bevel_smoothness.setRange(0, 100)
        self.bevel_smoothness.setValue(75)
        for r, (label, widget) in enumerate([
            ("모션 유형", self.anim_mode), ("회전 축", self.axis),
            ("회전 방향", self.direction), ("재생 길이", self.duration),
            ("회전 각도", self.rotation), ("속도 곡선", self.easing),
            ("기울기 X", self._wrap_slider(self.tilt_x, lambda v: f"{v}°")),
            ("기울기 Y", self._wrap_slider(self.tilt_y, lambda v: f"{v}°")),
            ("로고 크기", self._wrap_slider(self.logo_scale, lambda v: f"{round(v / 82.0 * 100)}%")),
            ("3D 돌출", self.extrusion),
            ("베벨 폭", self.bevel_width),
            ("베벨 깊이", self.bevel_depth),
            ("베벨 분할", self.bevel_segments),
            ("베벨 프로파일", self.bevel_profile),
            ("베벨 부드러움", self._wrap_slider(self.bevel_smoothness, lambda v: f"{v}%")),
        ]):
            ag.addWidget(QLabel(label), r, 0)
            ag.addWidget(widget, r, 1)
        right.addWidget(anim_group)

        # Logo color & extrusion material
        color_group = QGroupBox("로고 색상 / 돌출 재질")
        cg = QGridLayout(color_group)
        self.color_mode = QComboBox()
        self.color_mode.addItem("원본 유지", "original")
        self.color_mode.addItem("단색 채우기", "solid")
        self.color_mode.addItem("명암 유지 재색칠", "shade")
        self.color_mode.addItem("색상 반전", "invert")
        self.logo_color_btn = QPushButton("#000000")
        self.logo_color_btn.clicked.connect(self.choose_logo_color)
        self._apply_color_button_style(self.logo_color_btn, self.logo_color)

        self.side_color_mode = QComboBox()
        for label, key in SIDE_COLOR_PRESETS:
            self.side_color_mode.addItem(label, key)
        self.side_color_mode.currentIndexChanged.connect(self._update_side_color_ui)
        self.side_color_btn = QPushButton("#5A6274")
        self.side_color_btn.clicked.connect(self.choose_side_color)
        self._apply_color_button_style(self.side_color_btn, self.side_color)
        self.side_color_btn.setEnabled(False)
        self.side_shininess = QSlider(Qt.Orientation.Horizontal)
        self.side_shininess.setRange(0, 100)
        self.side_shininess.setValue(35)
        self.light_angle = QSlider(Qt.Orientation.Horizontal)
        self.light_angle.setRange(-180, 180)
        self.light_angle.setValue(-35)
        for r, (label, widget) in enumerate([
            ("색상 모드", self.color_mode), ("대상 색상", self.logo_color_btn),
            ("측면 재질", self.side_color_mode), ("측면 색상", self.side_color_btn),
            ("측면 광택", self._wrap_slider(self.side_shininess, lambda v: f"{v}%")),
            ("조명 각도", self._wrap_slider(self.light_angle, lambda v: f"{v}°")),
        ]):
            cg.addWidget(QLabel(label), r, 0)
            cg.addWidget(widget, r, 1)
        mat_layout.addWidget(color_group)

        material_group = QGroupBox("3D 재질")
        mg = QGridLayout(material_group)
        self.front_material = QComboBox()
        self.side_material = QComboBox()
        self.bevel_material = QComboBox()
        for combo in (self.front_material, self.side_material, self.bevel_material):
            for label, key in MATERIAL_PRESETS:
                combo.addItem(label, key)
        self.side_material.setCurrentIndex(self.side_material.findData("custom"))
        self.bevel_material.setCurrentIndex(self.bevel_material.findData("custom"))
        self.front_metallic = QSlider(Qt.Orientation.Horizontal)
        self.front_metallic.setRange(0, 100)
        self.front_metallic.setValue(0)
        self.front_roughness = QSlider(Qt.Orientation.Horizontal)
        self.front_roughness.setRange(4, 100)
        self.front_roughness.setValue(55)
        self.side_metallic = QSlider(Qt.Orientation.Horizontal)
        self.side_metallic.setRange(0, 100)
        self.side_metallic.setValue(35)
        self.side_roughness = QSlider(Qt.Orientation.Horizontal)
        self.side_roughness.setRange(4, 100)
        self.side_roughness.setValue(45)
        self.bevel_metallic = QSlider(Qt.Orientation.Horizontal)
        self.bevel_metallic.setRange(0, 100)
        self.bevel_metallic.setValue(35)
        self.bevel_roughness = QSlider(Qt.Orientation.Horizontal)
        self.bevel_roughness.setRange(4, 100)
        self.bevel_roughness.setValue(40)
        for r, (label, widget) in enumerate([
            ("전면 재질", self.front_material),
            ("전면 금속성", self._wrap_slider(self.front_metallic, lambda v: f"{v}%")),
            ("전면 거칠기", self._wrap_slider(self.front_roughness, lambda v: f"{v}%")),
            ("측면 재질 프리셋", self.side_material),
            ("측면 금속성", self._wrap_slider(self.side_metallic, lambda v: f"{v}%")),
            ("측면 거칠기", self._wrap_slider(self.side_roughness, lambda v: f"{v}%")),
            ("베벨 재질", self.bevel_material),
            ("베벨 금속성", self._wrap_slider(self.bevel_metallic, lambda v: f"{v}%")),
            ("베벨 거칠기", self._wrap_slider(self.bevel_roughness, lambda v: f"{v}%")),
        ]):
            mg.addWidget(QLabel(label), r, 0)
            mg.addWidget(widget, r, 1)
        mat_layout.addWidget(material_group)
        mat_layout.addStretch()

        light_group = QGroupBox("조명 / 카메라")
        lg = QGridLayout(light_group)
        self.light_intensity = QSlider(Qt.Orientation.Horizontal)
        self.light_intensity.setRange(0, 200)
        self.light_intensity.setValue(100)
        self.fill_intensity = QSlider(Qt.Orientation.Horizontal)
        self.fill_intensity.setRange(0, 200)
        self.fill_intensity.setValue(35)
        self.rim_intensity = QSlider(Qt.Orientation.Horizontal)
        self.rim_intensity.setRange(0, 200)
        self.rim_intensity.setValue(28)
        self.ambient_light = QSlider(Qt.Orientation.Horizontal)
        self.ambient_light.setRange(0, 100)
        self.ambient_light.setValue(32)
        self.camera_fov = QSlider(Qt.Orientation.Horizontal)
        self.camera_fov.setRange(12, 80)
        self.camera_fov.setValue(35)
        self.camera_distance = QSlider(Qt.Orientation.Horizontal)
        self.camera_distance.setRange(0, 800)
        self.camera_distance.setValue(0)
        self.camera_rot_x = QSlider(Qt.Orientation.Horizontal)
        self.camera_rot_x.setRange(-60, 60)
        self.camera_rot_x.setValue(0)
        self.camera_rot_y = QSlider(Qt.Orientation.Horizontal)
        self.camera_rot_y.setRange(-60, 60)
        self.camera_rot_y.setValue(0)
        self.camera_projection = QComboBox()
        self.camera_projection.addItem("원근 (Perspective)", "perspective")
        self.camera_projection.addItem("직교 (Orthographic)", "orthographic")
        for r, (label, widget) in enumerate([
            ("주광 강도", self._wrap_slider(self.light_intensity, lambda v: f"{v}%")),
            ("보조광", self._wrap_slider(self.fill_intensity, lambda v: f"{v}%")),
            ("림 라이트", self._wrap_slider(self.rim_intensity, lambda v: f"{v}%")),
            ("환경광", self._wrap_slider(self.ambient_light, lambda v: f"{v}%")),
            ("카메라 FOV", self._wrap_slider(self.camera_fov, lambda v: f"{v}°")),
            ("카메라 거리", self._wrap_slider(self.camera_distance, lambda v: f"{v}")),
            ("카메라 회전 X", self._wrap_slider(self.camera_rot_x, lambda v: f"{v}°")),
            ("카메라 회전 Y", self._wrap_slider(self.camera_rot_y, lambda v: f"{v}°")),
            ("투영", self.camera_projection),
        ]):
            lg.addWidget(QLabel(label), r, 0)
            lg.addWidget(widget, r, 1)
        light_layout.addWidget(light_group)
        light_layout.addStretch()

        # Visual effects
        fx_group = QGroupBox("시각 효과")
        fx = QGridLayout(fx_group)
        self.glow = QSlider(Qt.Orientation.Horizontal)
        self.glow.setRange(0, 100)
        self.glow.setValue(0)
        self.bloom = QSlider(Qt.Orientation.Horizontal)
        self.bloom.setRange(0, 100)
        self.bloom.setValue(0)
        self.rgb_split = QSlider(Qt.Orientation.Horizontal)
        self.rgb_split.setRange(0, 20)
        self.rgb_split.setValue(0)
        self.glow_btn = QPushButton("발광 색상: #FFFFFF")
        self.glow_btn.clicked.connect(self.choose_glow_color)
        self._apply_color_button_style(self.glow_btn, self.glow_color)
        for r, (label, widget) in enumerate([
            ("글로우", self._wrap_slider(self.glow, lambda v: f"{v}")),
            ("블룸", self._wrap_slider(self.bloom, lambda v: f"{v}")),
            ("RGB 분리", self._wrap_slider(self.rgb_split, lambda v: f"{v} px")),
            ("발광 색상", self.glow_btn),
        ]):
            fx.addWidget(QLabel(label), r, 0)
            fx.addWidget(widget, r, 1)
        fx_layout.addWidget(fx_group)
        fx_layout.addStretch()

        # Background / Output
        out_group = QGroupBox("배경 / 출력 설정")
        og = QGridLayout(out_group)
        self.bg_mode = QComboBox()
        for label, key in BG_MODES:
            self.bg_mode.addItem(label, key)
        self.bg_mode.currentIndexChanged.connect(self.background_mode_changed)
        self.bg_btn = QPushButton("그린 #00FF00")
        self.bg_btn.clicked.connect(self.choose_background)
        self.bg_btn.setEnabled(False)
        self._apply_color_button_style(self.bg_btn, self.bg_color)
        self.bg_btn2 = QPushButton("보조 #182038")
        self.bg_btn2.clicked.connect(self.choose_background2)
        self.bg_btn2.setEnabled(False)
        self._apply_color_button_style(self.bg_btn2, self.bg_color2)
        self.grad_dir = QComboBox()
        for label, val in GRADIENT_DIRS:
            self.grad_dir.addItem(label, val)
        self.grad_dir.setEnabled(False)
        self.bg_img_btn = QPushButton("배경 이미지 선택…")
        self.bg_img_btn.clicked.connect(self.choose_bg_image)
        self.bg_img_btn.setEnabled(False)

        self.format = QComboBox()
        self.format.addItems([FORMAT_MP4, FORMAT_MOV, FORMAT_WEBM, FORMAT_PNG])
        self.format.currentIndexChanged.connect(self.format_changed)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(320, 7680)
        self.width_spin.setSingleStep(2)
        self.width_spin.setValue(1920)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(240, 4320)
        self.height_spin.setSingleStep(2)
        self.height_spin.setValue(1080)
        self.fps = QComboBox()
        self.fps.addItems(["60", "30", "50", "25"])
        self.crf = QSpinBox()
        self.crf.setRange(10, 35)
        self.crf.setValue(16)
        self.preset = QComboBox()
        self.preset.addItems(["veryfast", "fast", "medium", "slow"])
        self.encoder = QComboBox()
        for label, key in ENCODER_OPTIONS:
            self.encoder.addItem(label, key)

        for r, (label, widget) in enumerate([
            ("배경 모드", self.bg_mode), ("배경 색상 1", self.bg_btn),
            ("배경 색상 2", self.bg_btn2), ("그라데이션", self.grad_dir),
            ("배경 이미지", self.bg_img_btn), ("출력 형식", self.format),
            ("가로 해상도", self.width_spin), ("세로 해상도", self.height_spin),
            ("프레임레이트", self.fps), ("화질 (CRF/CQ)", self.crf),
            ("CPU 프리셋", self.preset), ("MP4 인코더", self.encoder),
        ]):
            og.addWidget(QLabel(label), r, 0)
            og.addWidget(widget, r, 1)
        export_layout.addWidget(out_group)

        # Render controls
        render_group = QGroupBox("렌더링")
        rg = QVBoxLayout(render_group)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress_text = QLabel("렌더링 대기 중")
        self.progress_text.setObjectName("muted")
        btn_row = QHBoxLayout()
        self.render_btn = QPushButton("영상 생성 (GENERATE)")
        self.render_btn.setObjectName("primary")
        self.render_btn.clicked.connect(self.start_render)
        self.cancel_btn = QPushButton("취소")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_render)
        btn_row.addWidget(self.render_btn, 3)
        btn_row.addWidget(self.cancel_btn, 1)
        rg.addWidget(self.progress)
        rg.addWidget(self.progress_text)
        rg.addLayout(btn_row)
        geo_layout.addStretch()
        export_layout.addStretch()
        right_panel_layout.addWidget(render_group)

        self.timer = QTimer(self)
        self.timer.setInterval(self.preview_interval_ms)
        self.timer.timeout.connect(self.update_preview)
        self.preview_refresh_timer = QTimer(self)
        self.preview_refresh_timer.setSingleShot(True)
        self.preview_refresh_timer.setInterval(120)
        self.preview_refresh_timer.timeout.connect(self.render_preview_frame)
        self.preview_playing = False

        self.duration.valueChanged.connect(self.update_time_label)
        for widget in [
            self.anim_mode, self.axis, self.direction, self.duration, self.rotation,
            self.easing, self.tilt_x, self.tilt_y, self.logo_scale, self.extrusion,
            self.bevel_width, self.bevel_depth, self.bevel_segments, self.bevel_profile,
            self.bevel_smoothness,
            self.color_mode, self.side_color_mode, self.side_shininess, self.light_angle,
            self.front_material, self.side_material, self.bevel_material,
            self.front_metallic, self.front_roughness, self.side_metallic, self.side_roughness,
            self.bevel_metallic, self.bevel_roughness,
            self.light_intensity, self.fill_intensity, self.rim_intensity, self.ambient_light,
            self.camera_fov, self.camera_distance, self.camera_rot_x, self.camera_rot_y,
            self.camera_projection,
            self.glow, self.bloom, self.rgb_split, self.bg_mode, self.grad_dir,
            self.width_spin, self.height_spin, self.fps, self.format,
        ]:
            if isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self.refresh_preview)
            else:
                widget.valueChanged.connect(self.refresh_preview)
        self.update_time_label()

    def _wrap_slider(self, slider: QSlider, fmt) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        val_label = QLabel(fmt(slider.value()))
        val_label.setObjectName("muted")
        val_label.setMinimumWidth(42)
        val_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        slider.valueChanged.connect(lambda v, lbl=val_label, f=fmt: lbl.setText(f(v)))
        layout.addWidget(slider, 1)
        layout.addWidget(val_label)
        return container

    def _apply_color_button_style(self, button: QPushButton, color: QColor):
        fg = "#000000" if color.lightness() > 140 else "#FFFFFF"
        button.setStyleSheet(f"background:{color.name()};color:{fg};")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_IMAGE_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTS:
                    self.load_logo_file(path)
                    event.acceptProposedAction()
                    return

    def closeEvent(self, event):
        self.timer.stop()
        self.preview_refresh_timer.stop()
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_cancel()
            self.worker.wait()
        if self.preview_renderer is not None:
            self.preview_renderer.release()
            self.preview_renderer = None
        super().closeEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "body_splitter"):
            target = Qt.Orientation.Vertical if self.width() < 920 else Qt.Orientation.Horizontal
            if self.body_splitter.orientation() != target:
                self.body_splitter.setOrientation(target)

    def current_logo(self):
        return self.logo_rgba

    def preview_logo(self):
        if self.logo_rgba is None:
            return None
        key = (id(self.logo_rgba), self.logo_rgba.shape)
        if key != self._preview_logo_cache_key:
            image = self.logo_rgba
            h, w = image.shape[:2]
            max_side = 1100
            if max(w, h) > max_side:
                ratio = max_side / max(w, h)
                image = cv2.resize(
                    image, (max(1, int(w * ratio)), max(1, int(h * ratio))),
                    interpolation=cv2.INTER_AREA
                )
            self._preview_logo_cache = image
            self._preview_logo_cache_key = key
        return self._preview_logo_cache

    def load_logo_file(self, path: str):
        try:
            self.logo_rgba = load_logo(path)
            self._preview_logo_cache_key = None
            self._preview_logo_cache = None
            self.logo_path = path
            self.source_edit.setText(path)
            self.status.setText("로고 로드 완료")
            self.preview_progress = 0.0
            self._sync_timeline_slider()
            self.update_time_label()
            self.refresh_preview()
        except Exception as e:
            QMessageBox.critical(self, "불러오기 오류", str(e))

    def select_source(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "로고 파일 선택", "", "로고 파일 (*.svg *.png *.jpg *.jpeg *.webp)"
        )
        if path:
            self.load_logo_file(path)

    def select_output(self):
        fmt = self.format.currentText()
        if fmt == FORMAT_PNG:
            path = QFileDialog.getExistingDirectory(self, "PNG 시퀀스 폴더 선택", os.path.abspath("."))
            if path:
                self.output_edit.setText(path)
            return
        ext = "mov" if fmt == FORMAT_MOV else ("webm" if fmt == FORMAT_WEBM else "mp4")
        path, _ = QFileDialog.getSaveFileName(
            self, "출력 파일 저장", self.output_edit.text(), f"{ext.upper()} (*.{ext})"
        )
        if path:
            if not path.lower().endswith("." + ext):
                path += "." + ext
            self.output_edit.setText(path)

    def choose_logo_color(self):
        c = QColorDialog.getColor(self.logo_color, self, "로고 색상 선택")
        if c.isValid():
            self.logo_color = c
            self.logo_color_btn.setText(c.name().upper())
            self._apply_color_button_style(self.logo_color_btn, c)
            self.refresh_preview()

    def _update_side_color_ui(self):
        mode = self.side_color_mode.currentData()
        self.side_color_btn.setEnabled(mode == "custom")
        if mode in SIDE_PRESET_RGB:
            c = QColor(*SIDE_PRESET_RGB[mode])
            self.side_color_btn.setText(c.name().upper())
            self._apply_color_button_style(self.side_color_btn, c)
        elif mode == "custom":
            self.side_color_btn.setText(self.side_color.name().upper())
            self._apply_color_button_style(self.side_color_btn, self.side_color)
        else:
            self.side_color_btn.setText("자동")
            self.side_color_btn.setStyleSheet("")

    def choose_side_color(self):
        c = QColorDialog.getColor(self.side_color, self, "돌출 측면 색상 선택")
        if c.isValid():
            self.side_color = c
            self.side_color_btn.setText(c.name().upper())
            self._apply_color_button_style(self.side_color_btn, c)
            self.refresh_preview()

    def choose_glow_color(self):
        c = QColorDialog.getColor(self.glow_color, self, "발광 색상 선택")
        if c.isValid():
            self.glow_color = c
            self.glow_btn.setText("발광 색상: " + c.name().upper())
            self._apply_color_button_style(self.glow_btn, c)
            self.refresh_preview()

    def choose_background(self):
        c = QColorDialog.getColor(self.bg_color, self, "배경 색상 1 선택")
        if c.isValid():
            self.bg_color = c
            self.bg_btn.setText(c.name().upper())
            self._apply_color_button_style(self.bg_btn, c)
            self.refresh_preview()

    def choose_background2(self):
        c = QColorDialog.getColor(self.bg_color2, self, "배경 색상 2 선택")
        if c.isValid():
            self.bg_color2 = c
            self.bg_btn2.setText(c.name().upper())
            self._apply_color_button_style(self.bg_btn2, c)
            self.refresh_preview()

    def choose_bg_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "배경 이미지 선택", "", "이미지 파일 (*.png *.jpg *.jpeg *.webp *.svg)"
        )
        if path:
            self.bg_image_path = path
            self.bg_img_btn.setText(Path(path).name)
            self.refresh_preview()

    def background_mode_changed(self):
        mode = self.bg_mode.currentData()
        if mode == "green":
            self.bg_color = QColor("#00ff00")
            self.bg_btn.setText("그린 #00FF00")
            self._apply_color_button_style(self.bg_btn, self.bg_color)
        elif mode == "black":
            self.bg_color = QColor("#000000")
            self.bg_btn.setText("블랙 #000000")
            self._apply_color_button_style(self.bg_btn, self.bg_color)
        elif mode in ("solid", "gradient"):
            self.bg_btn.setText(self.bg_color.name().upper())
            self._apply_color_button_style(self.bg_btn, self.bg_color)
        elif mode == "image":
            self.bg_btn.setText(self.bg_color.name().upper())
            self._apply_color_button_style(self.bg_btn, self.bg_color)
        else:
            self.bg_btn.setText("투명")
            self.bg_btn.setStyleSheet("")
        self.bg_btn.setEnabled(mode in ("solid", "gradient"))
        self.bg_btn2.setEnabled(mode == "gradient")
        self.grad_dir.setEnabled(mode == "gradient")
        self.bg_img_btn.setEnabled(mode == "image")
        self.refresh_preview()

    def format_changed(self):
        fmt = self.format.currentText()
        raw_path = self.output_edit.text().strip()
        if raw_path:
            p = Path(raw_path)
            if fmt == FORMAT_MOV:
                self.output_edit.setText(str(p.with_suffix(".mov")))
            elif fmt == FORMAT_WEBM:
                self.output_edit.setText(str(p.with_suffix(".webm")))
            elif fmt == FORMAT_MP4:
                self.output_edit.setText(str(p.with_suffix(".mp4")))
            elif p.suffix.lower() in (".mp4", ".mov", ".webm"):
                self.output_edit.setText(str(p.with_suffix("")))
        alpha_only = fmt in (FORMAT_MOV, FORMAT_WEBM)
        if alpha_only:
            idx = self.bg_mode.findData("transparent")
            if idx >= 0:
                self.bg_mode.setCurrentIndex(idx)
            self.bg_mode.setEnabled(False)
        else:
            self.bg_mode.setEnabled(True)
            if fmt == FORMAT_MP4 and self.bg_mode.currentData() == "transparent":
                self.bg_mode.setCurrentIndex(0)
        self.refresh_preview()

    def settings(self):
        fmt = self.format.currentText()
        bg_mode = "transparent" if fmt in (FORMAT_MOV, FORMAT_WEBM) else self.bg_mode.currentData()
        return {
            "output": self.output_edit.text().strip(),
            "width": self.width_spin.value(),
            "height": self.height_spin.value(),
            "fps": int(self.fps.currentText()),
            "duration": self.duration.value(),
            "anim_mode": self.anim_mode.currentData(),
            "axis": self.axis.currentData(),
            "direction": 1 if self.direction.currentIndex() == 0 else -1,
            "rotation": self.rotation.value(),
            "easing": self.easing.currentData(),
            "tilt_x": self.tilt_x.value(),
            "tilt_y": self.tilt_y.value(),
            "logo_scale": self.logo_scale.value() / 82.0,
            "extrusion": self.extrusion.value(),
            "bevel_width": self.bevel_width.value(),
            "bevel_depth": self.bevel_depth.value(),
            "bevel_segments": self.bevel_segments.value(),
            "bevel_profile": self.bevel_profile.currentData(),
            "bevel_smoothness": self.bevel_smoothness.value() / 100.0,
            "color_mode": self.color_mode.currentData(),
            "logo_color": (self.logo_color.red(), self.logo_color.green(), self.logo_color.blue()),
            "side_color_mode": self.side_color_mode.currentData(),
            "side_color": (self.side_color.red(), self.side_color.green(), self.side_color.blue()),
            "side_shininess": self.side_shininess.value(),
            "light_angle": self.light_angle.value(),
            "front_material": self.front_material.currentData(),
            "side_material": self.side_material.currentData(),
            "bevel_material": self.bevel_material.currentData(),
            "front_metallic": self.front_metallic.value() / 100.0,
            "front_roughness": self.front_roughness.value() / 100.0,
            "side_metallic": self.side_metallic.value() / 100.0,
            "side_roughness": self.side_roughness.value() / 100.0,
            "bevel_metallic": self.bevel_metallic.value() / 100.0,
            "bevel_roughness": self.bevel_roughness.value() / 100.0,
            "light_intensity": self.light_intensity.value() / 100.0,
            "fill_intensity": self.fill_intensity.value() / 100.0,
            "rim_intensity": self.rim_intensity.value() / 100.0,
            "ambient_light": self.ambient_light.value() / 100.0,
            "camera_fov": self.camera_fov.value(),
            "camera_distance": float(self.camera_distance.value()),
            "camera_rot_x": self.camera_rot_x.value(),
            "camera_rot_y": self.camera_rot_y.value(),
            "camera_projection": self.camera_projection.currentData(),
            "background": (self.bg_color.red(), self.bg_color.green(), self.bg_color.blue()),
            "background2": (self.bg_color2.red(), self.bg_color2.green(), self.bg_color2.blue()),
            "gradient_dir": self.grad_dir.currentData(),
            "bg_image_path": self.bg_image_path,
            "background_mode": bg_mode,
            "format": fmt,
            "glow": self.glow.value(),
            "bloom": self.bloom.value(),
            "rgb_split": self.rgb_split.value(),
            "glow_color": (self.glow_color.red(), self.glow_color.green(), self.glow_color.blue()),
            "crf": self.crf.value(),
            "preset": self.preset.currentText(),
            "encoder": self.encoder.currentData(),
        }

    def save_preset(self):
        path, _ = QFileDialog.getSaveFileName(self, "프리셋 저장", "preset.json", "JSON (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        data = {
            "anim_mode": self.anim_mode.currentData(),
            "axis": self.axis.currentData(),
            "direction": self.direction.currentIndex(),
            "duration": self.duration.value(),
            "rotation": self.rotation.value(),
            "easing": self.easing.currentData(),
            "tilt_x": self.tilt_x.value(),
            "tilt_y": self.tilt_y.value(),
            "logo_scale": self.logo_scale.value(),
            "extrusion": self.extrusion.value(),
            "bevel_width": self.bevel_width.value(),
            "bevel_depth": self.bevel_depth.value(),
            "bevel_segments": self.bevel_segments.value(),
            "bevel_profile": self.bevel_profile.currentData(),
            "bevel_smoothness": self.bevel_smoothness.value(),
            "color_mode": self.color_mode.currentData(),
            "logo_color": self.logo_color.name(),
            "side_color_mode": self.side_color_mode.currentData(),
            "side_color": self.side_color.name(),
            "side_shininess": self.side_shininess.value(),
            "light_angle": self.light_angle.value(),
            "front_material": self.front_material.currentData(),
            "side_material": self.side_material.currentData(),
            "bevel_material": self.bevel_material.currentData(),
            "front_metallic": self.front_metallic.value(),
            "front_roughness": self.front_roughness.value(),
            "side_metallic": self.side_metallic.value(),
            "side_roughness": self.side_roughness.value(),
            "bevel_metallic": self.bevel_metallic.value(),
            "bevel_roughness": self.bevel_roughness.value(),
            "light_intensity": self.light_intensity.value(),
            "fill_intensity": self.fill_intensity.value(),
            "rim_intensity": self.rim_intensity.value(),
            "ambient_light": self.ambient_light.value(),
            "camera_fov": self.camera_fov.value(),
            "camera_distance": self.camera_distance.value(),
            "camera_rot_x": self.camera_rot_x.value(),
            "camera_rot_y": self.camera_rot_y.value(),
            "camera_projection": self.camera_projection.currentData(),
            "glow": self.glow.value(),
            "bloom": self.bloom.value(),
            "rgb_split": self.rgb_split.value(),
            "glow_color": self.glow_color.name(),
            "bg_mode": self.bg_mode.currentData(),
            "bg_color": self.bg_color.name(),
            "bg_color2": self.bg_color2.name(),
            "gradient_dir": self.grad_dir.currentData(),
            "bg_image_path": self.bg_image_path,
            "format": self.format.currentText(),
            "width": self.width_spin.value(),
            "height": self.height_spin.value(),
            "fps": self.fps.currentText(),
            "crf": self.crf.value(),
            "preset": self.preset.currentText(),
            "encoder": self.encoder.currentData(),
        }
        try:
            Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self.status.setText("프리셋 저장됨")
        except OSError as exc:
            QMessageBox.critical(self, "프리셋 저장 오류", str(exc))

    def load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, "프리셋 불러오기", "", "JSON (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self.apply_preset_dict(data)
            self.status.setText("프리셋 적용됨")
        except Exception as exc:
            QMessageBox.critical(self, "프리셋 불러오기 오류", str(exc))

    def apply_preset_dict(self, data: dict):
        def set_combo_data(combo: QComboBox, val):
            if val is None:
                return
            idx = combo.findData(val)
            if idx >= 0:
                combo.setCurrentIndex(idx)

        def set_combo_text(combo: QComboBox, val):
            if val is None:
                return
            idx = combo.findText(str(val))
            if idx >= 0:
                combo.setCurrentIndex(idx)

        def set_color(attr: str, btn: QPushButton, hex_str, prefix: str = ""):
            if not hex_str:
                return
            c = QColor(hex_str)
            if c.isValid():
                setattr(self, attr, c)
                btn.setText(prefix + c.name().upper())
                self._apply_color_button_style(btn, c)

        set_combo_data(self.anim_mode, data.get("anim_mode"))
        set_combo_data(self.axis, data.get("axis"))
        if "direction" in data:
            self.direction.setCurrentIndex(int(data["direction"]))
        if "duration" in data:
            self.duration.setValue(int(data["duration"]))
        if "rotation" in data:
            self.rotation.setValue(int(data["rotation"]))
        set_combo_data(self.easing, data.get("easing"))
        if "tilt_x" in data:
            self.tilt_x.setValue(int(data["tilt_x"]))
        if "tilt_y" in data:
            self.tilt_y.setValue(int(data["tilt_y"]))
        if "logo_scale" in data:
            self.logo_scale.setValue(int(data["logo_scale"]))
        if "extrusion" in data:
            self.extrusion.setValue(int(data["extrusion"]))
        if "bevel_width" in data:
            self.bevel_width.setValue(int(data["bevel_width"]))
        if "bevel_depth" in data:
            self.bevel_depth.setValue(int(data["bevel_depth"]))
        if "bevel_segments" in data:
            self.bevel_segments.setValue(int(data["bevel_segments"]))
        set_combo_data(self.bevel_profile, data.get("bevel_profile"))
        if "bevel_smoothness" in data:
            smooth = float(data["bevel_smoothness"])
            self.bevel_smoothness.setValue(int(round(smooth * 100.0 if smooth <= 1.0 else smooth)))
        set_combo_data(self.color_mode, data.get("color_mode"))
        set_color("logo_color", self.logo_color_btn, data.get("logo_color"))
        set_combo_data(self.side_color_mode, data.get("side_color_mode"))
        set_color("side_color", self.side_color_btn, data.get("side_color"))
        self._update_side_color_ui()
        if "side_shininess" in data:
            self.side_shininess.setValue(int(data["side_shininess"]))
        if "light_angle" in data:
            self.light_angle.setValue(int(data["light_angle"]))
        set_combo_data(self.front_material, data.get("front_material"))
        set_combo_data(self.side_material, data.get("side_material"))
        set_combo_data(self.bevel_material, data.get("bevel_material"))
        if "front_metallic" in data:
            self.front_metallic.setValue(int(data["front_metallic"]))
        if "front_roughness" in data:
            self.front_roughness.setValue(int(data["front_roughness"]))
        if "side_metallic" in data:
            self.side_metallic.setValue(int(data["side_metallic"]))
        if "side_roughness" in data:
            self.side_roughness.setValue(int(data["side_roughness"]))
        if "bevel_metallic" in data:
            self.bevel_metallic.setValue(int(data["bevel_metallic"]))
        if "bevel_roughness" in data:
            self.bevel_roughness.setValue(int(data["bevel_roughness"]))
        if "light_intensity" in data:
            self.light_intensity.setValue(int(data["light_intensity"]))
        if "fill_intensity" in data:
            self.fill_intensity.setValue(int(data["fill_intensity"]))
        if "rim_intensity" in data:
            self.rim_intensity.setValue(int(data["rim_intensity"]))
        if "ambient_light" in data:
            self.ambient_light.setValue(int(data["ambient_light"]))
        if "camera_fov" in data:
            self.camera_fov.setValue(int(data["camera_fov"]))
        if "camera_distance" in data:
            self.camera_distance.setValue(int(data["camera_distance"]))
        if "camera_rot_x" in data:
            self.camera_rot_x.setValue(int(data["camera_rot_x"]))
        if "camera_rot_y" in data:
            self.camera_rot_y.setValue(int(data["camera_rot_y"]))
        set_combo_data(self.camera_projection, data.get("camera_projection"))
        if "glow" in data:
            self.glow.setValue(int(data["glow"]))
        if "bloom" in data:
            self.bloom.setValue(int(data["bloom"]))
        if "rgb_split" in data:
            self.rgb_split.setValue(int(data["rgb_split"]))
        set_color("glow_color", self.glow_btn, data.get("glow_color"), "발광 색상: ")
        set_combo_text(self.format, data.get("format"))
        if self.format.currentText() in (FORMAT_MOV, FORMAT_WEBM):
            idx = self.bg_mode.findData("transparent")
            if idx >= 0:
                self.bg_mode.setCurrentIndex(idx)
            self.bg_mode.setEnabled(False)
        else:
            set_combo_data(self.bg_mode, data.get("bg_mode"))
        set_color("bg_color", self.bg_btn, data.get("bg_color"))
        set_color("bg_color2", self.bg_btn2, data.get("bg_color2"), "보조 ")
        set_combo_data(self.grad_dir, data.get("gradient_dir"))
        if "bg_image_path" in data:
            self.bg_image_path = str(data["bg_image_path"])
            self.bg_img_btn.setText(Path(self.bg_image_path).name if self.bg_image_path else "배경 이미지 선택…")
        if "width" in data:
            self.width_spin.setValue(int(data["width"]))
        if "height" in data:
            self.height_spin.setValue(int(data["height"]))
        set_combo_text(self.fps, data.get("fps"))
        if "crf" in data:
            self.crf.setValue(int(data["crf"]))
        set_combo_text(self.preset, data.get("preset"))
        set_combo_data(self.encoder, data.get("encoder"))
        self.background_mode_changed()
        self.refresh_preview()

    def refresh_preview(self, *args):
        if self.logo_rgba is None:
            return
        self.preview_refresh_timer.start()

    def render_preview_frame(self):
        if self.logo_rgba is None:
            return
        try:
            s = self.settings()
            output_width = max(1, int(s["width"]))
            output_height = max(1, int(s["height"]))
            preview_scale = min(480.0 / output_width, 270.0 / output_height)
            s["extrusion"] = float(s["extrusion"]) * preview_scale
            s["bevel_width"] = float(s.get("bevel_width", 0.0)) * preview_scale
            s["bevel_depth"] = float(s.get("bevel_depth", 0.0)) * preview_scale
            s["rgb_split"] = float(s["rgb_split"]) * preview_scale
            s["effect_scale"] = preview_scale
            s["width"], s["height"] = 480, 270
            preview_logo = self.preview_logo()
            if self.preview_renderer is None:
                self.preview_renderer = GpuRenderer(480, 270)
            frame = self.preview_renderer.render(
                preview_logo, s, self.preview_progress, preview=True
            )
            self.preview.show_frame(frame)
            if self.worker is None:
                self.status.setText("GPU 미리보기 · OpenGL")
        except Exception as e:
            self.status.setText("미리보기 오류")
            print(e)

    def _sync_timeline_slider(self):
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setValue(int(round(self.preview_progress * 1000)))
        self.timeline_slider.blockSignals(False)

    def _on_scrub_start(self):
        self._scrubbing = True

    def _on_scrub_end(self):
        self._scrubbing = False

    def _on_timeline_changed(self, value: int):
        self.preview_progress = value / 1000.0
        self.update_time_label()
        if self.logo_rgba is not None:
            self.refresh_preview()

    def reset_preview_time(self):
        self.preview_progress = 0.0
        self._sync_timeline_slider()
        self.update_time_label()
        self.refresh_preview()

    def toggle_preview(self):
        if self.logo_rgba is None:
            QMessageBox.information(self, "미리보기", "먼저 SVG 또는 PNG 로고를 불러오세요.")
            return
        self.preview_playing = not self.preview_playing
        if self.preview_playing:
            self.preview_btn.setText("Ⅱ 일시정지")
            self.timer.start()
        else:
            self.preview_btn.setText("▶ 재생")
            self.timer.stop()

    def update_time_label(self):
        total_sec = float(self.duration.value())
        cur_sec = self.preview_progress * total_sec
        self.time_label.setText(
            f"{int(cur_sec // 60):02d}:{cur_sec % 60:04.1f} / {int(total_sec // 60):02d}:{total_sec % 60:04.1f}"
        )

    def update_preview(self):
        if self._scrubbing:
            return
        dur_ms = max(1000.0, float(self.duration.value()) * 1000.0)
        self.preview_progress = (self.preview_progress + self.preview_interval_ms / dur_ms) % 1.0
        self._sync_timeline_slider()
        self.render_preview_frame()
        self.update_time_label()

    def start_render(self):
        if not self.logo_path:
            QMessageBox.warning(self, "로고 없음", "먼저 SVG 또는 PNG 로고를 선택하세요.")
            return
        if not self.output_edit.text().strip():
            QMessageBox.warning(self, "출력 경로 없음", "출력 경로를 지정하세요.")
            return
        fmt = self.format.currentText()
        out_path = self.output_edit.text().strip()
        if fmt == FORMAT_MOV and not out_path.lower().endswith(".mov"):
            QMessageBox.warning(self, "확장자 오류", "MOV (Alpha) 출력은 .mov 확장자를 사용하세요.")
            return
        if fmt == FORMAT_WEBM and not out_path.lower().endswith(".webm"):
            QMessageBox.warning(self, "확장자 오류", "WebM (Alpha) 출력은 .webm 확장자를 사용하세요.")
            return
        if fmt == FORMAT_MP4:
            if self.bg_mode.currentData() == "transparent":
                QMessageBox.warning(self, "투명 배경 안내", "투명 배경은 MOV (Alpha), WebM (Alpha) 또는 PNG 시퀀스로 출력해 주세요.")
                return
            if not out_path.lower().endswith(".mp4"):
                QMessageBox.warning(self, "확장자 오류", "MP4 출력은 .mp4 확장자를 사용하세요.")
                return
            if self.width_spin.value() % 2 != 0 or self.height_spin.value() % 2 != 0:
                QMessageBox.warning(self, "해상도 오류", "MP4 (H.264) 출력은 가로/세로 해상도가 모두 짝수여야 합니다.")
                return
        if self.bg_mode.currentData() == "image" and not self.bg_image_path:
            QMessageBox.warning(self, "배경 이미지 없음", "이미지 배경 모드에서는 배경 이미지를 먼저 선택하세요.")
            return

        if self.preview_playing:
            self.toggle_preview()
        self.preview_refresh_timer.stop()
        self.render_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setValue(0)
        self.status.setText("인코더 확인 중…")
        self.progress_text.setText("렌더링 준비 중…")
        self.worker = RenderWorker(self.settings(), self.current_logo().copy())
        self.worker.progress.connect(self.on_progress)
        self.worker.encoder_selected.connect(self.on_encoder_selected)
        self.worker.completed.connect(self.on_completed)
        self.worker.cancelled.connect(self.on_cancelled)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self._cleanup_worker)
        self.worker.start()

    def cancel_render(self):
        if self.worker is not None and self.worker.isRunning():
            self.cancel_btn.setEnabled(False)
            self.status.setText("취소 중…")
            self.progress_text.setText("렌더링을 중단하는 중입니다…")
            self.worker.request_cancel()

    def _cleanup_worker(self):
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()

    def on_encoder_selected(self, name: str):
        self.status.setText(f"렌더링 · {name}")

    def on_progress(self, v: int):
        self.progress.setValue(v)
        self.progress_text.setText(f"렌더링 진행률… {v}%")

    def on_completed(self, path: str):
        self.render_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status.setText("완료")
        self.progress_text.setText("완료: " + path)
        box = QMessageBox(self)
        box.setWindowTitle("생성 완료")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText("생성이 완료되었습니다.\n\n" + path)
        open_btn = box.addButton("폴더 열기", QMessageBox.ButtonRole.ActionRole)
        box.addButton("확인", QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if box.clickedButton() == open_btn:
            open_in_file_manager(path)

    def on_cancelled(self):
        self.render_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status.setText("취소됨")
        self.progress_text.setText("렌더링이 취소되었습니다.")

    def on_failed(self, msg: str):
        self.render_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status.setText("오류")
        self.progress_text.setText("렌더링 실패")
        QMessageBox.critical(self, "렌더링 오류", msg)


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "com.kushkim.easytodlogo"
            )
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName("EasyTo3DLogo")
    app.setApplicationDisplayName("EasyTo3DLogo")
    app.setWindowIcon(load_app_icon())
    app.setStyleSheet(APP_STYLE)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
