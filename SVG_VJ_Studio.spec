
# -*- mode: python ; coding: utf-8 -*-

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all


# PyInstaller spec 파일의 실제 위치
PROJECT_DIR = Path(SPECPATH).resolve()

# FFmpeg 경로
FFMPEG_DIR = os.environ.get("FFMPEG_DIR")

if not FFMPEG_DIR:
    raise RuntimeError(
        "FFMPEG_DIR 환경 변수가 설정되지 않았습니다. "
        "빌드 전에 FFmpeg 폴더를 지정해야 합니다."
    )

FFMPEG_DIR = Path(FFMPEG_DIR)

if not FFMPEG_DIR.is_dir():
    raise RuntimeError(
        f"FFmpeg 폴더를 찾을 수 없습니다: {FFMPEG_DIR}"
    )


# --------------------------------------------------
# Dependencies
# --------------------------------------------------

datas = []
binaries = []
hiddenimports = []

for package in ("moderngl", "glcontext", "mapbox_earcut", "pyclipper"):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)

    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports


# --------------------------------------------------
# Platform-specific OpenGL backend
# --------------------------------------------------

if sys.platform == "win32":
    hiddenimports.append("glcontext.wgl")

elif sys.platform == "darwin":
    hiddenimports.append("glcontext.darwin")


# 중복 제거
hiddenimports = list(dict.fromkeys(hiddenimports))

# Runtime window icon for Windows and macOS.
for icon_name in ("EasyTo3DLogo.ico", "EasyTo3DLogo.icns", "EasyTo3DLogo.png"):
    icon_path = PROJECT_DIR / "assets" / icon_name
    if icon_path.is_file():
        datas.append((str(icon_path), "assets"))


# --------------------------------------------------
# FFmpeg
# --------------------------------------------------

ffmpeg_files = [
    file_path
    for file_path in FFMPEG_DIR.iterdir()
    if file_path.is_file()
]

if not ffmpeg_files:
    raise RuntimeError(
        f"FFmpeg 실행 파일을 찾을 수 없습니다: {FFMPEG_DIR}"
    )

for file_path in ffmpeg_files:
    binaries.append(
        (str(file_path), "ffmpeg")
    )


# --------------------------------------------------
# Analysis
# --------------------------------------------------

a = Analysis(
    [str(PROJECT_DIR / "Main.py")],
    pathex=[str(PROJECT_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + [
        "core",
        "core.triangulator",
        "core.mesh_generator",
        "core.bevel",
        "core.material",
        "mapbox_earcut",
        "pyclipper",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[
        str(PROJECT_DIR / "runtime_hook.py")
    ],
    excludes=[
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtNetwork",
        "PySide6.QtSql",
        "PySide6.QtTest",
        "PySide6.QtCharts",
        "tkinter",
    ],
    noarchive=False,
    optimize=0,
)


# --------------------------------------------------
# PYZ
# --------------------------------------------------

pyz = PYZ(a.pure)


# --------------------------------------------------
# Executable
# --------------------------------------------------

exe_icon = PROJECT_DIR / "assets" / (
    "EasyTo3DLogo.icns" if sys.platform == "darwin" else "EasyTo3DLogo.ico"
)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="EasyTo3DLogo",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(exe_icon) if exe_icon.is_file() else None,
)


# --------------------------------------------------
# COLLECT
# --------------------------------------------------

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="EasyTo3DLogo",
)


# --------------------------------------------------
# macOS Application Bundle
# --------------------------------------------------

if sys.platform == "darwin":

    app = BUNDLE(
        coll,
        name="EasyTo3DLogo.app",
        icon=str(PROJECT_DIR / "assets" / "EasyTo3DLogo.icns"),
        bundle_identifier="com.kushkim.easytodlogo",
        info_plist={
            "NSHighResolutionCapable": True,
        },
    )
