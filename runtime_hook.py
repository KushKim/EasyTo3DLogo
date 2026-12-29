
import os
import sys
from pathlib import Path


def configure_ffmpeg():
    """
    PyInstaller 패키지에 포함된 FFmpeg를 PATH에 등록한다.
    """
    if getattr(sys, "frozen", False):
        base_dir = Path(sys._MEIPASS)
    else:
        base_dir = Path(__file__).resolve().parent

    ffmpeg_dir = base_dir / "ffmpeg"

    if not ffmpeg_dir.is_dir():
        return

    current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = str(ffmpeg_dir) + os.pathsep + current_path

    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(ffmpeg_dir))
        except OSError:
            pass


configure_ffmpeg()
