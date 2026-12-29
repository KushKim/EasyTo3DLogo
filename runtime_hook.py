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


def configure_moderngl():
    """
    운영체제에 맞는 ModernGL standalone context 백엔드를 지정한다.
    """
    try:
        import moderngl
    except ImportError:
        return

    original_create_context = moderngl.create_standalone_context

    def create_standalone_context(*args, **kwargs):
        if kwargs.get("backend") is None:
            if sys.platform == "darwin":
                kwargs["backend"] = "cgl"
            elif os.name == "nt":
                kwargs["backend"] = "wgl"

        return original_create_context(*args, **kwargs)

    moderngl.create_standalone_context = create_standalone_context


configure_ffmpeg()
configure_moderngl()
