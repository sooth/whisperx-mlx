"""Build helper for WhisperX-MLX native C++20/Objective-C++20 library (Release mode)."""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

NATIVE_DIR = Path(__file__).resolve().parent
DYLIB_PATH = NATIVE_DIR / "libwhisperx_native.dylib"
SOURCES = (
    NATIVE_DIR / "whisperx_native.h",
    NATIVE_DIR / "ctc_align.cpp",
    NATIVE_DIR / "silero_vad.cpp",
    NATIVE_DIR / "vbx_cluster.cpp",
    NATIVE_DIR / "coreml_diarizer.mm",
)


def is_supported_platform() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def needs_rebuild(dylib_path: Path = DYLIB_PATH) -> bool:
    if not dylib_path.is_file():
        return True
    dylib_mtime = dylib_path.stat().st_mtime
    for src in SOURCES:
        if src.is_file() and src.stat().st_mtime > dylib_mtime:
            return True
    return False


def build_native_library(force: bool = False) -> Optional[Path]:
    """Compile libwhisperx_native.dylib in Release mode (-O3 -DNDEBUG -flto -mcpu=native)."""
    if not is_supported_platform():
        return None
    if not force and not needs_rebuild(DYLIB_PATH):
        return DYLIB_PATH

    cpp_sources = [str(s) for s in SOURCES if s.suffix in (".cpp", ".mm")]
    tmp_out = NATIVE_DIR / f".libwhisperx_native.{os.getpid()}.dylib"
    cmd = [
        "/usr/bin/clang++",
        "-O3",
        "-DNDEBUG",
        "-flto",
        "-mcpu=native",
        "-std=c++20",
        "-fobjc-arc",
        "-dynamiclib",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-I",
        str(NATIVE_DIR),
        *cpp_sources,
        "-framework",
        "Foundation",
        "-framework",
        "CoreML",
        "-framework",
        "Accelerate",
        "-framework",
        "AudioToolbox",
        "-o",
        str(tmp_out),
    ]
    logger.info("Building native WhisperX-MLX acceleration library (Release)...")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp_out, DYLIB_PATH)
        logger.info("Built native library: %s", DYLIB_PATH)
        return DYLIB_PATH
    except Exception as exc:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass
        stderr = getattr(exc, "stderr", "")
        logger.warning("Failed to build libwhisperx_native.dylib: %s %s", exc, stderr)
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    out = build_native_library(force=True)
    if out is None:
        sys.exit(1)
    print(f"OK: {out}")
