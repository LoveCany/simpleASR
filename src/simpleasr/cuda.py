from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_HANDLES: list[Any] = []


def configure_cuda_dlls() -> list[Path]:
    if sys.platform != "win32":
        return []
    base = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    candidates = [base / "cublas" / "bin", base / "cudnn" / "bin", base / "cuda_nvrtc" / "bin"]
    paths = [path for path in candidates if path.is_dir()]
    if paths:
        os.environ["PATH"] = os.pathsep.join([*(str(path) for path in paths), os.environ.get("PATH", "")])
        if hasattr(os, "add_dll_directory"):
            _HANDLES.extend(os.add_dll_directory(str(path)) for path in paths)
    return paths


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
