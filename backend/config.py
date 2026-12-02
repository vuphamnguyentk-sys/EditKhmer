"""Configuration, paths, and hidden-subprocess helpers for EditKhmer."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

APP_NAME = "EditKhmer"
APP_VERSION = "1.1.1"

IS_WINDOWS = sys.platform == "win32"
IS_FROZEN = getattr(sys, "frozen", False)


def get_resource_dir() -> Path:
    """Return directory containing bundled static assets (frontend, ocr_runner)."""
    if IS_FROZEN and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def get_app_data_dir() -> Path:
    """Return writable data directory for runtime, binaries, models, and projects.

    Portable-first: stores everything inside `EditKhmerData/` right next to the
    executable (or project root) so moving or deleting the app folder removes all
    downloaded data cleanly. Falls back to %LOCALAPPDATA%/EditKhmer only if the
    executable directory is not writable (e.g. Program Files).
    """
    override = os.environ.get("EDITKHMER_DATA_DIR", "").strip()
    if override:
        base = Path(override)
        base.mkdir(parents=True, exist_ok=True)
        return base

    exe_dir = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent.parent
    portable_base = exe_dir / "EditKhmerData"
    try:
        portable_base.mkdir(parents=True, exist_ok=True)
        probe = portable_base / ".write_test"
        probe.touch(exist_ok=True)
        probe.unlink(missing_ok=True)
        return portable_base
    except OSError:
        if IS_WINDOWS:
            local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            base = Path(local_app_data) / APP_NAME
        else:
            base = Path.home() / ".local" / "share" / APP_NAME
        base.mkdir(parents=True, exist_ok=True)
        return base


APP_DATA_DIR = get_app_data_dir()
BIN_DIR = APP_DATA_DIR / "bin"
RUNTIME_DIR = APP_DATA_DIR / "runtime"
VENV_DIR = RUNTIME_DIR / "venv"
MODELS_DIR = APP_DATA_DIR / "models"
PROJECTS_DIR = APP_DATA_DIR / "projects"
CACHE_DIR = APP_DATA_DIR / "cache"
UPLOADS_DIR = APP_DATA_DIR / "uploads"

for _d in (BIN_DIR, RUNTIME_DIR, MODELS_DIR, PROJECTS_DIR, CACHE_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def hidden_subprocess_kwargs() -> dict[str, Any]:
    """Return subprocess kwargs that completely suppress CMD windows on Windows."""
    kwargs: dict[str, Any] = {}
    if IS_WINDOWS:
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0  # SW_HIDE
        kwargs["startupinfo"] = startupinfo
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def get_ffmpeg_path() -> Path | None:
    """Locate ffmpeg binary (local managed bin first, then system PATH)."""
    exe_name = "ffmpeg.exe" if IS_WINDOWS else "ffmpeg"
    local_bin = BIN_DIR / exe_name
    if local_bin.is_file():
        return local_bin
    sys_bin = shutil.which("ffmpeg")
    return Path(sys_bin) if sys_bin else None


def get_ffprobe_path() -> Path | None:
    """Locate ffprobe binary (local managed bin first, then system PATH)."""
    exe_name = "ffprobe.exe" if IS_WINDOWS else "ffprobe"
    local_bin = BIN_DIR / exe_name
    if local_bin.is_file():
        return local_bin
    sys_bin = shutil.which("ffprobe")
    return Path(sys_bin) if sys_bin else None


def get_uv_path() -> Path | None:
    """Locate uv binary (local managed bin first, then system PATH)."""
    exe_name = "uv.exe" if IS_WINDOWS else "uv"
    local_bin = BIN_DIR / exe_name
    if local_bin.is_file():
        return local_bin
    sys_bin = shutil.which("uv")
    return Path(sys_bin) if sys_bin else None


def _find_managed_base_python() -> Path | None:
    """Locate standalone uv-managed Python 3.11 executable inside RUNTIME_DIR/python."""
    py_root = RUNTIME_DIR / "python"
    if not py_root.is_dir():
        return None
    py_names = ("python.exe",) if IS_WINDOWS else ("bin/python3", "bin/python")
    candidates: list[Path] = []
    try:
        for entry in sorted(py_root.iterdir(), reverse=True):
            if not entry.name.startswith("cpython-") or not entry.is_dir():
                continue
            for rel in py_names:
                exe = entry / rel
                if exe.is_file():
                    candidates.append(exe)
                    break
    except OSError:
        return None
    # Prefer concrete versioned directories (e.g. cpython-3.11.18-...) over symlinks/junctions
    for exe in candidates:
        if not exe.parent.is_symlink() and not exe.parent.parent.is_symlink():
            return exe
    return candidates[0] if candidates else None


_VENV_REPAIR_LOCK = threading.Lock()


def repair_portable_venv() -> bool:
    """Repair portable AI venv if EditKhmerData was moved/renamed so pyvenv.cfg matches current path."""
    with _VENV_REPAIR_LOCK:
        cfg_path = VENV_DIR / "pyvenv.cfg"
        if not cfg_path.is_file():
            return False
        base_py = _find_managed_base_python()
        if not base_py:
            return False

        # Ensure Python & VC++ runtime DLLs exist in VENV_DIR/Scripts so Windows never pops up missing-DLL errors
        if IS_WINDOWS:
            scripts_dir = VENV_DIR / "Scripts"
            for dll_name in ("python311.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
                src_dll = base_py.parent / dll_name
                dst_dll = scripts_dir / dll_name
                if src_dll.is_file() and not dst_dll.is_file():
                    try:
                        shutil.copy2(src_dll, dst_dll)
                    except OSError:
                        pass

        try:
            lines = cfg_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return False

        home_val = ""
        for line in lines:
            clean_line = line.lstrip("\ufeff").strip()
            if clean_line.lower().startswith("home"):
                _, _, rhs = clean_line.partition("=")
                home_val = rhs.strip()
                break

        py_exe_name = "python.exe" if IS_WINDOWS else "python"
        expected_home = base_py.parent.resolve()
        if home_val:
            home_dir = Path(home_val)
            try:
                if (
                    home_dir.is_dir()
                    and (home_dir / py_exe_name).is_file()
                    and home_dir.resolve() == expected_home
                ):
                    return True
            except OSError:
                pass

        try:
            proc = subprocess.run(
                [str(base_py), "-m", "venv", "--upgrade", str(VENV_DIR)],
                capture_output=True,
                text=True,
                timeout=30,
                **hidden_subprocess_kwargs(),
            )
            if proc.returncode == 0:
                return True
        except Exception:
            pass

        # Fallback: rewrite pyvenv.cfg home path directly (handles non-ASCII / locked launcher cases)
        try:
            new_lines: list[str] = []
            replaced = False
            for line in lines:
                clean_line = line.lstrip("\ufeff").strip()
                if clean_line.lower().startswith("home"):
                    new_lines.append(f"home = {expected_home}")
                    replaced = True
                elif clean_line.lower().startswith("base-prefix"):
                    new_lines.append(f"base-prefix = {expected_home}")
                elif clean_line.lower().startswith("base-exec-prefix"):
                    new_lines.append(f"base-exec-prefix = {expected_home}")
                elif clean_line.lower().startswith("base-executable"):
                    new_lines.append(f"base-executable = {base_py.resolve()}")
                else:
                    new_lines.append(line.lstrip("\ufeff"))
            if not replaced:
                new_lines.insert(0, f"home = {expected_home}")
            cfg_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            return True
        except OSError:
            return False


def get_ai_python_path() -> Path | None:
    """Locate Python executable inside the managed AI virtual environment."""
    if IS_WINDOWS:
        candidate = VENV_DIR / "Scripts" / "python.exe"
    else:
        candidate = VENV_DIR / "bin" / "python"
    if candidate.is_file():
        repair_portable_venv()
        return candidate
    return None


def get_ai_env_vars() -> dict[str, str]:
    """Environment variables for AI subprocesses (cache models inside APP_DATA_DIR)."""
    env = os.environ.copy()
    env["TORCH_HOME"] = str(MODELS_DIR / "torch")
    env["HF_HOME"] = str(MODELS_DIR / "hf")
    env["XDG_CACHE_HOME"] = str(MODELS_DIR / "cache")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # Prepend managed bin, base Python DLL dir, and CUDA/OpenVINO DLL folders so ffmpeg, python311.dll & onnxruntime load cleanly
    path_sep = ";" if IS_WINDOWS else ":"
    extra_paths = [str(BIN_DIR)]
    base_py = _find_managed_base_python()
    if base_py:
        extra_paths.append(str(base_py.parent))
    if IS_WINDOWS:
        extra_paths.append(str(VENV_DIR / "Scripts"))
        site_pkgs = VENV_DIR / "Lib" / "site-packages"
        nvidia_root = site_pkgs / "nvidia"
        if nvidia_root.is_dir():
            for bin_dir in sorted(nvidia_root.glob("*/bin")):
                if bin_dir.is_dir():
                    extra_paths.append(str(bin_dir))
        for cand in (site_pkgs / "torch" / "lib", site_pkgs / "openvino" / "libs"):
            if cand.is_dir():
                extra_paths.append(str(cand))
    env["PATH"] = path_sep.join(extra_paths) + path_sep + env.get("PATH", "")
    return env


# Shared coordination lock so OCR & Separation don't collide on a single CUDA GPU
GPU_INFERENCE_LOCK = threading.Lock()


def detect_cpu_vendor() -> str:
    """Detect CPU vendor ('intel', 'amd', or 'other') quickly without spawning a console."""
    if IS_WINDOWS:
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "VendorIdentifier")
                v = str(val).lower()
                if "intel" in v:
                    return "intel"
                if "amd" in v:
                    return "amd"
        except Exception:
            pass
    return "other"


def detect_nvidia_gpu() -> dict[str, Any]:
    """Detect NVIDIA GPU quietly without flashing any console window."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi and IS_WINDOWS:
        default_smi = Path(r"C:\Windows\System32\nvidia-smi.exe")
        if default_smi.is_file():
            nvidia_smi = str(default_smi)

    if not nvidia_smi:
        return {"has_gpu": False, "name": None, "vram_mb": 0}

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            **hidden_subprocess_kwargs(),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            name = parts[0] if parts else "NVIDIA GPU"
            vram = int(float(parts[1])) if len(parts) > 1 and parts[1].isdigit() else 0
            return {"has_gpu": True, "name": name, "vram_mb": vram}
    except Exception:
        pass

    return {"has_gpu": False, "name": None, "vram_mb": 0}
