"""Automatic zero-CMD environment setup & dependency downloader for VocalForge."""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import tarfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from backend.config import (
    APP_DATA_DIR,
    BIN_DIR,
    IS_WINDOWS,
    MODELS_DIR,
    RUNTIME_DIR,
    VENV_DIR,
    detect_cpu_vendor,
    detect_nvidia_gpu,
    get_ai_env_vars,
    get_ai_python_path,
    get_ffmpeg_path,
    get_ffprobe_path,
    get_uv_path,
    hidden_subprocess_kwargs,
)

# Official download URLs (8.0.1 / 7.1.1 support NVENC on broad NVIDIA driver versions 550–610+)
FFMPEG_WIN_URL = (
    "https://github.com/GyanD/codexffmpeg/releases/download/8.0.1/"
    "ffmpeg-8.0.1-essentials_build.zip"
)
FFMPEG_WIN_FALLBACK_URL = (
    "https://github.com/GyanD/codexffmpeg/releases/download/7.1.1/"
    "ffmpeg-7.1.1-essentials_build.zip"
)
UV_WIN_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
UV_LINUX_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"


@dataclass
class InstallState:
    running: bool = False
    stage: str = "idle"
    message: str = ""
    progress: float = 0.0
    error: str | None = None
    logs: list[str] = field(default_factory=list)

    def log(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.logs.append(text)
        if len(self.logs) > 200:
            self.logs = self.logs[-200:]


class EnvironmentInstaller:
    """Checks and automatically installs FFmpeg, uv, Python 3.11, PyTorch (CUDA/CPU), Demucs, and RapidOCR."""

    def __init__(self) -> None:
        self.state = InstallState()
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._active_proc: subprocess.Popen[str] | None = None
        self._probe_cache: dict[str, Any] | None = None
        self._probe_cache_ts: float = 0.0

    def invalidate_cache(self) -> None:
        with self._lock:
            self._probe_cache = None
            self._probe_cache_ts = 0.0

    def _probe_runtimes(self, ai_py: Path | None) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if self._probe_cache is not None and (self.state.running or (now - self._probe_cache_ts) < 25.0):
                return dict(self._probe_cache)

        gpu = detect_nvidia_gpu()
        demucs_ok = False
        ocr_ok = False
        whisper_pkg_ok = False
        whisper_model_ok = (MODELS_DIR / "whisper" / "large-v3-turbo" / "model.bin").is_file()
        torch_cuda = False
        torch_version = None

        if ai_py and not self.state.running:
            try:
                proc = subprocess.run(
                    [
                        str(ai_py),
                        "-c",
                        (
                            "import importlib.util as u; "
                            "has_demucs = bool(u.find_spec('torch') and u.find_spec('demucs')); "
                            "has_ocr = bool(u.find_spec('rapidocr') and u.find_spec('onnxruntime') and u.find_spec('cv2')); "
                            "has_wh = bool(u.find_spec('faster_whisper') and u.find_spec('ctranslate2')); "
                            "ver = 'none'; cuda = False; "
                            "\nif has_demucs:\n"
                            " import torch; ver = torch.__version__; cuda = bool(torch.cuda.is_available())\n"
                            "print(f'{has_demucs}|{has_ocr}|{has_wh}|{ver}|{cuda}')"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=45,
                    env=get_ai_env_vars(),
                    **hidden_subprocess_kwargs(),
                )
                if proc.returncode == 0 and "|" in proc.stdout:
                    d_flag, o_flag, w_flag, ver, cuda_flag = [
                        x.strip() for x in proc.stdout.strip().splitlines()[-1].split("|")
                    ]
                    demucs_ok = d_flag.lower() == "true"
                    ocr_ok = o_flag.lower() == "true"
                    whisper_pkg_ok = w_flag.lower() == "true"
                    torch_version = None if ver == "none" else ver
                    torch_cuda = cuda_flag.lower() == "true"
            except Exception:
                pass

        result = {
            "gpu": gpu,
            "demucs_ok": demucs_ok,
            "ocr_ok": ocr_ok,
            "whisper_ok": bool(whisper_pkg_ok and whisper_model_ok),
            "whisper_pkg_ok": whisper_pkg_ok,
            "whisper_model_ok": whisper_model_ok,
            "torch_version": torch_version,
            "torch_cuda": torch_cuda,
        }
        with self._lock:
            self._probe_cache = result
            self._probe_cache_ts = time.monotonic()
        return dict(result)

    def check_environment(self) -> dict[str, Any]:
        """Return detailed readiness status of all components (cached during polling)."""
        ffmpeg = get_ffmpeg_path()
        ffprobe = get_ffprobe_path()
        uv = get_uv_path()
        ai_py = get_ai_python_path()

        probed = self._probe_runtimes(ai_py)
        demucs_ok = probed["demucs_ok"]
        ocr_ok = probed["ocr_ok"]
        ff_ok = bool(ffmpeg and ffprobe)

        ready = bool(ff_ok and ai_py and demucs_ok)
        ocr_ready = bool(ff_ok and ai_py and ocr_ok)
        whisper_ready = bool(ff_ok and ai_py and probed["whisper_ok"])

        with self._lock:
            inst_snapshot = {
                "running": self.state.running,
                "stage": self.state.stage,
                "message": self.state.message,
                "progress": round(self.state.progress, 1),
                "error": self.state.error,
                "logs": list(self.state.logs[-30:]),
            }

        return {
            "ready": ready,
            "ocr_ready": ocr_ready,
            "mdx_ready": ocr_ready,
            "whisper_ready": whisper_ready,
            "cpu_vendor": detect_cpu_vendor(),
            "data_dir": str(APP_DATA_DIR),
            "gpu": probed["gpu"],
            "components": {
                "ffmpeg": {"installed": ff_ok, "path": str(ffmpeg) if ffmpeg else None},
                "uv": {"installed": bool(uv), "path": str(uv) if uv else None},
                "ai_runtime": {
                    "installed": bool(ai_py and demucs_ok),
                    "python": str(ai_py) if ai_py else None,
                    "torch_version": probed["torch_version"],
                    "cuda_enabled": probed["torch_cuda"],
                },
                "ocr_runtime": {
                    "installed": bool(ai_py and ocr_ok),
                    "python": str(ai_py) if ai_py else None,
                },
                "whisper_runtime": {
                    "installed": whisper_ready,
                    "pkg_installed": probed["whisper_pkg_ok"],
                    "model_installed": probed["whisper_model_ok"],
                },
            },
            "installer": inst_snapshot,
        }

    def start_install(self, force_cpu: bool = False, mode: str = "all") -> bool:
        """Start background installation if not already running.

        mode: "all" (FFmpeg + Demucs + OCR, excludes optional 1.55GB Whisper),
              "ocr_only", "demucs_only", or "whisper_only" (faster-whisper + large-v3-turbo).
        """
        with self._lock:
            if self.state.running:
                return False
            self._cancel_event.clear()
            self._probe_cache = None
            self.state = InstallState(
                running=True,
                stage="starting",
                message="Đang kiểm tra môi trường...",
                progress=1.0,
            )

        thread = threading.Thread(
            target=self._run_install,
            args=(force_cpu, mode),
            daemon=True,
        )
        thread.start()
        return True

    def cancel_install(self) -> None:
        self._cancel_event.set()
        proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def terminate_all(self) -> None:
        """Stop active installation and kill child installer processes cleanly on app exit."""
        self.cancel_install()
        proc = self._active_proc
        if proc is not None and proc.poll() is None:
            if IS_WINDOWS:
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=5,
                        **hidden_subprocess_kwargs(),
                    )
                except Exception:
                    pass
            try:
                proc.kill()
            except Exception:
                pass

    def _download_file(self, url: str, dest: Path, start_pct: float, end_pct: float, label: str) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        self.state.log(f"Tải {label}: {url}")

        timeout = httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=15.0)
        last_exc: Exception | None = None
        for attempt in range(1, 6):
            if self._cancel_event.is_set():
                raise RuntimeError("Người dùng đã hủy cài đặt.")
            try:
                existing_bytes = tmp_path.stat().st_size if tmp_path.is_file() else 0
                headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}
                with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                    with client.stream("GET", url, headers=headers) as resp:
                        if existing_bytes > 0 and resp.status_code == 416:
                            self.state.log(f"{label} đã tải đủ ({existing_bytes} bytes), đang kiểm tra file...")
                        else:
                            resp.raise_for_status()
                            resumed = existing_bytes > 0 and resp.status_code == 206
                            mode = "ab" if resumed else "wb"
                            downloaded = existing_bytes if resumed else 0

                            total = 0
                            if resumed:
                                cr = resp.headers.get("content-range", "")
                                if "/" in cr:
                                    tail = cr.rsplit("/", 1)[-1].strip()
                                    if tail.isdigit():
                                        total = int(tail)
                            if total == 0:
                                cl = int(resp.headers.get("content-length") or 0)
                                total = (existing_bytes + cl) if (resumed and cl > 0) else cl

                            with open(tmp_path, mode) as f:
                                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                    if self._cancel_event.is_set():
                                        raise RuntimeError("Người dùng đã hủy cài đặt.")
                                    f.write(chunk)
                                    downloaded += len(chunk)
                                    if total > 0:
                                        ratio = min(1.0, downloaded / total)
                                        self.state.progress = start_pct + ratio * (end_pct - start_pct)
                                        mb_done = downloaded / (1024 * 1024)
                                        mb_tot = total / (1024 * 1024)
                                        self.state.message = f"Đang tải {label}: {mb_done:.1f} / {mb_tot:.1f} MB"
                                    else:
                                        mb_done = downloaded / (1024 * 1024)
                                        self.state.message = f"Đang tải {label}: {mb_done:.1f} MB"

                if dest.suffix.lower() == ".zip":
                    try:
                        with zipfile.ZipFile(tmp_path, "r") as zf:
                            zf.namelist()
                    except zipfile.BadZipFile as zerr:
                        tmp_path.unlink(missing_ok=True)
                        raise RuntimeError(f"Gói {label} tải về bị hỏng (BadZipFile): {zerr}") from zerr

                shutil.move(str(tmp_path), str(dest))
                return
            except Exception as exc:
                last_exc = exc
                if self._cancel_event.is_set():
                    raise
                if attempt < 5:
                    self.state.log(f"Thử lại tải {label} (lần {attempt + 1}/5): {exc}")
                    time.sleep(min(6.0, 1.5 * attempt))

        assert last_exc is not None
        raise last_exc

    def _system_ffmpeg_supports_nvenc(self, ffmpeg: Path) -> bool:
        try:
            proc = subprocess.run(
                [
                    str(ffmpeg),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=256x256:d=0.1",
                    "-vframes",
                    "1",
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p2",
                    "-cq",
                    "22",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=6,
                **hidden_subprocess_kwargs(),
            )
            return proc.returncode == 0
        except Exception:
            return False

    def _install_ffmpeg(self) -> None:
        existing_ff = get_ffmpeg_path()
        existing_fp = get_ffprobe_path()
        if existing_ff and existing_fp:
            local_ready = (BIN_DIR / ("ffmpeg.exe" if IS_WINDOWS else "ffmpeg")).is_file()
            needs_nvenc_fix = (
                IS_WINDOWS
                and not local_ready
                and bool(detect_nvidia_gpu().get("has_gpu"))
                and not self._system_ffmpeg_supports_nvenc(existing_ff)
            )
            if not needs_nvenc_fix:
                self.state.log("FFmpeg đã có sẵn, bỏ qua bước tải.")
                self.state.progress = 20.0
                return
            self.state.log("FFmpeg hệ thống không tương thích NVENC GPU hiện tại — tải bản tương thích vào bin...")

        self.state.stage = "ffmpeg"
        if not IS_WINDOWS:
            raise RuntimeError(
                "Trên Linux/macOS vui lòng cài ffmpeg qua package manager (vd: sudo apt install ffmpeg)."
            )

        zip_path = RUNTIME_DIR / "ffmpeg.zip"
        part_path = zip_path.with_suffix(".zip.part")
        urls = [
            (FFMPEG_WIN_URL, "FFmpeg"),
            (FFMPEG_WIN_FALLBACK_URL, "FFmpeg (dự phòng)"),
        ]
        last_err: Exception | None = None
        for idx, (url, label) in enumerate(urls):
            try:
                if idx > 0:
                    part_path.unlink(missing_ok=True)
                    zip_path.unlink(missing_ok=True)
                self._download_file(url, zip_path, 2.0, 16.0, label)
                self.state.message = "Đang giải nén FFmpeg & FFprobe..."
                self.state.progress = 17.0
                extracted = 0
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in zf.infolist():
                        base = Path(member.filename).name.lower()
                        if base in ("ffmpeg.exe", "ffprobe.exe"):
                            target = BIN_DIR / base
                            with zf.open(member) as src, open(target, "wb") as dst:
                                shutil.copyfileobj(src, dst)
                            extracted += 1
                            self.state.log(f"Đã giải nén {base}")
                zip_path.unlink(missing_ok=True)
                if extracted < 2:
                    raise RuntimeError("Không tìm thấy ffmpeg.exe và ffprobe.exe trong gói tải về.")
                self.state.progress = 20.0
                return
            except Exception as exc:
                last_err = exc
                zip_path.unlink(missing_ok=True)
                if self._cancel_event.is_set():
                    raise
                if idx + 1 < len(urls):
                    self.state.log(f"Mirror chính lỗi ({exc}), thử mirror dự phòng...")

        assert last_err is not None
        raise last_err

    def _install_uv(self) -> Path:
        existing = get_uv_path()
        if existing:
            self.state.log(f"Đã có uv tại {existing}")
            self.state.progress = 28.0
            return existing

        self.state.stage = "uv"
        if IS_WINDOWS:
            archive = RUNTIME_DIR / "uv.zip"
            self._download_file(UV_WIN_URL, archive, 20.0, 26.0, "Bộ cài nhanh uv")
            self.state.message = "Đang giải nén uv..."
            with zipfile.ZipFile(archive, "r") as zf:
                for member in zf.infolist():
                    if Path(member.filename).name.lower() == "uv.exe":
                        target = BIN_DIR / "uv.exe"
                        with zf.open(member) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        break
            archive.unlink(missing_ok=True)
            uv_path = BIN_DIR / "uv.exe"
        else:
            archive = RUNTIME_DIR / "uv.tar.gz"
            self._download_file(UV_LINUX_URL, archive, 20.0, 26.0, "uv")
            with tarfile.open(archive, "r:gz") as tf:
                for member in tf.getmembers():
                    if Path(member.name).name == "uv":
                        target = BIN_DIR / "uv"
                        f_obj = tf.extractfile(member)
                        if f_obj:
                            with open(target, "wb") as dst:
                                shutil.copyfileobj(f_obj, dst)
                            target.chmod(target.stat().st_mode | stat.S_IEXEC)
                        break
            archive.unlink(missing_ok=True)
            uv_path = BIN_DIR / "uv"

        if not uv_path.is_file():
            raise RuntimeError("Giải nén uv thất bại.")
        self.state.progress = 28.0
        return uv_path

    def _dir_size_mb(self, path: Path) -> float:
        total = 0
        try:
            stack = [path]
            while stack:
                cur = stack.pop()
                if not cur.exists():
                    continue
                with os.scandir(cur) as it:
                    for entry in it:
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(Path(entry.path))
                            elif entry.is_file(follow_symlinks=False):
                                total += entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            pass
        except OSError:
            pass
        return total / (1024.0 * 1024.0)

    def _run_hidden_streamed(
        self,
        cmd: list[str],
        env: dict[str, str],
        step_label: str,
        start_pct: float | None = None,
        end_pct: float | None = None,
        expected_mb: float = 0.0,
        monitor_dir: Path | None = None,
        retries: int = 2,
    ) -> None:
        last_err: Exception | None = None
        for attempt in range(1, max(1, retries) + 1):
            if self._cancel_event.is_set():
                raise RuntimeError("Người dùng đã hủy cài đặt.")
            self.state.log(f"$ {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                **hidden_subprocess_kwargs(),
            )
            self._active_proc = proc

            def _measure_mb() -> float:
                if monitor_dir is not None:
                    return self._dir_size_mb(monitor_dir)
                return self._dir_size_mb(RUNTIME_DIR / "uv_cache") + self._dir_size_mb(VENV_DIR)

            stop_mon = threading.Event()
            base_mb = _measure_mb()
            t0 = time.time()

            def _monitor_progress() -> None:
                while not stop_mon.wait(2.5):
                    if self._cancel_event.is_set():
                        proc.terminate()
                        return
                    if proc.poll() is not None:
                        return
                    cur_mb = _measure_mb()
                    delta_mb = max(0.0, cur_mb - base_mb)
                    elapsed = int(time.time() - t0)
                    if start_pct is not None and end_pct is not None and expected_mb > 0:
                        ratio = min(0.96, delta_mb / expected_mb)
                        self.state.progress = max(self.state.progress, start_pct + ratio * (end_pct - start_pct))
                    self.state.message = f"{step_label} (~{delta_mb:.0f} MB, {elapsed}s)..."

            mon_thread = threading.Thread(target=_monitor_progress, daemon=True)
            mon_thread.start()
            tail_lines: list[str] = []
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    if self._cancel_event.is_set():
                        proc.terminate()
                        raise RuntimeError("Người dùng đã hủy cài đặt.")
                    clean = line.strip()
                    if clean:
                        self.state.log(clean)
                        self.state.message = f"{step_label}: {clean[:90]}"
                        tail_lines.append(clean)
                        if len(tail_lines) > 8:
                            tail_lines.pop(0)

                code = proc.wait()
                if code == 0:
                    return
                detail = tail_lines[-1] if tail_lines else ""
                suffix = f" ({detail[:140]})" if detail else ""
                last_err = RuntimeError(f"Bước '{step_label}' kết thúc với mã lỗi {code}{suffix}.")
            except Exception as exc:
                last_err = exc
                if self._cancel_event.is_set():
                    raise
            finally:
                stop_mon.set()
                mon_thread.join(timeout=1.5)
                if self._active_proc is proc:
                    self._active_proc = None

            if attempt < retries and not self._cancel_event.is_set():
                self.state.log(f"Thử lại '{step_label}' (lần {attempt + 1}/{retries})...")
                time.sleep(2.0)

        assert last_err is not None
        raise last_err

    def _is_ai_python_working(self, ai_py: Path | None, env: dict[str, str]) -> bool:
        if not ai_py or not ai_py.is_file():
            return False
        try:
            proc = subprocess.run(
                [str(ai_py), "-c", "import sys; print(sys.version_info[:2])"],
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
                **hidden_subprocess_kwargs(),
            )
            return proc.returncode == 0
        except Exception:
            return False

    def _sanitize_managed_python_dir(self) -> None:
        """Remove broken NTFS junctions/symlinks and stale .temp dirs in runtime/python."""
        py_root = RUNTIME_DIR / "python"
        if not py_root.is_dir():
            return
        py_rel = "python.exe" if IS_WINDOWS else "bin/python3"
        try:
            with os.scandir(py_root) as it:
                for entry in it:
                    p = Path(entry.path)
                    if entry.name == ".temp":
                        shutil.rmtree(p, ignore_errors=True)
                        continue
                    try:
                        os.stat(p)
                        lstat_res = os.lstat(p)
                        is_reparse = (
                            bool(getattr(lstat_res, "st_file_attributes", 0) & 0x0400)
                            if IS_WINDOWS
                            else p.is_symlink()
                        )
                        if is_reparse and entry.name.startswith("cpython-") and not (p / py_rel).is_file():
                            raise OSError("Broken python link")
                    except OSError:
                        self.state.log(f"Dọn liên kết Python hỏng: {p.name}")
                        for remover in (os.rmdir, os.unlink, lambda x: shutil.rmtree(x, ignore_errors=True)):
                            try:
                                remover(p)
                                break
                            except OSError:
                                pass
        except OSError:
            pass

    def _run_install(self, force_cpu: bool, mode: str = "all") -> None:
        try:
            self._install_ffmpeg()
            uv_path = self._install_uv()

            env = get_ai_env_vars()
            env["UV_PYTHON_INSTALL_DIR"] = str(RUNTIME_DIR / "python")
            env["UV_CACHE_DIR"] = str(RUNTIME_DIR / "uv_cache")
            env["UV_HTTP_TIMEOUT"] = "300"
            env["UV_HTTP_RETRIES"] = "5"
            env["UV_CONCURRENT_DOWNLOADS"] = "4"
            env["UV_LINK_MODE"] = "copy"
            env["UV_SYSTEM_CERTS"] = "true"
            env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

            # Step 3: Ensure a working isolated Python 3.11 venv via uv (auto-recreates if moved/corrupted)
            self.state.stage = "python"
            self.state.progress = 32.0
            self.state.message = "Đang khởi tạo Python 3.11 độc lập..."
            ai_py = get_ai_python_path()
            if not self._is_ai_python_working(ai_py, env):
                if VENV_DIR.exists():
                    self.state.log("Phát hiện venv cũ bị hỏng hoặc sai đường dẫn — đang tạo lại...")
                    shutil.rmtree(VENV_DIR, ignore_errors=True)
                self._sanitize_managed_python_dir()
                venv_cmd = [
                    str(uv_path),
                    "venv",
                    "--managed-python",
                    "--python",
                    "3.11",
                    "--clear",
                    "--relocatable",
                    str(VENV_DIR),
                ]
                try:
                    self._run_hidden_streamed(venv_cmd, env, "Tạo môi trường Python 3.11", retries=1)
                except Exception as first_exc:
                    if self._cancel_event.is_set():
                        raise
                    self.state.log(f"Đang dọn thư mục Python quản lý và thử lại: {first_exc}")
                    shutil.rmtree(RUNTIME_DIR / "python", ignore_errors=True)
                    shutil.rmtree(VENV_DIR, ignore_errors=True)
                    self._run_hidden_streamed(venv_cmd, env, "Tạo môi trường Python 3.11", retries=2)
                ai_py = get_ai_python_path()

            if not ai_py:
                raise RuntimeError("Không tìm thấy Python sau khi tạo môi trường AI.")

            if mode in ("all", "demucs_only"):
                # Step 4: Install PyTorch (CUDA 12.1 if NVIDIA GPU detected, else CPU)
                gpu = detect_nvidia_gpu()
                use_cuda = gpu["has_gpu"] and not force_cpu
                self.state.stage = "torch"
                self.state.progress = 42.0

                if use_cuda:
                    self.state.message = f"Phát hiện {gpu['name']} — Đang tải PyTorch CUDA (~2.5 GB)..."
                    torch_index = "https://download.pytorch.org/whl/cu121"
                    torch_specs = ["torch==2.4.1+cu121", "torchaudio==2.4.1+cu121"]
                else:
                    self.state.message = "Đang tải PyTorch (chế độ CPU ~350 MB)..."
                    torch_index = "https://download.pytorch.org/whl/cpu"
                    torch_specs = ["torch==2.4.1+cpu", "torchaudio==2.4.1+cpu"]

                self._run_hidden_streamed(
                    [
                        str(uv_path),
                        "pip",
                        "install",
                        "--python",
                        str(ai_py),
                        *torch_specs,
                        "--index-url",
                        torch_index,
                    ],
                    env,
                    "Cài đặt PyTorch",
                    start_pct=42.0,
                    end_pct=72.0,
                    expected_mb=2550.0 if use_cuda else 360.0,
                )

                # Step 5: Install Demucs + soundfile
                self.state.stage = "demucs"
                self.state.progress = 73.0
                self.state.message = "Đang cài đặt Demucs AI & thư viện audio..."
                self._run_hidden_streamed(
                    [
                        str(uv_path),
                        "pip",
                        "install",
                        "--python",
                        str(ai_py),
                        "demucs",
                        "soundfile",
                    ],
                    env,
                    "Cài đặt Demucs",
                    start_pct=73.0,
                    end_pct=86.0 if mode == "all" else 98.0,
                    expected_mb=120.0,
                )

            if mode in ("all", "ocr_only"):
                # Step 6: Smart multi-machine ONNX install:
                #   NVIDIA GPU -> onnxruntime-gpu (CUDA 12, matching PyTorch/Whisper)
                #   Windows non-NVIDIA (Intel Iris Xe / UHD, AMD Radeon, CPU) -> onnxruntime-directml (DML + CPU)
                #   Other OS -> standard onnxruntime (CPU)
                gpu = detect_nvidia_gpu()
                use_cuda = gpu["has_gpu"] and not force_cpu
                self.state.stage = "ocr"
                start_p = 86.0 if mode == "all" else 42.0
                self.state.progress = start_p

                # Remove conflicting onnxruntime packages so switching CPU/DML/CUDA stays clean
                conflict_pkgs = (
                    ["onnxruntime", "onnxruntime-directml", "onnxruntime-openvino"]
                    if use_cuda
                    else (
                        ["onnxruntime-gpu", "onnxruntime", "onnxruntime-openvino"]
                        if (IS_WINDOWS and not force_cpu)
                        else ["onnxruntime-gpu", "onnxruntime-directml", "onnxruntime-openvino"]
                    )
                )
                for conflict_pkg in conflict_pkgs:
                    try:
                        subprocess.run(
                            [str(uv_path), "pip", "uninstall", "--python", str(ai_py), conflict_pkg],
                            capture_output=True,
                            text=True,
                            timeout=30,
                            env=env,
                            **hidden_subprocess_kwargs(),
                        )
                    except Exception:
                        pass

                ocr_pkgs = ["rapidocr", "opencv-python-headless"]
                if use_cuda:
                    # Pin <1.27 so onnxruntime-gpu stays on CUDA 12 (1.27+ requires CUDA 13)
                    # Include [cuda,cudnn] + cublas so OCR/MDX works even in ocr_only mode without PyTorch
                    ocr_pkgs.extend(["onnxruntime-gpu[cuda,cudnn]>=1.20.0,<1.27", "nvidia-cublas-cu12"])
                    self.state.message = f"Phát hiện {gpu['name']} — Đang cài OCR & MDX-Net hỗ trợ GPU CUDA..."
                    expected_ocr_mb = 480.0
                elif IS_WINDOWS and not force_cpu:
                    ocr_pkgs.append("onnxruntime-directml")
                    self.state.message = "Đang cài OCR & MDX-Net hỗ trợ card tích hợp DirectML / CPU..."
                    expected_ocr_mb = 110.0
                else:
                    ocr_pkgs.append("onnxruntime")
                    self.state.message = "Đang cài đặt OCR & MDX-Net ONNX (~95 MB)..."
                    expected_ocr_mb = 95.0

                self._run_hidden_streamed(
                    [
                        str(uv_path),
                        "pip",
                        "install",
                        "--python",
                        str(ai_py),
                        *ocr_pkgs,
                    ],
                    env,
                    "Cài đặt RapidOCR & ONNX",
                    start_pct=start_p,
                    end_pct=98.0,
                    expected_mb=expected_ocr_mb,
                )

            if mode == "whisper_only":
                # Separate optional download (~1.55 GB): faster-whisper + large-v3-turbo (excluded from "all")
                gpu = detect_nvidia_gpu()
                use_cuda = gpu["has_gpu"] and not force_cpu
                self.state.stage = "whisper_pkg"
                self.state.progress = 20.0
                wh_pkgs = ["faster-whisper"]
                if use_cuda:
                    wh_pkgs.extend(["nvidia-cublas-cu12", "nvidia-cudnn-cu12"])
                    self.state.message = f"Đang cài faster-whisper hỗ trợ GPU {gpu['name']}..."
                else:
                    self.state.message = "Đang cài thư viện faster-whisper (CPU int8)..."

                self._run_hidden_streamed(
                    [str(uv_path), "pip", "install", "--python", str(ai_py), *wh_pkgs],
                    env,
                    "Cài thư viện Whisper",
                    start_pct=20.0,
                    end_pct=38.0,
                    expected_mb=320.0 if use_cuda else 70.0,
                )

                self.state.stage = "whisper_model"
                self.state.progress = 39.0
                whisper_dir = MODELS_DIR / "whisper" / "large-v3-turbo"
                whisper_dir.mkdir(parents=True, exist_ok=True)
                self.state.message = "Đang tải mô hình Whisper Large-v3-Turbo (~1.55 GB, chỉ tải 1 lần đầu)..."
                dl_code = (
                    "from faster_whisper import download_model; "
                    f"download_model('large-v3-turbo', output_dir={str(whisper_dir)!r}); "
                    "print('WHISPER_MODEL_READY', flush=True)"
                )
                self._run_hidden_streamed(
                    [str(ai_py), "-c", dl_code],
                    env,
                    "Tải Whisper Large-v3-Turbo",
                    start_pct=39.0,
                    end_pct=98.0,
                    expected_mb=1550.0,
                    monitor_dir=whisper_dir,
                )

            shutil.rmtree(RUNTIME_DIR / "uv_cache", ignore_errors=True)
            self.state.stage = "done"
            self.state.progress = 100.0
            self.state.message = "Cài đặt hoàn tất! Ứng dụng đã sẵn sàng sử dụng."
            self.state.log("Hoàn tất thiết lập môi trường EditKhmer.")
        except Exception as exc:
            self.state.stage = "error"
            self.state.error = str(exc)
            self.state.message = f"Lỗi cài đặt: {exc}"
            self.state.log(f"ERROR: {exc}")
        finally:
            self.state.running = False
            self.invalidate_cache()


installer = EnvironmentInstaller()
