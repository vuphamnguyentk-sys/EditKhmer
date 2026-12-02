"""EditKhmer Desktop Application Entrypoint (PyWebView + Local FastAPI, Zero-CMD)."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn

from backend.audio_engine import export_manager
from backend.config import APP_NAME
from backend.demucs_worker import demucs_manager
from backend.installer import installer
from backend.ocr_worker import ocr_manager
from backend.server import app as fastapi_app
from backend.whisper_worker import whisper_manager

AUDIO_FILE_TYPES = (
    "Audio & Video (*.mp3;*.wav;*.flac;*.m4a;*.ogg;*.aac;*.wma;*.opus;*.mp4;*.mkv;*.mov;*.webm)",
    "All files (*.*)",
)


def _dialog_type(webview_mod: Any, kind: str) -> Any:
    fd = getattr(webview_mod, "FileDialog", None)
    if fd is not None and hasattr(fd, kind):
        return getattr(fd, kind)
    legacy = {"OPEN": "OPEN_DIALOG", "SAVE": "SAVE_DIALOG", "FOLDER": "FOLDER_DIALOG"}[kind]
    return getattr(webview_mod, legacy)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_backend_server(port: int) -> threading.Thread:
    import urllib.request

    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
        log_config=None,
    )
    server = uvicorn.Server(config)
    # Signal handlers can only be registered on the main thread
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for HTTP 200 OK on root "/" (instant, does not block on GPU/runtime probing)
    deadline = time.monotonic() + 20.0
    health_url = f"http://127.0.0.1:{port}/"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=0.5) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.08)
    return thread


class DesktopBridge:
    """JavaScript <-> Python native Windows file dialogs (zero-copy for 9-hour files)."""

    def __init__(self) -> None:
        self._window: Any = None

    def bind_window(self, window: Any) -> None:
        self._window = window

    def pick_audio_files(self, allow_multiple: bool = True) -> list[str]:
        if not self._window:
            return []
        import webview

        result = self._window.create_file_dialog(
            _dialog_type(webview, "OPEN"),
            allow_multiple=allow_multiple,
            file_types=AUDIO_FILE_TYPES,
        )
        if not result:
            return []
        return [str(Path(p)) for p in result]

    def pick_save_file(self, default_name: str = "EditKhmer_Mix.mp3", fmt: str = "mp3") -> str | None:
        if not self._window:
            return None
        import webview

        ft_map = {
            "mp3": ("MP3 Audio (*.mp3)",),
            "wav": ("WAV Audio (*.wav)",),
            "flac": ("FLAC Audio (*.flac)",),
            "mp4": ("MP4 Video (*.mp4)",),
            "srt": ("SubRip Subtitle (*.srt)",),
        }
        result = self._window.create_file_dialog(
            _dialog_type(webview, "SAVE"),
            save_filename=default_name,
            file_types=ft_map.get(fmt.lower(), ("All files (*.*)",)),
        )
        if not result:
            return None
        if isinstance(result, (list, tuple)):
            return str(result[0]) if result else None
        return str(result)

    def pick_folder(self) -> str | None:
        if not self._window:
            return None
        import webview

        result = self._window.create_file_dialog(_dialog_type(webview, "FOLDER"))
        if not result:
            return None
        if isinstance(result, (list, tuple)):
            return str(result[0]) if result else None
        return str(result)

    def pick_text_files(self) -> list[str]:
        if not self._window:
            return []
        import webview

        result = self._window.create_file_dialog(
            _dialog_type(webview, "OPEN"),
            allow_multiple=False,
            file_types=("Phụ đề & Văn bản (*.srt;*.txt)", "All files (*.*)"),
        )
        if not result:
            return []
        return [str(Path(p)) for p in result]

    def pick_image_files(self) -> list[str]:
        if not self._window:
            return []
        import webview

        result = self._window.create_file_dialog(
            _dialog_type(webview, "OPEN"),
            allow_multiple=True,
            file_types=("Hình ảnh & Logo (*.png;*.jpg;*.jpeg;*.webp;*.gif)", "All files (*.*)"),
        )
        if not result:
            return []
        return [str(Path(p)) for p in result]


def _show_error_dialog(title: str, message: str) -> None:
    """Show a native Windows dialog if running without console, or print to stderr."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, str(message), str(title), 0x10)
            return
        except Exception:
            pass
    print(f"[{title}] {message}", file=sys.stderr)


def _run_browser_fallback(url: str, reason: str, data_dir: Path) -> None:
    """Fallback cleanly to the system web browser when Edge WebView2 / pythonnet is unavailable."""
    import webbrowser

    try:
        (data_dir / "startup.log").write_text(
            f"WebView fallback triggered: {reason}\nURL: {url}\n",
            encoding="utf-8",
        )
    except Exception:
        pass
    try:
        webbrowser.open(url)
    except Exception:
        _show_error_dialog(
            APP_NAME,
            f"Không mở được cửa sổ WebView2 ({reason}).\nHãy mở trình duyệt và truy cập: {url}",
        )
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        sys.exit(0)


def main() -> None:
    import tempfile
    import traceback

    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--web", action="store_true", help="Run as local web server without PyWebView window")
    parser.add_argument("--port", type=int, default=0, help="Port to bind (0 = auto)")
    args = parser.parse_args()

    from backend.config import APP_DATA_DIR

    try:
        port = args.port or find_free_port()
        url = f"http://127.0.0.1:{port}"
        start_backend_server(port)
    except Exception as exc:
        tb = traceback.format_exc()
        try:
            (APP_DATA_DIR / "startup_error.log").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        _show_error_dialog(
            f"{APP_NAME} - Lỗi khởi động",
            f"Không khởi động được máy chủ cục bộ:\n{exc}\n\nChi tiết lưu tại: {APP_DATA_DIR / 'startup_error.log'}",
        )
        sys.exit(1)

    if args.web:
        print(f"{APP_NAME} running at {url}")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            sys.exit(0)

    try:
        import webview
    except Exception as exc:
        _run_browser_fallback(url, f"pywebview import failed: {exc}", APP_DATA_DIR)
        return

    bridge = DesktopBridge()
    window = webview.create_window(
        title=f"{APP_NAME} — Demucs 9h+, OCR Sub, Edge-TTS & Studio",
        url=url,
        js_api=bridge,
        width=1320,
        height=850,
        min_size=(960, 640),
        background_color="#0f1117",
    )
    bridge.bind_window(window)

    # Forward full local file paths from PyWebView DOM drop handler directly into JS (zero-copy!)
    def _on_dom_drop(e: dict[str, Any]) -> None:
        try:
            files = (e.get("dataTransfer") or {}).get("files") or []
            paths = [
                str(Path(f["pywebviewFullPath"]))
                for f in files
                if isinstance(f, dict) and f.get("pywebviewFullPath")
            ]
            if not paths:
                return
            cx = float(e.get("clientX") or 0.0)
            cy = float(e.get("clientY") or 0.0)
            payload_js = json.dumps(paths, ensure_ascii=False)
            window.evaluate_js(
                f"window.__onPyWebViewDrop && window.__onPyWebViewDrop({payload_js}, {cx}, {cy})"
            )
        except Exception:
            pass

    def _enable_dom_drop() -> None:
        try:
            from webview.dom import DOMEventHandler

            window.dom.document.events.drop += DOMEventHandler(_on_dom_drop, False, False)
        except Exception:
            pass

    def _on_window_closed() -> None:
        for mgr in (installer, demucs_manager, ocr_manager, whisper_manager, export_manager):
            try:
                mgr.terminate_all()
            except Exception:
                pass

    try:
        window.events.loaded += _enable_dom_drop
        window.events.closed += _on_window_closed
    except Exception:
        pass

    # Watchdog: if WebView2 ever stalls on initial navigation, force reload once
    def _watchdog() -> None:
        time.sleep(2.5)
        try:
            has_app = window.evaluate_js("Boolean(document.getElementById('app'))")
            if not has_app:
                window.load_url(url)
        except Exception:
            pass

    threading.Thread(target=_watchdog, daemon=True).start()

    webview_cache = APP_DATA_DIR / "webview_cache"
    try:
        webview_cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        webview_cache = Path(tempfile.gettempdir()) / "EditKhmer_webview_cache"
        webview_cache.mkdir(parents=True, exist_ok=True)

    # On Windows, prefer Edge WebView2; if missing (older Win10) or cache path fails, fall back cleanly
    try:
        webview.start(
            gui="edgechromium" if sys.platform == "win32" else None,
            storage_path=str(webview_cache),
            private_mode=False,
            debug=False,
        )
    except Exception as first_err:
        try:
            fallback_cache = Path(tempfile.gettempdir()) / "EditKhmer_webview_cache"
            fallback_cache.mkdir(parents=True, exist_ok=True)
            webview.start(
                gui=None,
                storage_path=str(fallback_cache),
                private_mode=False,
                debug=False,
            )
        except Exception as second_err:
            _run_browser_fallback(url, f"{first_err} | fallback: {second_err}", APP_DATA_DIR)


if __name__ == "__main__":
    main()
