"""Whisper AI Transcription Manager (faster-whisper large-v3-turbo subprocess -> SRT)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.config import (
    GPU_INFERENCE_LOCK,
    MODELS_DIR,
    PROJECTS_DIR,
    detect_nvidia_gpu,
    get_ai_env_vars,
    get_ai_python_path,
    get_ffmpeg_path,
    get_ffprobe_path,
    get_resource_dir,
    hidden_subprocess_kwargs,
)
from backend.demucs_worker import probe_duration
from backend.ocr_worker import cues_to_srt

WHISPER_MODEL_DIR = MODELS_DIR / "whisper" / "large-v3-turbo"

WHISPER_LANGUAGES = [
    {"id": "auto", "label": "Tự động nhận diện ngôn ngữ"},
    {"id": "zh", "label": "Tiếng Trung (Chinese)"},
    {"id": "en", "label": "Tiếng Anh (English)"},
    {"id": "vi", "label": "Tiếng Việt"},
    {"id": "ja", "label": "Tiếng Nhật (Japanese)"},
    {"id": "ko", "label": "Tiếng Hàn (Korean)"},
    {"id": "th", "label": "Tiếng Thái (Thai)"},
    {"id": "km", "label": "Tiếng Khmer (Cambodia)"},
    {"id": "ru", "label": "Tiếng Nga (Russian)"},
    {"id": "fr", "label": "Tiếng Pháp (French)"},
    {"id": "es", "label": "Tiếng Tây Ban Nha (Spanish)"},
]


@dataclass
class WhisperJob:
    id: str
    input_path: str
    input_name: str
    language: str = "auto"
    task: str = "transcribe"  # "transcribe" | "translate"
    start_sec: float = 0.0
    end_sec: float = 0.0
    timeline_start: float = 0.0
    total_duration: float = 0.0
    status: str = "running"
    progress: float = 0.0
    message: str = "Đang khởi tạo..."
    error: str | None = None
    output_srt: str | None = None
    cue_count: int = 0
    created_at: float = field(default_factory=time.time)

    def job_dir(self) -> Path:
        return PROJECTS_DIR / f"whisper_{self.id}"

    def save(self) -> None:
        d = self.job_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "WhisperJob":
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        job = cls(**valid)
        if job.status in ("running", "queued"):
            job.status = "paused"
            job.message = "Đã tạm dừng khi đóng ứng dụng — bấm Chạy tiếp để nghe tiếp"
        return job


class WhisperManager:
    """Manages faster-whisper large-v3-turbo transcription jobs and SRT exports."""

    def __init__(self) -> None:
        self._jobs: dict[str, WhisperJob] = {}
        self._lock = threading.Lock()
        self._pause_flags: dict[str, threading.Event] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._active_procs: dict[str, subprocess.Popen[str]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not PROJECTS_DIR.exists():
            return
        for d in PROJECTS_DIR.glob("whisper_*"):
            meta = d / "job.json"
            if meta.is_file():
                try:
                    j = WhisperJob.load(meta)
                    self._jobs[j.id] = j
                except Exception:
                    pass

    def terminate_all(self) -> None:
        with self._lock:
            for ev in self._cancel_flags.values():
                ev.set()
            for proc in list(self._active_procs.values()):
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(j) for j in sorted(self._jobs.values(), key=lambda x: x.created_at, reverse=True)]

    def get_cues(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
        if not job:
            raise KeyError("Không tìm thấy tác vụ Whisper.")
        cues_file = job.job_dir() / "cues.json"
        if not cues_file.is_file():
            return []
        return json.loads(cues_file.read_text(encoding="utf-8"))

    def create_job(
        self,
        input_path: str,
        language: str = "auto",
        task: str = "transcribe",
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        timeline_start: float = 0.0,
    ) -> dict[str, Any]:
        src = Path(input_path)
        if not src.is_file():
            raise FileNotFoundError(f"Không tìm thấy file: {input_path}")
        dur = probe_duration(src)
        if dur <= 0:
            raise ValueError("File âm thanh/video không có thời lượng hợp lệ.")

        s_sec = max(0.0, float(start_sec))
        e_sec = float(end_sec) if float(end_sec) > s_sec else round(dur, 3)
        job_id = uuid.uuid4().hex[:10]
        job = WhisperJob(
            id=job_id,
            input_path=str(src.resolve()),
            input_name=src.name,
            language=language or "auto",
            task="translate" if task == "translate" else "transcribe",
            start_sec=round(s_sec, 3),
            end_sec=round(min(dur, e_sec), 3),
            timeline_start=round(max(0.0, float(timeline_start)), 3),
            total_duration=round(dur, 3),
            status="running",
            message="Đang chuẩn bị chép phụ đề Whisper...",
        )
        with self._lock:
            self._jobs[job.id] = job
            self._pause_flags[job.id] = threading.Event()
            self._cancel_flags[job.id] = threading.Event()
            job.save()

        t = threading.Thread(target=self._worker, args=(job.id,), daemon=True)
        t.start()
        return asdict(job)

    def pause_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status not in ("running", "queued"):
                return False
            ev = self._pause_flags.get(job_id)
            if not ev:
                ev = threading.Event()
                self._pause_flags[job_id] = ev
            ev.set()
            proc = self._active_procs.get(job_id)
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            job.status = "paused"
            job.message = f"Đã tạm dừng ({round(job.progress or 0)}%)"
            job.save()
            return True

    def start_or_resume(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status in ("running", "completed"):
                return False
            self._pause_flags[job_id] = threading.Event()
            self._cancel_flags[job_id] = threading.Event()
            job.status = "running"
            job.error = None
            job.message = "Đang tiếp tục chép phụ đề Whisper..."
            job.save()

        t = threading.Thread(target=self._worker, args=(job_id,), daemon=True)
        t.start()
        return True

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            ev = self._cancel_flags.get(job_id)
            if ev:
                ev.set()
            proc = self._active_procs.get(job_id)
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            if job.status in ("running", "queued"):
                job.status = "cancelled"
                job.message = "Đã hủy Whisper"
                job.save()
            return True

    def delete_job(self, job_id: str) -> bool:
        self.cancel_job(job_id)
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if not job:
            return False
        shutil.rmtree(job.job_dir(), ignore_errors=True)
        return True

    def _worker(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            pause_ev = self._pause_flags.setdefault(job_id, threading.Event())
            cancel_ev = self._cancel_flags.setdefault(job_id, threading.Event())

        ffmpeg = get_ffmpeg_path()
        ffprobe = get_ffprobe_path()
        ai_py = get_ai_python_path()
        runner_script = get_resource_dir() / "backend" / "whisper_runner.py"

        if not ffmpeg or not ffprobe or not ai_py or not (WHISPER_MODEL_DIR / "model.bin").is_file():
            with self._lock:
                job.status = "failed"
                job.error = "Chưa tải tài nguyên Whisper Large-v3-Turbo (~1.55 GB). Hãy bấm 'Tải Whisper' trước."
                job.message = job.error
                job.save()
            return

        if not runner_script.is_file():
            with self._lock:
                job.status = "failed"
                job.error = f"Không tìm thấy module Whisper runner tại {runner_script}"
                job.message = job.error
                job.save()
            return

        d = job.job_dir()
        d.mkdir(parents=True, exist_ok=True)
        cues_path = d / "cues.json"
        cfg_path = d / "whisper_config.json"
        out_dir = d / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        gpu_info = detect_nvidia_gpu()
        cfg_data = {
            "input_path": job.input_path,
            "ffmpeg_path": str(ffmpeg),
            "ffprobe_path": str(ffprobe),
            "model_dir": str(WHISPER_MODEL_DIR),
            "cues_path": str(cues_path),
            "checkpoint_path": str(d / "whisper_checkpoint.json"),
            "language": job.language,
            "task": job.task,
            "start_sec": job.start_sec,
            "end_sec": job.end_sec,
            "vram_mb": int(gpu_info.get("vram_mb") or 0),
        }
        cfg_path.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")

        env = get_ai_env_vars()
        cmd = [str(ai_py), str(runner_script), "--config", str(cfg_path)]

        use_gpu_lock = bool(gpu_info.get("has_gpu"))
        gpu_acquired = False
        try:
            if use_gpu_lock:
                if not GPU_INFERENCE_LOCK.acquire(blocking=False):
                    with self._lock:
                        if not cancel_ev.is_set():
                            job.message = "Đang chờ GPU xử lý xong tác vụ AI khác..."
                            job.save()
                    GPU_INFERENCE_LOCK.acquire()
                gpu_acquired = True
            if cancel_ev.is_set():
                return

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                **hidden_subprocess_kwargs(),
            )
            with self._lock:
                self._active_procs[job_id] = proc

            stderr_chunks: list[str] = []

            def _drain_err() -> None:
                if proc.stderr is not None:
                    stderr_chunks.append(proc.stderr.read())

            err_thread = threading.Thread(target=_drain_err, daemon=True)
            err_thread.start()

            last_error_msg = None
            assert proc.stdout is not None
            for line in proc.stdout:
                if cancel_ev.is_set() or pause_ev.is_set():
                    break
                clean = line.strip()
                if not clean:
                    continue
                try:
                    ev = json.loads(clean)
                    ev_type = ev.get("type")
                    if ev_type == "error":
                        last_error_msg = ev.get("message")
                    elif ev_type in ("status", "progress", "done"):
                        with self._lock:
                            job.progress = float(ev.get("progress") or job.progress)
                            job.message = str(ev.get("message") or job.message)
                except json.JSONDecodeError:
                    pass

            code = proc.wait()
            err_thread.join(timeout=2.0)
            with self._lock:
                self._active_procs.pop(job_id, None)

            if cancel_ev.is_set():
                with self._lock:
                    job.status = "cancelled"
                    job.message = "Đã hủy Whisper"
                    job.save()
                return

            if pause_ev.is_set():
                with self._lock:
                    job.status = "paused"
                    job.message = f"Đã tạm dừng ({round(job.progress or 0)}%)"
                    job.save()
                return

            if code != 0:
                stderr_txt = "".join(stderr_chunks).strip()[-400:]
                raise RuntimeError(last_error_msg or stderr_txt or f"Whisper thoát với mã lỗi {code}")

            cues = json.loads(cues_path.read_text(encoding="utf-8")) if cues_path.is_file() else []
            shift = round(job.timeline_start - job.start_sec, 3)
            if abs(shift) > 0.001:
                for cue in cues:
                    cue["start"] = round(max(0.0, float(cue["start"]) + shift), 3)
                    cue["end"] = round(max(cue["start"] + 0.15, float(cue["end"]) + shift), 3)
                cues_path.write_text(json.dumps(cues, ensure_ascii=False), encoding="utf-8")
            safe_stem = Path(job.input_name).stem or "subtitles"
            srt_path = out_dir / f"{safe_stem}_Whisper.srt"
            srt_path.write_text(cues_to_srt(cues), encoding="utf-8")

            with self._lock:
                job.output_srt = str(srt_path.resolve())
                job.cue_count = len(cues)
                job.status = "completed"
                job.progress = 100.0
                job.message = (
                    f"Chép xong {len(cues)} câu phụ đề!"
                    if cues
                    else "Hoàn tất nhưng không phát hiện giọng nói rõ ràng."
                )
                job.save()

        except Exception as exc:
            with self._lock:
                self._active_procs.pop(job_id, None)
                if cancel_ev.is_set():
                    job.status = "cancelled"
                    job.message = "Đã hủy Whisper"
                elif pause_ev.is_set():
                    job.status = "paused"
                    job.message = f"Đã tạm dừng ({round(job.progress or 0)}%)"
                else:
                    job.status = "failed"
                    job.error = str(exc)
                    job.message = f"Lỗi Whisper: {exc}"
                job.save()
        finally:
            if gpu_acquired:
                GPU_INFERENCE_LOCK.release()


whisper_manager = WhisperManager()
