"""FastAPI local backend for EditKhmer."""

from __future__ import annotations

import json
import mimetypes
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.audio_engine import export_manager, generate_waveform_peaks, probe_media_info
from backend.config import (
    APP_NAME,
    APP_VERSION,
    IS_WINDOWS,
    PROJECTS_DIR,
    UPLOADS_DIR,
    get_resource_dir,
    hidden_subprocess_kwargs,
)
from backend.demucs_worker import demucs_manager
from backend.installer import installer
from backend.ocr_worker import OCR_LANGUAGES, cues_to_ass, cues_to_srt, ocr_manager
from backend.tts_worker import TTS_VOICES, parse_srt, tts_manager
from backend.updater import updater
from backend.whisper_worker import WHISPER_LANGUAGES, whisper_manager

app = FastAPI(title=APP_NAME, version=APP_VERSION)

FRONTEND_DIR = get_resource_dir() / "frontend"


class InstallRequest(BaseModel):
    force_cpu: bool = False
    mode: str = "all"  # "all" | "ocr_only" | "demucs_only" | "whisper_only"


class CreateJobRequest(BaseModel):
    input_path: str
    model: str = "htdemucs"
    stems: str = "2stems"
    output_format: str = "mp3"
    device: str = "auto"
    chunk_duration: float = Field(default=300.0, ge=30.0, le=1200.0)
    output_dir: str | None = None
    start_sec: float = 0.0
    end_sec: float = 0.0
    timeline_start: float = 0.0


class ExportRequest(BaseModel):
    clips: list[dict[str, Any]] = Field(default_factory=list)
    video_clips: list[dict[str, Any]] | None = None
    output_path: str | None = None
    output_dir: str | None = None
    output_format: str = "mp3"
    file_name: str = "EditKhmer_Mix"
    export_mode: str = "mix"  # "mix" | "selected_track" | "separate_tracks" | "video_mp4"
    tracks: list[dict[str, Any]] | None = None
    video_source_path: str | None = None
    video_resolution: str = "original"  # "original" | "720" | "1080" | "1440" | "2160"
    video_fps: str = "original"  # "original" | "24" | "30" | "60"
    video_aspect: str = "original"  # "original" | "16:9" | "9:16" | "1:1" | "4:3" | "3:4" | "21:9"
    crop_x: float = 0.5
    crop_y: float = 0.5
    overlays: list[dict[str, Any]] | None = None
    burn_subtitles: bool = False
    subtitles: list[dict[str, Any]] | None = None
    subtitle_style: dict[str, Any] | None = None


class CreateOCRJobRequest(BaseModel):
    video_path: str
    lang: str = "ch"
    sample_fps: float = Field(default=2.0, ge=0.5, le=10.0)
    roi: dict[str, float] | None = None
    start_sec: float = 0.0
    end_sec: float = 0.0
    timeline_start: float = 0.0


class CreateWhisperJobRequest(BaseModel):
    input_path: str
    language: str = "auto"
    task: str = "transcribe"
    start_sec: float = 0.0
    end_sec: float = 0.0
    timeline_start: float = 0.0


class ParseSubtitlesRequest(BaseModel):
    file_path: str | None = None
    content: str | None = None


class SaveSubtitlesRequest(BaseModel):
    cues: list[dict[str, Any]]
    output_path: str | None = None
    file_name: str = "EditKhmer_Subtitles.srt"


class WorkspaceStateRequest(BaseModel):
    state: dict[str, Any]


class OpenFolderRequest(BaseModel):
    path: str


# ---------------- Environment / Auto-Setup API ----------------


@app.get("/api/env")
def api_get_env() -> dict[str, Any]:
    return installer.check_environment()


@app.post("/api/env/install")
def api_start_install(req: InstallRequest) -> dict[str, Any]:
    started = installer.start_install(force_cpu=req.force_cpu, mode=req.mode)
    return {"started": started, "state": installer.check_environment()["installer"]}


@app.post("/api/env/cancel")
def api_cancel_install() -> dict[str, Any]:
    installer.cancel_install()
    return {"cancelled": True}


# ---------------- Demucs Separation Jobs API ----------------


@app.get("/api/jobs")
def api_list_jobs() -> dict[str, Any]:
    return {"jobs": demucs_manager.list_jobs()}


@app.post("/api/jobs")
def api_create_job(req: CreateJobRequest) -> dict[str, Any]:
    try:
        job = demucs_manager.create_job(
            input_path=req.input_path,
            model=req.model,
            stems=req.stems,
            output_format=req.output_format,
            device=req.device,
            chunk_duration=req.chunk_duration,
            output_dir=req.output_dir,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            timeline_start=req.timeline_start,
        )
        return {"job": job}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/pause")
def api_pause_job(job_id: str) -> dict[str, Any]:
    return {"ok": demucs_manager.pause_job(job_id)}


@app.post("/api/jobs/{job_id}/resume")
def api_resume_job(job_id: str) -> dict[str, Any]:
    return {"ok": demucs_manager.start_or_resume(job_id)}


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict[str, Any]:
    return {"ok": demucs_manager.cancel_job(job_id)}


@app.delete("/api/jobs/{job_id}")
def api_delete_job(job_id: str) -> dict[str, Any]:
    return {"ok": demucs_manager.delete_job(job_id)}


# ---------------- Audio Peaks, Streaming & Upload API ----------------


@app.post("/api/audio/upload")
async def api_upload_audio(file: UploadFile = File(...)) -> dict[str, Any]:
    """Fallback upload endpoint for browser drag-and-drop (desktop mode uses direct file paths)."""
    safe_name = Path(file.filename or "audio.mp3").name
    target = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    with open(target, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return {"path": str(target.resolve()), "name": safe_name}


@app.get("/api/audio/probe")
def api_audio_probe(
    path: str = Query(..., description="Absolute path to local audio/video file"),
    points: int = Query(default=2400, ge=200, le=8000),
) -> dict[str, Any]:
    try:
        return probe_media_info(path, target_points=points)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/audio/peaks")
def api_audio_peaks(
    path: str = Query(..., description="Absolute path to local audio file"),
    points: int = Query(default=2400, ge=200, le=8000),
) -> dict[str, Any]:
    try:
        return generate_waveform_peaks(path, target_points=points)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/audio/stream")
def api_stream_audio(request: Request, path: str = Query(...)):
    """Stream local audio with HTTP 206 Partial Content so seeking a 9-hour file is instant."""
    file_path = Path(path)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file audio.")

    file_size = file_path.stat().st_size
    ext_mime = {
        ".mp4": "video/mp4",
        ".mkv": "video/x-matroska",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".avi": "video/x-msvideo",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".ogg": "audio/ogg",
    }.get(file_path.suffix.lower())
    mime_type, _ = mimetypes.guess_type(str(file_path))
    mime_type = ext_mime or mime_type or "application/octet-stream"

    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path=file_path, media_type=mime_type, headers={"Accept-Ranges": "bytes"})

    # Parse "bytes=start-end"
    try:
        unit, range_spec = range_header.strip().split("=", 1)
        if unit.lower() != "bytes":
            raise ValueError("Unsupported range unit")
        start_str, end_str = range_spec.split("-", 1)
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else min(start + 2 * 1024 * 1024 - 1, file_size - 1)
        start = max(0, min(start, file_size - 1))
        end = max(start, min(end, file_size - 1))
    except Exception:
        return FileResponse(path=file_path, media_type=mime_type, headers={"Accept-Ranges": "bytes"})

    chunk_len = end - start + 1

    def iter_range():
        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = chunk_len
            while remaining > 0:
                data = f.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(iter_range(), status_code=206, media_type=mime_type, headers=headers)


# ---------------- Multitrack Export API ----------------


@app.post("/api/export")
def api_start_export(req: ExportRequest) -> dict[str, Any]:
    try:
        ext = req.output_format.lower().strip(".")
        safe_stem = "".join(c for c in req.file_name if c.isalnum() or c in ("-", "_", " ")).strip() or "EditKhmer"
        base_dir = Path(req.output_dir) if req.output_dir else (PROJECTS_DIR / "exports")
        base_dir.mkdir(parents=True, exist_ok=True)

        if req.export_mode == "video_mp4":
            if not req.video_source_path:
                raise ValueError("Vui lòng chọn file Video gốc để ghép tiếng.")
            out_path = req.output_path or str(base_dir / f"{safe_stem}.mp4")
            srt_file: str | None = None
            if req.burn_subtitles and req.subtitles:
                # Compute PlayResX / PlayResY matching output aspect so ASS font size & drag pos stay proportional
                play_y = 720
                aspect_map = {
                    "16:9": 16 / 9,
                    "9:16": 9 / 16,
                    "1:1": 1.0,
                    "4:3": 4 / 3,
                    "3:4": 3 / 4,
                    "21:9": 21 / 9,
                }
                if req.video_aspect in aspect_map:
                    play_x = max(320, int(round(play_y * aspect_map[req.video_aspect])))
                else:
                    from backend.audio_engine import probe_video_info

                    vi = probe_video_info(Path(req.video_source_path))
                    if vi and vi.get("width") and vi.get("height"):
                        play_x = max(320, int(round(play_y * (vi["width"] / vi["height"]))))
                    else:
                        play_x = 1280
                ass_txt = cues_to_ass(req.subtitles, req.subtitle_style, play_res_x=play_x, play_res_y=play_y)
                if ass_txt.strip():
                    sub_tmp = PROJECTS_DIR / "exports" / f"_burn_{uuid.uuid4().hex[:8]}.ass"
                    sub_tmp.parent.mkdir(parents=True, exist_ok=True)
                    sub_tmp.write_text(ass_txt, encoding="utf-8-sig")
                    srt_file = str(sub_tmp)
            task = export_manager.start_video_export(
                req.clips,
                req.video_source_path,
                out_path,
                resolution=req.video_resolution,
                fps=req.video_fps,
                aspect_ratio=req.video_aspect,
                crop_x=req.crop_x,
                crop_y=req.crop_y,
                overlays=req.overlays,
                video_clips=req.video_clips,
                subtitle_srt_path=srt_file,
            )
            return {"task": task}

        if req.export_mode == "separate_tracks" and req.tracks:
            out_dir = req.output_path or str(base_dir / f"{safe_stem}_Stems")
            task = export_manager.start_separate_tracks_export(req.tracks, out_dir, ext)
            return {"task": task}

        out_path = req.output_path or str(base_dir / f"{safe_stem}.{ext}")
        task = export_manager.start_export(req.clips, out_path, ext)
        return {"task": task}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/export/{task_id}")
def api_get_export(task_id: str) -> dict[str, Any]:
    task = export_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ xuất file.")
    return {"task": task}


@app.post("/api/export/{task_id}/cancel")
def api_cancel_export(task_id: str) -> dict[str, Any]:
    return {"ok": export_manager.cancel_task(task_id)}


# ---------------- Video Subtitle OCR & SRT API ----------------


@app.get("/api/ocr/languages")
def api_ocr_languages() -> dict[str, Any]:
    return {"languages": OCR_LANGUAGES}


@app.get("/api/ocr/jobs")
def api_ocr_list_jobs() -> dict[str, Any]:
    return {"jobs": ocr_manager.list_jobs()}


@app.post("/api/ocr/jobs")
def api_ocr_create_job(req: CreateOCRJobRequest) -> dict[str, Any]:
    try:
        job = ocr_manager.create_job(
            video_path=req.video_path,
            lang=req.lang,
            sample_fps=req.sample_fps,
            roi=req.roi,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            timeline_start=req.timeline_start,
        )
        return {"job": job}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/ocr/jobs/{job_id}/cues")
def api_ocr_job_cues(job_id: str) -> dict[str, Any]:
    try:
        return {"cues": ocr_manager.get_cues(job_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/ocr/jobs/{job_id}/pause")
def api_ocr_pause_job(job_id: str) -> dict[str, Any]:
    return {"ok": ocr_manager.pause_job(job_id)}


@app.post("/api/ocr/jobs/{job_id}/resume")
def api_ocr_resume_job(job_id: str) -> dict[str, Any]:
    return {"ok": ocr_manager.start_or_resume(job_id)}


@app.post("/api/ocr/jobs/{job_id}/cancel")
def api_ocr_cancel_job(job_id: str) -> dict[str, Any]:
    return {"ok": ocr_manager.cancel_job(job_id)}


@app.delete("/api/ocr/jobs/{job_id}")
def api_ocr_delete_job(job_id: str) -> dict[str, Any]:
    return {"ok": ocr_manager.delete_job(job_id)}


# ---------------- Whisper AI Transcription -> SRT API ----------------


@app.get("/api/whisper/languages")
def api_whisper_languages() -> dict[str, Any]:
    return {"languages": WHISPER_LANGUAGES}


@app.get("/api/whisper/jobs")
def api_whisper_list_jobs() -> dict[str, Any]:
    return {"jobs": whisper_manager.list_jobs()}


@app.post("/api/whisper/jobs")
def api_whisper_create_job(req: CreateWhisperJobRequest) -> dict[str, Any]:
    try:
        job = whisper_manager.create_job(
            input_path=req.input_path,
            language=req.language,
            task=req.task,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            timeline_start=req.timeline_start,
        )
        return {"job": job}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/whisper/jobs/{job_id}/cues")
def api_whisper_job_cues(job_id: str) -> dict[str, Any]:
    try:
        return {"cues": whisper_manager.get_cues(job_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/whisper/jobs/{job_id}/pause")
def api_whisper_pause_job(job_id: str) -> dict[str, Any]:
    return {"ok": whisper_manager.pause_job(job_id)}


@app.post("/api/whisper/jobs/{job_id}/resume")
def api_whisper_resume_job(job_id: str) -> dict[str, Any]:
    return {"ok": whisper_manager.start_or_resume(job_id)}


@app.post("/api/whisper/jobs/{job_id}/cancel")
def api_whisper_cancel_job(job_id: str) -> dict[str, Any]:
    return {"ok": whisper_manager.cancel_job(job_id)}


@app.delete("/api/whisper/jobs/{job_id}")
def api_whisper_delete_job(job_id: str) -> dict[str, Any]:
    return {"ok": whisper_manager.delete_job(job_id)}


@app.post("/api/subtitles/parse")
def api_parse_subtitles(req: ParseSubtitlesRequest) -> dict[str, Any]:
    text = req.content
    if req.file_path:
        p = Path(req.file_path)
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"Không tìm thấy file: {req.file_path}")
        text = p.read_text(encoding="utf-8", errors="replace")
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Nội dung file .SRT đang trống.")
    return {"cues": parse_srt(text)}


@app.post("/api/subtitles/save")
def api_save_subtitles(req: SaveSubtitlesRequest) -> dict[str, Any]:
    srt_text = cues_to_srt(req.cues)
    if not srt_text.strip():
        raise HTTPException(status_code=400, detail="Không có phụ đề nào để lưu.")
    if req.output_path:
        out_path = Path(req.output_path)
    else:
        exports_dir = PROJECTS_DIR / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(req.file_name or "EditKhmer_Subtitles.srt").name
        if not safe_name.lower().endswith(".srt"):
            safe_name += ".srt"
        out_path = exports_dir / safe_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(srt_text, encoding="utf-8")
    return {"path": str(out_path.resolve()), "srt": srt_text}


# ---------------- Project Workspace Persistence ----------------


@app.get("/api/project/state")
def api_get_project_state() -> dict[str, Any]:
    state_file = PROJECTS_DIR / "workspace_state.json"
    if not state_file.is_file():
        return {"state": None}
    try:
        return {"state": json.loads(state_file.read_text(encoding="utf-8"))}
    except Exception:
        return {"state": None}


@app.post("/api/project/state")
def api_save_project_state(req: WorkspaceStateRequest) -> dict[str, Any]:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    state_file = PROJECTS_DIR / "workspace_state.json"
    tmp_file = PROJECTS_DIR / "workspace_state.json.tmp"
    tmp_file.write_text(json.dumps(req.state, ensure_ascii=False), encoding="utf-8")
    shutil.move(str(tmp_file), str(state_file))
    return {"ok": True}


@app.post("/api/system/open-folder")
def api_open_folder(req: OpenFolderRequest) -> dict[str, Any]:
    target = Path(req.path)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Đường dẫn không tồn tại.")
    if IS_WINDOWS:
        if target.is_file():
            subprocess.Popen(["explorer", "/select,", str(target)], **hidden_subprocess_kwargs())
        else:
            os.startfile(str(target))  # type: ignore[attr-defined]
    else:
        opener = shutil.which("xdg-open") or shutil.which("open")
        if opener:
            folder = target.parent if target.is_file() else target
            subprocess.Popen([opener, str(folder)])
    return {"ok": True}


class CreateTTSJobRequest(BaseModel):
    source_name: str = "van_ban.txt"
    file_path: str | None = None
    content: str | None = None
    mode: str = "auto"  # "auto" | "srt" | "txt"
    voice: str = "vi-VN-HoaiMyNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"
    auto_fit: bool = True
    pause_between_txt: float = 0.35
    output_format: str = "mp3"


# ---------------- Edge-TTS (.srt & .txt) API ----------------


@app.get("/api/tts/voices")
def api_tts_voices() -> dict[str, Any]:
    return {"voices": TTS_VOICES}


@app.get("/api/tts/jobs")
def api_tts_list_jobs() -> dict[str, Any]:
    return {"jobs": tts_manager.list_jobs()}


@app.post("/api/tts/jobs")
def api_tts_create_job(req: CreateTTSJobRequest) -> dict[str, Any]:
    try:
        text = req.content
        name = req.source_name
        if req.file_path:
            p = Path(req.file_path)
            if not p.is_file():
                raise FileNotFoundError(f"Không tìm thấy file: {req.file_path}")
            text = p.read_text(encoding="utf-8", errors="replace")
            name = p.name
        if not text or not text.strip():
            raise ValueError("Nội dung file .srt / .txt đang trống.")

        job = tts_manager.create_job(
            source_name=name,
            content=text,
            mode=req.mode,
            voice=req.voice,
            rate=req.rate,
            pitch=req.pitch,
            auto_fit=req.auto_fit,
            pause_between_txt=req.pause_between_txt,
            output_format=req.output_format,
        )
        return {"job": job}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tts/jobs/{job_id}/pause")
def api_tts_pause(job_id: str) -> dict[str, Any]:
    return {"ok": tts_manager.pause_job(job_id)}


@app.post("/api/tts/jobs/{job_id}/resume")
def api_tts_resume(job_id: str) -> dict[str, Any]:
    return {"ok": tts_manager.start_or_resume(job_id)}


@app.delete("/api/tts/jobs/{job_id}")
def api_tts_delete(job_id: str) -> dict[str, Any]:
    return {"ok": tts_manager.delete_job(job_id)}


# ---------------- Auto-Updater API ----------------


@app.get("/api/update/check")
def api_check_update() -> dict[str, Any]:
    return updater.check_update()


@app.get("/api/update/status")
def api_update_status() -> dict[str, Any]:
    return updater.get_status()


@app.post("/api/update/start")
def api_start_update() -> dict[str, Any]:
    try:
        return updater.start_update()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------- Static Frontend ----------------

if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
