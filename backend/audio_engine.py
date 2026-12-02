"""Lightweight waveform peak generator and FFmpeg multitrack mix/export engine."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from backend.config import (
    CACHE_DIR,
    detect_nvidia_gpu,
    get_ffmpeg_path,
    get_ffprobe_path,
    hidden_subprocess_kwargs,
)
from backend.demucs_worker import probe_duration

_VIDEO_ENCODER_CACHE: dict[str, tuple[str, list[str]]] = {}
_PEAK_LOCK = threading.Lock()
_PEAK_EVENTS: dict[Path, threading.Event] = {}


def probe_video_info(file_path: str | Path) -> dict[str, Any] | None:
    """Return video stream width, height, and fps via ffprobe, or None if unavailable."""
    ffprobe = get_ffprobe_path()
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                str(ffprobe),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate",
                "-of",
                "json",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            **hidden_subprocess_kwargs(),
        )
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        if not streams:
            return None
        w = int(streams[0].get("width") or 0)
        h = int(streams[0].get("height") or 0)
        if w <= 0 or h <= 0:
            return None
        fps_str = str(streams[0].get("r_frame_rate") or "30/1")
        fps = 30.0
        if "/" in fps_str:
            num, den = fps_str.split("/", 1)
            if float(den) > 0:
                fps = float(num) / float(den)
        elif fps_str:
            fps = float(fps_str)
        fps = max(12.0, min(120.0, fps))
        return {"width": w, "height": h, "fps": fps}
    except Exception:
        return None


def _detect_best_video_encoder(ffmpeg: Path) -> tuple[str, list[str]]:
    """Auto-detect fastest working H.264 encoder (NVIDIA NVENC -> Intel QSV -> AMD AMF -> CPU libx264)."""
    key = str(ffmpeg)
    if key in _VIDEO_ENCODER_CACHE:
        return _VIDEO_ENCODER_CACHE[key]

    candidates: list[tuple[str, list[str], bool]] = [
        (
            "NVIDIA GPU",
            ["-c:v", "h264_nvenc", "-preset", "p2", "-cq", "22", "-pix_fmt", "yuv420p"],
            bool(detect_nvidia_gpu().get("has_gpu")),
        ),
        (
            "Intel QuickSync",
            ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "22", "-pix_fmt", "yuv420p"],
            True,
        ),
        (
            "AMD GPU",
            ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "21", "-qp_p", "22", "-pix_fmt", "yuv420p"],
            True,
        ),
    ]

    for label, args, should_try in candidates:
        if not should_try:
            continue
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
                    *args,
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=5,
                **hidden_subprocess_kwargs(),
            )
            if proc.returncode == 0:
                _VIDEO_ENCODER_CACHE[key] = (label, args)
                return label, args
        except Exception:
            pass

    fallback = (
        "CPU",
        ["-c:v", "libx264", "-preset", "superfast", "-crf", "21", "-threads", "0", "-pix_fmt", "yuv420p"],
    )
    _VIDEO_ENCODER_CACHE[key] = fallback
    return fallback


def _peak_cache_path(file_path: Path, target_points: int) -> Path:
    st = file_path.stat()
    key = f"{file_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{target_points}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"peaks_{digest}.json"


def probe_media_info(file_path: str | Path, target_points: int = 4000) -> dict[str, Any]:
    """Return instant media metadata (<0.2s even for 2GB+ 9-hour videos) using cached peaks if available."""
    src = Path(file_path)
    if not src.is_file():
        raise FileNotFoundError(f"Không tìm thấy file audio/video: {file_path}")

    cache_file = _peak_cache_path(src, target_points)
    if cache_file.is_file():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["cached"] = True
                data.setdefault("has_audio", any(v > 0.005 for v in (data.get("peaks") or [])))
                return data
        except Exception:
            pass

    duration = probe_duration(src)
    return {
        "path": str(src.resolve()),
        "name": src.name,
        "duration": round(duration, 3),
        "peaks": [],
        "has_audio": True,
        "cached": False,
    }


def generate_waveform_peaks(file_path: str | Path, target_points: int = 4000) -> dict[str, Any]:
    """Compute lightweight normalized amplitude peaks via streaming FFmpeg PCM pipe.

    Handles 9+ hour files with constant low RAM (~1 MB) and caches the result on disk.
    """
    src = Path(file_path)
    if not src.is_file():
        raise FileNotFoundError(f"Không tìm thấy file audio: {file_path}")

    cache_file = _peak_cache_path(src, target_points)
    if cache_file.is_file():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    # Deduplicate concurrent peak generation requests for the same file
    wait_ev: threading.Event | None = None
    owner = False
    with _PEAK_LOCK:
        if cache_file in _PEAK_EVENTS:
            wait_ev = _PEAK_EVENTS[cache_file]
        else:
            wait_ev = threading.Event()
            _PEAK_EVENTS[cache_file] = wait_ev
            owner = True

    if not owner and wait_ev is not None:
        wait_ev.wait(timeout=120.0)
        if cache_file.is_file():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

    try:
        duration = probe_duration(src)
        ffmpeg = get_ffmpeg_path()
        if not ffmpeg:
            raise RuntimeError("Chưa có FFmpeg.")

        # Use very low sample rate for ultra-fast streaming peak extraction on long files
        sample_rate = 400 if duration > 3600 else (1000 if duration > 600 else 2500)
        total_samples = max(1, int(duration * sample_rate))
        samples_per_bucket = max(1, math.ceil(total_samples / target_points))
        bucket_bytes = samples_per_bucket * 2

        cmd = [
            str(ffmpeg),
            "-v",
            "error",
            "-i",
            str(src),
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **hidden_subprocess_kwargs(),
        )

        stderr_chunks: list[bytes] = []

        def _drain_err() -> None:
            if proc.stderr is not None:
                stderr_chunks.append(proc.stderr.read())

        err_t = threading.Thread(target=_drain_err, daemon=True)
        err_t.start()

        peaks: list[float] = []
        buf = bytearray()

        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(max(65536, bucket_bytes * 4))
            if not raw:
                break
            buf.extend(raw)
            offset = 0
            limit = len(buf) - (len(buf) % bucket_bytes)
            while offset < limit:
                samples = struct.unpack_from(f"<{samples_per_bucket}h", buf, offset)
                amp = max(abs(min(samples)), abs(max(samples)))
                peaks.append(round(min(1.0, amp / 32768.0), 3))
                offset += bucket_bytes
            if offset:
                del buf[:offset]

        usable = len(buf) - (len(buf) % 2)
        if usable >= 2:
            n = usable // 2
            samples = struct.unpack(f"<{n}h", buf[:usable])
            amp = max(abs(min(samples)), abs(max(samples)))
            peaks.append(round(min(1.0, amp / 32768.0), 3))

        rc = proc.wait()
        err_t.join(timeout=1.5)
        has_audio = True
        if rc != 0 and not peaks:
            err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            low_err = err_msg.lower()
            if "does not contain any stream" in low_err or "matches no streams" in low_err or "no audio" in low_err:
                has_audio = False
                peaks = [0.0] * 160
            elif err_msg:
                raise RuntimeError(f"Lỗi đọc sóng âm: {err_msg[-240:]}")

        if not peaks:
            has_audio = False
            peaks = [0.0] * 160

        result = {
            "path": str(src.resolve()),
            "name": src.name,
            "duration": round(duration, 3),
            "peaks": peaks,
            "has_audio": has_audio,
        }
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(result, f)
        except Exception:
            pass
        return result
    finally:
        if owner:
            with _PEAK_LOCK:
                ev = _PEAK_EVENTS.pop(cache_file, None)
                if ev is not None:
                    ev.set()


def _build_atempo_filters(speed: float) -> list[str]:
    """Build valid FFmpeg atempo filter chain supporting any speed in [0.25, 8.0]."""
    spd = max(0.25, min(8.0, float(speed)))
    if abs(spd - 1.0) <= 0.001:
        return []
    filters: list[str] = []
    rem = spd
    while rem > 2.0 + 1e-6:
        filters.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5 - 1e-6:
        filters.append("atempo=0.5")
        rem /= 0.5
    if abs(rem - 1.0) > 0.001:
        filters.append(f"atempo={rem:.4f}")
    return filters


def _build_audio_mix_graph(
    clips: list[dict[str, Any]],
    inputs: list[str],
    filter_parts: list[str],
    start_input_idx: int = 0,
    allow_empty: bool = False,
) -> float:
    """Append FFmpeg audio clip inputs & filter chain, producing `[out]` audio stream."""
    if not clips:
        if not allow_empty:
            raise ValueError("Không có clip nào để xuất file.")
        filter_parts.append("anullsrc=r=44100:cl=stereo,atrim=0:0.1[out]")
        return 0.0

    mix_labels: list[str] = []
    max_end_time = 0.0

    for idx, clip in enumerate(clips):
        in_idx = start_input_idx + idx
        src = str(clip["path"])
        start_time = max(0.0, float(clip.get("startTime", 0.0)))
        trim_start = max(0.0, float(clip.get("trimStart", 0.0)))
        trim_end = float(clip.get("trimEnd", 0.0))
        speed = max(0.25, min(8.0, float(clip.get("speed", 1.0))))
        volume = max(0.0, min(3.0, float(clip.get("volume", 1.0))))
        fade_in = max(0.0, float(clip.get("fadeIn", 0.0)))
        fade_out = max(0.0, float(clip.get("fadeOut", 0.0)))

        src_dur = max(0.05, trim_end - trim_start)
        clip_dur = max(0.05, src_dur / speed)
        max_end_time = max(max_end_time, start_time + clip_dur)

        # Fast input seek for deep cuts (>30s) in multi-hour media while preserving exact trim for short trims
        if trim_start > 30.0:
            seek_pre = trim_start - 0.5
            local_start = 0.5
            local_end = local_start + src_dur
            inputs.extend(["-ss", f"{seek_pre:.4f}", "-t", f"{src_dur + 1.0:.4f}", "-i", src])
        else:
            local_start = trim_start
            local_end = trim_end
            inputs.extend(["-i", src])

        chain: list[str] = [
            f"atrim=start={local_start:.4f}:end={local_end:.4f}",
            "asetpts=PTS-STARTPTS",
        ]
        atempo_filters = _build_atempo_filters(speed)
        if atempo_filters:
            chain.extend(atempo_filters)
            chain.append("asetpts=PTS-STARTPTS")
        chain.append("aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo")
        if fade_in > 0.01:
            fi = min(fade_in, clip_dur / 2.0)
            chain.append(f"afade=t=in:st=0:d={fi:.4f}")
        if fade_out > 0.01:
            fo = min(fade_out, clip_dur / 2.0)
            fo_start = max(0.0, clip_dur - fo)
            chain.append(f"afade=t=out:st={fo_start:.4f}:d={fo:.4f}")
        if abs(volume - 1.0) > 0.001:
            chain.append(f"volume={volume:.4f}")

        delay_ms = int(round(start_time * 1000.0))
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}|{delay_ms}")

        label = f"a{idx}"
        filter_parts.append(f"[{in_idx}:a]{','.join(chain)}[{label}]")
        mix_labels.append(f"[{label}]")

    if len(mix_labels) == 1:
        filter_parts.append(f"{mix_labels[0]}alimiter=limit=0.98[out]")
    else:
        joined = "".join(mix_labels)
        filter_parts.append(
            f"{joined}amix=inputs={len(mix_labels)}:duration=longest:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.98[out]"
        )
    return max_end_time


def build_export_command(
    clips: list[dict[str, Any]],
    output_path: str | Path,
    output_format: str = "mp3",
    ffmpeg_path: str | Path = "ffmpeg",
) -> tuple[list[str], float]:
    """Build FFmpeg filter_complex command to mix edited multitrack clips.

    Returns (command_list, estimated_total_duration_seconds).
    """
    inputs: list[str] = []
    filter_parts: list[str] = []
    max_end_time = _build_audio_mix_graph(clips, inputs, filter_parts, start_input_idx=0, allow_empty=False)

    ext = output_format.lower()
    codec_args = {
        "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
        "flac": ["-c:a", "flac"],
        "wav": ["-c:a", "pcm_s16le"],
    }.get(ext, ["-c:a", "libmp3lame", "-b:a", "320k"])

    cmd = [
        str(ffmpeg_path),
        "-y",
        *inputs,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[out]",
        *codec_args,
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]
    return cmd, max_end_time


@dataclass
class ExportTask:
    id: str
    output_path: str
    status: str = "running"  # running, completed, failed
    progress: float = 0.0
    message: str = "Đang xuất file..."
    error: str | None = None
    created_at: float = 0.0


class ExportManager:
    def __init__(self) -> None:
        self._tasks: dict[str, ExportTask] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return asdict(task) if task else None

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.status != "running":
                return False
            self._cancelled.add(task_id)
            proc = self._procs.get(task_id)
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            task.status = "failed"
            task.error = "Đã hủy xuất file."
            task.message = "Đã hủy xuất file."
            return True

    def terminate_all(self) -> None:
        with self._lock:
            for tid, proc in list(self._procs.items()):
                self._cancelled.add(tid)
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass

    def start_export(
        self,
        clips: list[dict[str, Any]],
        output_path: str,
        output_format: str = "mp3",
    ) -> dict[str, Any]:
        ffmpeg = get_ffmpeg_path()
        if not ffmpeg:
            raise RuntimeError("Chưa có FFmpeg.")

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd, total_dur = build_export_command(clips, out_path, output_format, ffmpeg)

        task_id = uuid.uuid4().hex[:10]
        task = ExportTask(
            id=task_id,
            output_path=str(out_path.resolve()),
            created_at=time.time(),
        )
        with self._lock:
            self._tasks[task_id] = task

        t = threading.Thread(
            target=self._run_export,
            args=(task, cmd, total_dur),
            daemon=True,
        )
        t.start()
        return asdict(task)

    def _run_export(self, task: ExportTask, cmd: list[str], total_dur: float) -> None:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                **hidden_subprocess_kwargs(),
            )
            with self._lock:
                self._procs[task.id] = proc
            assert proc.stdout is not None
            stderr_chunks: list[str] = []

            def _drain_stderr() -> None:
                if proc.stderr is not None:
                    stderr_chunks.append(proc.stderr.read())

            err_thread = threading.Thread(target=_drain_stderr, daemon=True)
            err_thread.start()

            for line in proc.stdout:
                if task.id in self._cancelled:
                    break
                line = line.strip()
                if line.startswith("out_time_us="):
                    try:
                        us = int(line.split("=", 1)[1])
                        sec = us / 1_000_000.0
                        if total_dur > 0:
                            task.progress = round(min(99.0, (sec / total_dur) * 100.0), 1)
                            task.message = f"Đang xuất file... {task.progress:.0f}%"
                    except ValueError:
                        pass

            proc.wait()
            err_thread.join(timeout=2.0)
            with self._lock:
                self._procs.pop(task.id, None)
            if task.id in self._cancelled:
                return
            stderr = "".join(stderr_chunks)
            if proc.returncode != 0:
                raise RuntimeError(stderr.strip()[-400:] or f"FFmpeg thoát với mã lỗi {proc.returncode}")

            task.status = "completed"
            task.progress = 100.0
            task.message = "Xuất file thành công!"
        except Exception as exc:
            with self._lock:
                self._procs.pop(task.id, None)
            if task.id in self._cancelled:
                return
            task.status = "failed"
            task.error = str(exc)
            task.message = f"Lỗi xuất file: {exc}"

    def start_separate_tracks_export(
        self,
        tracks: list[dict[str, Any]],
        output_dir: str,
        output_format: str = "mp3",
    ) -> dict[str, Any]:
        """Export each active track as its own edited audio file in output_dir."""
        ffmpeg = get_ffmpeg_path()
        if not ffmpeg:
            raise RuntimeError("Chưa có FFmpeg.")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        valid_tracks = [t for t in tracks if t.get("clips")]
        if not valid_tracks:
            raise ValueError("Không có track nào có clip để xuất.")

        task_id = uuid.uuid4().hex[:10]
        task = ExportTask(
            id=task_id,
            output_path=str(out_dir.resolve()),
            created_at=time.time(),
            message=f"Đang xuất riêng {len(valid_tracks)} track...",
        )
        with self._lock:
            self._tasks[task_id] = task

        t = threading.Thread(
            target=self._run_separate_export,
            args=(task, valid_tracks, out_dir, output_format, ffmpeg),
            daemon=True,
        )
        t.start()
        return asdict(task)

    def _run_separate_export(
        self,
        task: ExportTask,
        tracks: list[dict[str, Any]],
        out_dir: Path,
        output_format: str,
        ffmpeg: Path,
    ) -> None:
        try:
            ext = output_format.lower().strip(".")
            total_tracks = len(tracks)
            for idx, tr in enumerate(tracks):
                raw_name = str(tr.get("name") or f"Track_{idx + 1}")
                safe = "".join(c for c in Path(raw_name).stem if c.isalnum() or c in ("-", "_", " ")).strip()
                out_file = out_dir / f"{idx + 1:02d}_{safe or 'Track'}.{ext}"
                cmd, total_dur = build_export_command(tr["clips"], out_file, ext, ffmpeg)
                task.message = f"Đang xuất track {idx + 1}/{total_tracks}: {raw_name}"

                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **hidden_subprocess_kwargs(),
                )
                with self._lock:
                    self._procs[task.id] = proc
                stderr_chunks: list[str] = []

                def _drain_sep_err() -> None:
                    if proc.stderr is not None:
                        stderr_chunks.append(proc.stderr.read())

                err_t = threading.Thread(target=_drain_sep_err, daemon=True)
                err_t.start()

                assert proc.stdout is not None
                for line in proc.stdout:
                    if task.id in self._cancelled:
                        break
                    line = line.strip()
                    if line.startswith("out_time_us=") and total_dur > 0:
                        try:
                            sec = int(line.split("=", 1)[1]) / 1_000_000.0
                            tr_pct = min(1.0, sec / total_dur)
                            overall = ((idx + tr_pct) / total_tracks) * 99.0
                            task.progress = round(overall, 1)
                        except ValueError:
                            pass
                proc.wait()
                err_t.join(timeout=2.0)
                with self._lock:
                    self._procs.pop(task.id, None)
                if task.id in self._cancelled:
                    return
                stderr = "".join(stderr_chunks)
                if proc.returncode != 0:
                    raise RuntimeError(stderr.strip()[-300:] or f"Lỗi xuất track {raw_name}")

            task.status = "completed"
            task.progress = 100.0
            task.message = f"Đã xuất xong {total_tracks} track riêng biệt!"
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc)
            task.message = f"Lỗi xuất file: {exc}"

    def start_video_export(
        self,
        clips: list[dict[str, Any]],
        video_source_path: str,
        output_path: str,
        resolution: str = "original",
        fps: str = "original",
        aspect_ratio: str = "original",
        crop_x: float = 0.5,
        crop_y: float = 0.5,
        overlays: list[dict[str, Any]] | None = None,
        video_clips: list[dict[str, Any]] | None = None,
        subtitle_srt_path: str | None = None,
    ) -> dict[str, Any]:
        """Mux edited multitrack audio, timeline-edited video cuts, crop, overlays, and optional subtitles onto MP4."""
        ffmpeg = get_ffmpeg_path()
        if not ffmpeg:
            raise RuntimeError("Chưa có FFmpeg.")
        vid = Path(video_source_path)
        if not vid.is_file():
            raise FileNotFoundError(f"Không tìm thấy video gốc: {video_source_path}")

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        valid_overlays = [
            o for o in (overlays or [])
            if (o.get("type", "image") != "image") or (o.get("path") and Path(o["path"]).is_file())
        ]

        vid_dur = probe_duration(vid)
        v_info = probe_video_info(vid)

        # Check whether user actually cut/trimmed/reordered video segments on timeline
        sorted_vclips = sorted(
            [vc for vc in (video_clips or []) if vc.get("path") and Path(vc["path"]).is_file()],
            key=lambda c: float(c.get("startTime", 0.0)),
        )
        has_timeline_video_edits = False
        if sorted_vclips:
            if len(sorted_vclips) > 1:
                has_timeline_video_edits = True
            else:
                vc0 = sorted_vclips[0]
                st0 = float(vc0.get("startTime", 0.0))
                ts0 = float(vc0.get("trimStart", 0.0))
                te0 = float(vc0.get("trimEnd", vid_dur))
                sp0 = max(0.25, min(8.0, float(vc0.get("speed", 1.0))))
                if (
                    abs(st0) > 0.08
                    or ts0 > 0.08
                    or abs(sp0 - 1.0) > 0.001
                    or (vid_dur > 0.5 and te0 < vid_dur - 0.25)
                    or Path(vc0["path"]).resolve() != vid.resolve()
                ):
                    has_timeline_video_edits = True

        inputs: list[str] = ["-i", str(vid)]
        filter_parts: list[str] = []

        # Audio clip inputs start at index 1
        max_end_time = _build_audio_mix_graph(
            clips,
            inputs,
            filter_parts,
            start_input_idx=1,
            allow_empty=True,
        )

        ratio_map = {
            "16:9": (16, 9),
            "9:16": (9, 16),
            "1:1": (1, 1),
            "4:3": (4, 3),
            "3:4": (3, 4),
            "21:9": (21, 9),
        }
        has_crop = aspect_ratio in ratio_map
        has_sub_burn = bool(subtitle_srt_path and Path(subtitle_srt_path).is_file())
        need_video_reencode = (
            has_timeline_video_edits
            or (resolution != "original")
            or (fps != "original")
            or has_crop
            or bool(valid_overlays)
            or has_sub_burn
        )

        video_map = "0:v:0"
        video_args: list[str] = []
        next_input_idx = 1 + len(clips)

        # Compute base output dimensions if known (used for exact mosaic & black-gap fill)
        src_w = v_info["width"] if v_info else 1280
        src_h = v_info["height"] if v_info else 720
        src_fps = v_info["fps"] if v_info else 30.0
        target_fps_val = float(fps) if fps in ("24", "30", "60") else round(src_fps, 3)

        enc_label = "Copy gốc"
        if not need_video_reencode:
            video_args = ["-c:v", "copy"]
        else:
            v_curr = "0:v:0"
            if has_timeline_video_edits:
                concat_labels: list[str] = []
                cursor = 0.0
                for s_i, vc in enumerate(sorted_vclips):
                    vc_start = max(cursor, float(vc.get("startTime", 0.0)))
                    gap = vc_start - cursor
                    if gap > 0.04:
                        g_lbl = f"vgap{s_i}"
                        filter_parts.append(
                            f"color=c=black:s={src_w}x{src_h}:r={target_fps_val:.3f}:d={gap:.4f},setsar=1,format=yuv420p[{g_lbl}]"
                        )
                        concat_labels.append(f"[{g_lbl}]")
                        cursor = vc_start

                    ts = max(0.0, float(vc.get("trimStart", 0.0)))
                    te = float(vc.get("trimEnd", ts + 1.0))
                    v_speed = max(0.25, min(8.0, float(vc.get("speed", 1.0))))
                    src_dur = max(0.05, te - ts)
                    out_dur = max(0.05, src_dur / v_speed)
                    v_in_idx = next_input_idx
                    next_input_idx += 1

                    if ts > 30.0:
                        seek_pre = ts - 0.5
                        loc_s = 0.5
                        loc_e = loc_s + src_dur
                        inputs.extend(["-ss", f"{seek_pre:.4f}", "-t", f"{src_dur + 1.0:.4f}", "-i", str(vc["path"])])
                    else:
                        loc_s = ts
                        loc_e = te
                        inputs.extend(["-i", str(vc["path"])])

                    c_lbl = f"vseg{s_i}"
                    pts_expr = f"(PTS-STARTPTS)/{v_speed:.6f}" if abs(v_speed - 1.0) > 0.001 else "PTS-STARTPTS"
                    filter_parts.append(
                        f"[{v_in_idx}:v]trim=start={loc_s:.4f}:end={loc_e:.4f},setpts={pts_expr},"
                        f"fps={target_fps_val:.3f},"
                        f"scale={src_w}:{src_h}:force_original_aspect_ratio=decrease,"
                        f"pad={src_w}:{src_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[{c_lbl}]"
                    )
                    concat_labels.append(f"[{c_lbl}]")
                    cursor += out_dur

                if max_end_time > cursor + 0.08:
                    tail_gap = max_end_time - cursor
                    filter_parts.append(
                        f"color=c=black:s={src_w}x{src_h}:r={target_fps_val:.3f}:d={tail_gap:.4f},setsar=1,format=yuv420p[vtail]"
                    )
                    concat_labels.append("[vtail]")
                    cursor = max_end_time

                filter_parts.append(f"{''.join(concat_labels)}concat=n={len(concat_labels)}:v=1:a=0[vtl]")
                v_curr = "vtl"
                max_end_time = max(max_end_time, cursor)

            # Determine final video canvas dimensions after crop & scale
            cur_w, cur_h = src_w, src_h
            vf_pre: list[str] = []
            if has_crop:
                rw, rh = ratio_map[aspect_ratio]
                cx = max(0.0, min(1.0, float(crop_x)))
                cy = max(0.0, min(1.0, float(crop_y)))
                ar = rw / rh
                cw_expr = f"trunc(if(gt(iw/ih\\,{ar:.6f})\\,ih*{ar:.6f}\\,iw)/2)*2"
                ch_expr = f"trunc(if(gt(iw/ih\\,{ar:.6f})\\,ih\\,iw/{ar:.6f})/2)*2"
                vf_pre.append(f"crop=w='{cw_expr}':h='{ch_expr}':x='(iw-ow)*{cx:.4f}':y='(ih-oh)*{cy:.4f}'")
                if v_info:
                    if (cur_w / cur_h) > ar:
                        cur_w = max(2, int(cur_h * ar) // 2 * 2)
                    else:
                        cur_h = max(2, int(cur_w / ar) // 2 * 2)
            if resolution in ("720", "1080", "1440", "2160"):
                target_h = int(resolution)
                vf_pre.append(f"scale=-2:{resolution}:flags=bilinear")
                if v_info and cur_h > 0:
                    cur_w = max(2, int(round(cur_w * (target_h / cur_h))) // 2 * 2)
                    cur_h = target_h
            if fps in ("24", "30", "60") and not has_timeline_video_edits:
                vf_pre.append(f"fps={fps}")
            if vf_pre:
                filter_parts.append(f"[{v_curr}]{','.join(vf_pre)}[vbase]")
                v_curr = "vbase"

            ov_next_input_idx = next_input_idx
            for o_idx, ov in enumerate(valid_overlays):
                ov_type = str(ov.get("type") or "image")
                x_pct = max(0.0, min(98.0, float(ov.get("xPct", 5.0)))) / 100.0
                y_pct = max(0.0, min(98.0, float(ov.get("yPct", 5.0)))) / 100.0
                w_pct = max(2.0, min(100.0, float(ov.get("widthPct", 20.0)))) / 100.0
                h_pct = max(2.0, min(100.0, float(ov.get("heightPct", 12.0)))) / 100.0
                opacity = max(0.05, min(1.0, float(ov.get("opacity", 1.0))))

                start_t = ov.get("startTime")
                end_t = ov.get("endTime")
                enable_part = ""
                if start_t is not None and end_t is not None:
                    st_f = max(0.0, float(start_t))
                    en_f = max(st_f + 0.05, float(end_t))
                    enable_part = f":enable='between(t,{st_f:.3f},{en_f:.3f})'"

                v_next = f"vout{o_idx}"

                if ov_type == "blur":
                    blur_rad = max(4, min(32, int(round(6 + opacity * 20))))
                    v_main = f"vm{o_idx}"
                    v_crop_src = f"vcs{o_idx}"
                    v_blurred = f"vb{o_idx}"
                    filter_parts.append(f"[{v_curr}]split=2[{v_main}][{v_crop_src}]")
                    if v_info:
                        # 4x downscale -> 1-pass boxblur -> upscale cuts blur CPU cost ~15-30x with smoother look
                        cw_px = max(16, min(cur_w, (int(cur_w * w_pct) // 2) * 2))
                        ch_px = max(16, min(cur_h, (int(cur_h * h_pct) // 2) * 2))
                        cx_px = max(0, min(cur_w - cw_px, (int(cur_w * x_pct) // 2) * 2))
                        cy_px = max(0, min(cur_h - ch_px, (int(cur_h * y_pct) // 2) * 2))
                        sw_px = max(8, (cw_px // 4 // 2) * 2)
                        sh_px = max(8, (ch_px // 4 // 2) * 2)
                        small_rad = max(2, min(min(sw_px, sh_px) // 2 - 1, int(round(blur_rad / 3.0))))
                        filter_parts.append(
                            f"[{v_crop_src}]crop=w={cw_px}:h={ch_px}:x={cx_px}:y={cy_px},"
                            f"scale=w={sw_px}:h={sh_px}:flags=bilinear,"
                            f"boxblur=lr={small_rad}:lp=1:cr={small_rad}:cp=1,"
                            f"scale=w={cw_px}:h={ch_px}:flags=bilinear[{v_blurred}]"
                        )
                        filter_parts.append(
                            f"[{v_main}][{v_blurred}]overlay=x={cx_px}:y={cy_px}{enable_part}[{v_next}]"
                        )
                    else:
                        filter_parts.append(
                            f"[{v_crop_src}]crop=w='max(8,trunc(iw*{w_pct:.4f}/2)*2)':h='max(8,trunc(ih*{h_pct:.4f}/2)*2)':"
                            f"x='trunc(iw*{x_pct:.4f}/2)*2':y='trunc(ih*{y_pct:.4f}/2)*2',"
                            f"boxblur=lr='min({blur_rad},min(w,h)/2-1)':lp=1:cr='min({blur_rad},min(cw,ch)/2-1)':cp=1[{v_blurred}]"
                        )
                        filter_parts.append(
                            f"[{v_main}][{v_blurred}]overlay=x='trunc(W*{x_pct:.4f}/2)*2':y='trunc(H*{y_pct:.4f}/2)*2'{enable_part}[{v_next}]"
                        )
                elif ov_type == "mosaic":
                    v_main = f"vm{o_idx}"
                    v_crop_src = f"vcs{o_idx}"
                    v_mos = f"vmos{o_idx}"
                    px_factor = max(6, int(round(8 + opacity * 14)))
                    filter_parts.append(f"[{v_curr}]split=2[{v_main}][{v_crop_src}]")
                    if v_info:
                        cw_px = max(16, min(cur_w, (int(cur_w * w_pct) // 2) * 2))
                        ch_px = max(16, min(cur_h, (int(cur_h * h_pct) // 2) * 2))
                        cx_px = max(0, min(cur_w - cw_px, (int(cur_w * x_pct) // 2) * 2))
                        cy_px = max(0, min(cur_h - ch_px, (int(cur_h * y_pct) // 2) * 2))
                        sw_px = max(4, cw_px // px_factor)
                        sh_px = max(4, ch_px // px_factor)
                        filter_parts.append(
                            f"[{v_crop_src}]crop=w={cw_px}:h={ch_px}:x={cx_px}:y={cy_px},"
                            f"scale=w={sw_px}:h={sh_px}:flags=neighbor,"
                            f"scale=w={cw_px}:h={ch_px}:flags=neighbor[{v_mos}]"
                        )
                        filter_parts.append(
                            f"[{v_main}][{v_mos}]overlay=x={cx_px}:y={cy_px}{enable_part}[{v_next}]"
                        )
                    else:
                        v_ref_m = f"vrm{o_idx}"
                        v_mos_s = f"vms{o_idx}"
                        filter_parts.append(
                            f"[{v_crop_src}]crop=w='max(16,trunc(iw*{w_pct:.4f}/2)*2)':h='max(16,trunc(ih*{h_pct:.4f}/2)*2)':"
                            f"x='trunc(iw*{x_pct:.4f}/2)*2':y='trunc(ih*{y_pct:.4f}/2)*2',split=2[{v_mos_s}][{v_ref_m}]"
                        )
                        filter_parts.append(
                            f"[{v_mos_s}]scale=w='max(4,trunc(iw/{px_factor}))':h='max(4,trunc(ih/{px_factor}))':flags=neighbor[{v_mos}_sm]"
                        )
                        filter_parts.append(
                            f"[{v_mos}_sm][{v_ref_m}]scale2ref=w=iw:h=ih:flags=neighbor[{v_mos}][_mref{o_idx}]"
                        )
                        filter_parts.append(
                            f"[{v_main}][{v_mos}]overlay=x='trunc(W*{x_pct:.4f}/2)*2':y='trunc(H*{y_pct:.4f}/2)*2'{enable_part}[{v_next}];[_mref{o_idx}]nullsink"
                        )
                elif ov_type in ("solid_black", "solid_white"):
                    color = "black" if ov_type == "solid_black" else "white"
                    filter_parts.append(
                        f"[{v_curr}]drawbox=x='iw*{x_pct:.4f}':y='ih*{y_pct:.4f}':"
                        f"w='iw*{w_pct:.4f}':h='ih*{h_pct:.4f}':color={color}@{opacity:.3f}:t=fill{enable_part}[{v_next}]"
                    )
                else:
                    in_idx = ov_next_input_idx
                    ov_next_input_idx += 1
                    ov_path = Path(str(ov["path"]))
                    is_gif = ov_path.suffix.lower() == ".gif"
                    if is_gif:
                        inputs.extend(["-ignore_loop", "0", "-i", str(ov_path)])
                    else:
                        inputs.extend(["-i", str(ov_path)])
                    ov_scaled = f"ov_s{o_idx}"
                    alpha_f = f",format=rgba,colorchannelmixer=aa={opacity:.3f}" if opacity < 0.99 else ",format=rgba"
                    if v_info:
                        target_ov_w = max(8, (int(round(cur_w * w_pct)) // 2) * 2)
                        target_ov_h = max(8, (int(round(cur_h * h_pct)) // 2) * 2) if ov.get("heightPct") is not None else -2
                        target_ov_x = int(round(cur_w * x_pct))
                        target_ov_y = int(round(cur_h * y_pct))
                        filter_parts.append(
                            f"[{in_idx}:v]scale=w={target_ov_w}:h={target_ov_h}:flags=bilinear,setsar=1{alpha_f}[{ov_scaled}]"
                        )
                        shortest_flag = ":shortest=1" if is_gif else ":shortest=0"
                        filter_parts.append(
                            f"[{v_curr}][{ov_scaled}]overlay=x={target_ov_x}:y={target_ov_y}{shortest_flag}{enable_part}[{v_next}]"
                        )
                    else:
                        v_ref = f"vref{o_idx}"
                        h_expr = f"main_h*{h_pct:.4f}" if ov.get("heightPct") is not None else "-1"
                        filter_parts.append(
                            f"[{in_idx}:v][{v_curr}]scale2ref=w=main_w*{w_pct:.4f}:h={h_expr}[{ov_scaled}_raw][{v_ref}]"
                        )
                        filter_parts.append(f"[{ov_scaled}_raw]setsar=1{alpha_f}[{ov_scaled}]")
                        shortest_flag = ":shortest=1" if is_gif else ":shortest=0"
                        filter_parts.append(
                            f"[{v_ref}][{ov_scaled}]overlay=x=W*{x_pct:.4f}:y=H*{y_pct:.4f}{shortest_flag}{enable_part}[{v_next}]"
                        )
                v_curr = v_next

            if has_sub_burn and subtitle_srt_path:
                sub_p = Path(subtitle_srt_path).resolve()
                esc_srt = str(sub_p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
                if sub_p.suffix.lower() == ".ass":
                    filter_parts.append(f"[{v_curr}]subtitles='{esc_srt}'[vsub]")
                else:
                    filter_parts.append(
                        f"[{v_curr}]subtitles='{esc_srt}':force_style='FontName=Arial,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,Outline=2,Shadow=1,MarginV=22'[vsub]"
                    )
                v_curr = "vsub"

            if v_curr != "0:v:0":
                video_map = f"[{v_curr}]"

            enc_label, enc_args = _detect_best_video_encoder(ffmpeg)
            video_args.extend(enc_args)

        cmd = [
            str(ffmpeg),
            "-y",
            "-filter_complex_threads",
            "0",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            video_map,
            "-map",
            "[out]",
            *video_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-progress",
            "pipe:1",
            "-nostats",
            str(out_path),
        ]

        task_id = uuid.uuid4().hex[:10]
        mode_desc = "Copy gốc" if not need_video_reencode else f"{resolution}p / {fps}fps • {enc_label}"
        if valid_overlays:
            mode_desc += f" + {len(valid_overlays)} lớp phủ"
        if has_sub_burn:
            mode_desc += " + Phụ đề"
        task = ExportTask(
            id=task_id,
            output_path=str(out_path.resolve()),
            created_at=time.time(),
            message=f"Đang xuất Video MP4 ({mode_desc})...",
        )
        with self._lock:
            self._tasks[task_id] = task

        est_dur = max_end_time if has_timeline_video_edits else max(max_end_time, vid_dur)
        t = threading.Thread(
            target=self._run_export,
            args=(task, cmd, est_dur),
            daemon=True,
        )
        t.start()
        return asdict(task)


export_manager = ExportManager()
