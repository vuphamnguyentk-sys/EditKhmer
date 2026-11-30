"""Fast Video Subtitle OCR Manager (RapidOCR ONNX subprocess + SRT generator)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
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

OCR_LANGUAGES = [
    {"id": "vi", "label": "Tiếng Việt"},
    {"id": "en", "label": "Tiếng Anh (English)"},
    {"id": "ch", "label": "Tiếng Trung (Giản thể)"},
    {"id": "chinese_cht", "label": "Tiếng Trung (Phồn thể)"},
    {"id": "korean", "label": "Tiếng Hàn (Korean)"},
    {"id": "japan", "label": "Tiếng Nhật (Japanese)"},
    {"id": "th", "label": "Tiếng Thái (Thai)"},
    {"id": "eslav", "label": "Tiếng Nga (Cyrillic)"},
    {"id": "arabic", "label": "Tiếng Ả Rập (Arabic)"},
]

_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def format_srt_timestamp(seconds: float) -> str:
    """Format non-negative seconds as HH:MM:SS,mmm for .srt files."""
    ms_total = max(0, int(round(seconds * 1000)))
    hrs = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    mins = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_ass_timestamp(seconds: float) -> str:
    """Format non-negative seconds as H:MM:SS.cc for .ass subtitle files."""
    cs_total = max(0, int(round(seconds * 100)))
    hrs = cs_total // 360_000
    rem = cs_total % 360_000
    mins = rem // 6_000
    rem %= 6_000
    secs = rem // 100
    cs = rem % 100
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _hex_to_ass_color(hex_color: str, alpha_opacity: float = 1.0) -> str:
    """Convert #RRGGBB + opacity (0..1) to ASS &HAABBGGRR (AA=00 opaque, FF transparent)."""
    clean = str(hex_color or "#ffffff").strip().lstrip("#")
    if len(clean) == 3:
        clean = "".join(ch * 2 for ch in clean)
    if len(clean) != 6:
        clean = "ffffff"
    try:
        r = int(clean[0:2], 16)
        g = int(clean[2:4], 16)
        b = int(clean[4:6], 16)
    except ValueError:
        r, g, b = 255, 255, 255
    op = max(0.0, min(1.0, float(alpha_opacity)))
    aa = int(round((1.0 - op) * 255))
    return f"&H{aa:02X}{b:02X}{g:02X}{r:02X}"


def _estimate_char_px(ch: str, font_size: int) -> float:
    """Estimate glyph advance width in ASS PlayRes pixels for Unicode/Khmer/CJK/Latin text."""
    if unicodedata.category(ch).startswith("M") or ch in ("\u200b", "\u200c", "\u200d", "\u17d2"):
        return 0.0
    code = ord(ch)
    if (0x1780 <= code <= 0x17FF) or (0x0E00 <= code <= 0x0EFF):
        # Khmer / Thai / Lao consonants & independent vowels
        return font_size * 0.72
    if (0x4E00 <= code <= 0x9FFF) or (0x3040 <= code <= 0x30FF) or (0xAC00 <= code <= 0xD7AF):
        return font_size * 0.98
    if ch in "ilI1.,;:'|! ":
        return font_size * 0.34
    if ch in "mwMW@QG":
        return font_size * 0.80
    return font_size * 0.54


def _wrap_ass_lines(text: str, max_px: float, font_size: int) -> list[str]:
    """Wrap subtitle text to stay inside max_px width while respecting explicit line breaks."""
    out_lines: list[str] = []
    limit = max(float(font_size) * 2.0, float(max_px))
    for para in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        para = para.strip()
        if not para:
            continue
        words = para.split(" ")
        cur = ""
        cur_w = 0.0
        space_w = font_size * 0.32
        for w in words:
            w_px = sum(_estimate_char_px(c, font_size) for c in w)
            if cur and (cur_w + space_w + w_px) <= limit:
                cur = f"{cur} {w}"
                cur_w += space_w + w_px
            elif not cur and w_px <= limit:
                cur = w
                cur_w = w_px
            elif w_px > limit:
                # Long unbroken token (e.g. Khmer/Chinese phrase without spaces): split cleanly
                if cur:
                    out_lines.append(cur)
                    cur = ""
                    cur_w = 0.0
                for ch in w:
                    cw = _estimate_char_px(ch, font_size)
                    if cur and cw > 0 and (cur_w + cw) > limit:
                        out_lines.append(cur)
                        cur = ch
                        cur_w = cw
                    else:
                        cur += ch
                        cur_w += cw
            else:
                if cur:
                    out_lines.append(cur)
                cur = w
                cur_w = w_px
        if cur:
            out_lines.append(cur)
    return out_lines or [text.strip()]


def cues_to_ass(
    cues: list[dict[str, Any]],
    style: dict[str, Any] | None = None,
    play_res_x: int = 1280,
    play_res_y: int = 720,
) -> str:
    """Generate a styled ASS subtitle script preserving CapCut colors, fonts, bubble boxes, wrap width, and position."""
    st = style or {}
    font_name = str(st.get("fontFamily") or "Arial").replace(",", " ").strip() or "Arial"
    font_size = max(10, min(96, int(round(float(st.get("fontSize") or 24)))))
    bold = -1 if st.get("bold", True) else 0
    italic = -1 if st.get("italic", False) else 0
    underline = -1 if st.get("underline", False) else 0
    primary_c = _hex_to_ass_color(str(st.get("textColor") or "#ffffff"), 1.0)

    bg_enabled = bool(st.get("bgEnabled", False))
    shadow = max(0, min(6, int(round(float(st.get("shadow", 1))))))
    if bg_enabled:
        border_style = 3
        outline = max(4, min(14, int(round(font_size * 0.25))))
        bg_op = max(0.15, min(1.0, float(st.get("bgOpacity", 0.78))))
        outline_c = _hex_to_ass_color(str(st.get("bgColor") or "#000000"), bg_op)
        back_c = _hex_to_ass_color("#000000", 0.45 if shadow > 0 else 0.0)
    else:
        border_style = 1
        outline = max(0, min(10, int(round(float(st.get("outlineWidth", 3))))))
        outline_c = _hex_to_ass_color(str(st.get("outlineColor") or "#000000"), 1.0)
        back_c = _hex_to_ass_color("#000000", 0.65 if shadow > 0 else 0.0)

    pos_x_pct = max(4.0, min(96.0, float(st.get("posX", 50.0))))
    pos_y_pct = max(4.0, min(96.0, float(st.get("posY", 88.0))))
    pos_x_px = int(round(play_res_x * pos_x_pct / 100.0))
    pos_y_px = int(round(play_res_y * pos_y_pct / 100.0))

    raw_box_w = st.get("boxWidthPct")
    box_w_pct = max(16.0, min(98.0, float(raw_box_w))) if raw_box_w not in (None, "", 0, 0.0) else None
    wrap_max_px = (play_res_x * (box_w_pct / 100.0) * 0.92) if box_w_pct is not None else None

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {play_res_x}",
            f"PlayResY: {play_res_y}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 0",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Default,{font_name},{font_size},{primary_c},&H000000FF,{outline_c},{back_c},"
            f"{bold},{italic},{underline},0,100,100,0,0,{border_style},{outline},{shadow},5,28,28,24,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []
    for cue in cues:
        raw_text = str(cue.get("text") or "").strip()
        if not raw_text:
            continue
        start = max(0.0, float(cue.get("start", 0.0)))
        end = max(start + 0.1, float(cue.get("end", start + 1.0)))
        if wrap_max_px is not None:
            wrapped = _wrap_ass_lines(raw_text, wrap_max_px, font_size)
            esc_text = r"\N".join(wrapped)
        else:
            esc_text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")
        if bg_enabled:
            esc_text = r"\N".join(f"  {ln.strip()}  " for ln in esc_text.split(r"\N"))
        pos_tag = rf"{{\an5\pos({pos_x_px},{pos_y_px})}}"
        events.append(
            f"Dialogue: 0,{format_ass_timestamp(start)},{format_ass_timestamp(end)},Default,,0,0,0,,{pos_tag}{esc_text}"
        )

    if not events:
        return ""
    return header + "\n" + "\n".join(events) + "\n"


def cues_to_srt(cues: list[dict[str, Any]]) -> str:
    """Serialize cue dicts [{start, end, text}] into valid UTF-8 SRT text."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        text = str(cue.get("text") or "").strip()
        if not text:
            continue
        start = float(cue.get("start", 0.0))
        end = max(start + 0.1, float(cue.get("end", start + 1.0)))
        blocks.append(f"{idx}\n{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _norm_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _text_similar(a: str, b: str, threshold: float = 0.82) -> bool:
    na = _norm_for_match(a)
    nb = _norm_for_match(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    return SequenceMatcher(None, na, nb).ratio() >= threshold


def merge_ocr_observations(
    observations: list[dict[str, Any]],
    sample_fps: float = 2.0,
    sim_threshold: float = 0.82,
    bridge_gap_sec: float = 0.55,
    min_cue_duration: float = 0.25,
) -> list[dict[str, Any]]:
    """Collapse per-frame OCR hits into clean, deduplicated SRT subtitle cues."""
    if not observations:
        return []

    step = 1.0 / max(0.5, float(sample_fps))
    cleaned_obs = [
        o for o in sorted(observations, key=lambda x: float(x["t"]))
        if str(o.get("text") or "").strip() and not _PUNCT_ONLY_RE.match(str(o.get("text") or "").strip())
    ]
    if not cleaned_obs:
        return []

    runs: list[dict[str, Any]] = []
    for obs in cleaned_obs:
        t = float(obs["t"])
        text = str(obs["text"]).strip()
        score = float(obs.get("score") or 0.0)

        if runs:
            prev = runs[-1]
            gap = t - prev["last_t"]
            if gap <= max(step * 1.6, bridge_gap_sec) and _text_similar(prev["text"], text, threshold=sim_threshold):
                prev["last_t"] = t
                prev["variants"].append((score, len(text), text))
                # Pick highest-weighted cleanest variant seen across the run
                best = max(prev["variants"], key=lambda v: (round(v[0], 2), v[1]))
                prev["text"] = best[2]
                continue

        runs.append(
            {
                "start": t,
                "last_t": t,
                "text": text,
                "variants": [(score, len(text), text)],
            }
        )

    cues: list[dict[str, Any]] = []
    for i, run in enumerate(runs):
        start = round(max(0.0, run["start"]), 3)
        end = round(run["last_t"] + step, 3)
        # Prevent overlap with the following cue
        if i + 1 < len(runs):
            next_start = round(max(0.0, runs[i + 1]["start"]), 3)
            if end > next_start:
                end = max(start + 0.15, round(next_start - 0.02, 3))
        if (end - start) < min_cue_duration and len(run["text"]) <= 2:
            continue
        cues.append(
            {
                "index": len(cues),
                "start": start,
                "end": max(round(start + 0.15, 3), end),
                "text": run["text"],
            }
        )

    return cues


@dataclass
class OCRJob:
    id: str
    video_path: str
    video_name: str
    lang: str = "ch"
    sample_fps: float = 2.0
    roi: dict[str, float] = field(
        default_factory=lambda: {"xPct": 8.0, "yPct": 76.0, "widthPct": 84.0, "heightPct": 16.0}
    )
    start_sec: float = 0.0
    end_sec: float = 0.0
    timeline_start: float = 0.0
    total_duration: float = 0.0
    status: str = "queued"  # queued, running, completed, failed, cancelled
    progress: float = 0.0
    message: str = "Đang chờ..."
    error: str | None = None
    output_srt: str | None = None
    cue_count: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def job_dir(self) -> Path:
        return PROJECTS_DIR / f"ocr_{self.id}"

    def save(self) -> None:
        self.updated_at = time.time()
        d = self.job_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "ocr_job.json.tmp"
        dst = d / "ocr_job.json"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        shutil.move(str(tmp), str(dst))

    @classmethod
    def load(cls, path: Path) -> OCRJob:
        data = json.loads(path.read_text(encoding="utf-8"))
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        job = cls(**{k: v for k, v in data.items() if k in valid})
        if job.status in ("running", "queued"):
            job.status = "paused"
            job.message = "Đã tạm dừng khi đóng ứng dụng — bấm Chạy tiếp để quét tiếp"
            job.save()
        return job


class OCRManager:
    """Manages fast RapidOCR subtitle extraction jobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, OCRJob] = {}
        self._lock = threading.Lock()
        self._pause_flags: dict[str, threading.Event] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._active_procs: dict[str, subprocess.Popen[str]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not PROJECTS_DIR.exists():
            return
        for d in PROJECTS_DIR.iterdir():
            meta = d / "ocr_job.json"
            if meta.is_file():
                try:
                    job = OCRJob.load(meta)
                    self._jobs[job.id] = job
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
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [asdict(j) for j in jobs]

    def get_cues(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
        if not job:
            raise KeyError("Không tìm thấy tác vụ OCR.")
        cues_file = job.job_dir() / "cues.json"
        if not cues_file.is_file():
            return []
        return json.loads(cues_file.read_text(encoding="utf-8"))

    def create_job(
        self,
        video_path: str,
        lang: str = "ch",
        sample_fps: float = 2.0,
        roi: dict[str, float] | None = None,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        timeline_start: float = 0.0,
    ) -> dict[str, Any]:
        src = Path(video_path)
        if not src.is_file():
            raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

        dur = probe_duration(src)
        if dur <= 0:
            raise ValueError("Video không có thời lượng hợp lệ.")

        job_id = uuid.uuid4().hex[:10]
        clean_roi = {
            "xPct": float((roi or {}).get("xPct", 8.0)),
            "yPct": float((roi or {}).get("yPct", 76.0)),
            "widthPct": float((roi or {}).get("widthPct", 84.0)),
            "heightPct": float((roi or {}).get("heightPct", 16.0)),
        }
        s_sec = max(0.0, float(start_sec))
        e_sec = float(end_sec) if float(end_sec) > s_sec else round(dur, 3)
        job = OCRJob(
            id=job_id,
            video_path=str(src.resolve()),
            video_name=src.name,
            lang=lang,
            sample_fps=max(0.5, min(10.0, float(sample_fps))),
            roi=clean_roi,
            start_sec=round(s_sec, 3),
            end_sec=round(min(dur, e_sec), 3),
            timeline_start=round(max(0.0, float(timeline_start)), 3),
            total_duration=round(dur, 3),
            status="running",
            message="Đang chuẩn bị quét phụ đề OCR...",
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
            job.message = "Đang tiếp tục quét phụ đề OCR..."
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
                job.message = "Đã hủy quét OCR"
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
        runner_script = get_resource_dir() / "backend" / "ocr_runner.py"

        if not ffmpeg or not ffprobe or not ai_py:
            with self._lock:
                job.status = "failed"
                job.error = "Thiếu FFmpeg hoặc môi trường OCR (RapidOCR). Hãy bấm Cài đặt trước."
                job.message = job.error
                job.save()
            return

        if not runner_script.is_file():
            with self._lock:
                job.status = "failed"
                job.error = f"Không tìm thấy module OCR runner tại {runner_script}"
                job.message = job.error
                job.save()
            return

        d = job.job_dir()
        d.mkdir(parents=True, exist_ok=True)
        obs_path = d / "observations.json"
        cfg_path = d / "ocr_config.json"
        out_dir = d / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        models_dir = MODELS_DIR / "rapidocr"
        models_dir.mkdir(parents=True, exist_ok=True)

        gpu_info = detect_nvidia_gpu()
        cfg_data = {
            "video_path": job.video_path,
            "ffmpeg_path": str(ffmpeg),
            "ffprobe_path": str(ffprobe),
            "models_dir": str(models_dir),
            "observations_path": str(obs_path),
            "checkpoint_path": str(d / "ocr_checkpoint.json"),
            "roi": job.roi,
            "lang": job.lang,
            "sample_fps": job.sample_fps,
            "start_sec": job.start_sec,
            "end_sec": job.end_sec,
            "conf_threshold": 0.55,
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
                            job.message = "Đang chờ GPU xử lý xong tác vụ tách giọng..."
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
                    job.message = "Đã hủy quét OCR"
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
                raise RuntimeError(last_error_msg or stderr_txt or f"OCR thoát với mã lỗi {code}")

            observations = json.loads(obs_path.read_text(encoding="utf-8")) if obs_path.is_file() else []
            cues = merge_ocr_observations(observations, sample_fps=job.sample_fps)
            shift = round(job.timeline_start - job.start_sec, 3)
            if abs(shift) > 0.001:
                for cue in cues:
                    cue["start"] = round(max(0.0, float(cue["start"]) + shift), 3)
                    cue["end"] = round(max(cue["start"] + 0.15, float(cue["end"]) + shift), 3)

            safe_stem = Path(job.video_name).stem or "subtitles"
            srt_path = out_dir / f"{safe_stem}_OCR.srt"
            srt_path.write_text(cues_to_srt(cues), encoding="utf-8")
            (d / "cues.json").write_text(json.dumps(cues, ensure_ascii=False), encoding="utf-8")
            obs_path.unlink(missing_ok=True)

            with self._lock:
                job.output_srt = str(srt_path.resolve())
                job.cue_count = len(cues)
                job.status = "completed"
                job.progress = 100.0
                job.message = (
                    f"Quét xong {len(cues)} câu phụ đề!"
                    if cues
                    else "Quét xong nhưng không phát hiện chữ trong khung chọn."
                )
                job.save()

        except Exception as exc:
            with self._lock:
                self._active_procs.pop(job_id, None)
                if cancel_ev.is_set():
                    job.status = "cancelled"
                    job.message = "Đã hủy quét OCR"
                elif pause_ev.is_set():
                    job.status = "paused"
                    job.message = f"Đã tạm dừng ({round(job.progress or 0)}%)"
                else:
                    job.status = "failed"
                    job.error = str(exc)
                    job.message = f"Lỗi OCR: {exc}"
                job.save()
        finally:
            if gpu_acquired:
                GPU_INFERENCE_LOCK.release()


ocr_manager = OCRManager()
