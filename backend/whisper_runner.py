"""Standalone faster-whisper (large-v3-turbo) runner with VAD & automatic CUDA/CPU selection."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _register_dll_dirs() -> None:
    if sys.platform != "win32":
        return
    venv_sp = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    candidates = [venv_sp / "torch" / "lib", venv_sp / "ctranslate2"]
    nv_root = venv_sp / "nvidia"
    if nv_root.is_dir():
        candidates.extend(p for p in nv_root.glob("*/bin") if p.is_dir())
    add_paths: list[str] = []
    for d in candidates:
        if d.is_dir():
            add_paths.append(str(d))
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(d))
                except Exception:
                    pass
    if add_paths:
        os.environ["PATH"] = ";".join(add_paths) + ";" + os.environ.get("PATH", "")


_register_dll_dirs()


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def _hidden_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        kwargs["startupinfo"] = si
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def _probe_duration(ffprobe_path: str, input_path: str) -> float:
    try:
        proc = subprocess.run(
            [
                ffprobe_path,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                input_path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            **_hidden_kwargs(),
        )
        return max(0.0, float(proc.stdout.strip() or 0.0))
    except Exception:
        return 0.0


def _pick_device(vram_mb: int = 0) -> tuple[str, str]:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            # RTX 3050/3060 (4-6 GB VRAM): int8_float16 cuts VRAM nearly in half (~1.6 GB) with minimal loss
            ctype = "int8_float16" if 0 < vram_mb <= 6500 else "float16"
            return "cuda", ctype
    except Exception:
        pass
    return "cpu", "int8"


def _load_whisper_model(model_dir: str, device: str, compute_type: str, cpu_threads: int) -> tuple[Any, str]:
    from faster_whisper import WhisperModel

    try:
        model = WhisperModel(
            model_dir,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        return model, device
    except Exception:
        if device != "cpu":
            model = WhisperModel(
                model_dir,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
            )
            return model, "cpu"
        raise


def run_whisper(cfg_path: Path) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    input_path = str(cfg["input_path"])
    ffmpeg_path = str(cfg["ffmpeg_path"])
    ffprobe_path = str(cfg["ffprobe_path"])
    model_dir = str(cfg["model_dir"])
    out_cues_path = Path(cfg["cues_path"])
    lang = str(cfg.get("language") or "auto")
    task = str(cfg.get("task") or "transcribe")
    vram_mb = int(cfg.get("vram_mb") or 0)

    total_dur = _probe_duration(ffprobe_path, input_path)
    start_sec = max(0.0, float(cfg.get("start_sec") or 0.0))
    end_sec = float(cfg.get("end_sec") or total_dur)
    if end_sec <= start_sec or (total_dur > 0 and end_sec > total_dur):
        end_sec = total_dur or end_sec
    clip_dur = max(0.2, (end_sec - start_sec) if end_sec > start_sec else max(1.0, total_dur))

    ckpt_path = Path(cfg["checkpoint_path"]) if cfg.get("checkpoint_path") else out_cues_path.with_name("whisper_checkpoint.json")
    prior_cues: list[dict[str, Any]] = []
    resume_from = start_sec
    if ckpt_path.is_file():
        try:
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            saved_sec = float(ckpt.get("next_sec") or start_sec)
            if saved_sec > start_sec + 0.5 and out_cues_path.is_file():
                prior_cues = json.loads(out_cues_path.read_text(encoding="utf-8"))
                resume_from = max(start_sec, saved_sec - 0.5)
        except Exception:
            prior_cues = []
            resume_from = start_sec

    device, compute_type = _pick_device(vram_mb)
    cpu_threads = max(2, os.cpu_count() or 4)

    base_prog = min(95.0, 3.0 + ((resume_from - start_sec) / clip_dur) * 90.0)
    _emit(
        {
            "type": "status",
            "progress": round(base_prog, 1),
            "message": f"Đang nạp Whisper Large-v3-Turbo ({'GPU ' + compute_type if device == 'cuda' else 'CPU int8'})...",
        }
    )

    model, active_dev = _load_whisper_model(model_dir, device, compute_type, cpu_threads)
    dev_label = "GPU CUDA" if active_dev == "cuda" else "CPU"
    _emit(
        {
            "type": "status",
            "progress": round(min(95.0, base_prog + 3.0), 1),
            "message": f"Đang nhận diện giọng nói ({dev_label}, lọc khoảng lặng VAD)...",
        }
    )

    def _save_partial(cues_list: list[dict[str, Any]], next_sec: float) -> None:
        out_cues_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = out_cues_path.with_suffix(".json.tmp")
        tmp_c.write_text(json.dumps(cues_list, ensure_ascii=False), encoding="utf-8")
        tmp_c.replace(out_cues_path)
        tmp_k = ckpt_path.with_suffix(".json.tmp")
        tmp_k.write_text(json.dumps({"next_sec": round(next_sec, 3), "cues": len(cues_list)}), encoding="utf-8")
        tmp_k.replace(ckpt_path)

    def _run_transcribe(src_audio: str, offset_sec: float) -> list[dict[str, Any]]:
        segments, info = model.transcribe(
            src_audio,
            language=None if lang == "auto" else lang,
            task="translate" if task == "translate" else "transcribe",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            condition_on_previous_text=True,
        )
        span = max(1.0, clip_dur or float(getattr(info, "duration", 0.0) or 1.0))
        det_lang = getattr(info, "language", lang)
        cues = list(prior_cues)
        min_new_start = prior_cues[-1]["end"] - 0.15 if prior_cues else -1.0
        last_emit = 0.0
        new_count = 0
        for seg in segments:
            text = str(seg.text or "").strip()
            s_abs = round(max(0.0, offset_sec + float(seg.start)), 3)
            e_abs = round(max(s_abs + 0.1, offset_sec + float(seg.end)), 3)
            if text and s_abs >= min_new_start:
                cues.append({"start": s_abs, "end": e_abs, "text": text})
                new_count += 1
            pct = min(97.0, 6.0 + (max(0.0, e_abs - start_sec) / span) * 90.0)
            if new_count % 3 == 0:
                _save_partial(cues, e_abs)
            if pct - last_emit >= 1.5 or new_count % 3 == 0:
                last_emit = pct
                _emit(
                    {
                        "type": "progress",
                        "progress": round(pct, 1),
                        "cues": len(cues),
                        "message": f"Đang chép phụ đề ({dev_label} • {det_lang}): đã nhận {len(cues)} câu...",
                    }
                )
        return cues

    cues: list[dict[str, Any]] = []
    trimmed_window = resume_from > 0.0 or (total_dur > 0 and end_sec < total_dur - 0.15)
    if trimmed_window:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_wav = Path(tmp_dir) / "whisper_slice_16k.wav"
            ff_cmd = [ffmpeg_path, "-y", "-loglevel", "error", "-ss", f"{resume_from:.3f}"]
            if end_sec > resume_from:
                ff_cmd.extend(["-t", f"{end_sec - resume_from:.3f}"])
            ff_cmd.extend(["-i", input_path, "-vn", "-ac", "1", "-ar", "16000", str(tmp_wav)])
            proc = subprocess.run(ff_cmd, capture_output=True, text=True, **_hidden_kwargs())
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or "FFmpeg không trích xuất được đoạn âm thanh.")
            cues = _run_transcribe(str(tmp_wav), resume_from)
    else:
        try:
            cues = _run_transcribe(input_path, 0.0)
        except Exception:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_wav = Path(tmp_dir) / "whisper_16k.wav"
                proc = subprocess.run(
                    [ffmpeg_path, "-y", "-loglevel", "error", "-i", input_path, "-vn", "-ac", "1", "-ar", "16000", str(tmp_wav)],
                    capture_output=True,
                    text=True,
                    **_hidden_kwargs(),
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr.strip() or "FFmpeg không trích xuất được âm thanh.")
                cues = _run_transcribe(str(tmp_wav), 0.0)

    _save_partial(cues, end_sec or (cues[-1]["end"] if cues else 0.0))
    _emit({"type": "done", "progress": 99.0, "cues": len(cues), "message": f"Nhận diện xong {len(cues)} câu phụ đề"})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        run_whisper(Path(args.config))
        return 0
    except Exception as exc:
        _emit({"type": "error", "message": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
