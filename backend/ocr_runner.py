"""Standalone RapidOCR subtitle scanning runner (multi-worker, fast Det.limit_type=max)."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _register_dll_dirs() -> None:
    if sys.platform != "win32":
        return
    venv_sp = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    candidates: list[Path] = []
    nv_root = venv_sp / "nvidia"
    if nv_root.is_dir():
        candidates.extend(sorted(p for p in nv_root.glob("*/bin") if p.is_dir()))
    candidates.extend([venv_sp / "torch" / "lib", venv_sp / "openvino" / "libs"])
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
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
    except Exception:
        pass
    try:
        import openvino  # noqa: F401
    except Exception:
        pass


_register_dll_dirs()
from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

_ACTIVE_PROCS: set[subprocess.Popen[bytes]] = set()
_PROCS_LOCK = threading.Lock()


def _cleanup_procs() -> None:
    with _PROCS_LOCK:
        for p in list(_ACTIVE_PROCS):
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass


atexit.register(_cleanup_procs)


def _hidden_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        kwargs["startupinfo"] = si
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def _probe_video(ffprobe_path: str, video_path: str) -> tuple[int, int, float]:
    proc = subprocess.run(
        [
            ffprobe_path,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
            video_path,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        **_hidden_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFprobe không đọc được video: {proc.stderr.strip()}")
    info = json.loads(proc.stdout)
    streams = info.get("streams") or []
    if not streams:
        raise RuntimeError("File không có luồng Video để quét OCR.")
    w = int(streams[0].get("width") or 0)
    h = int(streams[0].get("height") or 0)
    dur = float((info.get("format") or {}).get("duration") or streams[0].get("duration") or 0.0)
    if w <= 0 or h <= 0 or dur <= 0:
        raise RuntimeError("Kích thước hoặc thời lượng video không hợp lệ.")
    return w, h, dur


def _has_cuda_ort() -> bool:
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _has_dml_ort() -> bool:
    try:
        import onnxruntime as ort

        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _verify_engine_provider(engine: RapidOCR, provider_name: str) -> bool:
    """Eagerly initialize Det/Rec ONNX sessions and verify `provider_name` is active on both."""
    try:
        det = engine._load_det_model()
        rec = engine._load_rec_model()
        det_provs = det.session.session.get_providers()
        rec_provs = rec.session.session.get_providers()
        return (provider_name in det_provs) and (provider_name in rec_provs)
    except Exception:
        return False


def _verify_engine_cuda(engine: RapidOCR) -> bool:
    """Eagerly initialize Det/Rec ONNX sessions and verify CUDAExecutionProvider is actually active."""
    return _verify_engine_provider(engine, "CUDAExecutionProvider")


def _pick_num_workers(
    scan_dur: float,
    cpu_cores: int,
    using_cuda: bool,
    vram_mb: int = 0,
    using_dml: bool = False,
) -> int:
    if using_cuda:
        if (vram_mb >= 6000 or vram_mb == 0) and cpu_cores >= 6 and scan_dur >= 90.0:
            return 4
        return 2 if scan_dur >= 25.0 else 1
    if using_dml:
        # DmlExecutionProvider shares a single DX12 device queue; 1 worker avoids concurrent DML crashes
        return 1
    if scan_dur >= 90.0:
        return min(8, max(2, cpu_cores // 2))
    if scan_dur >= 35.0:
        return 2
    return 1


def _build_ocr_engine(
    lang: str,
    models_dir: str,
    conf_threshold: float,
    intra_threads: int = 2,
    allow_cuda: bool = True,
    allow_dml: bool = False,
) -> RapidOCR:
    # Det.limit_type="max" prevents 7.6x upscaling of cropped subtitle strips (30x+ speedup on CPU)
    # Note: Keep CPUExecutionProvider on non-GPU systems because dynamic Rec widths recompile OpenVINO (2x slower).
    v6_langs = {"ch", "chinese_cht", "en", "vi", "japan", "fr", "de", "es"}
    use_cuda = allow_cuda and _has_cuda_ort()
    use_dml = (not use_cuda) and allow_dml and _has_dml_ort()
    params: dict[str, Any] = {
        "Global.model_root_dir": models_dir,
        "Global.use_cls": False,
        "Global.log_level": "error",
        "Global.text_score": conf_threshold,
        "EngineConfig.onnxruntime.use_cuda": use_cuda,
        "EngineConfig.onnxruntime.use_dml": use_dml,
        "EngineConfig.onnxruntime.enable_cpu_mem_arena": not (use_cuda or use_dml),
        "EngineConfig.onnxruntime.intra_op_num_threads": intra_threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.MOBILE,
        "Det.limit_type": "max",
        "Det.limit_side_len": 512,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
    }
    if use_cuda:
        # HEURISTIC avoids cuDNN EXHAUSTIVE benchmarking stalls on variable-width subtitle boxes
        params["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] = "HEURISTIC"
    if lang in v6_langs:
        params.update(
            {
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_type": ModelType.SMALL,
                "Rec.lang_type": lang,
            }
        )
    else:
        params.update(
            {
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.lang_type": "latin" if lang == "latin" else lang,
            }
        )

    def _init_rapidocr(p: dict[str, Any], dml_mode: bool) -> RapidOCR:
        eng = RapidOCR(params=p)
        if dml_mode:
            from omegaconf import OmegaConf

            OmegaConf.set_struct(eng.cfg, False)
            eng.cfg.EngineConfig.onnxruntime.dml_ep_cfg = None
        return eng

    try:
        return _init_rapidocr(params, use_dml)
    except Exception:
        if use_cuda or use_dml:
            params["EngineConfig.onnxruntime.use_cuda"] = False
            params["EngineConfig.onnxruntime.use_dml"] = False
            params["EngineConfig.onnxruntime.enable_cpu_mem_arena"] = True
            return _init_rapidocr(params, False)
        raise


def _extract_sorted_text(res: Any, conf_threshold: float) -> tuple[str, float]:
    if not res or not getattr(res, "txts", None):
        return "", 0.0
    txts = list(res.txts or [])
    scores = list(res.scores or [])
    boxes = list(res.boxes) if getattr(res, "boxes", None) is not None else []

    items: list[tuple[float, float, float, str, float]] = []
    for idx, txt in enumerate(txts):
        clean = str(txt).strip()
        if not clean:
            continue
        sc = float(scores[idx]) if idx < len(scores) else 0.0
        if sc < conf_threshold:
            continue
        y_center = float(idx * 20)
        box_h = 20.0
        x_left = float(idx)
        if idx < len(boxes):
            try:
                pts = boxes[idx]
                ys = [float(p[1]) for p in pts]
                xs = [float(p[0]) for p in pts]
                y_center = (min(ys) + max(ys)) / 2.0
                box_h = max(10.0, max(ys) - min(ys))
                x_left = min(xs)
            except Exception:
                pass
        items.append((y_center, box_h, x_left, clean, sc))

    if not items:
        return "", 0.0

    items.sort(key=lambda t: t[0])
    line_groups: list[list[tuple[float, float, float, str, float]]] = []
    for item in items:
        yc, _, _, _, _ = item
        if line_groups:
            prev_group = line_groups[-1]
            avg_y = sum(g[0] for g in prev_group) / len(prev_group)
            avg_h = sum(g[1] for g in prev_group) / len(prev_group)
            if abs(yc - avg_y) <= max(14.0, avg_h * 0.55):
                prev_group.append(item)
                continue
        line_groups.append([item])

    lines: list[str] = []
    for group in line_groups:
        group.sort(key=lambda t: t[2])
        lines.append(" ".join(g[3] for g in group))

    avg_score = sum(x[4] for x in items) / len(items)
    return "\n".join(lines).strip(), round(avg_score, 4)


_EMIT_LOCK = threading.Lock()


def _emit(payload: dict[str, Any]) -> None:
    with _EMIT_LOCK:
        print(json.dumps(payload, ensure_ascii=False), flush=True)


def _scan_segment(
    seg_start: float,
    seg_dur: float,
    video_path: str,
    ffmpeg_path: str,
    cw: int,
    ch: int,
    cx: int,
    cy: int,
    ocr_w: int,
    ocr_h: int,
    sample_fps: float,
    conf_threshold: float,
    ocr_engine: RapidOCR,
    use_skip_noref: bool,
    progress_cb: Any,
    ffmpeg_threads: int = 0,
) -> list[dict[str, Any]]:
    vf = f"crop={cw}:{ch}:{cx}:{cy},fps={sample_fps},scale={ocr_w}:{ocr_h}:flags=bilinear"
    cmd = [ffmpeg_path, "-v", "error"]
    if use_skip_noref:
        cmd.extend(["-skip_frame", "noref"])
    cmd.extend(
        [
            "-threads",
            str(max(0, ffmpeg_threads)),
            "-ss",
            f"{seg_start:.3f}",
            "-t",
            f"{seg_dur:.3f}",
            "-i",
            video_path,
            "-an",
            "-sn",
            "-dn",
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
    )

    frame_bytes = ocr_w * ocr_h * 3
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=max(1024 * 1024, frame_bytes * 4),
        **_hidden_kwargs(),
    )
    with _PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)

    observations: list[dict[str, Any]] = []
    prev_thumb: np.ndarray | None = None
    prev_text = ""
    prev_score = 0.0
    frames_since_ocr = 0
    max_skip_frames = max(4, int(round(sample_fps * 8.0)))
    frame_idx = 0
    ocr_calls = 0

    try:
        assert proc.stdout is not None
        while True:
            buf = bytearray()
            while len(buf) < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
            if len(buf) < frame_bytes:
                break

            t_sec = round(seg_start + frame_idx / sample_fps, 3)
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((ocr_h, ocr_w, 3))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            thumb = cv2.resize(gray, (160, 32), interpolation=cv2.INTER_AREA)

            need_ocr = False
            if prev_thumb is None or frames_since_ocr >= max_skip_frames:
                need_ocr = True
            else:
                diff_mean = float(np.mean(cv2.absdiff(thumb, prev_thumb)))
                bright_curr = thumb > 175
                bright_prev = prev_thumb > 175
                bright_delta = float(np.mean(bright_curr ^ bright_prev))
                if diff_mean >= 4.2 or bright_delta >= 0.015:
                    need_ocr = True

            if need_ocr:
                if float(np.std(thumb)) < 5.0:
                    text, score = "", 0.0
                else:
                    res = ocr_engine(frame)
                    ocr_calls += 1
                    text, score = _extract_sorted_text(res, conf_threshold)
                prev_thumb = thumb
                prev_text = text
                prev_score = score
                frames_since_ocr = 0
            else:
                text = prev_text
                score = prev_score
                frames_since_ocr += 1

            if text:
                observations.append({"t": t_sec, "text": text, "score": score})

            frame_idx += 1
            if frame_idx % 8 == 0:
                progress_cb(8, ocr_calls, len(observations))
                ocr_calls = 0

        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
        rem_frames = frame_idx % 8
        if rem_frames or ocr_calls:
            progress_cb(rem_frames, ocr_calls, len(observations))
        if rc != 0 and frame_idx == 0:
            if use_skip_noref:
                return _scan_segment(
                    seg_start, seg_dur, video_path, ffmpeg_path,
                    cw, ch, cx, cy, ocr_w, ocr_h, sample_fps,
                    conf_threshold, ocr_engine, False, progress_cb, ffmpeg_threads,
                )
            raise RuntimeError(stderr_bytes.decode("utf-8", errors="replace").strip()[-350:] or "FFmpeg giải mã thất bại.")
    finally:
        with _PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    return observations


def run_ocr(cfg_path: Path) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    video_path = str(cfg["video_path"])
    ffmpeg_path = str(cfg["ffmpeg_path"])
    ffprobe_path = str(cfg["ffprobe_path"])
    models_dir = str(cfg["models_dir"])
    out_obs_path = Path(cfg["observations_path"])

    roi = cfg.get("roi") or {}
    x_pct = max(0.0, min(98.0, float(roi.get("xPct", 8.0)))) / 100.0
    y_pct = max(0.0, min(98.0, float(roi.get("yPct", 75.0)))) / 100.0
    w_pct = max(2.0, min(100.0 - x_pct * 100.0, float(roi.get("widthPct", 84.0)))) / 100.0
    h_pct = max(2.0, min(100.0 - y_pct * 100.0, float(roi.get("heightPct", 18.0)))) / 100.0

    lang = str(cfg.get("lang") or "ch")
    sample_fps = max(0.5, min(10.0, float(cfg.get("sample_fps") or 2.0)))
    conf_threshold = max(0.25, min(0.95, float(cfg.get("conf_threshold") or 0.55)))

    vw, vh, total_dur = _probe_video(ffprobe_path, video_path)
    start_sec = max(0.0, float(cfg.get("start_sec") or 0.0))
    end_sec = float(cfg.get("end_sec") or total_dur)
    if end_sec <= start_sec or end_sec > total_dur:
        end_sec = total_dur
    scan_dur = max(0.2, end_sec - start_sec)
    expected_frames = max(1, int(round(scan_dur * sample_fps)))

    cx = max(0, min(vw - 32, int(round(vw * x_pct)) // 2 * 2))
    cy = max(0, min(vh - 16, int(round(vh * y_pct)) // 2 * 2))
    cw = max(32, min(vw - cx, int(round(vw * w_pct)) // 2 * 2))
    ch = max(16, min(vh - cy, int(round(vh * h_pct)) // 2 * 2))

    # Keep OCR crop height ~96-140px and width <= 960px for optimal speed + sharpness
    ocr_w = cw
    ocr_h = ch
    if ocr_h < 96:
        scale_f = min(2.5, 104.0 / max(1, ocr_h))
        ocr_w = int(round(ocr_w * scale_f)) // 2 * 2
        ocr_h = int(round(ocr_h * scale_f)) // 2 * 2
    if ocr_w > 960:
        ratio = 960.0 / ocr_w
        ocr_w = 960
        ocr_h = max(32, int(round(ocr_h * ratio)) // 2 * 2)

    try:
        cv2.setNumThreads(1)
    except Exception:
        pass

    cpu_cores = os.cpu_count() or 4
    vram_mb = int(cfg.get("vram_mb") or 0)
    has_cuda = _has_cuda_ort()
    has_dml = (not has_cuda) and _has_dml_ort()
    est_workers = _pick_num_workers(scan_dur, cpu_cores, has_cuda, vram_mb, has_dml)
    init_threads = max(1, min(4, cpu_cores // est_workers))

    _emit({"type": "status", "progress": 2.0, "message": "Đang nạp mô hình RapidOCR..."})
    try:
        first_engine = _build_ocr_engine(
            lang, models_dir, conf_threshold, init_threads, allow_cuda=has_cuda, allow_dml=has_dml
        )
    except Exception:
        first_engine = _build_ocr_engine(
            lang, models_dir, conf_threshold, init_threads, allow_cuda=False, allow_dml=False
        )
        has_cuda = False
        has_dml = False

    using_cuda = has_cuda and _verify_engine_provider(first_engine, "CUDAExecutionProvider")
    using_dml = (not using_cuda) and has_dml and _verify_engine_provider(first_engine, "DmlExecutionProvider")
    num_workers = _pick_num_workers(scan_dur, cpu_cores, using_cuda, vram_mb, using_dml)
    threads_per_worker = max(1, min(4, cpu_cores // num_workers))
    ffmpeg_threads = max(2, cpu_cores // num_workers)

    def _build_worker_engine(_: int) -> RapidOCR:
        try:
            eng = _build_ocr_engine(
                lang, models_dir, conf_threshold, threads_per_worker, allow_cuda=using_cuda, allow_dml=using_dml
            )
        except Exception:
            eng = _build_ocr_engine(
                lang, models_dir, conf_threshold, threads_per_worker, allow_cuda=False, allow_dml=False
            )
        try:
            eng._load_det_model()
            eng._load_rec_model()
        except Exception:
            pass
        return eng

    engines = [first_engine]
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers - 1) as init_pool:
            engines.extend(init_pool.map(_build_worker_engine, range(num_workers - 1)))

    dev_label = "GPU CUDA" if using_cuda else ("GPU DirectML" if using_dml else "CPU")
    _emit(
        {
            "type": "status",
            "progress": 5.0,
            "message": f"Đang quét ({dev_label} • {cw}x{ch}) ở {sample_fps:.1f} fps với {num_workers} luồng song song...",
        }
    )

    progress_lock = threading.Lock()
    ckpt_path = Path(cfg["checkpoint_path"]) if cfg.get("checkpoint_path") else out_obs_path.with_name("ocr_checkpoint.json")
    all_observations: list[dict[str, Any]] = []
    resume_from = start_sec
    base_scanned = 0
    base_ocr_calls = 0

    if ckpt_path.is_file():
        try:
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            saved_next = float(ckpt.get("next_sec") or start_sec)
            if start_sec < saved_next <= end_sec:
                resume_from = saved_next
                base_scanned = int(ckpt.get("scanned") or 0)
                base_ocr_calls = int(ckpt.get("ocr_calls") or 0)
                if out_obs_path.is_file():
                    all_observations = json.loads(out_obs_path.read_text(encoding="utf-8"))
        except Exception:
            all_observations = []
            resume_from = start_sec
            base_scanned = 0
            base_ocr_calls = 0

    stats = {"scanned": base_scanned, "ocr_calls": base_ocr_calls}

    def on_progress(d_frames: int, d_ocr: int, _obs: int) -> None:
        with progress_lock:
            stats["scanned"] += d_frames
            stats["ocr_calls"] += d_ocr
            sc = stats["scanned"]
            oc = stats["ocr_calls"]
            pct = min(96.0, 5.0 + (sc / expected_frames) * 90.0)
            _emit(
                {
                    "type": "progress",
                    "progress": round(pct, 1),
                    "scanned": sc,
                    "total_frames": expected_frames,
                    "ocr_calls": oc,
                    "message": f"Đang quét OCR ({dev_label} • {num_workers} luồng): {sc}/{expected_frames} khung ({oc} lần nhận diện)...",
                }
            )

    # Checkpoint every 150-300s block (minimizes FFmpeg seek/respawn overhead while keeping Pause/Resume safe)
    block_size = 300.0 if scan_dur > 600.0 else (150.0 if scan_dur > 180.0 else scan_dur)
    cur_start = resume_from
    while cur_start < end_sec - 0.05:
        cur_end = min(end_sec, cur_start + block_size)
        cur_dur = max(0.2, cur_end - cur_start)
        block_obs: list[dict[str, Any]] = []

        if num_workers == 1 or cur_dur < 10.0:
            block_obs = _scan_segment(
                cur_start, cur_dur, video_path, ffmpeg_path,
                cw, ch, cx, cy, ocr_w, ocr_h, sample_fps,
                conf_threshold, engines[0], True, on_progress, ffmpeg_threads,
            )
        else:
            slice_dur = cur_dur / num_workers
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                futures = [
                    pool.submit(
                        _scan_segment,
                        cur_start + i * slice_dur,
                        slice_dur if i < num_workers - 1 else max(0.2, cur_end - (cur_start + i * slice_dur)),
                        video_path,
                        ffmpeg_path,
                        cw, ch, cx, cy, ocr_w, ocr_h,
                        sample_fps,
                        conf_threshold,
                        engines[i],
                        True,
                        on_progress,
                        ffmpeg_threads,
                    )
                    for i in range(num_workers)
                ]
                for fut in futures:
                    block_obs.extend(fut.result())

        all_observations.extend(block_obs)
        all_observations.sort(key=lambda o: float(o["t"]))
        out_obs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_obs = out_obs_path.with_suffix(".json.tmp")
        tmp_obs.write_text(json.dumps(all_observations, ensure_ascii=False), encoding="utf-8")
        tmp_obs.replace(out_obs_path)
        tmp_ckpt = ckpt_path.with_suffix(".json.tmp")
        tmp_ckpt.write_text(
            json.dumps({"next_sec": round(cur_end, 3), "scanned": stats["scanned"], "ocr_calls": stats["ocr_calls"]}),
            encoding="utf-8",
        )
        tmp_ckpt.replace(ckpt_path)
        cur_start = cur_end
    _emit(
        {
            "type": "done",
            "progress": 98.0,
            "scanned": stats["scanned"],
            "total_frames": expected_frames,
            "ocr_calls": stats["ocr_calls"],
            "obs_count": len(all_observations),
            "message": f"Hoàn tất quét {stats['scanned']} khung ({stats['ocr_calls']} lần OCR), đang tổng hợp .SRT...",
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="EditKhmer Video Subtitle OCR Runner")
    parser.add_argument("--config", required=True, help="Path to OCR job config JSON")
    args = parser.parse_args()
    try:
        run_ocr(Path(args.config))
    except Exception as exc:
        _emit({"type": "error", "message": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()
