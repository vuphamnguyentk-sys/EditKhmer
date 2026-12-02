"""Core unit tests for VocalForge chunking, export builder, and API endpoints."""

from __future__ import annotations

import unittest

from backend.audio_engine import build_export_command
from backend.demucs_worker import compute_chunks


class TestVocalForgeCore(unittest.TestCase):
    def test_compute_chunks_9_hours_exact_coverage(self) -> None:
        total = 9 * 3600.0  # 32,400 seconds (9 hours)
        chunks = compute_chunks(total, chunk_duration=300.0, overlap=4.0)

        self.assertEqual(len(chunks), 108)
        self.assertEqual(chunks[0].core_start, 0.0)
        self.assertEqual(chunks[0].extract_start, 0.0)
        self.assertEqual(chunks[0].trim_offset, 0.0)
        self.assertEqual(chunks[0].extract_end, 304.0)

        # Middle chunk has 4s overlap on both sides
        mid = chunks[50]
        self.assertEqual(mid.trim_offset, 4.0)
        self.assertEqual(mid.extract_start, mid.core_start - 4.0)
        self.assertEqual(mid.extract_end, mid.core_end + 4.0)

        # Last chunk ends exactly at 9 hours
        last = chunks[-1]
        self.assertEqual(last.core_end, total)
        self.assertEqual(last.extract_end, total)

        # Contiguous, non-overlapping cores sum to exact total duration
        covered = 0.0
        for i, c in enumerate(chunks):
            self.assertAlmostEqual(c.core_start, covered, places=4)
            covered += c.core_duration
            self.assertEqual(c.index, i)
        self.assertAlmostEqual(covered, total, places=4)

    def test_compute_chunks_short_file(self) -> None:
        chunks = compute_chunks(42.5, chunk_duration=300.0, overlap=4.0)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].core_start, 0.0)
        self.assertEqual(chunks[0].core_end, 42.5)
        self.assertEqual(chunks[0].trim_offset, 0.0)

    def test_build_export_command_multitrack(self) -> None:
        clips = [
            {
                "path": "/tmp/vocals.mp3",
                "startTime": 0.0,
                "trimStart": 10.0,
                "trimEnd": 70.0,
                "volume": 1.2,
                "fadeIn": 1.5,
                "fadeOut": 2.0,
            },
            {
                "path": "/tmp/bgm.mp3",
                "startTime": 5.5,
                "trimStart": 0.0,
                "trimEnd": 120.0,
                "volume": 0.6,
                "fadeIn": 0.0,
                "fadeOut": 3.0,
            },
        ]
        cmd, total_dur = build_export_command(clips, "/tmp/out.mp3", "mp3", "ffmpeg")
        self.assertAlmostEqual(total_dur, 125.5, places=3)
        fc_idx = cmd.index("-filter_complex")
        fc = cmd[fc_idx + 1]
        self.assertIn("atrim=start=10.0000:end=70.0000", fc)
        self.assertIn("afade=t=in:st=0:d=1.5000", fc)
        self.assertIn("adelay=5500|5500", fc)
        self.assertIn("amix=inputs=2:duration=longest:dropout_transition=0:normalize=0", fc)
        self.assertIn("libmp3lame", cmd)

    def test_parse_srt_and_txt(self) -> None:
        from backend.tts_worker import parse_srt, parse_txt

        srt = (
            "1\n"
            "00:00:01,500 --> 00:00:04,250\n"
            "<i>Xin chào</i> các bạn.\n\n"
            "2\n"
            "01:02:03,000 --> 01:02:06,500\n"
            "Đây là câu thứ hai\ntrên hai dòng.\n"
        )
        cues = parse_srt(srt)
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0]["start"], 1.5, places=3)
        self.assertAlmostEqual(cues[0]["end"], 4.25, places=3)
        self.assertEqual(cues[0]["text"], "Xin chào các bạn.")
        self.assertAlmostEqual(cues[1]["start"], 3723.0, places=3)
        self.assertEqual(cues[1]["text"], "Đây là câu thứ hai trên hai dòng.")

        txt = "Đoạn một rất ngắn.\n\n" + ("Câu dài lặp lại nhiều lần. " * 25)
        segs = parse_txt(txt, max_chars=200)
        self.assertGreaterEqual(len(segs), 3)
        self.assertEqual(segs[0]["text"], "Đoạn một rất ngắn.")
        for seg in segs:
            self.assertLessEqual(len(seg["text"]), 200)

    def test_khmer_tts_voices_and_splitting(self) -> None:
        from backend.tts_worker import TTSJob, TTS_VOICES, build_atempo_chain, clean_tts_text, parse_srt, parse_txt

        voice_ids = {v["id"] for v in TTS_VOICES}
        self.assertIn("km-KH-SreymomNeural", voice_ids)
        self.assertIn("km-KH-PisethNeural", voice_ids)
        self.assertEqual(clean_tts_text("សួស្តី\u200b\u200c  បង\n"), "សួស្តី បង")
        self.assertEqual(build_atempo_chain(2.6), "atempo=2.0,atempo=1.3000")
        self.assertGreaterEqual(TTSJob(id="t", source_name="a.srt", mode="srt").max_speed, 4.0)
        parsed = parse_srt("1\n00:00:01,000 --> 00:00:03,000\nសួស្តី\u200bលោក!\n")
        self.assertEqual(parsed[0]["text"], "សួស្តី លោក!")

        khmer_long = "សួស្តីអ្នកទាំងអស់គ្នា នេះជាការសាកល្បងអានភាសាខ្មែរ។" * 12
        segs = parse_txt(khmer_long, max_chars=120)
        self.assertGreaterEqual(len(segs), 3)
        for seg in segs:
            self.assertLessEqual(len(seg["text"]), 120)
            self.assertTrue(seg["text"].endswith("។"))

    def test_video_export_timed_overlays_and_routes(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from backend.audio_engine import ExportManager
        from backend.server import app

        captured: dict[str, object] = {}

        class _FakeThread:
            def __init__(self, target=None, args=(), daemon=True):
                captured["args"] = args
            def start(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "video.mp4"
            vid.write_bytes(b"fake")
            logo = Path(tmp) / "logo.png"
            logo.write_bytes(b"fake")
            out = Path(tmp) / "out.mp4"

            mgr = ExportManager()
            with patch("backend.audio_engine.get_ffmpeg_path", return_value=Path("ffmpeg")), \
                 patch("backend.audio_engine._detect_best_video_encoder", return_value=("CPU", ["-c:v", "libx264"])), \
                 patch("backend.audio_engine.probe_duration", return_value=60.0), \
                 patch("backend.audio_engine.threading.Thread", _FakeThread):
                mgr.start_video_export(
                    clips=[{"path": str(vid), "startTime": 0, "trimStart": 0, "trimEnd": 30, "volume": 1.0, "fadeIn": 0, "fadeOut": 0}],
                    video_source_path=str(vid),
                    output_path=str(out),
                    aspect_ratio="16:9",
                    overlays=[
                        {"type": "image", "path": str(logo), "xPct": 70, "yPct": 5, "widthPct": 20, "heightPct": 15, "opacity": 1.0, "startTime": 10.0, "endTime": 15.0},
                        {"type": "blur", "xPct": 10, "yPct": 80, "widthPct": 60, "heightPct": 12, "opacity": 0.85, "startTime": 20.0, "endTime": 25.0},
                    ],
                )
            cmd = captured["args"][1]
            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("enable='between(t,10.000,15.000)'", fc)
            self.assertIn("enable='between(t,20.000,25.000)'", fc)
            self.assertIn("boxblur=", fc)
            self.assertIn("-filter_complex_threads", cmd)

        client = TestClient(app)
        for route in (
            "/",
            "/styles.css",
            "/app.js",
            "/api/env",
            "/api/jobs",
            "/api/tts/voices",
            "/api/tts/jobs",
            "/api/ocr/languages",
            "/api/ocr/jobs",
            "/api/whisper/languages",
            "/api/whisper/jobs",
            "/api/project/state",
            "/api/update/check",
        ):
            resp = client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route failed: {route}")

        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "long_3h.mp4"
            vid.write_bytes(b"fake")
            with patch("backend.audio_engine.probe_duration", return_value=10800.0):
                probe_resp = client.get(f"/api/audio/probe?path={vid}")
                self.assertEqual(probe_resp.status_code, 200)
                pdata = probe_resp.json()
                self.assertEqual(pdata["duration"], 10800.0)
                self.assertEqual(pdata["name"], "long_3h.mp4")

    def test_ocr_merge_observations_and_srt_export(self) -> None:
        from backend.ocr_worker import cues_to_srt, format_srt_timestamp, merge_ocr_observations

        self.assertEqual(format_srt_timestamp(3723.456), "01:02:03,456")

        obs = [
            {"t": 1.0, "text": "Xin chào mọi người", "score": 0.91},
            {"t": 1.5, "text": "Xin chào moi người", "score": 0.88},  # minor flicker
            {"t": 2.0, "text": "Xin chào mọi người", "score": 0.97},
            {"t": 2.5, "text": "||", "score": 0.6},  # noise punctuation
            {"t": 4.0, "text": "Hôm nay trời đẹp quá", "score": 0.95},
            {"t": 4.5, "text": "Hôm nay trời đẹp quá", "score": 0.96},
        ]
        cues = merge_ocr_observations(obs, sample_fps=2.0)
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0]["start"], 1.0, places=2)
        self.assertAlmostEqual(cues[0]["end"], 2.5, places=2)
        self.assertEqual(cues[0]["text"], "Xin chào mọi người")
        self.assertAlmostEqual(cues[1]["start"], 4.0, places=2)
        self.assertEqual(cues[1]["text"], "Hôm nay trời đẹp quá")

        srt = cues_to_srt(cues)
        self.assertIn("00:00:01,000 --> 00:00:02,500", srt)
        self.assertIn("Hôm nay trời đẹp quá", srt)

    def test_video_export_timeline_cuts_mosaic_and_deep_seek(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from backend.audio_engine import ExportManager

        cmd, total_dur = build_export_command(
            [{"path": "/tmp/9h.mp3", "startTime": 0.0, "trimStart": 3600.0, "trimEnd": 3660.0, "volume": 1.0}],
            "/tmp/deep.mp3",
            "mp3",
            "ffmpeg",
        )
        self.assertAlmostEqual(total_dur, 60.0, places=2)
        self.assertIn("-ss", cmd)
        self.assertIn("3599.5000", cmd)

        captured: dict[str, object] = {}

        class _FakeThread:
            def __init__(self, target=None, args=(), daemon=True):
                captured["args"] = args
            def start(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "movie.mp4"
            vid.write_bytes(b"fake")
            srt = Path(tmp) / "subs.srt"
            srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nTest Sub\n", encoding="utf-8")
            out = Path(tmp) / "out.mp4"

            mgr = ExportManager()
            with patch("backend.audio_engine.get_ffmpeg_path", return_value=Path("ffmpeg")), \
                 patch("backend.audio_engine._detect_best_video_encoder", return_value=("CPU", ["-c:v", "libx264"])), \
                 patch("backend.audio_engine.probe_duration", return_value=120.0), \
                 patch("backend.audio_engine.probe_video_info", return_value={"width": 1920, "height": 1080, "fps": 30.0}), \
                 patch("backend.audio_engine.threading.Thread", _FakeThread):
                mgr.start_video_export(
                    clips=[{"path": str(vid), "startTime": 2.0, "trimStart": 10.0, "trimEnd": 20.0, "volume": 1.0}],
                    video_source_path=str(vid),
                    output_path=str(out),
                    overlays=[{"type": "mosaic", "xPct": 10, "yPct": 80, "widthPct": 50, "heightPct": 12, "opacity": 0.8}],
                    video_clips=[
                        {"path": str(vid), "startTime": 2.0, "trimStart": 10.0, "trimEnd": 20.0},
                        {"path": str(vid), "startTime": 14.0, "trimStart": 50.0, "trimEnd": 60.0},
                    ],
                    subtitle_srt_path=str(srt),
                )
            vcmd = captured["args"][1]
            vfc = vcmd[vcmd.index("-filter_complex") + 1]
            self.assertIn("concat=n=", vfc)
            self.assertIn("color=c=black", vfc)
            self.assertIn("subtitles=", vfc)
            self.assertIn("scale=w=960:h=128:flags=neighbor", vfc)

    def test_mdx_model_routing_and_cpu_vendor(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from backend.config import detect_cpu_vendor
        from backend.demucs_worker import DemucsManager

        self.assertIn(detect_cpu_vendor(), ("intel", "amd", "other"))

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "sample.wav"
            wav.write_bytes(b"fake")
            mgr = DemucsManager()
            with patch("backend.demucs_worker.probe_duration", return_value=45.0), \
                 patch.object(mgr, "start_or_resume", return_value=True):
                j2 = mgr.create_job(str(wav), model="mdx_vocal", stems="2stems")
                self.assertEqual(j2["model"], "mdx_vocal")
                j4 = mgr.create_job(str(wav), model="mdx_vocal", stems="4stems")
                self.assertEqual(j4["model"], "htdemucs")

                # Trimmed clip separation should compute total_duration from [start_sec, end_sec] only
                j_trim = mgr.create_job(
                    str(wav),
                    model="mdx_vocal",
                    stems="2stems",
                    start_sec=10.0,
                    end_sec=28.5,
                    timeline_start=4.0,
                )
                self.assertEqual(j_trim["start_sec"], 10.0)
                self.assertEqual(j_trim["end_sec"], 28.5)
                self.assertEqual(j_trim["timeline_start"], 4.0)
                self.assertEqual(j_trim["total_duration"], 18.5)

    def test_whisper_worker_and_env_separation(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from backend.server import app
        from backend.whisper_worker import WHISPER_LANGUAGES, WhisperManager

        lang_ids = {l["id"] for l in WHISPER_LANGUAGES}
        self.assertIn("auto", lang_ids)
        self.assertIn("zh", lang_ids)
        self.assertIn("km", lang_ids)

        client = TestClient(app)
        env = client.get("/api/env").json()
        self.assertIn("whisper_ready", env)
        self.assertIn("whisper_runtime", env["components"])

        w_langs = client.get("/api/whisper/languages").json()["languages"]
        self.assertGreaterEqual(len(w_langs), 10)
        mgr = WhisperManager()
        self.assertIsInstance(mgr.list_jobs(), list)

        # Verify Pause/Resume API routes respond cleanly for OCR and Whisper
        self.assertEqual(client.post("/api/ocr/jobs/nonexistent/pause").json()["ok"], False)
        self.assertEqual(client.post("/api/ocr/jobs/nonexistent/resume").json()["ok"], False)
        self.assertEqual(client.post("/api/whisper/jobs/nonexistent/pause").json()["ok"], False)
        self.assertEqual(client.post("/api/whisper/jobs/nonexistent/resume").json()["ok"], False)

        # Verify timeline_start / trimmed start_sec..end_sec shift on OCR & Whisper
        from backend.ocr_worker import OCRManager
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "clip.mp4"
            vid.write_bytes(b"fake")
            om = OCRManager()
            with patch("backend.ocr_worker.probe_duration", return_value=600.0), \
                 patch.object(om, "_worker", return_value=None):
                oj = om.create_job(str(vid), start_sec=120.0, end_sec=240.0, timeline_start=5.0)
                self.assertEqual(oj["start_sec"], 120.0)
                self.assertEqual(oj["end_sec"], 240.0)
                self.assertEqual(oj["timeline_start"], 5.0)

    def test_ass_subtitle_styles_and_drag_position(self) -> None:
        from backend.ocr_worker import cues_to_ass

        cues = [{"start": 1.0, "end": 3.5, "text": "Xin chào\nសួស្តី"}]
        # Outline yellow text + black border dragged to top-ish (posX=40, posY=22)
        ass_txt = cues_to_ass(
            cues,
            style={
                "fontFamily": "Segoe UI",
                "fontSize": 28,
                "bold": True,
                "italic": True,
                "underline": True,
                "textColor": "#fde047",
                "outlineColor": "#000000",
                "outlineWidth": 4,
                "bgEnabled": False,
                "posX": 40,
                "posY": 22,
            },
            play_res_x=1280,
            play_res_y=720,
        )
        self.assertIn("Style: Default,Segoe UI,28,&H0047E0FD", ass_txt)
        self.assertIn(",-1,-1,-1,0,", ass_txt)
        self.assertIn(",1,4,", ass_txt)
        self.assertIn(r"{\an5\pos(512,158)}Xin chào\Nសួស្តី", ass_txt)

        # CapCut yellow pill bubble (BorderStyle=3)
        ass_box = cues_to_ass(
            cues,
            style={
                "bgEnabled": True,
                "bgColor": "#facc15",
                "bgOpacity": 1.0,
                "textColor": "#111111",
                "posX": 50,
                "posY": 85,
            },
            play_res_x=405,
            play_res_y=720,
        )
        self.assertIn("PlayResX: 405", ass_box)
        self.assertIn(",3,", ass_box)
        self.assertIn("&H0015CCFA", ass_box)

        # Narrow boxWidthPct wraps into multiple ASS lines; wide boxWidthPct keeps single line
        long_cue = [{"start": 0.0, "end": 3.0, "text": "Day la mot cau phu de rat dai de kiem tra xuong dong tu dong"}]
        ass_narrow = cues_to_ass(long_cue, style={"fontSize": 28, "boxWidthPct": 24}, play_res_x=1280, play_res_y=720)
        ass_wide = cues_to_ass(long_cue, style={"fontSize": 28, "boxWidthPct": 96}, play_res_x=1280, play_res_y=720)
        self.assertIn(r"\N", ass_narrow.split("Dialogue:")[1])
        self.assertNotIn(r"\N", ass_wide.split("Dialogue:")[1])

    def test_portable_venv_repair_and_installer_resilience(self) -> None:
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from backend import config as cfg
        from backend.installer import EnvironmentInstaller

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = root / "runtime"
            venv = rt / "venv"
            base_dir = rt / "python" / "cpython-3.11.18-windows-x86_64-none"
            (venv / "Scripts").mkdir(parents=True)
            base_dir.mkdir(parents=True)
            py_name = "python.exe" if cfg.IS_WINDOWS else "python3"
            (base_dir / py_name).write_bytes(b"fake")
            (venv / "Scripts" / ("python.exe" if cfg.IS_WINDOWS else "python")).write_bytes(b"fake")
            # Simulate moved folder: pyvenv.cfg still points to non-existent old path
            (venv / "pyvenv.cfg").write_text(f"home = {root / 'OLD_PATH'}\n", encoding="utf-8")

            with patch.object(cfg, "RUNTIME_DIR", rt), \
                 patch.object(cfg, "VENV_DIR", venv), \
                 patch("backend.config.subprocess.run", return_value=SimpleNamespace(returncode=0)) as mock_run:
                self.assertTrue(cfg.repair_portable_venv())
                mock_run.assert_called_once()
                cmd = mock_run.call_args.args[0]
                self.assertIn("--upgrade", cmd)
                self.assertIn(str(venv), cmd)

            # Verify installer recreates broken venv with --managed-python --clear --relocatable
            inst = EnvironmentInstaller()
            calls: list[list[str]] = []

            def _fake_stream(cmd, env, label, **kwargs):
                calls.append(list(cmd))

            with patch("backend.installer.VENV_DIR", venv), \
                 patch("backend.installer.RUNTIME_DIR", rt), \
                 patch.object(inst, "_install_ffmpeg"), \
                 patch.object(inst, "_install_uv", return_value=root / "uv.exe"), \
                 patch.object(inst, "_is_ai_python_working", return_value=False), \
                 patch.object(inst, "_run_hidden_streamed", side_effect=_fake_stream), \
                 patch("backend.installer.get_ai_python_path", return_value=venv / "Scripts" / "python.exe"):
                inst._run_install(force_cpu=True, mode="ocr_only")
            venv_cmd = next(c for c in calls if "venv" in c)
            self.assertIn("--managed-python", venv_cmd)
            self.assertIn("--clear", venv_cmd)
            self.assertIn("--relocatable", venv_cmd)

    def test_probe_media_info_and_silent_video_peaks(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from backend.audio_engine import generate_waveform_peaks, probe_media_info

        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "silent.mp4"
            vid.write_bytes(b"fake")
            with patch("backend.audio_engine.CACHE_DIR", Path(tmp)), \
                 patch("backend.audio_engine.probe_duration", return_value=12.5):
                info = probe_media_info(vid)
                self.assertEqual(info["peaks"], [])
                self.assertFalse(info["cached"])

            class _SilentProc:
                def __init__(self) -> None:
                    import io
                    self.stdout = io.BytesIO(b"")
                    self.stderr = io.BytesIO(b"Output file #0 does not contain any stream")

                def wait(self) -> int:
                    return 1

            with patch("backend.audio_engine.CACHE_DIR", Path(tmp)), \
                 patch("backend.audio_engine.probe_duration", return_value=12.5), \
                 patch("backend.audio_engine.get_ffmpeg_path", return_value=Path("ffmpeg")), \
                 patch("backend.audio_engine.subprocess.Popen", return_value=_SilentProc()):
                res = generate_waveform_peaks(vid)
                self.assertFalse(res["has_audio"])
                self.assertTrue(all(v == 0.0 for v in res["peaks"]))

            # Multi-chunk PCM streaming must not raise BufferError on del buf[:offset]
            aud = Path(tmp) / "voiced.wav"
            aud.write_bytes(b"fake")
            import struct as _st
            pcm_bytes = _st.pack("<10000h", *([16000] * 5000 + [0] * 5000))

            class _VoicedProc:
                def __init__(self) -> None:
                    import io
                    self.stdout = io.BytesIO(pcm_bytes)
                    self.stderr = io.BytesIO(b"")

                def wait(self) -> int:
                    return 0

            with patch("backend.audio_engine.CACHE_DIR", Path(tmp)), \
                 patch("backend.audio_engine.probe_duration", return_value=4.0), \
                 patch("backend.audio_engine.get_ffmpeg_path", return_value=Path("ffmpeg")), \
                 patch("backend.audio_engine.subprocess.Popen", return_value=_VoicedProc()):
                res2 = generate_waveform_peaks(aud, target_points=200)
                self.assertTrue(res2["has_audio"])
                self.assertGreater(max(res2["peaks"]), 0.4)
                self.assertEqual(min(res2["peaks"]), 0.0)

    def test_clip_speed_audio_and_video_export(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from backend.audio_engine import _build_atempo_filters, export_manager

        self.assertEqual(_build_atempo_filters(1.0), [])
        self.assertEqual(_build_atempo_filters(0.25), ["atempo=0.5", "atempo=0.5000"])
        self.assertEqual(_build_atempo_filters(3.0), ["atempo=2.0", "atempo=1.5000"])

        # Audio: 20s source at 2x speed -> 10s output duration & fade-out anchored to 10s
        cmd, est = build_export_command(
            [
                {
                    "path": "a.wav",
                    "startTime": 0.0,
                    "trimStart": 0.0,
                    "trimEnd": 20.0,
                    "speed": 2.0,
                    "volume": 1.0,
                    "fadeIn": 0.0,
                    "fadeOut": 2.0,
                }
            ],
            output_path="out.mp3",
            output_format="mp3",
        )
        self.assertAlmostEqual(est, 10.0, places=3)
        fc = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("atempo=2.0", fc)
        self.assertIn("afade=t=out:st=8.0000:d=2.0000", fc)

        # Video: 20s source at 2x speed -> triggers timeline re-encode with setpts=(PTS-STARTPTS)/2.000000
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "clip.mp4"
            vid.write_bytes(b"fake")
            out_mp4 = Path(tmp) / "out.mp4"
            captured: dict[str, object] = {}

            def _fake_run(task, c_list, dur):
                captured["cmd"] = c_list
                captured["dur"] = dur

            with patch("backend.audio_engine.get_ffmpeg_path", return_value=Path("ffmpeg")), \
                 patch("backend.audio_engine.probe_duration", return_value=20.0), \
                 patch("backend.audio_engine.probe_video_info", return_value={"width": 1280, "height": 720, "fps": 30.0}), \
                 patch("backend.audio_engine._detect_best_video_encoder", return_value=("CPU", ["-c:v", "libx264"])), \
                 patch.object(export_manager, "_run_export", side_effect=_fake_run):
                export_manager.start_video_export(
                    video_source_path=vid,
                    clips=[
                        {
                            "path": str(vid),
                            "startTime": 0.0,
                            "trimStart": 0.0,
                            "trimEnd": 20.0,
                            "speed": 2.0,
                            "volume": 1.0,
                        }
                    ],
                    output_path=out_mp4,
                    video_clips=[
                        {
                            "path": str(vid),
                            "startTime": 0.0,
                            "trimStart": 0.0,
                            "trimEnd": 20.0,
                            "speed": 2.0,
                        }
                    ],
                )
            v_cmd = captured["cmd"]
            assert isinstance(v_cmd, list)
            v_fc = v_cmd[v_cmd.index("-filter_complex") + 1]
            self.assertIn("setpts=(PTS-STARTPTS)/2.000000", v_fc)
            self.assertAlmostEqual(float(captured["dur"]), 10.0, places=2)


if __name__ == "__main__":
    unittest.main()
