"""Standalone MDX-Net (Kim_Vocal_2) ONNX vocal separator for fast 2-stem movie/music separation."""

from __future__ import annotations

import argparse
import os
import sys
import wave
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np

MODEL_FILENAME = "Kim_Vocal_2.onnx"
MODEL_URL = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx"

# Exact Kim_Vocal_2 architecture parameters (matches UVR model_data.json)
N_FFT = 7680
HOP_LENGTH = 1024
DIM_F = 3072
DIM_T = 256
COMPENSATE = 1.009
SAMPLE_RATE = 44100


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


def ensure_model_downloaded(model_path: Path) -> Path:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.is_file() and model_path.stat().st_size > 50_000_000:
        return model_path

    tmp = model_path.with_suffix(".onnx.part")
    req = Request(MODEL_URL, headers={"User-Agent": "EditKhmer/1.1"})
    print(f"[MDX] Downloading {MODEL_FILENAME} (~64 MB)...", flush=True)
    with urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    if tmp.stat().st_size < 50_000_000:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Tải model MDX-Net thất bại (file không đủ dung lượng).")
    tmp.replace(model_path)
    return model_path


def _read_wav_stereo(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {sw}")
    data = data.reshape(-1, ch).T  # (ch, N)
    if ch == 1:
        data = np.repeat(data, 2, axis=0)
    elif ch > 2:
        data = data[:2]
    return np.ascontiguousarray(data, dtype=np.float32)


def _write_wav_stereo(wav_path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped.T * 32767.0).round().astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class MdxStft:
    """Center-padded periodic-Hann STFT/ISTFT matching torch.stft for MDX-Net."""

    def __init__(self, n_fft: int = N_FFT, hop: int = HOP_LENGTH, dim_f: int = DIM_F) -> None:
        self.n_fft = n_fft
        self.hop = hop
        self.dim_f = dim_f
        self.pad = n_fft // 2
        self.n_bins = n_fft // 2 + 1
        self.window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
        self.win_sq = self.window * self.window

    def stft_chunk(self, x: np.ndarray) -> np.ndarray:
        """x: (2, chunk_len) -> complex tensor (1, 4, dim_f, n_frames) float32."""
        padded = np.pad(x, ((0, 0), (self.pad, self.pad)), mode="reflect")
        n_frames = (padded.shape[1] - self.n_fft) // self.hop + 1
        stride_c, stride_s = padded.strides
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(2, n_frames, self.n_fft),
            strides=(stride_c, self.hop * stride_s, stride_s),
        )
        spec = np.fft.rfft(frames * self.window, axis=-1)[:, :, : self.dim_f]  # (2, T, dim_f)
        spec = np.transpose(spec, (0, 2, 1))  # (2, dim_f, T)
        out = np.empty((1, 4, self.dim_f, n_frames), dtype=np.float32)
        out[0, 0] = spec[0].real
        out[0, 1] = spec[0].imag
        out[0, 2] = spec[1].real
        out[0, 3] = spec[1].imag
        return out

    def istft_chunk(self, y: np.ndarray, expected_len: int) -> np.ndarray:
        """y: (1, 4, dim_f, n_frames) float32 -> (2, expected_len) float32."""
        n_frames = y.shape[3]
        full_spec = np.zeros((2, n_frames, self.n_bins), dtype=np.complex64)
        l_c = (y[0, 0] + 1j * y[0, 1]).T  # (T, dim_f)
        r_c = (y[0, 2] + 1j * y[0, 3]).T
        full_spec[0, :, : self.dim_f] = l_c
        full_spec[1, :, : self.dim_f] = r_c

        frames_rec = np.fft.irfft(full_spec, n=self.n_fft, axis=-1).astype(np.float32)
        frames_rec *= self.window

        total_len = (n_frames - 1) * self.hop + self.n_fft
        out = np.zeros((2, total_len), dtype=np.float32)
        win_sum = np.zeros((total_len,), dtype=np.float32)

        for t_idx in range(n_frames):
            pos = t_idx * self.hop
            out[:, pos : pos + self.n_fft] += frames_rec[:, t_idx, :]
            win_sum[pos : pos + self.n_fft] += self.win_sq

        valid = win_sum > 1e-8
        out[:, valid] /= win_sum[valid]
        return out[:, self.pad : self.pad + expected_len]


def _create_session(model_path: Path, device: str, threads: int, cache_dir: Path) -> Any:
    import onnxruntime as ort

    available = ort.get_available_providers()
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        sess_opts.intra_op_num_threads = threads
        sess_opts.inter_op_num_threads = 1

    attempts: list[tuple[list[str], list[dict[str, Any]] | None]] = []
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        attempts.append((["CUDAExecutionProvider", "CPUExecutionProvider"], None))
    if device in ("auto", "dml") and "DmlExecutionProvider" in available:
        attempts.append((["DmlExecutionProvider", "CPUExecutionProvider"], None))
    if device != "cuda" and "OpenVINOExecutionProvider" in available:
        cache_dir.mkdir(parents=True, exist_ok=True)
        attempts.append(
            (
                ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
                [{"device_type": "CPU", "num_of_threads": max(1, threads), "cache_dir": str(cache_dir)}, {}],
            )
        )
    attempts.append((["CPUExecutionProvider"], None))

    last_err: Exception | None = None
    for provs, opts in attempts:
        try:
            return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=provs, provider_options=opts)
        except Exception as exc:
            last_err = exc
    if last_err:
        raise last_err
    return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])


def separate_file(
    input_wav: Path,
    out_dir: Path,
    model_path: Path,
    device: str = "auto",
    threads: int = 0,
    cache_dir: Path | None = None,
) -> None:
    _register_dll_dirs()
    model_path = ensure_model_downloaded(model_path)
    mix = _read_wav_stereo(input_wav)
    n_samples = mix.shape[1]

    stft = MdxStft()
    chunk_size = HOP_LENGTH * (DIM_T - 1)  # 261120
    trim = N_FFT // 2  # 3840
    gen_size = chunk_size - 2 * trim  # 253440

    pad_right = (gen_size - (n_samples % gen_size)) % gen_size + trim
    mix_padded = np.pad(mix, ((0, 0), (trim, pad_right)), mode="constant")

    cpu_threads = threads if threads > 0 else max(1, os.cpu_count() or 4)
    ov_cache = cache_dir or (model_path.parent / "ov_cache")
    print("[MDX] Loading ONNX/OpenVINO session...", flush=True)
    sess = _create_session(model_path, device, cpu_threads, ov_cache)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    out_chunks: list[np.ndarray] = []
    pos = 0
    while pos < n_samples:
        seg = mix_padded[:, pos : pos + chunk_size]
        if seg.shape[1] < chunk_size:
            seg = np.pad(seg, ((0, 0), (0, chunk_size - seg.shape[1])), mode="constant")
        spec_in = stft.stft_chunk(seg)
        spec_out = sess.run([out_name], {in_name: spec_in})[0]
        wave_seg = stft.istft_chunk(spec_out, chunk_size)
        out_chunks.append(wave_seg[:, trim : trim + gen_size])
        pos += gen_size
        pct = min(100.0, (min(pos, n_samples) / max(1, n_samples)) * 100.0)
        print(f"MDX_PROGRESS:{pct:.1f}", flush=True)

    vocals_raw = np.concatenate(out_chunks, axis=1)[:, :n_samples]
    vocals = np.clip(vocals_raw * COMPENSATE, -1.0, 1.0)
    no_vocals = np.clip(mix - vocals, -1.0, 1.0)

    _write_wav_stereo(out_dir / "vocals.wav", vocals)
    _write_wav_stereo(out_dir / "no_vocals.wav", no_vocals)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--cache-dir", default="")
    args = parser.parse_args()

    separate_file(
        Path(args.input),
        Path(args.out_dir),
        Path(args.model_path),
        device=args.device,
        threads=args.threads,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
