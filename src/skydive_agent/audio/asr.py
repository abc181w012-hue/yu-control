"""Fast ASR clients: Built-in local SenseVoice-Small int8 (sherpa-onnx), remote OpenAI-compatible HTTP/WS, and Mock."""
from __future__ import annotations

import asyncio
import ctypes
import gc
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Protocol, runtime_checkable
from urllib.parse import urlencode

import httpx
import numpy as np

from ..config import ASRConfig
from .asr_correction import correct_asr_text

_SENSEVOICE_FILES = ("tokens.txt", "model.int8.onnx")
_SENSEVOICE_MIRRORS = (
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main",
    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main",
)
_AISPEECH_REPO = "AISpeech/aispeech-ASR-1206-hf"
_AISPEECH_REVISION = "39b01beffffe49f1c86a214d0d05341d6fbb903a"
_AISPEECH_FILES = (
    "config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def default_aispeech_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Skydive-Agent" / "models" / "aispeech-1206"
    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA")
        base = Path(local_appdata) if local_appdata else (Path.home() / "AppData" / "Local")
        return base / "MiniSkydive" / "models" / "aispeech-1206"
    return Path.home() / ".cache" / "skydive-agent" / "models" / "aispeech-1206"


def resolve_aispeech_dir(configured: str = "") -> Path:
    """Locate the AISpeech ASR-1206 Hugging Face snapshot directory."""
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    if env_dir := os.environ.get("SKYDIVE_AISPEECH_DIR"):
        candidates.append(Path(env_dir).expanduser())
    try:
        cwd_models = Path.cwd() / "models" / "aispeech-1206"
        if cwd_models.is_dir():
            candidates.append(cwd_models)
    except OSError:
        pass
    pkg_dir = Path(__file__).resolve()
    for parent in pkg_dir.parents:
        res_models = parent / "models" / "aispeech-1206"
        if res_models.is_dir():
            candidates.append(res_models)
            break
    candidates.append(default_aispeech_dir())
    for cand in candidates:
        if all((cand / f).is_file() for f in _AISPEECH_FILES):
            return cand
    return candidates[0] if configured else default_aispeech_dir()


def pcm_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def default_local_asr_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Skydive-Agent" / "models" / "sensevoice"
    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA")
        base = Path(local_appdata) if local_appdata else (Path.home() / "AppData" / "Local")
        return base / "MiniSkydive" / "models" / "sensevoice"
    return Path.home() / ".cache" / "skydive-agent" / "models" / "sensevoice"


def resolve_sensevoice_dir(configured: str = "") -> Path:
    """Locate cached or bundled SenseVoice-Small int8 model directory."""
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    if env_dir := os.environ.get("SKYDIVE_LOCAL_ASR_DIR"):
        candidates.append(Path(env_dir).expanduser())
    # Bundled inside standalone macOS .app / Windows dir (`models/sensevoice`)
    try:
        cwd_models = Path.cwd() / "models" / "sensevoice"
        if cwd_models.is_dir():
            candidates.append(cwd_models)
    except OSError:
        pass
    pkg_dir = Path(__file__).resolve()
    for parent in pkg_dir.parents:
        res_models = parent / "models" / "sensevoice"
        if res_models.is_dir():
            candidates.append(res_models)
            break
    candidates.append(default_local_asr_dir())
    for cand in candidates:
        if (cand / "model.int8.onnx").is_file() and (cand / "tokens.txt").is_file():
            return cand
    return candidates[0] if configured else default_local_asr_dir()


def ensure_sensevoice_model(model_dir: Path) -> Path:
    """Ensure `model.int8.onnx` and `tokens.txt` exist locally, downloading on first run if needed."""
    model_dir.mkdir(parents=True, exist_ok=True)
    missing = [f for f in _SENSEVOICE_FILES if not (model_dir / f).is_file() or (model_dir / f).stat().st_size == 0]
    if not missing:
        return model_dir
    for fname in missing:
        dst = model_dir / fname
        tmp = model_dir / f".{fname}.part"
        last_err: Exception | None = None
        for base in _SENSEVOICE_MIRRORS:
            url = f"{base}/{fname}"
            try:
                print(f"[ASR] Downloading built-in SenseVoice-Small ({fname}) -> {dst} ...", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "MiniSkydive/0.2"})
                with urllib.request.urlopen(req, timeout=15) as resp, tmp.open("wb") as out:
                    while chunk := resp.read(256 * 1024):
                        out.write(chunk)
                tmp.replace(dst)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                tmp.unlink(missing_ok=True)
        if last_err is not None:
            raise RuntimeError(f"Failed to download built-in SenseVoice model ({fname}): {last_err}") from last_err
    return model_dir


@dataclass(frozen=True)
class ASREvent:
    text: str
    is_final: bool = True
    elapsed_ms: float = 0.0
    lang: str = ""


def _preprocess_pcm16_float(pcm: bytes, rate: int) -> np.ndarray:
    """DC removal, quiet-mic gain up to +18 dB, and short silence padding around speech."""
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return samples
    if float(np.sqrt(np.mean(samples * samples))) < 1e-3:
        return samples
    x = samples - float(samples.mean())
    rms = float(np.sqrt(np.mean(x * x))) + 1e-9
    peak = float(np.max(np.abs(x))) + 1e-9
    gain = min((10.0 ** (-20.0 / 20.0)) / rms, 8.0, 0.98 / peak)
    if gain > 1.02:
        x = x * gain
    head = np.zeros(int(rate * 0.08), dtype=np.float32)
    tail = np.zeros(int(rate * 0.24), dtype=np.float32)
    return np.concatenate([head, x, tail])


@runtime_checkable
class FastASR(Protocol):
    name: str

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent: ...


class LocalSenseVoiceASR:
    """Built-in on-device bilingual streaming ASR powered by sherpa-onnx SenseVoice-Small int8 (~20ms partial)."""

    def __init__(self, cfg: ASRConfig, *, auto_download: bool = True):
        self.cfg = cfg
        self.auto_download = auto_download
        self.name = "local:sensevoice-int8"
        self._recognizer: Any = None
        self._lock = threading.Lock()
        self._model_dir: Path | None = None

    def _ensure_loaded_sync(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer
        with self._lock:
            if self._recognizer is not None:
                return self._recognizer
            try:
                import sherpa_onnx
            except ImportError as exc:
                raise RuntimeError(
                    "Built-in local ASR requires `sherpa-onnx` (install with `pip install sherpa-onnx`)."
                ) from exc
            model_dir = resolve_sensevoice_dir(self.cfg.local_model_dir)
            if self.auto_download:
                ensure_sensevoice_model(model_dir)
            fp32_path = model_dir / "model.onnx"
            model_path = fp32_path if fp32_path.is_file() else (model_dir / "model.int8.onnx")
            model_kind = "fp32" if model_path == fp32_path else "int8"
            tokens_path = model_dir / "tokens.txt"
            if not model_path.is_file() or not tokens_path.is_file():
                raise FileNotFoundError(f"SenseVoice model files not found in {model_dir}")
            t0 = time.perf_counter()
            threads = max(2, min(4, os.cpu_count() or 4))
            language = (self.cfg.language or "").strip()
            if language.lower() in ("auto", "detect"):
                language = ""
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=threads,
                language=language,
                use_itn=True,
                debug=False,
            )
            self._model_dir = model_dir
            print(
                f"[ASR] Loaded built-in SenseVoice-Small {model_kind} in {(time.perf_counter() - t0) * 1000:.0f}ms ({model_dir})",
                flush=True,
            )
            return self._recognizer

    def _transcribe_sync(self, pcm: bytes, rate: int) -> tuple[str, str]:
        if len(pcm) < 320:
            return "", ""
        rec = self._ensure_loaded_sync()
        samples = _preprocess_pcm16_float(pcm, rate)
        with self._lock:
            stream = rec.create_stream()
            stream.accept_waveform(rate, samples)
            rec.decode_stream(stream)
            result = stream.result
            raw = str(result.text or "").strip()
            raw_lang = str(getattr(result, "lang", "") or "")
            raw_event = str(getattr(result, "event", "") or "")
        lang = raw_lang.strip("<|> ").lower()
        if "<|BGM|>" in raw_event and "<|Speech|>" not in raw_event:
            return "", lang
        return correct_asr_text(raw), lang

    async def prewarm(self) -> None:
        await asyncio.to_thread(self._ensure_loaded_sync)

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        t0 = time.perf_counter()
        text, lang = await asyncio.to_thread(self._transcribe_sync, pcm, rate)
        return ASREvent(text=text, is_final=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0, lang=lang)

    async def aclose(self) -> None:
        return None


def aispeech_model_installed(cfg: ASRConfig) -> bool:
    model_dir = resolve_aispeech_dir(cfg.aispeech_model_dir)
    return all((model_dir / f).is_file() for f in _AISPEECH_FILES)


def _looks_like_english_text(text: str) -> bool:
    """True when a SenseVoice transcript is Latin-script (no CJK/Kana/Hangul) with at least 2 letters."""
    t = (text or "").strip()
    if not t:
        return False
    for ch in t:
        code = ord(ch)
        if (
            0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF
            or 0x3040 <= code <= 0x30FF
            or 0xAC00 <= code <= 0xD7AF
            or 0xF900 <= code <= 0xFAFF
        ):
            return False
    return sum(1 for ch in t if ch.isascii() and ch.isalpha()) >= 2


def _resample_pcm16_16k(pcm: bytes, rate: int) -> bytes:
    if rate == 16000 or rate <= 0 or not pcm:
        return pcm
    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    new_len = max(1, int(round(len(arr) * 16000.0 / rate)))
    resampled = np.interp(np.linspace(0, len(arr) - 1, new_len), np.arange(len(arr)), arr)
    return np.clip(resampled, -32768, 32767).astype(np.int16).tobytes()


_PRIVACY_TITLE_HINTS = (
    "1password", "bitwarden", "keepass", "lastpass", "dashlane", "manage passwords", "密码",
)
_NOISE_TITLES = {
    "program manager",
    "windows input experience",
    "windows 输入体验",
    "nvidia geforce overlay",
    "msctfime ui",
    "default ime",
    "settings",
}
_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x00000080


def collect_visible_window_hotwords(max_chars: int = 240) -> str:
    """Collect active visible Windows desktop window titles as dynamic ASR hotwords."""
    if sys.platform != "win32" or max_chars <= 0:
        return ""
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        titles: list[str] = []
        seen: set[str] = set()

        def _add_token(raw: str) -> None:
            t = re.sub(r"\s+", " ", raw or "").strip(" -—|·•\t\r\n")
            if len(t) < 2 or len(t) > 48:
                return
            low = t.lower()
            if low in _NOISE_TITLES or low in seen:
                return
            if any(p in low for p in _PRIVACY_TITLE_HINTS):
                return
            seen.add(low)
            titles.append(t)

        fg = user32.GetForegroundWindow()
        if fg:
            n = int(user32.GetWindowTextLengthW(fg))
            if 0 < n <= 256:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(fg, buf, n + 1)
                full = buf.value.strip()
                if not any(p in full.lower() for p in _PRIVACY_TITLE_HINTS):
                    for part in re.split(r"\s+[-—|]\s+", full):
                        _add_token(part)

        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if len(titles) >= 14:
                return False
            try:
                if not user32.IsWindowVisible(hwnd):
                    return True
                ex_style = int(user32.GetWindowLongW(hwnd, _GWL_EXSTYLE))
                if ex_style & _WS_EX_TOOLWINDOW:
                    return True
                n = int(user32.GetWindowTextLengthW(hwnd))
                if n <= 0 or n > 256:
                    return True
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                full = buf.value.strip()
                if not full or any(p in full.lower() for p in _PRIVACY_TITLE_HINTS):
                    return True
                parts = re.split(r"\s+[-—|]\s+", full)
                if parts:
                    _add_token(parts[-1])
                    if len(parts) >= 2:
                        _add_token(parts[0])
            except Exception:
                pass
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
        if not titles:
            return ""
        joined = ", ".join(titles)
        if len(joined) > max_chars:
            joined = joined[:max_chars].rsplit(",", 1)[0].strip()
        return joined
    except Exception:
        return ""


class AISpeechASR:
    """English ASR powered by AISpeech ASR-1206 (Qwen3-ASR 2B, bfloat16, local CUDA GPU)."""

    def __init__(self, cfg: ASRConfig):
        self.cfg = cfg
        self.name = "aispeech:aispeech-asr-1206"
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._device: Any = None
        self._dtype: Any = None
        self._lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._timer_lock = threading.Lock()
        self._idle_timer: threading.Timer | None = None
        self._last_used_at: float = 0.0
        self._load_error: Exception | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def _cancel_idle_timer(self) -> None:
        with self._timer_lock:
            timer = self._idle_timer
            self._idle_timer = None
        if timer is not None:
            timer.cancel()

    def _schedule_idle_timer(self, delay_s: float) -> None:
        if delay_s <= 0:
            return
        with self._timer_lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
            t = threading.Timer(delay_s, self._on_idle_timer)
            t.daemon = True
            self._idle_timer = t
            t.start()

    def _touch_activity(self) -> None:
        self._last_used_at = time.monotonic()
        idle_s = float(getattr(self.cfg, "aispeech_idle_unload_s", 300.0) or 0.0)
        if idle_s > 0:
            self._schedule_idle_timer(idle_s)
        else:
            self._cancel_idle_timer()

    def _release_weights_locked(self) -> bool:
        if self._model is None and self._processor is None:
            return False
        self._model = None
        self._processor = None
        gc.collect()
        if self._torch is not None and self._device is not None and str(self._device).startswith("cuda"):
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass
        return True

    def _on_idle_timer(self) -> None:
        idle_s = float(getattr(self.cfg, "aispeech_idle_unload_s", 300.0) or 0.0)
        if idle_s <= 0:
            return
        # Never unload mid-generation; reschedule cleanly if an utterance is currently decoding.
        if not self._gen_lock.acquire(blocking=False):
            self._schedule_idle_timer(idle_s)
            return
        try:
            with self._lock:
                if self._model is None and self._processor is None:
                    return
                elapsed = time.monotonic() - self._last_used_at
                if elapsed + 0.02 < idle_s:
                    self._schedule_idle_timer(max(0.05, idle_s - elapsed))
                    return
                if self._release_weights_locked():
                    print(
                        f"[ASR] Unloaded idle AISpeech ASR-1206 from GPU after {elapsed:.1f}s inactivity",
                        flush=True,
                    )
        finally:
            self._gen_lock.release()

    def unload(self) -> bool:
        """Explicitly unload AISpeech weights and empty CUDA cache."""
        self._cancel_idle_timer()
        with self._gen_lock:
            with self._lock:
                return self._release_weights_locked()

    def _ensure_loaded_sync(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._processor, self._model
        if self._load_error is not None:
            raise self._load_error
        with self._lock:
            if self._model is not None and self._processor is not None:
                return self._processor, self._model
            if self._load_error is not None:
                raise self._load_error
            try:
                import torch
                from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
            except ImportError as exc:
                self._load_error = RuntimeError(
                    "AISpeech ASR needs CUDA PyTorch and transformers>=5.26.0 "
                    "(pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128; "
                    "pip install transformers==5.26.0): " + str(exc)
                )
                raise self._load_error from exc
            model_dir = resolve_aispeech_dir(self.cfg.aispeech_model_dir)
            missing = [f for f in _AISPEECH_FILES if not (model_dir / f).is_file()]
            if missing:
                self._load_error = FileNotFoundError(
                    f"AISpeech ASR-1206 model files missing in {model_dir} ({', '.join(missing)}). "
                    "Run windows\\setup_aispeech.py or download from "
                    f"https://hf-mirror.com/{_AISPEECH_REPO} (revision {_AISPEECH_REVISION})."
                )
                raise self._load_error
            device_pref = (os.environ.get("SKYDIVE_AISPEECH_DEVICE") or "cuda").strip().lower()
            if device_pref.startswith("cuda"):
                if not torch.cuda.is_available():
                    self._load_error = RuntimeError(
                        "AISpeech ASR requires a CUDA GPU, but torch.cuda.is_available() is false."
                    )
                    raise self._load_error
                device = torch.device("cuda")
                dtype = torch.bfloat16
            else:
                device = torch.device("cpu")
                dtype = torch.float32
            try:
                t0 = time.perf_counter()
                processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
                try:
                    model = Qwen3ASRForConditionalGeneration.from_pretrained(
                        str(model_dir),
                        dtype=dtype,
                        attn_implementation="sdpa",
                        local_files_only=True,
                    )
                except TypeError:
                    model = Qwen3ASRForConditionalGeneration.from_pretrained(
                        str(model_dir),
                        torch_dtype=dtype,
                        attn_implementation="sdpa",
                        local_files_only=True,
                    )
                model = model.to(device).eval()
            except Exception as exc:
                self._load_error = RuntimeError(f"Failed to load AISpeech ASR-1206 from {model_dir}: {exc}")
                raise self._load_error from exc
            self._torch = torch
            self._device = device
            self._dtype = dtype
            self._processor = processor
            self._model = model
            self._touch_activity()
            print(
                f"[ASR] Loaded AISpeech ASR-1206 ({str(dtype).replace('torch.', '')}) on {device} "
                f"in {(time.perf_counter() - t0) * 1000:.0f}ms ({model_dir})",
                flush=True,
            )
            return processor, model

    def _build_effective_prompt(self) -> str:
        base = str(getattr(self.cfg, "aispeech_prompt", "") or "").strip()
        if bool(getattr(self.cfg, "aispeech_dynamic_hotwords", True)):
            dyn = collect_visible_window_hotwords()
            if dyn:
                return f"{base} Active desktop windows: {dyn}." if base else f"Active desktop windows: {dyn}."
        return base

    def _decode_segment_sync(self, samples: np.ndarray) -> str:
        processor, model = self._ensure_loaded_sync()
        torch = self._torch
        kwargs: dict[str, Any] = {"language": "en"}
        hotwords = self._build_effective_prompt()
        if hotwords:
            kwargs["prompt"] = hotwords
        inputs = processor.apply_transcription_request(audio=[samples], **kwargs)
        inputs = inputs.to(self._device, dtype=self._dtype)
        audio_sec = len(samples) / 16000.0 if len(samples) else 0.0
        cfg_cap = max(16, int(getattr(self.cfg, "aispeech_max_new_tokens", 96) or 96))
        max_new_tokens = min(cfg_cap, max(24, int(audio_sec * 18) + 16))
        num_beams = max(1, int(getattr(self.cfg, "aispeech_num_beams", 1) or 1))
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)
        prompt_len = int(inputs["input_ids"].shape[1])
        texts = processor.decode(ids[:, prompt_len:], return_format="transcription_only")
        text = texts[0] if isinstance(texts, (list, tuple)) and texts else texts
        cleaned = str(text or "").strip()
        if "Common Windows app names" in cleaned or "Active desktop windows" in cleaned:
            return ""
        return cleaned

    def _transcribe_sync(self, pcm: bytes, rate: int) -> str:
        if len(pcm) < 320:
            return ""
        pcm16k = _resample_pcm16_16k(pcm, rate)
        self._ensure_loaded_sync()
        # Qwen3-ASR handles ~30s windows; split longer speech into 25s chunks.
        chunk_bytes = 25 * 16000 * 2
        chunks = [pcm16k[i : i + chunk_bytes] for i in range(0, len(pcm16k), chunk_bytes)]
        with self._gen_lock:
            self._touch_activity()
            parts = [
                self._decode_segment_sync(_preprocess_pcm16_float(chunk, 16000))
                for chunk in chunks
                if len(chunk) >= 320
            ]
            self._touch_activity()
        return " ".join(p for p in parts if p).strip()

    async def prewarm(self) -> None:
        await asyncio.to_thread(self._ensure_loaded_sync)

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        t0 = time.perf_counter()
        text = await asyncio.to_thread(self._transcribe_sync, pcm, rate)
        return ASREvent(text=text, is_final=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0, lang="en")

    def close(self) -> None:
        self.unload()


class HttpFastASR:
    def __init__(self, cfg: ASRConfig, *, http_client: httpx.AsyncClient | None = None):
        self.cfg = cfg
        self.name = f"http:{cfg.model}"
        self._owns = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout_s, connect=5.0))

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        t0 = time.perf_counter()
        headers = {}
        if key := self.cfg.api_key():
            headers["Authorization"] = f"Bearer {key}"
        data: dict[str, str] = {"model": self.cfg.model}
        if self.cfg.language:
            data["language"] = self.cfg.language
        resp = await self._client.post(
            self.cfg.endpoint,
            headers=headers,
            data=data,
            files={"file": ("utterance.wav", pcm_to_wav(pcm, rate), "audio/wav")},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(f"ASR HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            payload = resp.json()
            text = str(payload.get("text") or "").strip() if isinstance(payload, dict) else str(payload).strip()
        except Exception:
            text = resp.text.strip()
        return ASREvent(text=text, is_final=True, elapsed_ms=elapsed_ms)

    async def aclose(self) -> None:
        if self._owns:
            await self._client.aclose()


async def _ws_connect(url: str, headers: dict[str, str]):
    import websockets

    return await websockets.connect(url, additional_headers=headers or None, open_timeout=10.0)


class WebSocketStreamingASR:
    def __init__(self, cfg: ASRConfig, *, connect: Callable[[str, dict[str, str]], Any] = _ws_connect):
        self.cfg = cfg
        self.name = f"ws:{cfg.model}"
        self._connect = connect

    def _ws_url(self, rate: int) -> str:
        url = self.cfg.endpoint
        if url.startswith("http://"):
            url = "ws://" + url[len("http://") :]
        elif url.startswith("https://"):
            url = "wss://" + url[len("https://") :]
        qs = urlencode({"model": self.cfg.model, "sample_rate": rate, "language": self.cfg.language})
        return f"{url}{'&' if '?' in url else '?'}{qs}"

    async def stream_utterance(self, pcm_chunks: AsyncIterator[bytes], rate: int) -> AsyncIterator[ASREvent]:
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {k}"} if (k := self.cfg.api_key()) else {}
        ws = await self._connect(self._ws_url(rate), headers)

        async def sender() -> None:
            async for chunk in pcm_chunks:
                if chunk:
                    await ws.send(chunk)
            await ws.send(json.dumps({"type": "eof"}))

        send_task = asyncio.create_task(sender())
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                text = (msg.get("final") or msg.get("text") or msg.get("transcript") or msg.get("partial") or "").strip()
                if not text:
                    continue
                is_final = bool(msg.get("is_final") or msg.get("final") or msg.get("type") == "final")
                yield ASREvent(text=text, is_final=is_final, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            await send_task
        finally:
            if not send_task.done():
                send_task.cancel()
                await asyncio.gather(send_task, return_exceptions=True)
            await ws.close()

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        t0 = time.perf_counter()

        async def one_shot() -> AsyncIterator[bytes]:
            step = max(2, int(rate * 0.1) * 2)
            for i in range(0, len(pcm), step):
                yield pcm[i : i + step]

        finals: list[str] = []
        last_partial = ""
        async for ev in self.stream_utterance(one_shot(), rate):
            if ev.is_final:
                finals.append(ev.text)
                last_partial = ""
            else:
                last_partial = ev.text
        text = " ".join([*finals, *([last_partial] if last_partial else [])]).strip()
        return ASREvent(text=text, is_final=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)


class DynamicASR:
    """Hot-swappable ASR dispatcher that follows live `ASRConfig.mode` updates without restart."""

    def __init__(
        self,
        cfg: ASRConfig,
        *,
        local_asr: LocalSenseVoiceASR | None = None,
        http_asr: HttpFastASR | None = None,
        ws_asr: WebSocketStreamingASR | None = None,
        aispeech_asr: AISpeechASR | None = None,
    ):
        self.cfg = cfg
        self._local = local_asr
        self._http = http_asr
        self._ws = ws_asr
        self._aispeech = aispeech_asr
        self._aispeech_warned = False
        self._aispeech_retry_at = 0.0

    def _effective_mode(self) -> str:
        mode = (self.cfg.mode or "local").strip().lower()
        if mode == "auto":
            return "http" if self.cfg.api_key() else "local"
        if mode in ("hybrid", "bilingual", "zh_en"):
            return "dual"
        return mode

    @property
    def name(self) -> str:
        m = self._effective_mode()
        if m == "local":
            return "local:sensevoice-int8"
        if m == "dual":
            return "dual:sensevoice+aispeech-1206"
        if m == "aispeech":
            return "aispeech:aispeech-asr-1206"
        if m == "ws":
            return f"ws:{self.cfg.model}"
        if m == "mock":
            return "mock"
        return f"http:{self.cfg.model}"

    def _local_backend(self) -> LocalSenseVoiceASR:
        if self._local is None:
            self._local = LocalSenseVoiceASR(self.cfg)
        return self._local

    def _aispeech_backend(self) -> AISpeechASR:
        if self._aispeech is None:
            self._aispeech = AISpeechASR(self.cfg)
        return self._aispeech

    def _active_backend(self) -> FastASR:
        m = self._effective_mode()
        if m in ("local", "dual", "aispeech"):
            return self._local_backend()
        if m == "ws":
            if self._ws is None:
                self._ws = WebSocketStreamingASR(self.cfg)
            return self._ws
        if m == "mock":
            return MockASR()
        if self._http is None:
            self._http = HttpFastASR(self.cfg)
        return self._http

    def _warn_aispeech(self, exc: Exception) -> None:
        self._aispeech_retry_at = time.monotonic() + 60.0
        if not self._aispeech_warned:
            self._aispeech_warned = True
            print(
                f"[ASR] AISpeech English engine unavailable, falling back to SenseVoice: {exc}",
                flush=True,
            )

    def _should_use_aispeech(self, text: str, lang: str = "") -> bool:
        cfg_lang = (self.cfg.language or "").strip().lower()
        if cfg_lang in ("en", "english", "en-us", "en-gb"):
            return True
        if cfg_lang and cfg_lang not in ("auto", ""):
            return False
        detected = (lang or "").strip().lower()
        if detected in ("en", "english"):
            return True
        if detected in ("zh", "chinese", "ja", "japanese", "ko", "korean", "yue", "cantonese"):
            return False
        return _looks_like_english_text(text)

    async def _try_aispeech(self, pcm: bytes, rate: int) -> ASREvent | None:
        if time.monotonic() < self._aispeech_retry_at:
            return None
        try:
            return await self._aispeech_backend().transcribe(pcm, rate)
        except Exception as exc:
            self._warn_aispeech(exc)
            return None

    async def prewarm(self) -> None:
        m = self._effective_mode()
        if m in ("local", "dual", "aispeech"):
            await self._local_backend().prewarm()
            if m in ("dual", "aispeech") and bool(getattr(self.cfg, "aispeech_prewarm", True)):
                try:
                    await self._aispeech_backend().prewarm()
                except Exception as exc:
                    self._warn_aispeech(exc)
            return
        if m in ("http", "ws") and hasattr(self._active_backend(), "prewarm"):
            await self._active_backend().prewarm()  # type: ignore[attr-defined]

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        m = self._effective_mode()
        if m == "dual":
            local_ev = await self._local_backend().transcribe(pcm, rate)
            if self._should_use_aispeech(local_ev.text, getattr(local_ev, "lang", "")):
                ai_ev = await self._try_aispeech(pcm, rate)
                if ai_ev is not None and ai_ev.text.strip():
                    return ASREvent(
                        text=ai_ev.text.strip(),
                        is_final=True,
                        elapsed_ms=local_ev.elapsed_ms + ai_ev.elapsed_ms,
                    )
            return local_ev
        if m == "aispeech":
            if time.monotonic() >= self._aispeech_retry_at:
                try:
                    return await self._aispeech_backend().transcribe(pcm, rate)
                except Exception as exc:
                    self._warn_aispeech(exc)
            return await self._local_backend().transcribe(pcm, rate)
        return await self._active_backend().transcribe(pcm, rate)

    async def transcribe_partial(self, pcm: bytes, rate: int) -> ASREvent:
        # Streaming partials always stay on fast SenseVoice; AISpeech is for final English transcripts only.
        m = self._effective_mode()
        if m in ("local", "dual", "aispeech"):
            return await self._local_backend().transcribe(pcm, rate)
        return await self._active_backend().transcribe(pcm, rate)

    def is_aispeech_loaded(self) -> bool:
        return bool(self._aispeech is not None and getattr(self._aispeech, "is_loaded", False))

    def unload_aispeech(self) -> bool:
        if self._aispeech is not None and hasattr(self._aispeech, "unload"):
            return bool(self._aispeech.unload())
        return False

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
        if self._local is not None:
            await self._local.aclose()
        if self._aispeech is not None and hasattr(self._aispeech, "close"):
            self._aispeech.close()


class MockASR:
    def __init__(self, text: str = "Open the browser and search"):
        self.text = text
        self.name = "mock"
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        self.calls += 1
        return ASREvent(text=self.text, is_final=True, elapsed_ms=1.0)


def make_asr(cfg: ASRConfig) -> FastASR:
    mode = cfg.mode.strip().lower()
    if mode == "mock":
        return MockASR()
    if mode in ("local", "http", "ws", "auto", "dual", "aispeech", "hybrid", "bilingual", "zh_en"):
        return DynamicASR(cfg)
    raise ValueError(f"unknown ASR mode: {cfg.mode!r}")
