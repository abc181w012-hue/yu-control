"""Typed configuration for skydive-agent (defaults -> TOML -> SKYDIVE_DS_* env overrides)."""
from __future__ import annotations

import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_NON_VISIBLE_ASCII_RE = re.compile(r"[^\x21-\x7e]+")


def sanitize_ascii_field(raw: str | None) -> str:
    """Normalize mobile/macOS IME punctuation & strip non-ASCII/control/Option-key chars (e.g. '\\xdf' ß, '\\xa0')."""
    if not raw:
        return ""
    s = _UNICODE_DASH_RE.sub("-", raw).replace("：", ":").replace("／", "/").strip()
    return _NON_VISIBLE_ASCII_RE.sub("", s)


def sanitize_api_token(raw: str | None) -> str:
    """Strip whitespace and any non-ASCII bytes from HTTP Bearer tokens so httpx never fails ASCII header encoding."""
    return sanitize_ascii_field(raw)


def _safe_cwd() -> Path | None:
    """Return `Path.cwd()` or `None` if the process working directory was deleted/unmounted."""
    try:
        return Path.cwd()
    except OSError:
        return None


def _default_user_data_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Skydive-Agent"
    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA")
        base = Path(local_appdata) if local_appdata else (Path.home() / "AppData" / "Local")
        return base / "MiniSkydive"
    return Path.home() / ".local" / "share" / "skydive-agent"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8790
    # Extra Host names (besides localhost and IP addresses) and extra browser origins allowed to
    # call the local API. Empty by default: native clients and the built-in /console work as-is.
    allowed_hosts: list[str] = field(default_factory=list)
    allowed_origins: list[str] = field(default_factory=list)


@dataclass
class LLMConfig:
    dialect: str = "deepseek"  # OpenAI-compatible wire dialect ("deepseek" | "qwen4")
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "your-vision-model"
    api_key_env: str = "SKYDIVE_API_TOKEN"
    api_key_value: str = ""
    api_key_cleared: bool = False
    fallback_base_url: str = ""
    fallback_model: str = ""
    fallback_api_key_value: str = ""
    timeout_s: float = 60.0
    action_max_tokens: int = 768
    reflect_max_tokens: int = 6144
    reflect_reasoning_effort: str = "low"
    reflect_effort_int: int | None = 25

    def api_key(self) -> str | None:
        if self.api_key_cleared:
            return None
        if self.api_key_value:
            cleaned = sanitize_api_token(self.api_key_value)
            if cleaned:
                return cleaned
        for env_name in (
            self.api_key_env,
            "SKYDIVE_LLM_API_KEY",
            "SKYDIVE_API_TOKEN",
            "SKYDIVE_DS_LLM_API_KEY",
            "OPENAI_API_KEY",
        ):
            if env_name and (val := os.environ.get(env_name)):
                if cleaned := sanitize_api_token(val):
                    return cleaned
        return None


@dataclass
class ContextConfig:
    max_tokens: int = 131072  # 128K context window (auto-clamped if server advertises a smaller max_model_len)
    reserve_output_tokens: int = 4096
    evict_high_ratio: float = 0.90
    rollover_idle_ratio: float = 0.85  # Proactive rollover + background KV re-prefill once model output stops
    evict_target_ratio: float = 0.50  # Keep ~50% recent fast/slow interaction tail + compacted summary on rollover
    pin_prefix_tokens: int = 0  # 0 = lock System Prompt only (optional >0 pins earliest N tokens)
    keep_initial_frame: bool = False  # False = avoid pinning stale hours-old screenshots in 7x24 sessions
    compact_evicted_summary: bool = True
    prefill_on_rollover: bool = True
    max_summary_chars: int = 3200
    image_token_estimate: int = 900
    runs_dir: str = "runs"
    frames_max_files: int = 1500
    frames_max_mb: int = 512
    frames_retention_days: float = 7.0
    persistent_desktop_memory: bool = True
    desktop_memory_id: str = "desktop"
    restore_recent_memory: bool = True


@dataclass
class VADConfig:
    backend: str = "silero"  # silero (local CPU ONNX) | auto | energy
    sample_rate: int = 16000
    frame_ms: int = 30
    speech_dbfs: float = -38.0
    silero_threshold: float = 0.5
    silero_model_path: str = ""
    start_ms: int = 90
    hangover_ms: int = 450
    speculative_pause_ms: int = 0  # >0 emits speech_pause early (e.g. 128ms silence) for speculative final ASR
    streaming_partial: bool = True
    partial_min_ms: int = 300
    partial_interval_ms: int = 250
    echo_cancel_enabled: bool = True
    echo_corr_threshold: float = 0.55


@dataclass
class ASRConfig:
    mode: str = "local"  # local (SenseVoice) | dual (SenseVoice zh + AISpeech en) | aispeech | http | ws | auto | mock
    endpoint: str = "http://127.0.0.1:8001/v1/audio/transcriptions"
    model: str = "FunAudioLLM/SenseVoiceSmall"
    local_model_dir: str = ""
    aispeech_model_dir: str = ""
    aispeech_max_new_tokens: int = 96
    aispeech_num_beams: int = 1
    aispeech_prompt: str = (
        "Common Windows app names: Notepad, Calculator, File Explorer, Visual Studio Code, "
        "Chrome, Microsoft Edge, Excel, Word, PowerPoint, Outlook, Settings, Terminal, "
        "Command Prompt, Task Manager, WeChat, QQ."
    )
    aispeech_prewarm: bool = True
    aispeech_idle_unload_s: float = 300.0
    aispeech_dynamic_hotwords: bool = True
    partial_max_audio_s: float = 10.0
    api_key_env: str = "SKYDIVE_ASR_TOKEN"
    api_key_value: str = ""
    api_key_cleared: bool = False
    language: str = ""
    timeout_s: float = 15.0

    def api_key(self) -> str | None:
        if self.api_key_cleared:
            return None
        if self.api_key_value:
            cleaned = sanitize_api_token(self.api_key_value)
            if cleaned:
                return cleaned
        for env_name in (self.api_key_env, "SKYDIVE_ASR_API_KEY", "SKYDIVE_ASR_TOKEN", "SKYDIVE_DS_ASR_API_KEY"):
            if env_name and (val := os.environ.get(env_name)):
                if cleaned := sanitize_api_token(val):
                    return cleaned
        return None


@dataclass
class AgentConfig:
    max_steps_per_task: int = 36
    fast_burst_max_steps: int = 12  # Fast closed-loop steps before escalating to slow planner/verifier
    reflect_mode: str = "smart"  # "smart" (skip slow only for pure non-GUI Q&A; ALWAYS verify GUI tasks) | "always"
    coord_space: str = "pixel"  # "pixel" (native WxH screenshot pixels) | "normalized" (0..1000)
    normalized_pointer_offset_x: float = 0.0  # optional pointer bias correction in 0..1000 units
    normalized_pointer_offset_y: float = 0.0
    uia_first: bool = False  # add Windows UI Automation element hints to fast-action prompts (needs uiautomation)
    uia_max_elements: int = 24
    uia_max_depth: int = 10
    uia_timeout_ms: int = 150
    roi_zoom_enabled: bool = True
    roi_zoom_size: int = 512
    # Phase 1: pre-click 2x zoomed refinement on unanchored icons, conditional compact prompt, and tree-only intermediate steps
    second_look_enabled: bool = False
    second_look_timeout_ms: int = 900
    prompt_profile: str = "full"  # "full" | "compact"
    perception_tier: str = "always_vision"  # "always_vision" | "auto" (tree-only intermediate steps when UIA/OCR rich)
    # Phase 2: zero-LLM deterministic local fast-lane & non-destructive command queueing while running
    local_fast_lane_enabled: bool = False
    queue_commands_while_running: bool = True
    latent_verify_enabled: bool = True
    latent_verify_skip_reflector: bool = False
    latent_model_path: str = ""
    latent_provider: str = "cpu"  # cpu (0 VRAM) | cuda | dml
    latent_idle_unload_s: float = 60.0
    latent_change_threshold: float = 0.06
    macro_replay_enabled: bool = True
    macro_min_success_count: int = 2
    macro_store_path: str = ""
    trajectory_collect_enabled: bool = True
    trajectory_dir: str = ""
    capture_mode: str = "primary"  # primary | active_window | display
    capture_display: int = 0  # 0-based monitor index when capture_mode == "display"
    privacy_blocked_titles: list[str] = field(default_factory=lambda: [
        "1Password", "Bitwarden", "KeePass", "LastPass", "Dashlane", "Manage passwords", "密码",
    ])
    device_target: str = "auto"  # "auto" (macos/windows/linux host) | "macos" | "windows" | "linux" | "android" ("phone")
    adb_serial: str = ""  # Optional Android ADB device serial (e.g. "emulator-5554" or "192.168.1.20:5555")
    adb_path: str = "adb"
    dry_run: bool = True
    virtual_cursor: bool = True  # Show smooth click-through AI virtual pointer overlay on desktop shells
    post_action_settle_ms: int = 250
    post_action_fresh_timeout_ms: int = 400
    auto_capture_screen: bool = False
    # Continuous visual screen-change trigger (audio + vision dual-driven)
    proactive_screen_watch: bool = False
    watch_min_interval_s: float = 0.6
    watch_min_change_ratio: float = 0.03
    watch_post_action_cooldown_s: float = 0.8
    active_stream_min_interval_s: float = 0.12
    active_stream_min_change_ratio: float = 0.012
    think_frame_interval_ms: int = 180
    watch_max_edge: int = 1280
    jpeg_quality: int = 62
    # Streaming partial-speech speculative early execution (disabled by default to prevent mid-sentence proxy resets)
    early_action_on_partial: bool = False
    early_action_min_chars: int = 3
    early_action_max_per_utterance: int = 5
    # Calibrated Mini-JEPA surprise threshold (Round 8 val mean ~0.006; 0.03 catches ~34% anomalies with ~1.1% FP)
    jepa_surprise_threshold: float = 0.03
    # Idle open-mic binary gate ("是/否" text-only) to ignore background video/chatter while idle
    idle_voice_gate_enabled: bool = False
    # Slow-model memory recall & controlled bash tool loop
    allow_slow_bash: bool = True
    slow_bash_timeout_s: float = 30.0
    slow_max_tool_rounds: int = 12
    slow_bash_allowlist_enabled: bool = False
    slow_bash_allowlist: list[str] = field(default_factory=list)


@dataclass
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


def _apply_section(target: Any, data: dict[str, Any]) -> None:
    for k, v in data.items():
        if hasattr(target, k):
            setattr(target, k, v)


def _load_local_env(env_path: Path) -> None:
    """Populate missing env vars from a local gitignored `.env.local` file."""
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg = AppConfig()
    if path is not None:
        p = Path(path).expanduser().resolve()
        in_app_bundle = ".app/Contents/" in p.as_posix()
        if in_app_bundle:
            _load_local_env(_default_user_data_dir() / ".env.local")
        _load_local_env(p.parent / ".env.local")
        with p.open("rb") as fh:
            raw = tomllib.load(fh)
        for sec in ("server", "llm", "context", "vad", "asr", "agent"):
            if isinstance(raw.get(sec), dict):
                _apply_section(getattr(cfg, sec), raw[sec])
        # Resolve relative runs_dir safely: never write inside a signed/read-only `.app` bundle or read-only DMG!
        runs_p = Path(cfg.context.runs_dir).expanduser()
        if not runs_p.is_absolute():
            base_dir = _default_user_data_dir() if (in_app_bundle or not os.access(p.parent, os.W_OK)) else p.parent
            cfg.context.runs_dir = str((base_dir / runs_p).resolve())
    else:
        runs_p = Path(cfg.context.runs_dir).expanduser()
        if not runs_p.is_absolute():
            cwd = _safe_cwd()
            if cwd is None or not os.access(cwd, os.W_OK):
                cfg.context.runs_dir = str((_default_user_data_dir() / runs_p).resolve())

    if v := os.environ.get("SKYDIVE_DS_HOST"):
        cfg.server.host = v
    if v := os.environ.get("SKYDIVE_DS_PORT"):
        cfg.server.port = int(v)
    if v := os.environ.get("SKYDIVE_DS_DIALECT"):
        cfg.llm.dialect = v
    if v := (os.environ.get("SKYDIVE_API_BASE_URL") or os.environ.get("SKYDIVE_DS_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")):
        cfg.llm.base_url = v.rstrip("/")
    if v := (os.environ.get("SKYDIVE_MODEL") or os.environ.get("SKYDIVE_DS_LLM_MODEL")):
        cfg.llm.model = v
    if v := (
        os.environ.get("SKYDIVE_LLM_API_KEY")
        or os.environ.get("SKYDIVE_API_TOKEN")
        or os.environ.get("SKYDIVE_DS_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    ):
        cfg.llm.api_key_value = v
    if v := (os.environ.get("SKYDIVE_FALLBACK_API_BASE_URL") or os.environ.get("SKYDIVE_FALLBACK_LLM_BASE_URL")):
        cfg.llm.fallback_base_url = v.rstrip("/")
    if v := (os.environ.get("SKYDIVE_FALLBACK_MODEL") or os.environ.get("SKYDIVE_FALLBACK_LLM_MODEL")):
        cfg.llm.fallback_model = v
    if v := (os.environ.get("SKYDIVE_FALLBACK_API_TOKEN") or os.environ.get("SKYDIVE_FALLBACK_API_KEY")):
        cfg.llm.fallback_api_key_value = v
    if v := (os.environ.get("SKYDIVE_ASR_MODE") or os.environ.get("SKYDIVE_DS_ASR_MODE")):
        cfg.asr.mode = v
    if v := os.environ.get("SKYDIVE_LOCAL_ASR_DIR"):
        cfg.asr.local_model_dir = v
    if v := os.environ.get("SKYDIVE_AISPEECH_DIR"):
        cfg.asr.aispeech_model_dir = v
    if v := (os.environ.get("SKYDIVE_ASR_URL") or os.environ.get("SKYDIVE_DS_ASR_ENDPOINT")):
        cfg.asr.endpoint = v
    if v := (os.environ.get("SKYDIVE_ASR_MODEL") or os.environ.get("SKYDIVE_DS_ASR_MODEL")):
        cfg.asr.model = v
    if v := (
        os.environ.get("SKYDIVE_ASR_API_KEY")
        or os.environ.get("SKYDIVE_ASR_TOKEN")
        or os.environ.get("SKYDIVE_DS_ASR_API_KEY")
    ):
        cfg.asr.api_key_value = v
    if v := os.environ.get("SKYDIVE_DS_DRY_RUN"):
        cfg.agent.dry_run = v.lower() in {"1", "true", "yes", "on"}
    if v := (os.environ.get("SKYDIVE_TARGET") or os.environ.get("SKYDIVE_DEVICE_TARGET")):
        cfg.agent.device_target = v.strip().lower()
    if v := (os.environ.get("SKYDIVE_ADB_SERIAL") or os.environ.get("ANDROID_SERIAL")):
        cfg.agent.adb_serial = v.strip()
    if v := os.environ.get("SKYDIVE_ADB_PATH"):
        cfg.agent.adb_path = v.strip()
    return cfg
