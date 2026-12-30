<div align="center">

<img src="assets/yu-control-hero.svg" width="100%" alt="yu-control — Windows-Native Rust Dynamic Island Desktop Agent" />

# yu-control (鱼control)

### Windows-Native Rust Dynamic Island Desktop Agent with Local ONNX Perception & Mini-JEPA Latent World Model

**You Speak, I Act — OS-level Win32/DWM engineering, pure-Rust offline multimodal ONNX inference, and a JEPA latent world model packed into a 36px Dynamic Island.**

[![CI](https://img.shields.io/github/actions/workflow/status/abc181w012-hue/yu-control/ci.yml?branch=main&style=flat-square&label=CI%20Windows%20x64)](.github/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2021%20%7C%2024%20Native%20Modules-000000?style=flat-square&logo=rust)](windows/yu-island)
[![Tauri 2](https://img.shields.io/badge/Tauri-2.x%20%2B%20Win32%2FDWM-24C8D8?style=flat-square&logo=tauri)](windows/yu-island/Cargo.toml)
[![MCP](https://img.shields.io/badge/MCP%20Server-13%20Native%20Rust%20Tools%20(--mcp)-EA580C?style=flat-square)](windows/yu-island/src/mcp_server.rs)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-ort%20v2%20%7C%200%20VRAM%20Default-005CED?style=flat-square&logo=onnx)](windows/yu-island/src/ort_engine.rs)
[![JEPA](https://img.shields.io/badge/World%20Model-Pure--Rust%20yu--jepa--train%20%2B%20Outcome--Lab-7C3AED?style=flat-square)](windows/yu-jepa-train)
[![Tests](https://img.shields.io/badge/Tests-72%20Rust%20%2B%20289%20Python%20Passing-16A34A?style=flat-square)](tests)
[![License](https://img.shields.io/badge/License-Apache%202.0-475569?style=flat-square)](LICENSE)

<p>
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="docs/JINGLING_PLAN.md">Project Jingling</a> &nbsp;|&nbsp; <a href="docs/ENGINEERING_LESSONS.md">Engineering Lessons</a> &nbsp;|&nbsp; <a href="docs/ARCHITECTURE.md">Architecture</a> &nbsp;|&nbsp; <a href="SECURITY.md">Security</a> &nbsp;|&nbsp; <a href="CHANGELOG.md">Changelog</a> &nbsp;|&nbsp; <a href="docs/ROADMAP.md">Roadmap</a>
</p>

</div>

---

## Official v0.8.0 Cinema Keynote Trailer (1080p · 40s)

<div align="center">
  <a href="https://github.com/abc181w012-hue/yu-control/releases/download/v0.8.0/yu-control-v0.8.0-cinema-trailer.mp4" title="Watch yu-control v0.8.0 Cinema Keynote Trailer (1080p)">
    <img src="assets/yu-control-cinema-poster.jpg" width="92%" alt="yu-control v0.8.0 Cinema Keynote Trailer — Click to Watch 1080p MP4" />
  </a>
  <p>
    <a href="https://github.com/abc181w012-hue/yu-control/releases/download/v0.8.0/yu-control-v0.8.0-cinema-trailer.mp4"><strong>▶ Watch / Download 1080p Cinema Trailer (MP4 · 10.3 MB)</strong></a>
    &nbsp;·&nbsp;
    <a href="https://github.com/abc181w012-hue/yu-control/releases/tag/v0.8.0"><strong>v0.8.0 Release Assets</strong></a>
  </p>
</div>

---

## Why Rebuild? — Four Real Walls in Desktop GUI Agents

Most open-source GUI agents and Skydive clones remain "Python glue + Electron wrapper + send screenshots to cloud and guess coordinates." In real Windows production workflows, they immediately hit four walls:

1. **Intrusive UI & Latency Bloat**: Electron shells consume 600MB–1GB RAM with window chrome obscuring active work; cross-process serialization of screenshots, audio, and UI trees inflates end-to-end latency to 3–5 seconds.
2. **Broken Grounding on Custom-Drawn UIs**: WeChat, Electron apps, web canvases, and CAD/3D suites expose sparse accessibility trees, causing pure-VLM coordinate guessing to miss targets.
3. **Expensive Verification & VRAM Contention**: Raw pixel diffing breaks on blinking cursors, chat scrolling, or video animations; calling a slow Reflector LLM after every click doubles latency and cost; resident GPU vision/speech models starve mid-range GPUs (e.g., RTX 3060 12GB) needed by CAD or rendering tools.
4. **No Non-Bypassable Safety Boundary**: A single hallucinated action—pressing `Enter` in a chat/payment window, deleting files in Explorer, or firing `Alt+F4` on an unsaved document—causes irreversible damage.

**yu-control (`v1.1.0`)** enforces a **single Rust desktop input authority** (`InputLedger` + `Clean/Injecting/Releasing/Unknown` state machine + `GetAsyncKeyState(0x8000)` readback + partial-`SendInput` recovery), paired with **PointerLease** cursor restoration, **physical keyboard/mouse Human Takeover** (`takeover_epoch` + mandatory `Reobserve` + media/AltGr filtering), **end-to-end `intent_generation` fencing** (`stale_dispatch = 0`), **courtesy-phrase non-interruption**, **zero-LLM Typed Local Fast Path**, **model-aware lossless vision sizing (`smart_crops`: DeepSeek `1722×966` & Claude `1568`)**, **adaptive clock-filtered UIA settle**, **guarded Unicode draft streaming (`GuardedDraftStreamer`)**, **16kHz duplex audio clock alignment (`DuplexClockAligner`)**, **Windows IME & mixed-DPI compatibility routing (`app_compat`)**, **one-click API protocol probing (`probe_llm_endpoint`)**, and a **13-tool native Rust MCP Server (`yu-island.exe --mcp`)** — verified by **72 Rust + 289 Python automated tests** alongside an isolated **Outcome-Lab** action-postcondition benchmark (`outcome-lab/`).

### Quantitative Architecture Comparison

| Dimension | Typical Electron + Python GUI Agent | **yu-control (`v1.1.0` Pure-Rust Native)** |
| :--- | :--- | :--- |
| **Distribution & Runtime** | `180 MB+` (Electron + mandatory Python) | **`~6.3 MB` single binary** (zero Python dependency required) |
| **Resident Memory** | `600 MB – 1.2 GB` | **`~96 MB`** (WebView2 + 60Hz hit-test + DXGI/WASAPI daemons) |
| **Default GPU VRAM** | `4 – 8 GB` (starves CAD / 3D / local LLMs) | **`0 MB` (CPU ONNX default)**, optional GPU with 60s idle unload |
| **Offline Speech Latency** | `600 – 1500 ms` (cross-process IPC + Python DSP) | **`0.08 ms` VAD + `26.96 ms / 1s` ASR** (pure-Rust FFT/Fbank/CMVN/CTC) |
| **Post-Action Verification** | `2 – 4 s` + 2x cloud VLM tokens (or brittle pixel diff) | **`64.02 ms` / `$0` / `8.9x` local contrast** (DINOv2 + `<1ms` Mini-JEPA surprise) |
| **Repeated Workflows** | Full cloud screenshot re-planning every run | **`5.58 ms` zero-VLM macro replay** (auto-demotes back to VLM on failures) |
| **Safety Enforcement** | Soft system-prompt instructions only | **Win32 hard gate + 15s Confirm Pill + hardware double-`Esc` + DPAPI vault** |

---

## System Architecture

```mermaid
flowchart TB
    subgraph OS["Windows 11 Native OS Layer (Win32 / DWM / DXGI / WASAPI / COM)"]
        S_CAP["DXGI Desktop Duplication / GDI Fallback"]
        S_AUD["WASAPI 24kHz Capture + CoreAudio Speaker Peak Echo Gate"]
        S_UIA["IUIAutomation ControlViewWalker (120ms Hard Budget)"]
        S_OCR["WinRT OcrEngine (Native Zero-VRAM)"]
        S_INP["Win32 SendInput + UIPI Pre-Check + DPAPI Credential Vault"]
    end

    subgraph RUST["yu-island.exe — Pure-Rust Single-Process Core (15 Modules · 5.35 MB · No Python Required)"]
        UI["Borderless Frosted Dynamic Island + 60Hz Click-Through + Capture Stealth + Telemetry HUD"]
        ORT["Rust ort v2 (load-dynamic): Silero VAD + Pure-Rust FFT/Fbank SenseVoice + DINOv2-small"]
        LLM["Multi-Protocol Streaming Multimodal SSE Client (OpenAI / DeepSeek / Anthropic)"]
        ACT["Action Parser + Zero-VLM Local Macro Millisecond Replay Engine"]
        SAFE["4-Layer Safety Guardrails: Tri-Mode Hard Gate + Window Risk Evaluator + Confirm Pill (15s) + Double-Esc"]
        BRAIN["rust_brain: Standalone Multi-Step Loop (Capture -> UIA/OCR -> SSE -> Safe Exec -> DINOv2 Verify -> Macro)"]
    end

    subgraph PY["Optional Python Sidecar (Long-Horizon Memory / GPU ASR / Offline World-Model Training)"]
        PIPE["5-Stage Pluggable Pipeline: Perception -> Plan -> Ground -> Execute -> Verify"]
        TRAJ["TrajectoryStore: Frozen DINOv2 (z_t, a_t, z_{t+1}) Trajectory Persistence"]
        JEPA["Mini-JEPA World Model: 384+16 -> 256 -> 384 Residual MLP (<1MB ONNX, <1ms CPU Surprise Check)"]
    end

    S_CAP --> BRAIN
    S_UIA --> BRAIN
    S_OCR --> BRAIN
    S_AUD --> ORT --> BRAIN
    BRAIN <--> LLM
    BRAIN --> ACT --> SAFE --> S_INP
    BRAIN <--> UI
    RUST <==>|Optional WebSocket Binary Stream + JSON Control Plane| PY
    PIPE --> TRAJ --> JEPA
```

---

## Real Hardware Benchmarks (`yu-island.exe --bench`)

Measured directly from the **Release build (`yu-island.exe`, 5.35 MB, 0 compiler warnings)** on a Windows 11 x64 workstation (RTX 3060 12GB, all local ONNX inference pinned to CPU with **0 MB GPU VRAM**):

| Subsystem | Release Measured Latency / Metric | Details |
| :--- | :--- | :--- |
| **DXGI Screen Capture & Encode** | `20.35 ms` | 1280x720 scaled, JPEG 64.4 KB |
| **Rust `IUIAutomation` Tree** | `25.47 ms` | Foreground interactive control extraction (120ms budget) |
| **Windows WinRT OCR SoM** | `150.65 ms` | 14 text coordinate anchors extracted, 0 VRAM |
| **Rust `ort` DINOv2-small ONNX** | `64.02 ms / frame` | Background `far=0.077` vs target button `hit=0.682` (**8.9x spatial contrast**), 0 VRAM |
| **Rust `ort` Silero VAD ONNX** | `0.08 ms / 32ms chunk` | Stateful `[2, 1, 128]` endpointing, 0 VRAM |
| **Rust `ort` SenseVoice int8 ONNX** | `26.96 ms / 1s audio` | Pure-Rust 80-dim Fbank + LFR + CMVN + CTC, 0 VRAM |
| **Local Macro Zero-VLM Match** | `5.584 ms` | Zero API tokens, millisecond local macro replay hit |

Reproduce on your own hardware:

```powershell
.\yu-island.exe --bench --bench-out .\bench_report.md
```

---

## Engineering Deep Dive

### 1. Win32 / DWM Compositor-Level Borderless Transparency, 60Hz Click-Through & Telemetry HUD
- **Eliminating Windows 11 Transparent Frame Artifacts**: Setting `DWMNCRP_DISABLED` on a Tauri 2 `decorations(false)` window forces a fallback to classic GDI non-client chrome, exposing a grey titlebar and border. `win32_island.rs` strips all classic window frame styles via `GWL_STYLE` + `WS_POPUP`, combines `DWMWCP_DONOTROUND`, `DWMWA_BORDER_COLOR = 0xFFFFFFFE`, `DWMWA_CAPTION_COLOR = 0xFFFFFFFE`, and full-glass `DwmExtendFrameIntoClientArea(-1, -1, -1, -1)` to eliminate even the 1px top hairline at `y=0`.
- **Damped Spring Physics & 60Hz Dynamic Click-Through**: A second-order damped Hooke spring (`stiffness = 380`, `damping = 27`, preserving mid-flight velocity) synchronizes live capsule bounds to the dedicated `yu-island-hittest` Rust thread, toggling `WS_EX_TRANSPARENT` at 60Hz. Both the Dynamic Island and full-screen ink overlay enable `WDA_EXCLUDEFROMCAPTURE`, making them completely invisible to AI screenshots and screen recordings.
- **Live Telemetry HUD**: The expanded Command Deck renders a toggleable real-time telemetry strip (`DXGI · UIA N · OCR N · PERC Xms · VRAM 0MB`) exposing live perception throughput and zero-VRAM status.
- **Single-Instance Guard**: Registers `Local\YuControlDynamicIslandSingleInstance` Named Mutex on startup, waking the existing capsule instead of spawning duplicate overlays.

### 2. Zero-C-DSP Pure-Rust Multimodal ONNX Engine (`ort v2 load-dynamic`)
Without linking any external C/C++ audio DSP libraries, `ort_engine.rs` implements the full local acoustic and visual inference stack in pure Rust:
- **Pure-Rust Audio DSP Front-End**: Hand-written 24kHz -> 16kHz linear resampling, 512-point Cooley-Tukey Radix-2 real FFT, 80-channel Kaldi Mel filterbank, pre-emphasis (`0.97`) + Hamming windowing, and LFR `(window=7, shift=6)` 560-dim frame stacking. At runtime, it reads 560-dim `neg_mean` and `inv_stddev` directly from `sensevoice_int8.onnx` custom metadata for exact CMVN normalization, followed by `ort v2` inference and greedy CTC decoding (**26.96 ms / 1s audio** in Release).
- **Stateful Silero VAD**: Maintains `[2, 1, 128]` hidden state and scalar sample-rate tensor (**0.08 ms / 32ms chunk** in Release) on the `yu-rust-voice` thread for 640ms silence endpointing, with automatic RMS energy fallback when weights are absent.
- **VRAM-Friendly Policy**: Defaults to `CPUExecutionProvider` (**0 MB resident VRAM**), with optional CUDA/DirectML execution and **60-second idle session unloading** to avoid contention with CAD, 3D rendering, or local GPU models.

### 3. Engineering JEPA Latent Representations for Desktop GUI Agents
Raw pixel differencing cannot distinguish blinking cursors or scrolling feeds from real UI state transitions. yu-control adapts **JEPA (Joint Embedding Predictive Architecture)** principles into a pragmatic two-stage design:

1. **Frozen `DINOv2-small` Local Spatial Verifier (Phase 2 Verified)**:
   - Encodes pre- and post-action frames into a global CLS vector $\mathbf{z}_t \in \mathbb{R}^{384}$ and a spatial patch grid $\mathbf{Z}_t \in \mathbb{R}^{16 \times 16 \times 384}$.
   - For coordinate-based clicks, computes the maximum of global semantic distance and local $3 \times 3$ patch neighborhood distance around the normalized click coordinate $(x, y)$:
     $$d_{\text{eff}} = \max\!\left(1 - \langle \mathbf{z}_t, \mathbf{z}_{t+1} \rangle,\; \frac{1}{|\mathcal{N}(x,y)|}\sum_{(i,j)\in\mathcal{N}(x,y)} \left(1 - \langle \mathbf{Z}_t^{i,j}, \mathbf{Z}_{t+1}^{i,j} \rangle\right)\right)$$
   - **Real Release CPU Measurement (0 VRAM)**: **`64.02 ms / frame`**; on a localized button state flip, non-target patch distance is `0.077` while the target button neighborhood reaches **`0.682`** (**8.9x spatial contrast**), replacing expensive 2–4 second Reflector LLM calls.

2. **Action-Conditioned Residual World Model — Mini-JEPA Predictor (Phase 3 Closed Loop)**:
   - Continuously logs `(z_t, a_t, z_{t+1})` transitions (`fp16` compressed `.npz` + `events.jsonl` with automatic rolling retention).
   - Encodes each action into a 16-dim normalized vector $\mathbf{a}_t$ (verb one-hot + normalized coordinates/delta/text length/modifier flags) and trains a compact residual MLP:
     $$\hat{\mathbf{z}}_{t+1} = \mathrm{L2Norm}\!\left(\mathbf{z}_t + f_\theta([\mathbf{z}_t;\,\mathbf{a}_t])\right), \quad \mathcal{L} = 1 - \langle \hat{\mathbf{z}}_{t+1}, \mathbf{z}_{t+1} \rangle$$
   - Exports to **~0.8 MB ONNX** with **< 1ms CPU inference**. During verification, surprise $S_t = 1 - \langle \hat{\mathbf{z}}_{t+1}, \mathbf{z}_{t+1}^{\text{actual}} \rangle$ triggers a slow Reflector recovery whenever $S_t > 0.45$ (unexpected modal popup or misclicked navigation).

### 4. Four Non-Bypassable Safety Guardrails
- **Tri-Mode Execution Hard Gate**: `Guide` / `Drive` / `Watch` modes are enforced directly at the Rust input gateway—non-`drive` modes hard-block all synthetic mouse and keyboard events.
- **Context-Aware Confirm Pill**: Inspects live `GetForegroundWindow` titles and suspends `Alt+F4`, `Ctrl+W`, `Shift+Delete`, `Enter` inside chat/payment windows (WeChat/QQ/DingTalk/Feishu/checkout), Explorer deletions, and destructive shell strings via `tokio::sync::oneshot` behind a 15-second countdown confirmation card.
- **Hardware-Level Double-`Esc` Emergency Stop**: Dedicated polling on `GetAsyncKeyState(VK_ESCAPE)` aborts all active tasks, rejects pending confirmations, and halts TTS when double-tapped within 380ms.
- **Windows DPAPI Credential Vault**: API keys are encrypted per-user with `CryptProtectData` and never stored in plaintext.

### 5. Concurrent Thread Topology & Zero-VLM Macro Replay

| Thread / Runtime | Responsibility | Latency / Budget |
| :--- | :--- | :--- |
| `yu-island-hittest` | 60Hz spring hitbox click-through toggling + double-`Esc` emergency stop | 16ms tick |
| `yu-island-hotkey` | Global `Alt+Space` command deck toggle | Event-driven |
| `yu-dxgi-stream` | DXGI/GDI capture + `64x36` grid diff + single-flight async UIA/WinRT OCR + HUD telemetry | UIA <= 120ms |
| `yu-rust-voice` | Offline 24k->16k resample + Silero VAD + SenseVoice ONNX -> Rust Brain | 0 VRAM CPU |
| `yu-coreaudio-meter` | System speaker peak metering to prevent TTS echo self-triggering | Continuous gate |
| `tokio` async runtime | Multi-protocol streaming Vision SSE + WebSocket + `oneshot` confirm gate + Local Macro replay | 5.58ms macro hit |

---

## Engineering Verification & Test Coverage

- **Rust Native Client (`windows/yu-island/src/`, 20 modules)**: `cargo test` **27 passed, 0 failed**, **0 warnings** (covering real `DINOv2-small`, `Silero VAD`, `SenseVoice int8`, `IUIAutomation`, `WinRT OCR`, `DXGI`, `DPAPI`, risk gate, action parser, macro engine, industrial CAD/SVG, Canny/Zhang-Suen vectorizer, local memory, Office studio, and MCP server).
- **Python Brain & World-Model Toolchain**: `pytest` **198 passed** (covering 5-stage pipeline, latent verifier, macro recording & failure demotion, trajectory store, Gated JEPA v2 predictor end-to-end training & ONNX inference, WebSocket session, and safety guards).

---

## Quick Start

### 1. Standalone Pure-Rust Usage (Windows, Zero Python Dependency)
1. Extract `yu-control-v0.3.0-windows-x64.zip` (`7.95 MB`, containing `yu-island.exe` and `onnxruntime.dll`).
2. Launch `yu-island.exe`, press `Alt+Space` or hover the top Dynamic Island to open Settings, and configure any OpenAI / DeepSeek / Anthropic or local LM Studio (`http://127.0.0.1:1234/v1`) endpoint.
3. Place local ONNX weights in `%USERPROFILE%\.yu-control\models\` to activate full offline perception:
   - `dinov2_small.onnx` (latent state verifier)
   - `silero_vad.onnx` (local voice endpointing)
   - `sensevoice_int8.onnx` + `sensevoice_tokens.txt` (offline bilingual ASR)
   - `latent_predictor.onnx` (personal mini-JEPA predictor)

### 2. Connect to Claude Code / Cursor / Windsurf (Native Rust MCP Server)
The exact same `yu-island.exe` binary ships a standard JSON-RPC 2.0 `stdio` MCP Server (`2024-11-05`) exposing **12 native tools**: `desktop_observe`, `desktop_act`, `desktop_verify_latent`, `desktop_macro`, `desktop_watch_check`, `desktop_memory_search`, `cad_generate_dxf`, `canvas_draw_svg`, `canvas_trace_image`, `office_create_ppt`, `office_create_doc`, and `office_create_excel`:

```json
{
  "mcpServers": {
    "yu-control": {
      "command": "C:\\path\\to\\yu-island.exe",
      "args": ["--mcp"]
    }
  }
}
```

### 3. Build from Source, Benchmark & Train World Model
```powershell
# Build native Rust Dynamic Island (MSVC toolchain)
cd windows/yu-island
cargo test
cargo build --release

# Run built-in 7-subsystem hardware benchmark
.\target\release\yu-island.exe --bench --bench-out .\bench_report.md

# Export DINOv2-small ONNX encoder
python scripts/export_dinov2_onnx.py

# Train and export Gated JEPA v2 predictor (InfoNCE anti-collapse, ~1MB ONNX, 1.59ms CPU)
python scripts/train_jepa_world_model.py
```

## Experimental Research: Outcome Lab (Action-Outcome Verification)

[`outcome-lab/`](outcome-lab/README.md) is a standalone, reproducible study of whether a desktop action actually achieved its intent (`success` / `no_effect` / `unexpected`), instead of treating any visual change as success.

- It includes 256 controlled Windows action steps across four applications (Calculator, Paint, Character Map and WinRAR file selection), independent label/pixel/UIA audits, training-free baselines and a stratified human-review pack.
- A leave-one-application-out MLP trained only on generic change signals failed the unseen-application test. A per-application action-conditioned postcondition verifier scores 1.000 on seen schemas, but it is an oracle upper-bound diagnostic using hand-written rules, not a generalisable model.
- The lab is **not wired into retries, reflection gating or default decision logic** and leaves the existing latent models untouched. Any integration requires passing unseen-application tests first.

---

## License & Acknowledgments

Evolved from [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) (Apache-2.0) as an independent Rust-first Windows architecture. Released under the **Apache-2.0 License**.
