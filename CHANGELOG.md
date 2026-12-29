# Changelog

All notable changes to **yu-control** are documented in this file.

## [0.8.0] - 2026-12-29

### Added
- **Standalone Pure-Rust Mini-JEPA Trainer (`windows/yu-jepa-train`)**: New independent Rust crate implementing AdaLN-Zero + SIGReg + AdamW + SafeTensors + NPZ loading, integrated into Windows CI (`clippy`, unit tests, and Release build).
- **Round 10 Calibrated World Model & `SupervisedResidualMLP` Recipe (`scripts/train_jepa_world_model.py`, `scripts/mine_desktop_trajectories.py`)**:
  - Trained on 2,965 real 384-dim DINOv2 desktop trajectories (15% shuffled held-out `1−cos = 0.01679` vs `0.03094` identity baseline, P95 `0.06533`, anomaly separation margin `+0.3305`, `0.111 ms` CPU inference, `0 MB VRAM`).
  - Calibrated JEPA anomaly surprise threshold from hardcoded `0.45` to configurable `0.03` across Python (`config.py`, `config.toml`, `runtime.py`) and Rust (`ort_engine.rs`, `mcp_server.rs`, `rust_brain.rs`), and raised `TrajectoryStore.max_samples` to `20000`.
- **Dual-Pipeline Stable-Prefix Pseudo-Streaming Voice Overlap (`audio_pipeline.py`, `skydive_session.py`, `session_bridge.rs`, `rust_brain.rs`)**: Decoupled Rust `yu-rust-voice` + `yu-rust-asr` threads (300ms start, 250ms cadence, <=8s sliding window), longest-common-prefix stability gating, reversible-only partial whitelist, spoken revoke cancellation, prior-action deduplication, and `[SPEECH-OVERLAP]` lead-time telemetry.
- **Phase 1 & Phase 2 Native Perception / Audio / Execution Upgrades**:
  - **WASAPI Loopback Reference Stream (`kind=3`) + FFT Echo Cancellation** (`audio_io.rs`, `echo_filter.py`).
  - **Resident SAPI TTS (`#6`), BGRA Zero-Copy WinRT OCR with Engine Reuse (`#7`), and Win32 Native Clipboard Paste (`#8`)** (`audio_io.rs`, `winrt_ocr.rs`, `win_input.rs`, `windows_executor.py`).
  - **Precision Click Guard & Human Takeover**: Stale-frame rejection, ±60×±40 local-region pre-click guard, 2x pre-click verification, OCR text direct-click/snap, pointer lease return, and immediate human-click takeover (`session_bridge.rs`, `dxgi_capture.rs`, `win_input.rs`).
  - **Zero-VLM Local Fast-Lane & In-Flight Command Queue (`#5`)**, Tree-only on-demand screenshots, `MapVirtualKeyW` scan-code modifier hold for WinUI3 `Ctrl+S`, and glowing YuYu virtual cursor overlay (`overlay.html`).
- **Objective Benchmark & Expanded Regression Suite**: Added 8-task end-state verification suite (`tests/bench_v2_suite.py`) and Phase 1/2/UIA/Trajectory tests (**41 Rust + 227 Python tests passing**).

## [0.7.0] - 2026-12-27

### Added
- **Commercial Office & Writing Studio (`office_engine.rs`, `src/skydive_agent/office/studio.py`)**:
  - **PPTX + Interactive HTML Deck Generator (`office_create_ppt`)**: Generates 16:9 PowerPoint `.pptx` presentations paired with synchronized interactive `.html` decks across 3 commercial themes (`obsidian`, `executive`, `editorial`) and 6 layouts (`cover`, `metrics`, `two_column`, `timeline`, `table`, `bullets`).
  - **Structured Word / Writing Engine (`office_create_doc`)**: Produces executive `.docx` + `.md` reports with summary callouts, multi-level headings, bullet blocks, and styled tables.
  - **Formula & Chart Excel Engine (`office_create_excel`)**: Produces `.xlsx` workbooks with frozen headers, zebra striping, auto column widths, native Excel formulas (`AVERAGE`/`ROUND`/`SUM`), and embedded native `BarChart` visuals.
  - **Zero-Python Fallback & Specialist Routing**: Automatically falls back to pure-Rust HTML/Markdown/CSV artifacts when Python is unavailable, and extends LM Studio specialist routing (`llm_client.rs`, `rust_brain.rs`) to writing/PPT/office tasks.
- **JEPA v2 World Model Training Pipeline (`scripts/train_jepa_world_model.py`)**: Upgraded the residual predictor to a **Gated Residual JEPA** with `LayerNorm`, `CosineAnnealingLR`, and **InfoNCE contrastive anti-collapse loss**. Verified on RTX 3060 CUDA (`140 epochs`, `final_cos_loss=0.01685`, `val_normal_surprise=0.4121` vs `val_anomalous_surprise=0.9932`, **`+0.5812` anomaly separation margin**, `1.59 ms` CPU ONNX inference, `0 MB VRAM`).
- **Expanded MCP Server (`mcp_server.rs`)**: Expanded to **12 native Rust MCP tools** (`office_create_ppt`, `office_create_doc`, `office_create_excel` added) with **27 Rust unit tests** passing.

## [0.6.0] - 2026-12-27

### Added
- **Pure-Rust Image-to-Strokes Vectorizer (`image_vectorizer.rs`)**: Zero-OpenCV Canny edge detection + Zhang-Suen single-pixel skeleton thinning + endpoint-first 8-neighbor contour tracing + Douglas-Peucker simplification + Chaikin smoothing. Converts any illustration/photo into ordered drawable vector strokes (`canvas_trace_image` MCP tool).
- **Industrial-Grade 2D CAD Standard (`cad_draw_engine.rs`)**: Added DXF `LTYPE` table (`CONTINUOUS`, `CENTER`, `DASHED`), parametric `rounded_rect` (fillet arcs), `hatch_rect` (45-deg section hatching), `title_block` (engineering sheet frame + 4-cell title block), 15-deg dimension arrowheads, and a 1024x768 blueprint rasterizer with embedded 5x7 vector engineering font and dash-dot centerline rendering.
- **Pure-Rust Local Long-Horizon Memory (`memory_store.rs`)**: Zero-C-dependency rolling JSONL timeline with hybrid keyword + 384-dim DINOv2 visual vector retrieval (`desktop_memory_search` MCP tool, 9 native Rust MCP tools total).

## [0.5.0] - 2026-12-27

### Added
- **Pure-Rust Native CAD DXF Engine (`cad_draw_engine.rs`)**: Generates millimeter-accurate AC1009 (R12) `.dxf` files (layers, lines, rects, circles, arcs, polylines, text annotations) compatible with AutoCAD, SketchUp, FreeCAD, and LibreCAD with zero Python dependency.
- **Pure-Rust SVG Bezier Brush Engine (`cad_draw_engine.rs`, `win_input.rs`)**: Parses `<svg>` primitives and `M/L/H/V/C/Q/Z` cubic/quadratic Bezier paths into smooth screen-space polylines and draws directly onto Paint/Photoshop/Krita/Figma/Whiteboard canvases via `execute_stroke_polyline`, while archiving `.svg` vector outputs.
- **Automatic Local LM Studio Specialist Routing (`llm_client.rs`, `rust_brain.rs`)**: Auto-probes `http://127.0.0.1:1234/v1/models` to route CAD tasks to `CADmium` / `CAD-Coder` / `Qwen2.5-Coder` and drawing tasks to `OmniSVG` / `StarVector` / `Qwen2.5-Coder` / `Qwen2.5-VL` at zero API cost, falling back seamlessly to the primary configured endpoint.
- **Expanded MCP Server (`mcp_server.rs`)**: Added `cad_generate_dxf` and `canvas_draw_svg` (7 native Rust MCP tools total).

## [0.4.0] - 2026-12-27

### Added
- **Native Rust MCP Server (`mcp_server.rs`, `yu-island.exe --mcp`)**: Standard JSON-RPC 2.0 `stdio` MCP server (`2024-11-05`) exposing 5 Windows Computer-Use tools (`desktop_observe`, `desktop_act`, `desktop_verify_latent`, `desktop_macro`, `desktop_watch_check`) with zero Python dependency.
- **Unified Handle Grounding (`@uN` / `@tN`)**: Added `AnchorRegistry` and `resolve_anchor_command` in `action_parser.rs`, shared by both the standalone Rust Brain and the MCP Server to click UIA controls (`@u1..`) and WinRT OCR anchors (`@t1..`) without blind pixel guessing.
- **Pure-Rust Mini-JEPA Surprise Predictor (`ort_engine.rs`)**: Added `encode_action_vec_16` and `RustLatentPredictor` loading `latent_predictor.onnx` natively in Rust (`<1ms` CPU inference) to flag unexpected popups or misclicks ($S_t > 0.45$) directly inside the standalone Rust loop.
- **Zero-Token `Watch` Visual Sentinel (`rust_brain.rs`)**: Submitting keywords in `Watch` mode launches a zero-API-cost, zero-VRAM background WinRT OCR & window-title watcher that alerts via Dynamic Island bubble and TTS on match.

## [0.3.0] - 2026-12-26

### Added
- **Standalone Pure-Rust Multi-Step Brain (`rust_brain.rs`, `llm_client.rs`, `action_parser.rs`)**: Full vision + voice desktop control loop with streaming SSE support for OpenAI, DeepSeek, Anthropic, and local OpenAI-compatible endpoints—no Python runtime required.
- **Pure-Rust Offline Speech & Vision ONNX Engine (`ort_engine.rs`)**:
  - Dynamic `ort v2` (`load-dynamic`) integration with `CPUExecutionProvider` default (`0 MB VRAM`) and 60-second idle unload.
  - Stateful `silero_vad.onnx` (`0.08 ms / 32ms chunk`) with automatic RMS fallback.
  - Pure-Rust 24kHz -> 16kHz resampler, 512-point Radix-2 FFT, 80-dim Kaldi Mel filterbank, LFR `(7, 6)`, ONNX metadata CMVN, and greedy CTC decoder for `sensevoice_int8.onnx` (`26.96 ms / 1s audio`), wired directly into the standalone Rust Brain.
  - Local `dinov2_small.onnx` spatial patch verifier (`64.02 ms / frame`, `8.9x` local contrast).
- **Native Windows Perception (`win_uia.rs`, `winrt_ocr.rs`)**: 120ms-budget `IUIAutomation` control tree extractor and zero-VRAM Windows WinRT OCR Set-of-Mark anchor engine.
- **Tri-Mode Hard Gate & High-Risk Confirm Pill**: Native Rust enforcement for `Guide` / `Drive` / `Watch` modes plus foreground-aware `tokio::sync::oneshot` 15-second confirmation card.
- **Mini-JEPA Latent World Model & Zero-VLM Macros**:
  - 5-stage Python pipeline refactor (`pipeline.py`), `(z_t, a_t, z_{t+1})` trajectory collector (`trajectory_store.py`), residual MLP predictor (`latent_predictor.py` + `scripts/train_latent_predictor.py`), and local macro replay with failure demotion (`macro_engine.rs`, `macro_store.py`, `5.584 ms` match).
- **Built-in Hardware Benchmark CLI & Telemetry HUD (`bench.rs`)**: Added `yu-island.exe --bench [--bench-out <path>]` and a toggleable bottom telemetry HUD (`DXGI · UIA · OCR · PERC · VRAM 0MB`) inside the expanded Dynamic Island.
- **CI/CD & Documentation**: Added GitHub Actions Windows CI/Release workflows, dark vector Hero Banner (`assets/yu-control-hero.svg`), `docs/ARCHITECTURE.md`, `SECURITY.md`, and flagship bilingual READMEs.

### Fixed
- **Windows 11 Borderless Frame Artifact**: Replaced `DWMNCRP_DISABLED` (which triggered classic GDI chrome fallback) with `WS_POPUP` + `DWMWCP_DONOTROUND` + `DWMWA_COLOR_NONE` + `DwmExtendFrameIntoClientArea(-1, -1, -1, -1)` to eliminate the top 1px hairline and titlebar bleed.
- **Single-Instance Guard**: Added `Local\YuControlDynamicIslandSingleInstance` Named Mutex to prevent duplicate Dynamic Island instances.
- **Zero Compiler Warnings**: Resolved all Rust dead-code and clippy warnings across all 15 native modules (`18` Rust tests + `93` Python tests passing).
