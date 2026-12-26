# Changelog

All notable changes to **yu-control** are documented in this file.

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
