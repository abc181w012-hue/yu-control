# Security Policy & Threat Model

**yu-control** is a local desktop automation agent capable of observing screen content, listening to microphone audio, and injecting synthetic mouse and keyboard input on Windows 10/11. Because desktop control carries higher blast radius than pure chat assistants, security boundaries are enforced in native Rust rather than prompt instructions alone.

---

## 1. Defense-in-Depth Guardrails

### Layer 1: Tri-Mode Native Hard Gate
The execution mode (`Guide` / `Drive` / `Watch`) is enforced directly inside the Rust input gateway (`session_bridge.rs` / `win32_input.rs`):
- **`Guide`**: Allows screen ink annotations and replies only; hard-blocks all `SendInput` mouse and keyboard injection.
- **`Watch`**: Passive background observation; hard-blocks all `SendInput` injection.
- **`Drive`**: Required to dispatch synthetic input, still subject to Layer 2 and Layer 3.

### Layer 2: Context-Aware High-Risk Confirmation (`Confirm Pill`)
Before executing high-impact actions, `assess_command_risk` inspects the command payload together with the live `GetForegroundWindow` title and suspends execution via a `tokio::sync::oneshot` channel for up to **15 seconds** (fail-closed on timeout):

| Risk Category | Trigger Examples | Default Policy |
| :--- | :--- | :--- |
| Destructive Window / File Shortcuts | `Alt+F4`, `Ctrl+W`, `Shift+Delete`, Explorer delete | Suspend & require Confirm Pill approval |
| Messaging / Payment Submission | `Enter` while foreground title matches WeChat / QQ / DingTalk / Feishu / Checkout / Payment | Suspend & require Confirm Pill approval |
| Destructive Shell / System Text | `rm -rf`, `Remove-Item -Recurse -Force`, `format`, `shutdown`, `reg delete` | Suspend & require Confirm Pill approval |
| Timeout or Dismissal | User ignores card for 15s or clicks Reject | Auto-reject and abort action |

### Layer 3: Hardware-Level Emergency Stop
A dedicated Win32 thread polls `GetAsyncKeyState(VK_ESCAPE)`. Double-tapping `Esc` within `380 ms` immediately cancels active tasks, rejects any pending confirmation card, and stops TTS playback regardless of WebView UI responsiveness.

### Layer 4: OS Privilege & Credential Isolation
- **UIPI Respect**: By default, `yu-island.exe` runs at standard user integrity level and cannot inject input into elevated (Administrator) windows unless the user explicitly triggers elevation via UAC.
- **Windows DPAPI Vault**: Model API keys are encrypted per Windows user account using `CryptProtectData` (`dpapi_store.rs`) and are never written in plaintext to repository files or logs.
- **Capture Stealth**: The Dynamic Island and ink overlay set `WDA_EXCLUDEFROMCAPTURE` so private UI state and confirmation prompts are excluded from desktop capture buffers.

---

## 2. Local Privacy Guarantee

- **Offline Perception**: DXGI screen capture, `IUIAutomation` tree extraction, WinRT OCR, Silero VAD, SenseVoice int8 ASR, and DINOv2-small latent verification all execute locally on CPU (`0 MB VRAM`) without uploading raw audio or intermediate frames.
- **External Network Traffic**: Outbound HTTPS requests occur only to the user-configured Vision LLM endpoint (`Base URL` in Settings). Using a local OpenAI-compatible server (e.g., LM Studio at `http://127.0.0.1:1234/v1`) keeps the entire pipeline 100% offline.

---

## 3. Reporting a Vulnerability

If you discover a security issue (such as a risk-gate bypass, credential leak, or unintended input injection outside `Drive` mode):
1. Do **not** open a public issue with exploit details against third-party environments.
2. Open a private security advisory on GitHub or contact the repository maintainer directly with reproduction steps and affected commit hash.
3. Confirmed bypasses of the Rust safety gate or DPAPI storage are treated as high-priority fixes.
