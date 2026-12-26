# 鱼control（freefall-windows）自主演进路线图与实现笔记

本文档固化基于当前 `yu-island`（Rust + Tauri 2）与 `skydive_agent`（Python Brain）底座的三期演进路线，并与 Rust 下沉策略对齐，后续开发按阶段逐项推进、不丢失任何设计项。

## 一期（R1）：体验跃升、安全可控与结构解耦

目标：在不推倒重来的前提下，立即可见地提升交互可控性与代码可维护性。

- **灵动岛三模式热切换**：在灵动岛展开栏内嵌 `Guide`（仅屏幕画笔指引不接管）、`Drive`（直接操控）、`Watch`（盯屏监听提醒）一键切换，不再依赖启动参数。
- **高危动作确认微卡片（Confirm Pill）**：对发送消息、删除文件、支付、关闭未保存文档、高危终端命令等动作在灵动岛弹出“允许 / 拒绝”确认卡片，等待点击或口头确认后再执行。
- **Windows 单实例互斥锁**：在 `yu-island` Rust 入口加入 Win32 Named Mutex，避免重复双击快捷方式叠加多个灵动岛实例。
- **拆分 `runtime.py` 动作管线**：将 `src/skydive_agent/agent/runtime.py` 中 1000+ 行的 `_run_goal` 拆分为 `Perception -> Plan -> Ground -> Execute -> Verify` 独立状态机，便于单步测速与模块热插拔。

## 二期（R2）：Rust 感知提速、混合定位与 JEPA 潜空间验证

目标：大幅提升自绘软件点击命中率，同时砍掉 40%–60% 的动作验证延迟与 LLM API 费用。

- **UIA + WinRT OCR + SoM 三级混合定位（Rust 下沉）**：
  - 在 `yu-island` 中复用 `windows 0.61`（开启 `Win32_UI_Accessibility`、`Media_Ocr`），直接基于 `dxgi_capture.rs` 内存中的 BGRA 帧执行 UIA 控件树采集与 Windows 原生 WinRT OCR，叠加 Set-of-Mark (SoM) 编号。
  - 路由优先级：UIA 语义控件 -> WinRT OCR / SoM 编号 -> 通用 VLM 坐标兜底。
- **轻量 ONNX 潜空间状态验证器（JEPA 思路第一步，已定型）**：
  - 本机硬件基线：`RTX 3060 12GB`（需兼顾 AISpeech 2B ~4.5GB 及 AutoCAD / SketchUp 显存）。
  - **首选模型**：`DINOv2-small (vit_small_patch14_dinov2)` 量化 ONNX（22M，INT8 ~24MB / FP16 ~44MB）。通过 Rust `ort` 默认走 CPU（~18ms/帧，0 显存占用），或可选 DirectML / CUDA（~3–5ms/帧，< 250MB 显存，空闲 60 秒自动卸载）。同时输出全局向量与 Patch 网格特征，可直接算点击点周围局部语义变化，抗光标闪烁与动画干扰。
  - **备选模型**：若 `Watch` 模式需要按自然语言规则直接图文匹配画面，可选 `MobileCLIP-S1` 视觉塔 ONNX（21M，~42MB）。
  - 动作执行后比较动作前后潜空间语义距离，替代纯像素 diff，仅在界面疑似未生效、卡死或出现异常弹窗时才触发 `PostActionReflector` 调用 LLM；同时服务于 `Watch` 模式的语义帧门控。
- **本地语音链路进 Rust**：在 `ort` 中接入 Silero VAD + SenseVoice int8 ONNX，使纯中文极速语音链路脱离 Python 依赖。

## 三期（R3）：个人记忆护城河与纯 Rust 主脑闭环

目标：形成可自我沉淀技能的自主 Windows 原生桌面 AI 伴侣。

- **高频任务自动录制为本地可回放技能（Macro）**：将成功执行的重复操作流自动沉淀为“UIA 语义锚点 + 动作序列”本地宏，下次命中直接本地毫秒级回放，无需重复调用 VLM。
- **本地轨迹收集 + 极轻量 Action-Conditioned Latent Predictor（迷你 JEPA 世界模型）**：
  - 持久化本地 `(屏前嵌入 z_t, 动作 a_t, 屏后嵌入 z_{t+1})` 交互轨迹。
  - 训练几 MB 级轻量 Predictor 头，在执行前做 1 步风险预判与候选控件排序。
- **纯 Rust 单二进制主脑闭环**：将 LLM 流式调度（OpenAI / Anthropic / DeepSeek 兼容）、Action Parser、SQLite 记忆与本地 Macro 回放合入 Rust；Python 降级为按需拉起的可选 GPU Sidecar（仅用于 AISpeech 2B 等 PyTorch 大模型或离线 Predictor 训练），日常使用零 Python 依赖。

## 已落地实现笔记（2026-12-26）

### 1. Windows 11 透明悬浮窗彻底去边框（`windows/yu-island/src/win32_island.rs`）

- **坑与根因**：对 Tauri 2 `decorations(false)` 窗口调用 `DWMWA_NCRENDERING_POLICY = DWMNCRP_DISABLED` 会迫使 Windows 回退到 GDI 经典非客户区渲染，把底层残留的标题栏和白边框画出来。
- **正确做法**：
  1. 从 `GWL_STYLE` 显式剥离 `WS_CAPTION | WS_THICKFRAME | WS_BORDER | WS_DLGFRAME | WS_SYSMENU | WS_MINIMIZEBOX | WS_MAXIMIZEBOX`，置为 `WS_POPUP`；同时清理 `GWL_EXSTYLE` 边缘位。
  2. 设置 `DWMWCP_DONOTROUND`、`DWMWA_BORDER_COLOR = DWMWA_COLOR_NONE`、`DWMWA_CAPTION_COLOR = DWMWA_COLOR_NONE`。
  3. 调用 `DwmExtendFrameIntoClientArea(hwnd, &MARGINS { -1, -1, -1, -1 })` 让整个客户区融入 DWM 透明玻璃帧，消除顶边 `y=0` 残留的 1px 边界线。
  4. 调用 `SetWindowPos(..., SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED)` 刷新窗口帧。

### 2. 灵动岛磨砂玻璃 UI 与回复自动弹出（`windows/yu-island/ui/`）

- **视觉结构**：保留顶部居中与暗黑灵动岛物理弹簧，升级为半透明磨砂玻璃（`rgba(11, 13, 18, 0.78)` + `backdrop-filter: blur(22px) saturate(165%)`）+ 1px 玻璃高光描边；收起态仅保留状态灯、极简状态文案、5 柱声波条与一键启停按钮（空闲切麦 / 执行中急停）。
- **回复自动弹出（`is-peeking`）**：收到 `island://bubble` 或快照 `bubble_text` 更新时自动进入 `440px` 宽的回复展示态，按文本实际渲染高度动态撑开弹簧（最高 `136px` 文本区可滚动），普通回复 8 秒自动收起（错误 10 秒），鼠标悬停自动暂停倒计时。
- **编译环境注意**：本机默认 Rust toolchain 为 `gnu`（缺少 `dlltool.exe`），编译 `yu-island` 需显式使用 `cargo +1.100.1-x86_64-pc-windows-msvc build --release`。

### 3. 一期 / 二期 / 三期核心落地进度（2026-12-26）

- **一期（R1，已完成）**：
  - Windows 单实例 Named Mutex 互斥锁（`win32_island.rs` / `main.rs`）。
  - 灵动岛 `指引 / 接管 / 盯屏` 三模式热切换 + Rust 执行层二次硬拦截（`session_bridge.rs` / `skydive_session.py` / `ui/`）。
  - 高危动作确认微卡片 Confirm Pill（`win32_island.rs` / `session_bridge.rs` / `main.rs` / `ui/`，15 秒超时安全拒绝 + `Esc` 急停联动）。
  - 五阶段动作管线解耦（`src/skydive_agent/agent/pipeline.py` + `runtime.py`）。
- **二期（R2，Rust 原生感知与本地 ONNX 推理已完成）**：
  - Rust 原生 Windows UIA 控件树（`windows/yu-island/src/win_uia.rs`）与 WinRT OCR + SoM 坐标锚点引擎（`windows/yu-island/src/winrt_ocr.rs`），复用 `windows 0.61` 零显存、零额外 crate。
  - Rust `ort v2`（`load-dynamic` 加载 `onnxruntime.dll`）落地 `RustDinov2Verifier`、`RustSileroVad`、`RustSenseVoiceAsr`（`windows/yu-island/src/ort_engine.rs`），真机实测加载 `C:\Users\12286\.yu-control\models\dinov2_small.onnx`（84.3 MB，CPU 0 显存，局部按钮语义变化精准区分，支持 60 秒空闲卸载）。
  - Python 侧同步保留 `src/skydive_agent/agent/latent_verifier.py` 与 `scripts/export_dinov2_onnx.py`。
- **三期（R3，纯 Rust 主脑闭环、Macro 录制回放与迷你 JEPA 预测器已完成）**：
  - 纯 Rust 流式多协议视觉 LLM 客户端（`windows/yu-island/src/llm_client.rs`，支持 OpenAI / DeepSeek / Anthropic SSE 逐行流式输出）与纯 Rust 动作解析器（`windows/yu-island/src/action_parser.rs`）。
  - 纯 Rust 独立多步看屏操控主脑闭环（`windows/yu-island/src/rust_brain.rs`：DXGI 抓屏 -> UIA+WinRT OCR -> 流式 VLM -> 高危闸门+Win32 执行 -> Rust `ort` DINOv2 语义验证 -> 自动沉淀本地 Macro），Python Brain 离线时亦可独立运行，Python 降级为可选 GPU Sidecar。
  - 本地 Macro 录制与零 VLM 回放（Rust `macro_engine.rs` + Python `macro_store.py` 共享 `~/.yu-control/macros.json`）。
  - 本地 `(z_t, a_t, z_{t+1})` 轨迹收集器（`trajectory_store.py`）与极轻量 Action-Conditioned Latent Predictor 迷你 JEPA 世界模型（`latent_predictor.py` + `scripts/train_latent_predictor.py`，残差 MLP 导出 <1MB ONNX）。
