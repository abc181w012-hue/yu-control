<div align="center">

<img src="assets/yu-control-hero.svg" width="100%" alt="yu-control — Windows-Native Rust Dynamic Island Desktop Agent" />

# 鱼control (yu-control)

### Windows-Native Rust Dynamic Island Desktop Agent with Local ONNX Perception & Mini-JEPA Latent World Model

**You Speak, I Act — 当操作系统内核级工程、纯 Rust 离线多模态推理与 JEPA 潜空间世界模型汇于一粒 36px 灵动岛。**

[![CI](https://img.shields.io/github/actions/workflow/status/abc181w012-hue/yu-control/ci.yml?branch=main&style=flat-square&label=CI%20Windows%20x64)](.github/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2021%20%7C%2024%20Native%20Modules-000000?style=flat-square&logo=rust)](windows/yu-island)
[![Tauri 2](https://img.shields.io/badge/Tauri-2.x%20%2B%20Win32%2FDWM-24C8D8?style=flat-square&logo=tauri)](windows/yu-island/Cargo.toml)
[![MCP](https://img.shields.io/badge/MCP%20Server-13%20Native%20Rust%20Tools%20(--mcp)-EA580C?style=flat-square)](windows/yu-island/src/mcp_server.rs)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-ort%20v2%20%7C%200%20VRAM%20Default-005CED?style=flat-square&logo=onnx)](windows/yu-island/src/ort_engine.rs)
[![JEPA](https://img.shields.io/badge/World%20Model-Pure--Rust%20yu--jepa--train%20%2B%20Outcome--Lab-7C3AED?style=flat-square)](windows/yu-jepa-train)
[![Tests](https://img.shields.io/badge/Tests-72%20Rust%20%2B%20289%20Python%20Passing-16A34A?style=flat-square)](tests)
[![License](https://img.shields.io/badge/License-Apache%202.0-475569?style=flat-square)](LICENSE)

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="docs/JINGLING_PLAN.md">鲸灵计划</a> &nbsp;|&nbsp; <a href="docs/ENGINEERING_LESSONS.md">工程教训</a> &nbsp;|&nbsp; <a href="docs/ARCHITECTURE.md">架构白皮书</a> &nbsp;|&nbsp; <a href="SECURITY.md">安全模型</a> &nbsp;|&nbsp; <a href="CHANGELOG.md">更新日志</a> &nbsp;|&nbsp; <a href="docs/ROADMAP.md">路线图</a>
</p>

</div>

---

## 官方 v0.8.0 电影级发布会宣传片（1080p · 40s）

<div align="center">
  <a href="https://github.com/abc181w012-hue/yu-control/releases/download/v0.8.0/yu-control-v0.8.0-cinema-trailer.mp4" title="点击观看 yu-control v0.8.0 电影级发布会宣传片（1080p）">
    <img src="assets/yu-control-cinema-poster.jpg" width="92%" alt="yu-control v0.8.0 电影级发布会宣传片 — 点击观看 1080p 高清 MP4" />
  </a>
  <p>
    <a href="https://github.com/abc181w012-hue/yu-control/releases/download/v0.8.0/yu-control-v0.8.0-cinema-trailer.mp4"><strong>▶ 立即观看 / 下载 1080p 电影级宣传片（MP4 · 10.3 MB）</strong></a>
    &nbsp;·&nbsp;
    <a href="https://github.com/abc181w012-hue/yu-control/releases/tag/v0.8.0"><strong>v0.8.0 发布页与安装包</strong></a>
  </p>
</div>

---

## 为什么重构？— 桌面智能体的四个真问题

市面上的开源 GUI Agent / Skydive 复刻大多停留在「Python 胶水 + Electron 套壳 + 截图发云端盲猜坐标」的演示阶段，在真实 Windows 生产环境下会立刻撞上四堵墙：

1. **交互侵入与性能失控**：Electron 客户端常驻 600MB–1GB 内存，系统窗框与标题栏遮挡工作区；截屏、音频、控件树跨进程反复序列化，端到端延迟动辄 3–5 秒。
2. **自绘界面定位失灵**：微信、Electron、网页 Canvas、专业 CAD/设计软件的控件树残缺，纯 VLM 坐标盲点极易点偏。
3. **验证昂贵且显存冲突**：动作后靠纯像素 diff 会被光标闪烁、聊天滚动、视频动效误导；每步调用慢速 Reflector LLM 又慢又烧钱；常驻视觉/语音大模型直接挤爆中端显卡（如 RTX 3060 12GB）留给专业软件的显存。
4. **缺少不可绕过的安全边界**：AI 一旦误判，在微信里直接回车发错消息、在资源管理器误删文件、或在未保存文档上触发 `Alt+F4`，后果不可逆。

**鱼control (`v1.1.0`)** 以 **Rust 唯一物理桌面输入权威**为安全底座（`InputLedger` 账本 + `Clean/Injecting/Releasing/Unknown` 状态机 + `GetAsyncKeyState(0x8000)` 高位回读 + 部分 `SendInput` 恢复），全面融合 **PointerLease 指针租约归位**、**物理键鼠双通道即时接管（`takeover_epoch` 单调递增 + 恢复前强制 `Reobserve` + 过滤音量媒体键与 AltGr）**、**全链路 `intent_generation` 围栏（`stale_dispatch = 0`）**、**纯礼貌语不打断与强类型零模型本地快车道（Typed Local Fast Path）**、**模型感知无损视觉缩放（`smart_crops`：DeepSeek `1722×966` / Claude `1568`）**、**过滤时钟跳秒的自适应 UIA 稳定等待**、**本地编辑器安全流式草稿（`GuardedDraftStreamer`）**、**16kHz 双工音频时钟对齐（`DuplexClockAligner`）**、**Windows IME 与混合 DPI 兼容路由（`app_compat`）**、**一键 API 协议自动探测（`probe_llm_endpoint`）**以及 **工业级 CAD / 商业 Office 工坊**，通过 **`yu-island.exe --mcp`** 暴露 **13 个原生 Rust 工具**，并经 **72 项 Rust + 289 项 Python 自动化回归测试**验证（配套独立隔离的 `outcome-lab/` 动作后置条件验真基准）。

### 架构代差量化对比

| 评估维度 | 常见 Electron + Python GUI Agent | **鱼control (`v1.1.0` 纯 Rust 原生)** |
| :--- | :--- | :--- |
| **分发体积与运行时** | `180 MB+`（Electron + 强制 Python 环境） | **`~6.3 MB` 单二进制**（零强制 Python 依赖） |
| **常驻内存占用** | `600 MB – 1.2 GB` | **`~96 MB`**（含 WebView2 + 60Hz 穿透 + 音频/抓屏守护线程） |
| **默认 GPU 显存占用** | `4 – 8 GB`（挤占 CAD / 3D / 游戏显存） | **`0 MB`（全量 CPU ONNX）**，可选 GPU 并在 60s 空闲后自动卸载 |
| **离线中文语音延迟** | `600 – 1500 ms`（跨进程 IPC + Python DSP） | **`0.08 ms` VAD + `26.96 ms / 1s` ASR**（纯 Rust FFT/Fbank/CMVN/CTC） |
| **动作后状态验证** | `2 – 4 s` + 双倍云端 VLM Token（或脆弱像素 diff） | **`64.02 ms` / `$0` / `8.9x` 局部对比度**（DINOv2 + `<1ms` Mini-JEPA 惊奇度） |
| **高频任务重复执行** | 每次重新截图发云端规划 | **`5.58 ms` 零 VLM 宏回放**（连续失败自动降权回退 VLM） |
| **高危操作安全边界** | 仅靠 System Prompt 软约束 | **Win32 网关硬拦截 + 15s Confirm Pill + 硬件双击 `Esc` + DPAPI 加密** |

---

## 系统全景架构

```mermaid
flowchart TB
    subgraph OS["Windows 11 原生系统层 (Win32 / DWM / DXGI / WASAPI / COM)"]
        S_CAP["DXGI Desktop Duplication / GDI 回退"]
        S_AUD["WASAPI 24kHz 采集 + CoreAudio 扬声器峰值回声门控"]
        S_UIA["IUIAutomation ControlViewWalker (120ms 硬预算)"]
        S_OCR["WinRT OcrEngine (zh-Hans-CN 原生零显存)"]
        S_INP["Win32 SendInput + UIPI 提权检测 + DPAPI 系统密钥库"]
    end

    subgraph RUST["yu-island.exe — 纯 Rust 单进程原生核心 (15 Modules · 5.35 MB · 零强制 Python 依赖)"]
        UI["无边框磨砂灵动岛 + 60Hz 动态穿透 + 截屏隐身 + 极客遥测 HUD"]
        ORT["Rust ort v2 (load-dynamic): Silero VAD + 纯 Rust FFT/Fbank SenseVoice + DINOv2-small"]
        LLM["多协议流式多模态 SSE 客户端 (OpenAI / DeepSeek / Anthropic)"]
        ACT["Action Parser + 本地 Macro 零 VLM 毫秒级回放引擎"]
        SAFE["四重安全护栏: 三模式硬拦截 + 前台窗口风险评估 + Confirm Pill (15s) + 双击 Esc 急停"]
        BRAIN["rust_brain: 独立多步视觉操控闭环 (抓屏 -> UIA/OCR -> SSE -> 安全执行 -> DINOv2 验证 -> 宏沉淀)"]
    end

    subgraph PY["可选 Python Sidecar (高阶长程记忆 / GPU 语音大模型 / 离线世界模型训练)"]
        PIPE["五阶段可插拔管线: Perception -> Plan -> Ground -> Execute -> Verify"]
        TRAJ["TrajectoryStore: 冻结 DINOv2 (z_t, a_t, z_{t+1}) 轨迹持久化"]
        JEPA["迷你 JEPA 世界模型: 384+16 -> 256 -> 384 残差 MLP (<1MB ONNX, <1ms CPU 惊奇度自检)"]
    end

    S_CAP --> BRAIN
    S_UIA --> BRAIN
    S_OCR --> BRAIN
    S_AUD --> ORT --> BRAIN
    BRAIN <--> LLM
    BRAIN --> ACT --> SAFE --> S_INP
    BRAIN <--> UI
    RUST <==>|可选 WebSocket 二进制流 + JSON 控制面| PY
    PIPE --> TRAJ --> JEPA
```

---

## 真机实测基准（`yu-island.exe --bench`）

以下数据由 **Release 编译版 `yu-island.exe`（5.35 MB，0 编译器警告）** 在 Windows 11 x64 工作站（RTX 3060 12GB，本地 ONNX 推理全量运行于 CPU、**0 MB 显存占用**）通过内置 `--bench` 命令直接实测产出：

| 核心子系统 | Release 实测延迟 / 指标 | 实测细节 |
| :--- | :--- | :--- |
| **DXGI 屏幕捕获与编码** | `20.35 ms` | 1280x720 缩放，JPEG 64.4 KB |
| **Rust `IUIAutomation` 控件树** | `25.47 ms` | 前台窗口交互控件提取（120ms 硬预算内） |
| **Windows WinRT OCR SoM** | `150.65 ms` | 14 处文本坐标锚点，0 VRAM |
| **Rust `ort` DINOv2-small ONNX** | `64.02 ms / 帧` | 非点击区 `far=0.077` vs 目标按钮 `hit=0.682`（**8.9x 空间区分度**），0 VRAM |
| **Rust `ort` Silero VAD ONNX** | `0.08 ms / 32ms 帧` | 状态化 `[2, 1, 128]` 端点检测，0 VRAM |
| **Rust `ort` SenseVoice int8 ONNX** | `26.96 ms / 1s 音频` | 纯 Rust 80 维 Fbank + LFR + CMVN + CTC，0 VRAM |
| **本地 Macro 零 VLM 匹配** | `5.584 ms` | 零 Token 消耗、毫秒级命中已录制动作宏 |

在本机复现完整基准报告：

```powershell
.\yu-island.exe --bench --bench-out .\bench_report.md
```

---

## 核心技术深水区剖析

### 1. Win32 / DWM 合成器级无边框透明悬浮、60Hz 动态穿透与极客遥测 HUD
- **根治 Windows 11 透明窗边框残留**：对 Tauri 2 `decorations(false)` 窗口直接设置 `DWMNCRP_DISABLED` 会迫使系统回退 GDI 经典非客户区，露出灰白标题栏与边框。`win32_island.rs` 通过 `GWL_STYLE` 剥离全部经典窗框位并置 `WS_POPUP`，组合 `DWMWCP_DONOTROUND`、`DWMWA_BORDER_COLOR = 0xFFFFFFFE`、`DWMWA_CAPTION_COLOR = 0xFFFFFFFE` 与全窗玻璃延伸 `DwmExtendFrameIntoClientArea(-1, -1, -1, -1)`，彻底抹除顶边 `y=0` 的 1px 系统分界线。
- **物理弹簧与 60Hz 动态点击穿透**：前端采用二阶阻尼胡克弹簧（刚度 `380`、阻尼 `27`，保留中途变速动量），实时同步胶囊几何包围盒至独立 Rust `yu-island-hittest` 线程，60Hz 动态切换 `WS_EX_TRANSPARENT`；全屏画笔层与灵动岛同时启用 `WDA_EXCLUDEFROMCAPTURE`，AI 截屏与系统录屏完全不可见。
- **实时底层遥测 HUD**：展开态指令舱底部常驻极客遥测条 `DXGI · UIA N · OCR N · PERC Xms · VRAM 0MB`（可在设置抽屉一键开关），直观暴露底层感知管线的实时吞吐与零显存状态。
- **单实例保护**：入口注册 `Local\YuControlDynamicIslandSingleInstance` Named Mutex，二次启动直接唤醒既有灵动岛，杜绝窗口叠加。

### 2. 零外部 C/C++ DSP 库的纯 Rust 多模型 ONNX 引擎（`ort v2 load-dynamic`）
在不引入任何 C/C++ 静态音频库的前提下，`ort_engine.rs` 在纯 Rust 中实现了完整的多模态本地推理栈：
- **纯 Rust 音频 DSP 前端**：手写 24kHz -> 16kHz 线性重采样、512 点 Cooley-Tukey Radix-2 实数 FFT、80 通道 Kaldi 风格 Mel 滤波器组、Pre-emphasis (`0.97`) + Hamming 窗、LFR `(window=7, shift=6)` 560 维帧拼接；运行时直接从 `sensevoice_int8.onnx` 的 Custom Metadata 读取 560 维 `neg_mean` 与 `inv_stddev` 完成精确 CMVN 归一化，经 `ort v2` 推理与 CTC 贪婪解码输出带标点中英文本（Release 实测 **26.96 ms / 1s 音频**）。
- **Silero VAD 状态机**：完整维护 `[2, 1, 128]` 隐藏状态与标量采样率张量（Release 实测 **0.08 ms / 32ms 帧**），在 `yu-rust-voice` 线程实现 640ms 静音端点自动切分，缺失权重时自动平滑降级为 RMS 能量门控。
- **显存友好策略**：默认全程走 `CPUExecutionProvider`（**0 显存常驻**），支持可选 CUDA/DirectML 并在 **空闲 60 秒后自动卸载释放会话**，与大型 3D/CAD/渲染软件及 GPU 语音大模型零显存冲突。

### 3. JEPA 潜空间表征在桌面 GUI Agent 的工程化落地
传统像素差分无法区分「光标闪动/消息滚动」与「按钮真正触发界面跃迁」。鱼control 引入 **JEPA（Joint Embedding Predictive Architecture）** 思路，将冻结视觉表征、局部空间变化度量与动作条件世界模型拆解为两阶段务实落地：

1. **冻结 `DINOv2-small` 局部空间验证器（Phase 2 已实测）**：
   - 将动作前后截屏编码为全局向量 $\mathbf{z}_t \in \mathbb{R}^{384}$ 与空间网格 $\mathbf{Z}_t \in \mathbb{R}^{16 \times 16 \times 384}$。
   - 对带坐标的点击操作，计算全局语义距离与点击归一化坐标 $(x, y)$ 周围 $3 \times 3$ 邻域 Patch 局部语义距离的极大值：
     $$d_{\text{eff}} = \max\!\left(1 - \langle \mathbf{z}_t, \mathbf{z}_{t+1} \rangle,\; \frac{1}{|\mathcal{N}(x,y)|}\sum_{(i,j)\in\mathcal{N}(x,y)} \left(1 - \langle \mathbf{Z}_t^{i,j}, \mathbf{Z}_{t+1}^{i,j} \rangle\right)\right)$$
   - **真机 Release CPU 实测（0 显存）**：单帧编码 **`64.02 ms`**；仅变更右下角局部按钮区域时，非目标区局部距离 `0.077`，目标按钮区局部距离 **`0.682`**（**8.9x 空间区分度**），有效替代大量耗时 2–4 秒的慢速 LLM 反思调用。

2. **动作条件残差世界模型 — Mini JEPA Predictor（Phase 3 已闭环）**：
   - 后台自动采集 `(z_t, a_t, z_{t+1})` 转移轨迹（`fp16` 压缩 `.npz` + `events.jsonl`，容量上限自动滚动清理）。
   - 将动作指令编码为 16 维归一化特征向量 $\mathbf{a}_t$（动词 one-hot + 归一化坐标/位移/文本长度/组合键标记），训练极轻量残差 MLP：
     $$\hat{\mathbf{z}}_{t+1} = \mathrm{L2Norm}\!\left(\mathbf{z}_t + f_\theta([\mathbf{z}_t;\,\mathbf{a}_t])\right), \quad \mathcal{L} = 1 - \langle \hat{\mathbf{z}}_{t+1}, \mathbf{z}_{t+1} \rangle$$
   - 导出 ONNX 仅 **~0.8 MB**，CPU 推理 **< 1ms**。在验证阶段计算惊奇度 $S_t = 1 - \langle \hat{\mathbf{z}}_{t+1}, \mathbf{z}_{t+1}^{\text{actual}} \rangle$，当 $S_t > 0.45$（实际界面与世界模型预期严重偏离，如意外弹窗或点偏跳页）时强制唤醒慢速 Reflector 纠偏。

### 4. 四重不可绕过安全护栏
- **三模式执行层硬隔离**：`指引 (Guide)` / `接管 (Drive)` / `盯屏 (Watch)` 不仅同步至后端，更在 Rust 物理输入网关层做二次硬拦截，非 `drive` 模式下绝对禁止任何模拟键鼠事件。
- **上下文感知高危确认微卡片（Confirm Pill）**：实时读取 `GetForegroundWindow` 标题，对 `Alt+F4`、`Ctrl+W`、`Shift+Delete`、聊天/支付窗口（微信/QQ/钉钉/飞书/收银台）回车发送、资源管理器删除、破坏性终端文本自动通过 `tokio::sync::oneshot` 挂起并弹出 15 秒倒计时确认卡。
- **硬件级双击 `Esc` 急停**：独立线程轮询 `GetAsyncKeyState(VK_ESCAPE)`，380ms 内双击立即中断全部活跃任务、拒绝所有挂起确认卡并停止 TTS。
- **Windows DPAPI 凭据保护**：API Key 通过 `CryptProtectData` 绑定当前 Windows 账户加密落盘，绝不以明文出现。

### 5. 多线程并发拓扑与高频技能零 VLM 回放

| 线程 / 运行时 | 职责 | 延迟 / 预算 |
| :--- | :--- | :--- |
| `yu-island-hittest` | 60Hz 弹簧包围盒鼠标穿透切换 + 双击 `Esc` 急停 | 16ms 周期 |
| `yu-island-hotkey` | 全局 `Alt+Space` 热键唤出指挥台 | 事件驱动 |
| `yu-dxgi-stream` | DXGI/GDI 抓屏 + `64x36` 网格差分 + 单飞异步 UIA/WinRT OCR + HUD 遥测 | UIA <= 120ms |
| `yu-rust-voice` | 离线 24k->16k 重采样 + Silero VAD + SenseVoice ONNX -> Rust 主脑 | 0 显存 CPU |
| `yu-coreaudio-meter` | 系统扬声器实时峰值采样，防止 TTS 播报触发回声自激 | 持续门控 |
| `tokio` async runtime | 多协议流式视觉 SSE + WebSocket + `oneshot` 高危确认闸门 + 本地 Macro 回放 | 5.58ms 宏命中 |

---

## 工程实证与测试覆盖

- **Rust 原生客户端（`windows/yu-island/src/`，20 个核心模块）**：`cargo test` **27 passed, 0 failed**，**0 warnings**（真机验证 `DINOv2-small`、`Silero VAD`、`SenseVoice int8`、`IUIAutomation`、`WinRT OCR`、`DXGI`、`DPAPI`、高危闸门、动作解析、Macro 引擎、工业 CAD/SVG、Canny/Zhang-Suen 图像矢量化、长程记忆、Office 工坊与 MCP 服务）。
- **Python Brain 与世界模型工具链**：`pytest` **198 passed**（覆盖五阶段可插拔管线、潜空间验证器、Macro 录制与降权回退、轨迹存储、门控 JEPA v2 预测器端到端训练与 ONNX 推理、WebSocket 会话与安全守卫）。

---

## 快速开始

### 1. 纯 Rust 独立使用（Windows，零 Python 依赖）
1. 解压 Release 包 `yu-control-v0.3.0-windows-x64.zip`（`7.95 MB`，内含 `yu-island.exe` 与 `onnxruntime.dll`）。
2. 运行 `yu-island.exe`，按 `Alt+Space` 或悬停顶部灵动岛打开设置，配置任意 OpenAI / DeepSeek / Anthropic 或本地 LM Studio（`http://127.0.0.1:1234/v1`）接口即可直接语音或文字操控桌面。
3. 将本地 ONNX 模型放至 `%USERPROFILE%\.yu-control\models\` 自动激活全部离线感知能力：
   - `dinov2_small.onnx`（潜空间状态验证器）
   - `silero_vad.onnx`（本地语音端点检测）
   - `sensevoice_int8.onnx` + `sensevoice_tokens.txt`（本地离线中英语音识别）
   - `latent_predictor.onnx`（个人迷你 JEPA 预测器）

### 2. 接入 Claude Code / Cursor / Windsurf（原生 Rust MCP Server）
同一个 `yu-island.exe` 二进制内置标准 JSON-RPC 2.0 `stdio` MCP Server（协议 `2024-11-05`），暴露 **13 个原生工具**：`desktop_observe`、`desktop_act`、`desktop_act_and_verify`、`desktop_verify_latent`、`desktop_macro`、`desktop_watch_check`、`desktop_memory_search`、`cad_generate_dxf`、`canvas_draw_svg`、`canvas_trace_image`、`office_create_ppt`、`office_create_doc` 与 `office_create_excel`：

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

### 3. 源码构建、基准测试与世界模型训练
```powershell
# 编译 Rust 原生灵动岛（MSVC 工具链）
cd windows/yu-island
cargo test
cargo build --release

# 运行本机 7 大子系统硬件基准测试
.\target\release\yu-island.exe --bench --bench-out .\bench_report.md

# 一键导出 DINOv2-small ONNX 编码器
python scripts/export_dinov2_onnx.py

# 使用 InfoNCE 抗坍塌损失训练并导出门控 JEPA v2 预测器（~1MB ONNX，1.59ms CPU）
python scripts/train_jepa_world_model.py
```

## 实验研究：Outcome Lab（动作结果判断）

[`outcome-lab/`](outcome-lab/README.md) 是一套独立于核心运行时的可复现实验，研究“这一步操作是否达成意图”（`success` / `no_effect` / `unexpected`），而不是只看画面是否变化。

- 当前包含 4 款受控 Windows 软件（计算器、画图、字符映射表、WinRAR 文件选择）的 256 步采集样本、独立标签/像素/UIA 审计、无训练基线与分层人工复核模板。
- 只依赖通用变化信号的留一软件 MLP 探针未通过未见软件测试；逐软件动作条件化后置条件验证器在已见 schema 上达到 1.000，但这是人工规则的上界诊断，不是通用模型。
- 因此该实验**尚未接入自动重试、反思门控或默认判断逻辑**，也不修改现有潜向量模型；是否接入必须以未见软件测试通过为前提。

---

## 协议与致谢

本项目基于 [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)（Apache-2.0）深度重构与独立演进，遵循 **Apache-2.0** 协议开源。
