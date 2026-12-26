# yu-control Architecture Whitepaper

本文档记录 `yu-control` (`v0.3.0`) 的底层系统架构、线程拓扑、二进制协议、纯 Rust DSP/ONNX 推理链路与 JEPA 潜空间世界模型闭环设计。

---

## 1. 设计目标与工程约束

1. **单二进制自主运行**：Windows 客户端 `yu-island.exe`（`5.35 MB` Release）独立完成视觉感知、离线中文语音、多协议流式 VLM 规划、安全门控、键鼠执行与本地 Macro 回放，不强制依赖 Python 运行时。
2. **默认零显存占用**：所有本地视觉与语音 ONNX 模型默认运行在 `CPUExecutionProvider`（0 MB VRAM），支持可选 CUDA/DirectML 并在空闲 60 秒后自动卸载，避免与 RTX 3060 12GB 等单卡工作站上的 CAD / 3D 渲染 / 本地大模型争抢显存。
3. **非侵入交互与不可绕过安全边界**：无边框透明灵动岛在胶囊外保持 100% 点击穿透与截屏隐身，所有物理输入指令必须经过 Rust 侧三模式硬门控与高危动作确认闸门。

---

## 2. 进程与线程拓扑

`yu-island.exe` 采用「原生 OS 实时线程 + Tokio 异步运行时 + WebView2 轻量渲染层」的混合并发模型：

| 线程 / 执行器 | 源码模块 | 调度策略 | 核心职责 |
| :--- | :--- | :--- | :--- |
| Main / WebView2 UI | `main.rs`, `ui/island.js` | 消息循环 + `requestAnimationFrame` | 二阶阻尼胡克弹簧渲染、指令舱、Confirm Pill、极客遥测 HUD |
| `yu-island-hittest` | `win32_island.rs` | 60Hz（16ms 轮询） | 实时比对光标坐标与弹簧包围盒，动态切换 `WS_EX_TRANSPARENT`；监听 380ms 内双击 `Esc` 急停 |
| `yu-island-hotkey` | `win32_island.rs` | Win32 `GetMessageW` 阻塞 | 全局 `Alt+Space` 热键唤出/固定/收起指挥台 |
| `yu-dxgi-stream` | `dxgi_capture.rs`, `session_bridge.rs` | 帧驱动 + 单飞异步 | DXGI Desktop Duplication（异常回退 GDI）、`64x36` 网格差分、120ms 硬预算 UIA 与 WinRT OCR 提取、刷新 HUD |
| `yu-rust-voice` | `audio_io.rs`, `ort_engine.rs` | 32ms 音频帧驱动 | WASAPI 24kHz -> 16kHz 重采样、Silero VAD 端点切句、纯 Rust DSP + SenseVoice int8 推理直连 `rust_brain` |
| `yu-coreaudio-meter` | `audio_io.rs` | 连续峰值采样 | 监听系统扬声器输出峰值，TTS 播报期间动态抑制麦克风防回声自激 |
| Tokio Async Runtime | `rust_brain.rs`, `llm_client.rs`, `macro_engine.rs` | 多线程工作窃取 | SSE 流式多模态 LLM、Action Parser、Local Macro 优先匹配、`tokio::sync::oneshot` 高危确认闸门、可选 Python WebSocket 桥接 |

---

## 3. Win32 / DWM 无边框合成与 60Hz 穿透状态机

### 3.1 消除 Windows 11 透明窗边框残留
在 Windows 11 上，对 Tauri 2 `decorations(false)` 窗口调用 `DWMWA_NCRENDERING_POLICY = DWMNCRP_DISABLED` 会迫使系统回退至经典 GDI 非客户区，在顶部暴露出灰白标题栏与 1px 边框。

`win32_island.rs` 采用四步原生组合彻底消除边框：
1. `GetWindowLongW(GWL_STYLE)` 剥离 `WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU`，置入 `WS_POPUP`。
2. `DwmSetWindowAttribute(DWMWA_WINDOW_CORNER_PREFERENCE = DWMWCP_DONOTROUND)` 关闭系统强制圆角裁切。
3. `DWMWA_BORDER_COLOR` 与 `DWMWA_CAPTION_COLOR` 均设为 `DWMWA_COLOR_NONE (0xFFFFFFFE)`。
4. `DwmExtendFrameIntoClientArea(hwnd, MARGINS{-1, -1, -1, -1})` 将玻璃合成扩展至全客户端区域，配合 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` 实现截屏隐身。

### 3.2 物理弹簧与包围盒同步
前端维护二阶阻尼胡克弹簧（刚度 $k = 380$，阻尼 $c = 27$）：

$$
a(t) = k\bigl(x_{\text{target}} - x(t)\bigr) - c\,v(t)
$$

当宽度、高度变化超过 `2px` 或固定状态变化时，经 `update_capsule_bounds` 原子写入共享状态；`yu-island-hittest` 线程每 16ms 读取鼠标屏幕坐标并在胶囊内外无闪烁切换 `WS_EX_TRANSPARENT`。

---

## 4. 二进制媒体流帧头协议（可选 Python Sidecar 通道）

当用户启用可选 Python GPU Sidecar 时，Rust 端通过 WebSocket 二进制帧向本地 Brain 推送视频与音频流，帧头采用紧凑的大端序（Big-Endian）结构：

| 字节偏移 | 长度 | 类型 | 含义 |
| :--- | :--- | :--- | :--- |
| `0` | 1 B | `u8` | 媒体类型标识（`0x01` = JPEG 屏幕帧，`0x02` = 24kHz PCM16 音频块） |
| `1..9` | 8 B | `u64 (BE)` | 毫秒级单调时间戳（Unix Epoch ms） |
| `9..13` | 4 B | `u32 (BE)` | 附加元信息 / 帧序号或采样率 |
| `13..` | N B | `[u8]` | 原始 JPEG 载荷或 PCM16 Little-Endian 字节流 |

---

## 5. 纯 Rust 离线声学前端与 ONNX Runtime 动态加载

`ort_engine.rs` 通过 `ort v2` 的 `load-dynamic` 特性在运行时动态加载同目录 `onnxruntime.dll`，无需编译期静态链接大型推理库。

### 5.1 Silero VAD 推理契约
- 输入：`input: [1, 512] f32`（16kHz 32ms 窗）、`state: [2, 1, 128] f32`、`sr: scalar int64`（0 维张量 `[0usize; 0]`，值 `16000`）。
- 输出：语音概率标量 + 更新后的 `stateN [2, 1, 128]`。
- Release 实测延迟：`0.08 ms / 32ms 帧`，连续静音 `640 ms` 触发切句。

### 5.2 SenseVoice int8 纯 Rust DSP 流水线
完整声学前端不依赖任何 C/C++ FFT 或 Kaldi 库：
1. **重采样**：24kHz PCM16 -> 16kHz 浮点线性插值。
2. **预加重与分帧**：$\alpha = 0.97$，帧长 `400`（25ms），帧移 `160`（10ms），Hamming 窗。
3. **512 点基 2 FFT**：纯 Rust Cooley-Tukey Radix-2 实数频谱与功率谱计算。
4. **80 维 Kaldi Mel Filterbank + Log**：生成 $[T, 80]$ 对数梅尔特征。
5. **LFR 拼接与在线 CMVN**：`window = 7, shift = 6` 拼接为 $[T', 560]$；运行时直接从 `sensevoice_int8.onnx` 的 Custom Metadata 读取 `neg_mean` 与 `inv_stddev`（各 560 维）完成精确归一化。
6. **ONNX 推理与 CTC 贪婪解码**：输入 `x: [1, T', 560]`、`x_length: [1] i32`、`language: [1] i32 (0=auto)`、`text_norm: [1] i32 (14=with_itn)`，执行去重去空白符解码并剥离语言/情感控制标签。Release 实测延迟：`26.96 ms / 1s 音频`。

---

## 6. JEPA 启发式潜空间验证与残差世界模型

### 6.1 冻结 DINOv2-small 局部空间对比度
`dinov2_small.onnx` 输出 $[1, 257, 384]$（索引 `0` 为全局 CLS 向量 $\mathbf{z}_t$，索引 `1..257` 映射为 $16 \times 16$ 空间 Patch 网格 $\mathbf{Z}_t$）。执行带坐标动作后，综合全局余弦距离与落点 $(x, y)$ 周围 $3 \times 3$ 邻域 Patch 的平均余弦距离：

$$
d_{\text{eff}} = \max\!\left(1 - \langle \mathbf{z}_t, \mathbf{z}_{t+1} \rangle,\; \frac{1}{|\mathcal{N}(x,y)|}\sum_{(i,j)\in\mathcal{N}(x,y)} \left(1 - \langle \mathbf{Z}_t^{i,j}, \mathbf{Z}_{t+1}^{i,j} \rangle\right)\right)
$$

Release CPU 实测单帧编码 `64.02 ms`（0 显存），目标按钮区域与非目标背景区区分度达 **8.9x**（`0.682` vs `0.077`）。当 $d_{\text{eff}}$ 超过阈值且无异常弹窗时，直接跳过慢速云端 Reflector VLM 调用。

### 6.2 Mini-JEPA 动作条件残差世界模型
- **轨迹采集**：`trajectory_store.py` 后台将每次验证的 $(z_t, a_t, z_{t+1})$ 以 `fp16` `.npz` 与 `events.jsonl` 持久化并按上限自动滚动清理。
- **残差预测器**：`latent_predictor.py` 与 `scripts/train_latent_predictor.py` 训练 `384 + 16 -> 256 -> 384` 轻量残差 MLP：
  $$\hat{\mathbf{z}}_{t+1} = \mathrm{L2Norm}\!\left(\mathbf{z}_t + f_\theta([\mathbf{z}_t;\,\mathbf{a}_t])\right)$$
- **惊奇度纠偏**：导出 ONNX 约 `0.8 MB`（CPU `< 1ms`）。若实际状态与预测状态的惊奇度 $S_t = 1 - \langle \hat{\mathbf{z}}_{t+1}, \mathbf{z}_{t+1}^{\text{actual}} \rangle > 0.45$，表明出现了模型未预期的界面跳变（如权限弹窗、错误对话框或点偏），强制唤醒慢速 Reflector 接管恢复。

---

## 7. 本地 Macro 零 VLM 引擎与自动降权

`macro_engine.rs` 与 `macro_store.py` 维护高频成功任务的动作序列缓存：
- 收到用户指令后优先进行规范化匹配（Release 实测 `5.584 ms`），命中后直接执行录制动作链，消耗 **0 VLM Token**。
- 每个宏维护连续失败计数；若因界面改版或窗口布局变更导致连续失败达到阈值，自动降权并无缝回退至多模态 VLM 规划重新执行。
