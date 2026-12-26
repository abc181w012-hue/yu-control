# 鱼control · 本地二开版说明（基于 MiniSkydive 完整源码的独立成品）

- 基线源码：`MiG-NJU/MiniSkydive` 固定提交 `1d828838ad9a9900a343149898f28bd771608701`（Apache-2.0，完整源码树 236 个文件已本地化）
- 原 Freefall 工程已完整备份到：`D:\12286\Documents\freefall-windows-freefall-backup`
- 工具名：**鱼control**
- 当前目录：`D:\12286\Documents\freefall-windows`（独立成品）
- GitHub 仓库：`https://github.com/abc181w012-hue/yu-control`（公开，SSH 远端，分支 `main`）

## 模型接入：DeepSeek Anthropic 兼容端点

`config.toml` 已指向：

- Base URL：`https://api.deepseek.com/anthropic`
- 显示模型名：`DeepSeek-V4.1-Flash`
- API Key：只保存在 `.env.local`（已被 `.gitignore` 忽略），不会写入文档或代码

说明：DeepSeek 端点当前接受的实际模型 ID 是 `deepseek-flash` / `deepseek-v4-pro`；直接发送 `DeepSeek-V4.1-Flash` 会返回 400。客户端已内置别名映射：`DeepSeek-V4.1-Flash` / `deepseek-v4.1-flash` 自动映射为 `deepseek-flash`，界面仍显示您指定的模型名。

客户端改动：

- `src/skydive_agent/llm/client.py`：自动识别 `/anthropic` 端点，转换为 Anthropic Messages API（`/v1/messages`、`x-api-key`、`anthropic-version`、system 顶层字段、`image` base64 块、SSE 流式 `text_delta`/`thinking_delta`、usage 映射）。
- 快速动作关闭 thinking（`thinking: disabled`），低思考反思启用低预算 thinking；无文本时自动用关闭 thinking 的救援请求提取 JSON。
- `prefill_cache` / `detect_max_model_len` 对 Anthropic 端点安全跳过（不会错误请求不存在的接口）。

## 语音识别：双引擎（SenseVoice 中文 + AISpeech 英文）

`config.toml` 的 `[asr]` 默认：

- `mode = "dual"`：SenseVoice-Small int8 负责流式 partial（约 20–100 ms，继续驱动 early action）与中文最终转写；英文最终转写交给本机 GPU 上的 AISpeech ASR-1206。
- 英文判定：优先使用 SenseVoice 返回的语言标记（`en` → AISpeech，`zh`/`ja`/`ko`/`yue` → 本地；`stream.result.lang`），标记缺失时再用“不含 CJK/假名/韩文且至少 2 个拉丁字母”的文本启发式；`language = "en"` 强制最终句走 AISpeech；`language = "zh"` 等则只用 SenseVoice。
- AISpeech 异常（缺模型、无 CUDA、显存不足等）时自动回退到 SenseVoice，并只打印一次警告（60 秒冷却后重试），不中断语音功能。
- 可选 `mode = "local"`（纯 SenseVoice）、`mode = "aispeech"`（最终句纯 AISpeech，失败仍回退 SenseVoice）、`http` / `ws` / `auto` / `mock`。
- 设置界面 ASR 单选项新增 `Dual (中/英 双引擎)` 与识别语言 `Auto / 中文 / English`。
- 本轮语音链路增强：
  - SenseVoice 预处理：去直流偏移、安静麦克风自动增益（最高 +18dB，峰值保护）、前后静音补帧；优先使用 `model.onnx` 全精度模型（存在时）。
  - SenseVoice 中文命令词纠错 `audio/asr_correction.py`（如 单机→点击、新件→新建、excel→Excel，带“单机游戏”等保护词）。
  - AISpeech 支持 `aispeech_prompt` 热词提示（默认包含 Notepad、File Explorer、VS Code、Chrome、Excel、WeChat 等常用应用名）。
  - `aispeech_prewarm = false` 可改为首次英文最终句懒加载；`partial_max_audio_s = 10.0` 限制流式 partial 只解码最近 10 秒，避免长句重复解码开销增长。
  - `/v1/config` 的 `asr` 返回 `language` 与 `aispeech_model_installed` 状态。
  - RealtimeVAD 风格投机端点：`[vad] speculative_pause_ms = 128` 在静音 128ms 时发出 `speech_pause`（早于 300ms hangover）；英文 partial 时提前用 AISpeech 解码最终句，若用户继续说话（`speech_resume`）立即取消；句末 `speech_end` 复用仍在进行的投机结果（最多等 2.5s），失败回退普通最终识别。
  - 结构化延迟记录：每次会话写入 `runs/<session>/metrics.jsonl`（`asr` / `action` / `reflect` / `bash` / `task`，含 elapsed_ms、是否 speculative 等）。
  - 自适应性能默认：`reflect_mode = "smart"`（纯非 GUI 问答跳过慢反思，GUI 任务仍必检）；`[context] max_tokens = 32768` 降低图像/历史 token 与 TTFT。
  - 可选 Windows 本地 TTS 已在设置中提供开关（见下）。

AISpeech 模型：

- 仓库：`AISpeech/aispeech-ASR-1206-hf`（固定提交 `39b01beffffe49f1c86a214d0d05341d6fbb903a`，Apache-2.0，Transformers 原生 Qwen3-ASR 格式，无需 `trust_remote_code`）
- 规模：2,038,052,480 参数，bfloat16 单文件约 4.08 GB；官方只实测英语，中文/其他语言不在实测保证范围内，因此只在英文路径使用
- 默认目录：`%LOCALAPPDATA%\MiniSkydive\models\aispeech-1206`
- 下载/校验脚本：`windows\setup_aispeech.py`（hf-mirror，多线程 Range 续传，逐文件 SHA-256 校验，含 `--install-deps` 可选参数）
- 推理依赖：`torch==2.8.0+cu128`（`https://download.pytorch.org/whl/cu128`）与 `transformers==5.26.0`；RTX 3060 12GB 可以承载
- 运行约束：无流式输出，仅用于最终句；超过 25 秒的语音自动切块；`aispeech_max_new_tokens = 512`、`aispeech_num_beams = 1`（可调）

## Windows 启动与稳定性

- 启动脚本：`windows\start_windows.bat`（默认真实执行；加 `--dry-run` 可按原样计划但不注入输入）
- 新的发射器 `windows/launch_miniskydive.py`：
  - 先用 `.venv` 启动 Brain，轮询 `/health` 直到就绪（最长 45 秒），再打开界面，避免固定 2 秒等待导致的偶发连接失败
  - 如果端口上已有 Brain 则直接附着，不重复启动
  - 日志写入 `%LOCALAPPDATA%\MiniSkydive\logs\brain.log` 和 `ui.log`
  - 关闭 UI 时自动通知并回收由本次启动的 Brain
- Windows 界面 `windows/miniskydive_win.py` 顶部悬浮条改版：改为屏幕顶部居中，圆角 DWM 窗口、深色面板+顶部青色细线、品牌/状态胶囊、入口边框聚焦高亮、统一的扁平按钮风格；并在截图差异遮罩中屏蔽顶部条区域。
- Windows 界面 `windows/miniskydive_win.py` 修复闪光/卡顿：
  - 浮动栏启用 Win32 `WS_EX_COMPOSITED` 双缓冲
  - 虚拟指针动画复用同一组 Canvas 元素（只更新坐标/颜色），不再 25fps 反复删除重建导致闪烁
  - Stop 按钮常驻但空闲时禁用，任务开始/结束时只切换状态，避免布局重排抖动
  - 状态徽章相同内容不重复重绘；网络断开错误去重记录到日志
- 安全与隐私加固（同步上游 v0.2.1 并补充本地）：
  - `api/security.py` 的 `LocalOriginGuard` 拦截跨站浏览器 HTTP/WebSocket 和 DNS rebinding；`[server] allowed_hosts / allowed_origins` 可显式放行；非回环监听启动告警。
  - `settings.json` 中的 `token` / `asr_api_key` 使用 Windows DPAPI 加密保存（兼容读取旧明文）。
  - `brain.log` 中 `type "..."` 的输入内容脱敏为 `<redacted N chars>`。
  - 日志轮转：`brain.log` / `ui.log` 超过 5MB 时自动转存 `.1`，避免无限增长。
  - 帧归档清理：`frames_max_files = 1500`、`frames_max_mb = 512`、`frames_retention_days = 7.0`，启动及每 25 帧自动清理旧帧。
  - 顶部悬浮条 UI 增强（保留现有顶部条设计）：外观支持 `Auto / Dark / Light / Clear Glass`（深/浅色面板、Clear Glass 半透明 + Win11 DWM backdrop/圆角/深色标题栏）；界面支持 `English / 中文` 切换并持久化（顶部状态徽章、麦克风/停止按钮、设置标签、历史弹窗等）；新增 `🕘` 任务历史按钮与弹窗（追踪 `task.updated` / `task.outcome`，按 session+task_id 去重，支持清除已完成）。
  - 敏感窗口隐私保护：当前前台窗口标题命中 `agent.privacy_blocked_titles`（默认 1Password/Bitwarden/KeePass/LastPass/Dashlane/Manage passwords/密码）时，后端丢弃上传的屏幕帧并跳过主动屏幕监听。
  - UIA-first 提示原型：`agent.uia_first = true` 时通过 `uiautomation` 读取前台窗口可交互控件，把中心点按截图分辨率换算后追加到 fast action 提示中（“匹配控件时直接点 UIA 中心，否则回退视觉坐标”）；依赖安装在 `.[uia]` 可选组，不可用时静默回退纯视觉。
  - 可选 Bash 白名单模式：`agent.slow_bash_allowlist_enabled` + `slow_bash_allowlist` 正则列表（默认关，配置内附只读命令示例），开启后慢模型仅能执行匹配命令。
  - 断线重连 UI 修复：收到新 `session.created` 时把旧任务标记为 Interrupted，清除 Stop 按钮激活状态，不再卡在 Working。
  - Windows 便携打包脚本修复：`windows/package_windows.sh` 现在会复制 `launch_miniskydive.py`、`setup_aispeech.py` 和 `windows/launcher`，并支持 Git Bash（Python 替代 rsync/zip/unzip、`Scripts/python.exe`）；已实际构建 `dist/MiniSkydive-Windows-x64.zip` 与 `MiniSkydive-Windows-x64-Setup.exe`（Setup 解包烟测通过，含 SenseVoice/Silero/uv/Go launcher）。
  - 系统播放回声过滤：UI 用 pycaw/CoreAudio 读取扬声器峰值表；检测到媒体播放时丢弃麦克风帧（无参考波形的安全门控，避免视频/音乐被当指令）；同时保留 `audio/echo_filter.py` 的 FFT 互相关参考消除器供外部 loopback PCM 使用。Sym 频段 `<|BGM|>` 的纯音乐标记也会被 SenseVoice 过滤。`soundcard` 在 Python 3.13 会崩溃，已弃用并卸载。
  - 活动窗口/多屏捕获：`[agent] capture_mode` 支持 `primary` / `active_window` / `display`，`capture_display` 选择显示器；`ScreenFrame.bounds` 携带捕获屏幕矩形，WindowsExecutor 按该 bounds 映射点击坐标；设置界面新增 Screen Capture Source（Primary / Active Window / Monitor 1..N）。
  - 管理员重启修复（#66 适配）：设置内 Restart as Admin 不再先关闭后端；写 `.admin_handoff` 标记并通过 `launch_miniskydive.py --adopt-backend` 提权重启启动器，新启动器接管已有 Brain，旧启动器等待交接后退出且不再误杀后端。
  - Qwen3-ASR 量化/vLLM 评估结论：AISpeech 1206 bf16 约 4GB 显存，本机 12GB 充足（加载后剩余 ~6.8GB），prewarm 5–11s；Qwen3-ASR 0.6B/1.7B 官方流式仅 vLLM 后端（Windows 原生不支持，需 WSL/Linux），0.6B 精度低于 1.7B，当前本地双引擎更低风险，因此暂不替换/不引入 vLLM；量化（int8/int4）可能破坏 Qwen3-ASR Transformers 兼容性与精度，保留 bf16。
- 稳定性修复（同步上游）：
  - `vad.backend="silero"` 在缺少 `silero-vad` 时自动回退 EnergyVAD 并打印安装提示，不再启动崩溃；`install_windows.bat` 自动安装并自检 Silero VAD。
  - 停止任务时会取消排队 partial 的重新提交，防止 Stop 后又自己跑起来。
  - Windows 像素坐标使用包含末像素的区间映射，并支持 `normalized_pointer_offset_x/y` 校准偏移。
  - partial 阶段的提前动作白名单收紧为 `overlay / say / open_app / open_url / wait / noop`，不再允许半句话触发鼠标点击或滚动。
- 语音播报（可选）：
  - 设置界面新增 `Voice replies (TTS)` 开关（默认 OFF），开启后通过 Windows SAPI（System.Speech，PowerShell 无窗口调用）朗读 `say` 回复；英文/中文分别使用系统已装 Zira/Huihui 语音。
  - TTS 播放期间 UI 自动丢弃麦克风音频帧，避免助手自己的声音被再次识别；关闭 Mic/退出/关闭开关时立即停止当前播报。
- 本地模型已安装到 `%LOCALAPPDATA%\MiniSkydive\models`：
  - SenseVoice-Small int8：`models\sensevoice\model.int8.onnx` + `tokens.txt`
  - Silero VAD：`models\silero_vad.onnx`（官方固定提交，SHA-256 校验一致）
- Python 虚拟环境：项目内 `.venv`（Python 3.13，已安装 `skydive-agent` 可编辑包、onnxruntime 1.23.2、sherpa-onnx 1.13.8、sounddevice、mss、pillow、websockets、`torch 2.8.0+cu128`、`transformers 5.26.0` 等）

## 测试

```powershell
.venv\Scripts\python.exe -m pytest -q
```

另外新增 `tests/test_deepseek_anthropic.py` 覆盖端点自动识别、消息/图片转换、模型别名、SSE 流式解析、usage 映射、反思 JSON 与救援路径；`tests/test_llm_and_asr.py` 新增双引擎中英文路由、语言标记路由、强制语言、流式 partial 固定走 SenseVoice、AISpeech 故障回退、预处理与中文纠错测试；`tests/test_api_and_session.py` 增加 `/v1/config` 的 `asr.mode=dual` 与 `language` 校验；同步上游新增 `tests/test_security_guard.py`、`tests/test_local_api_attack_chain.py`、`tests/test_vad_fallback.py`；新增 `tests/test_phase1_optimizations.py` 覆盖帧清理、日志脱敏、DPAPI 加密和双引擎模型文件检测。

## 实测结果

- 全量测试：`182 passed`（新增 VAD pause/resume、metrics、privacy、UIA 格式化、bash allowlist、DPAPI、echo gate、capture bounds 等回归）
- DeepSeek 真实调用：fast 动作 TTFT 约 `226–451 ms`，反思 JSON 正常返回并映射缓存 token 统计
- 真实语音 dry-run 会话（中文 `zh.wav` → Silero VAD → SenseVoice-Small）：VAD 起点概率 `0.99`，流式部分转写延迟 `30–104 ms`，`early_action_on_partial` 触发，最终转写与回答完成，反思 `done=True`
- AISpeech ASR-1206 下载校验：`model.safetensors` 4,076,193,080 字节，SHA-256 `0f278fd4...30801` 校验通过；全部小文件校验通过；RTX 3060 12GB 预加载约 `5.0 s`（已加载状态显存占用合计约 5.3GB）
- 本轮增强直测（真实模型 + 测试音频）：SenseVoice 语言标记 `en` / `zh` 正确返回；AISpeech 带热词提示最终输出 `Open the Notes fixture and type hello.`（含预处理，冷启动首句 `2237 ms`，此后短句约 `0.3–1.4 s`）
- 双引擎直测（Windows TTS 16k 单声道样本）：
  - `en_open_notepad.wav`：SenseVoice 原始 `OpenNoteppad and typey Hello World.` → AISpeech 最终 `Open Notepad and type Hello World.`；AISpeech 推理 `1392 ms`（该样本首跑冷缓存）；后续短句 `308–434 ms`
  - `en_click_save.wav`：双引擎最终 `Click the save button.`（`387 ms`）
  - `zh_open_notepad.wav`：SenseVoice 最终 `打开记事本，然后输入你好世界。`（`112 ms`），未调用 AISpeech
- 双引擎完整 dry-run WebSocket 会话（Silero VAD + 媒体帧音频流）：
  - 英文：`live.state.provider = skydive:silero+dual:sensevoice+aispeech-1206`；partial 延迟 `29–68 ms` 并触发 early action；最终 `Open Notepad and type Hello World.`，AISpeech `1329 ms`
  - 中文：partial 实时持续输出，最终 SenseVoice `84 ms` 返回 `打开记事本，然后输入你好世界。`
- 桌面快捷方式重启实测：`/v1/config` 返回 `asr.mode=dual`，Brain 日志显示 SenseVoice `903 ms` + AISpeech `5040 ms` 预加载成功，UI/Brain 进程正常
- 启动发射器 `windows\start_windows.bat` 实测拉起 Brain + UI，日志在 `%LOCALAPPDATA%\MiniSkydive\logs\`

## 2026 架构大升级：Rust 苹果灵动岛桌面端与 Python Brain 深度重构

### 1. Rust 原生灵动岛桌面端（`windows/yu-island`）

替代旧版 Tkinter 悬浮条，采用 **Rust（`1.100.1-x86_64-pc-windows-msvc`）+ Tauri 2.13 + `windows 0.61`** 构建单文件原生客户端 `yu-island.exe`（LTO 优化后约 `4.79 MB`），由 `windows\start_windows.bat` 默认拉起：

- **五态二阶胡克阻尼弹簧灵动岛**（`ui/island.js` + `ui/island.css`）：
  - `Compact (196x36)`：呼吸态纯黑胶囊 + 状态呼吸点 + 微型声波指示
  - `Hearing (356x42)`：实时麦克风 RMS 驱动声波律动条 + SenseVoice 流式 partial 字幕滚动
  - `Working / Thinking (388x44)`：快动作 / 慢反思脉冲光环 + 当前执行步骤摘要 + 一键中止按钮
  - `Command Deck (520x108..166)`：鼠标移入胶囊或按 `Alt+Space` 弹簧展开，支持直接键入文本指令、开闭麦克风、中止任务、提权重启与打开抽屉
  - `History & Settings Drawer (540x404..458)`：内嵌任务历史流与完整配置面板（API URL / Model / DPAPI Token / 双引擎 ASR 与语言 / AISpeech 显存即时释放 / 抓屏源 / 本地 TTS）
- **动态胶囊命中包围盒 100% 鼠标穿透与抓屏自隐身**（`src/win32_island.rs`）：
  - 主窗口采用固定画布透明分层窗口（`WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED`），后台 60Hz 线程用 `GetCursorPos` 对照前端实时上报的弹簧胶囊矩形动态切换 `WS_EX_TRANSPARENT`：胶囊外像素 100% 物理点击穿透到底层软件，永不抢夺焦点或遮挡其他窗口标题栏。
  - 主窗口与全屏标注层均调用 `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`（`0x11`），对 DXGI/GDI 抓屏天然隐身，既不遮挡 VLM 视觉视野，也杜绝灵动岛自身动画触发虚假屏幕帧差。
- **全屏鼠标穿透标注层**（`ui/overlay.html`）：独立全屏顶置穿透窗口，负责渲染平滑虚拟 AI 光标、`overlay` 高亮框与底部流式字幕胶囊。
- **Rust 原生外设与安全底座**：
  - `src/brain_supervisor.rs`：自动探测/拉起 `.venv` Python Brain，管理生命周期，退出时对自启动实例发送 `POST /v1/shutdown` 优雅回收。
  - `src/dxgi_capture.rs`：`IDXGIOutputDuplication` GPU 桌面帧捕获 + GDI `CreateDIBSection` 无缝保底，内置 `64x36` 亮度网格帧差过滤与 `>BdI` 13 字节大端二进制媒体头（`kind = 1`）直推 `/v1/session`。
  - `src/audio_io.rs`：`cpal` WASAPI 默认麦克风采集 + `24kHz` 单声道 `PCM16` 线性重采样（`kind = 2`），配合 COM `IAudioMeterInformation` 系统扬声器硬件峰值回声门控与无窗口 SAPI TTS 播报期间自静音。
  - `src/win_input.rs`：64 位 Win32 `SendInput` 物理虚拟桌面归一化坐标点击、拖拽、滚轮、Unicode 键入与热键执行，附带前台目标进程 Token Integrity Level UIPI 预检告警。
  - `src/dpapi_store.rs`：直接调用 `CryptProtectData` / `CryptUnprotectData` 读写 `%LOCALAPPDATA%\MiniSkydive\settings.json` 中的 `dpapi:<base64>` 加密凭据，与旧版配置 100% 双向兼容。

### 2. Python AI Brain 三大核心升级与模块解耦

- **极速 UIA 缓存控件树与原生模式动作**（`src/skydive_agent/actions/windows_uia.py`、`parser.py`、`windows_executor.py`）：
  - 独立 STA 常驻工作线程 + `IUIAutomationCacheRequest`（树深度 10，批量预取 `ControlType` / `Name` / `AutomationId` / `BoundingRectangle` / 可交互标志），首次冷预热超时 2000ms、热态超时 150ms（实测热态采集仅 `~19.9ms`），支持多屏与活动窗口 `bounds` 坐标偏移换算及越界裁剪。
  - 新增 `click_element #id` 与 `set_text #id "text"` 原生动作语法：优先走 UIA `InvokePattern` / `ValuePattern` 零光标漂移直达控件，不支持时自动回退至控件中心物理 `SendInput` 点击与粘贴输入，并在会话日志中自动脱敏 `set_text` 文本。
- **512x512 鼠标局部 1:1 高清 ROI 裁剪**（`src/skydive_agent/agent/frame_ops.py`、`runtime.py`）：在保留全屏缩放帧与 `ScreenFrame.bounds` 元数据的同时，围绕当前指针位置额外裁剪 `512x512` 原始像素级特写帧喂给 VLM，显著提升密集小图标与高分屏细小按钮点击准确率。
- **AISpeech 2B 显存治理与桌面窗口标题热词注入**（`config.toml`、`src/skydive_agent/audio/asr.py`、`api/server.py`）：
  - 默认 `aispeech_prewarm = false`（按需懒加载，启动零额外显存占用）+ `aispeech_idle_unload_s = 300.0`（空闲 5 分钟自动卸载模型并执行 `torch.cuda.empty_cache()` 归还 ~4.1GB 显存），同时 `/v1/config` 支持手动触发即时卸载。
  - 每次英文最终句转写前动态采样当前桌面可见窗口标题并拼入 `aispeech_prompt`，提升专有软件名与项目名识别率。
- **核心巨石文件解耦**：从 `agent/runtime.py` 与 `api/skydive_session.py` 拆出 `agent/frame_ops.py`、`agent/audio_pipeline.py` 与 `api/session_wire.py`，保持向后兼容重导出，Python 全量测试扩充至 **`188 passed`**（0 warnings），Rust 单元测试 **`5 passed`**（0 warnings）。

### 3. 仓库瘦身与 CI/Release 自动化

- 移除上游重型静态评测包 `skydive-arena/`（~31 MB）、`MiniSkydive_Technical_Report.pdf`（~4.9 MB）与 `assets/demo.gif`（~8.0 MB），工作树体积削减超 85%。
- `.github/workflows/ci.yml` 引入变更路径检测并集成 `windows/yu-island` 的 `cargo test` 与 `cargo check --release`。
- 新增 `.github/workflows/release.yml`：推送 `v*` 标签时自动构建 `yu-island.exe` Windows x64 便携发行包并附带 SHA-256 校验发布至 GitHub Releases。

## 许可证

保留上游 Apache-2.0 `LICENSE` 与版权归属；此前双引擎版本已推送到 `https://github.com/abc181w012-hue/yu-control`（最新提交 `ec08ca9`）。本轮安全/稳定性/语音优化目前在本地，尚未推送。`.env.local`、模型权重与虚拟环境均在 `.gitignore` 中，不会进入仓库。
