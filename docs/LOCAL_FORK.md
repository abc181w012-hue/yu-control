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
- 英文判定：`language = ""`（自动）时，SenseVoice 最终文本不含 CJK/假名/韩文且至少有 2 个拉丁字母，就用同一段 PCM 调 AISpeech 复核；`language = "en"` 强制最终句走 AISpeech；`language = "zh"` 等则只用 SenseVoice。
- AISpeech 异常（缺模型、无 CUDA、显存不足等）时自动回退到 SenseVoice，并只打印一次警告，不中断语音功能。
- 可选 `mode = "local"`（纯 SenseVoice）、`mode = "aispeech"`（最终句纯 AISpeech，失败仍回退 SenseVoice）、`http` / `ws` / `auto` / `mock`。
- 设置界面 ASR 单选项新增 `Dual (中/英 双引擎)`。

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
- 本地模型已安装到 `%LOCALAPPDATA%\MiniSkydive\models`：
  - SenseVoice-Small int8：`models\sensevoice\model.int8.onnx` + `tokens.txt`
  - Silero VAD：`models\silero_vad.onnx`（官方固定提交，SHA-256 校验一致）
- Python 虚拟环境：项目内 `.venv`（Python 3.13，已安装 `skydive-agent` 可编辑包、onnxruntime 1.23.2、sherpa-onnx 1.13.8、sounddevice、mss、pillow、websockets、`torch 2.8.0+cu128`、`transformers 5.26.0` 等）

## 测试

```powershell
.venv\Scripts\python.exe -m pytest -q
```

另外新增 `tests/test_deepseek_anthropic.py` 覆盖端点自动识别、消息/图片转换、模型别名、SSE 流式解析、usage 映射、反思 JSON 与救援路径；`tests/test_llm_and_asr.py` 新增双引擎中英文路由、强制语言、流式 partial 固定走 SenseVoice、AISpeech 故障回退与 `make_asr` 模式测试；`tests/test_api_and_session.py` 增加 `/v1/config` 的 `asr.mode=dual` 与 `language` 校验。

## 实测结果

- 全量测试：`155 passed, 1 skipped`
- DeepSeek 真实调用：fast 动作 TTFT 约 `226–451 ms`，反思 JSON 正常返回并映射缓存 token 统计
- 真实语音 dry-run 会话（中文 `zh.wav` → Silero VAD → SenseVoice-Small）：VAD 起点概率 `0.99`，流式部分转写延迟 `30–104 ms`，`early_action_on_partial` 触发，最终转写与回答完成，反思 `done=True`
- AISpeech ASR-1206 下载校验：`model.safetensors` 4,076,193,080 字节，SHA-256 `0f278fd4...30801` 校验通过；全部小文件校验通过；RTX 3060 12GB 预加载约 `5.0 s`（已加载状态显存占用合计约 5.3GB）
- 双引擎直测（Windows TTS 16k 单声道样本）：
  - `en_open_notepad.wav`：SenseVoice 原始 `OpenNoteppad and typey Hello World.` → AISpeech 最终 `Open Notepad and type Hello World.`；AISpeech 推理 `1392 ms`（该样本首跑冷缓存）；后续短句 `308–434 ms`
  - `en_click_save.wav`：双引擎最终 `Click the save button.`（`387 ms`）
  - `zh_open_notepad.wav`：SenseVoice 最终 `打开记事本，然后输入你好世界。`（`112 ms`），未调用 AISpeech
- 双引擎完整 dry-run WebSocket 会话（Silero VAD + 媒体帧音频流）：
  - 英文：`live.state.provider = skydive:silero+dual:sensevoice+aispeech-1206`；partial 延迟 `29–68 ms` 并触发 early action；最终 `Open Notepad and type Hello World.`，AISpeech `1329 ms`
  - 中文：partial 实时持续输出，最终 SenseVoice `84 ms` 返回 `打开记事本，然后输入你好世界。`
- 桌面快捷方式重启实测：`/v1/config` 返回 `asr.mode=dual`，Brain 日志显示 SenseVoice `903 ms` + AISpeech `5040 ms` 预加载成功，UI/Brain 进程正常
- 启动发射器 `windows\start_windows.bat` 实测拉起 Brain + UI，日志在 `%LOCALAPPDATA%\MiniSkydive\logs\`

## 许可证

保留上游 Apache-2.0 `LICENSE` 与版权归属；本地二开修改已推送到 `https://github.com/abc181w012-hue/yu-control`。`.env.local`、模型权重与虚拟环境均在 `.gitignore` 中，不会进入仓库。
