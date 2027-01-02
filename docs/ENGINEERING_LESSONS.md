# yu-control 工程血泪教训与架构演进宪章（Engineering Lessons & Open-Source Synthesis）

> 本文件汇总 `yu-control`（鲸灵计划）从 `v0.1.0` 到 `v0.8.0+` 真实踩过的 **10 大生产级深坑**，以及对标 GitHub 顶尖开源项目（Microsoft **OmniParser v2 / UFO2**、Meta **V-JEPA 2**、Anthropic **MCP 2025-06 规范**）提炼出的永久防呆架构原则。

---

## 一、十大生产级血泪教训（根因 → 现象 → 永久防呆设计）

| # | 血泪现象 | 真正根因 | 永久防呆架构设计 |
| :--- | :--- | :--- | :--- |
| **1** | Win11 顶部出现 `yu-control` 灰白标题栏与 1px 细线 | `DWMNCRP_DISABLED` 触发经典 GDI 非客户区回退，`WM_NCACTIVATE` 重绘系统标题栏 | `win32_island.rs` 注入 `GWLP_WNDPROC` 子类钩子拦截 `WM_NCCALCSIZE/WM_NCPAINT/WM_NCACTIVATE`，配合 `SetWindowTextW("")`、`DwmExtendFrameIntoClientArea(0)`、`y = -2` 彻底根除 |
| **2** | `settings.json` 重启后被清空回默认 `watch` 模式 | PowerShell `Set-Content -Encoding UTF8` 写入 UTF-8 BOM，`serde_json` 解析报错并覆写默认配置 | 所有配置脚本统一使用 `UTF8Encoding($false)`；`dpapi_store.rs` 读取时强制 `.trim_start_matches('\u{feff}')` |
| **3** | 本机开代理后 LLM 频发 `ConnectError` / `SSL UNEXPECTED_EOF` | 1) `NO_PROXY` 导致 `urllib.request.getproxies()` 跳过 Windows 注册表代理；2) 本机 7890 代理长连接池复用产生 20% SSL 断流 | 国内直连端点跳过代理；海外端点走 `getproxies_registry()` + `trust_env=False` + 代理 `max_keepalive_connections=0` + 4s 握手超时 + 50ms 5× 建池重连 |
| **4** | 说话 1 秒却卡死 29 秒才回复 | AISpeech 在短静音噪点上复读 `Common Windows app names:...` 直到打满 512 tokens | 动态按音频时长封顶 `max_new_tokens` + 过滤热词复读幻觉；日常模式默认走零显存本地 SenseVoice ONNX（`~45ms`） |
| **5** | 话没说完就取消重连，越抢跑越慢 | 旧版 `partial_speech` 一有新字就 `stop_current` 取消前序请求 | 落地双链路 **稳定前缀（LCP）门禁 + 仅撤回口令取消 + 可撤销白名单 + 先前动作防重复**，实现实测 `LEAD = +1,006 ms` 提前动手 |
| **6** | WinUI3 / 记事本 `Ctrl+S` 漏修饰键变成输入 `s` | 仅填 `wVk` 未填 `MapVirtualKeyW` 硬件扫描码，且修饰键释放过早 | `win_input.rs` 与 `windows_executor.py` 补齐硬件扫描码与原子修饰键保持时序 |
| **7** | JEPA v2（InfoNCE）在真实桌面轨迹上卡在 Identity 基线 | 真实桌面动作前后变化高度局部，纯对比学习在低方差样本上难以拉开 | 第 4 轮切换 `SupervisedResidualMLP`（3 层 Linear+GELU+残差+L2，直优 `1−cos`），2,965 条合训 Round 10 将留出误差打到 `0.01679`（Identity `0.03094`） |
| **8** | 写死 `0.45` 惊奇度阈值永不触发 + `max_samples=2000` 误删历史向量 | 线上模型正常均值仅 `0.002–0.017`，`0.45` 形同虚设；采集超 2000 自动清理导致 51 条向量悬空 | Python & Rust 全链路标定默认阈值为 `0.03`（`ort_engine.rs` 下限放开至 `0.005`）；`TrajectoryStore` 默认上限提至 `20000` |
| **9** | 粗暴 `1/n` 分组加权导致验证集退化（`0.0170 -> 0.0223`） | 187 个 `goal` 中存在大量 1–2 条孤立日常样本，反比加权放大噪点 | 改为平方根阻尼 + `[0.25, 4.0]` 裁剪归一化，复测 `val = 0.0171`、`margin = 0.3431`（反超无加权） |
| **10** | 跨布局 OOD 误报 + 绝对阈值 `0.08` 漏放行纯色按钮翻转 | 全图 CLS 在未见新布局上输出高 surprise，而纯色小按钮局部 patch 变化为 `0.0147`（全局 `0.0035`，局部对比度 `4.2×`） | 引入局部/全局比例门控（`local >= 0.012 && local >= global * 3.0 && global < 0.03`）抑制 OOD 假阳性，同时在 `.npz` 中持久化 384 维 `3×3` 焦点 Patch 向量 |
| **11** | 流式 SSE 中文回复偶发乱码或 JSON 截断 | `llm_client.rs` 对每个 TCP chunk 直接 `String::from_utf8_lossy`，多字节 UTF-8 汉字被拆包到相邻 chunk 后产生替换符 | 改为原始 `Vec<u8>` 按 `\n` 字节边界切帧后再做 UTF-8 解码（`drain_complete_sse_lines`），并补齐跨包拆字单元测试 |
| **12** | 长时间运行后 COM 线程泄漏或前台假死拖垮 UIA | `win_uia.rs` / `winrt_ocr.rs` / `audio_io.rs` 手写 `CoInitializeEx` 缺少早退路径反初始化，且未跳过无响应窗口 | 引入 `ComGuard` RAII 自动配对 `CoUninitialize`，并在抓取前执行 `IsHungAppWindow` 快速失败保护 |
| **13** | 剪贴板粘贴中文后原图片/文件列表丢失或覆盖用户新复制内容 | 旧实现仅备份纯文本 `CF_UNICODETEXT` 且未核对剪贴板序列号，恢复时破坏 `CF_DIB`/`CF_HDROP` 并存在竞态覆写 | `win_input.rs` 升级为多格式 `HGLOBAL` 快照备份/恢复，恢复前校验 `GetClipboardSequenceNumber()` 并将异步粘贴窗口稳定在 75ms |
| **14** | 语音抢跑白名单误拦包含 `enter` 的合法 URL（如 `internet`/`center`） | `is_safe_partial_wire_cmd` 使用原始子串匹配，把 `internet` 里的 `enter` 误判为高危回车提交 | 改为词边界敏感匹配（严格区分独立 token 与单词内部子串），同时为 `TaskRevisionController::is_paused()` 增加 120 秒自动防卡死超时 |
| **15** | 多显示器负坐标截屏黑屏/错位，或 DXGI 映射异常触发 panic | GDI 回退写死 `(0, 0)` 原点未读真实 `DXGI_OUTPUT_DESC` 坐标；存在 `staging.unwrap()` 及冷启动硬编码 35ms `sleep` | `dxgi_capture.rs` 新增 `query_dxgi_output_bounds` 多屏真实坐标映射，清除生产路径 `.unwrap()` 与固定休眠 |
| **16** | 空闲态 CPU 持续轮询浪费（~3,750 次/秒系统调用） | `win32_island.rs` 空闲时仍以固定高频全量轮询 60 个虚拟键检测真人接管，且每帧重复查询 DPI、未检查窗口存活性 | 空闲态跳过 60-VK 接管轮询并切为 48ms 节能节拍（任务态切回 16ms），引入 500ms DPI 缓存与 `IsWindow` 退出守卫 |
| **17** | 无空格中文长期记忆检索 0% 命中 + 日志压缩意外断电损坏 | `memory_store.rs` 按空格切词导致连续中文整句无法匹配，且日志截断直接覆写原文件 | 升级为 CJK Bigram + ASCII 混合分词器与进程内 `RwLock` 预分词缓存；日志压缩改为临时文件原子重命名 |
| **18** | UIA `FindAllBuildCache` 在 Electron/Chromium 窗口只抓到 0 个控件 | 默认深度 9 且仅遍历子集合，遇到 Chromium HWND 宿主桥接层时直接中断 | 深度放宽至 18、在 `depth <= 3` 引入 `ControlViewWalker::GetFirstChildElementBuildCache` 穿透并配合视口视锥剪枝，实机恢复 48/48 控件提取 |
| **19** | 中文角色词缀剥离失效（如"搜索框"未识别为目标"搜索"） | `split_target_and_role_hint` 使用 `cleaned.len() > sfx.len()` 判断，整词等于后缀时跳过裁剪 | 为 `"搜索框"/"查找框"/"密码框"/"地址栏"` 增加显式 `trim_tail_opt` 规则，精准保留核心语义与 `Edit` 角色约束 |
| **20** | PowerShell 5.1 写中文源码破坏 UTF-8 与 `windows_subsystem="windows"` 压测提前返回 | PowerShell 5.1 默认 GBK 编码读写文件损坏中文引号；GUI 子系统进程直接调用立即返回未等文件落盘 | 读写脚本统一显式指定 `UTF8Encoding($false)`；CLI 压测模式统一通过 `Start-Process -Wait -PassThru -NoNewWindow` 同步等待落盘 |

---

## 二、对标顶级开源项目的四大架构融合

1. **OmniParser v2 / UFO2 → 纯 Rust 空间融合去重（`action_parser.rs::fuse_uia_and_ocr_anchors`）**
   - 在 `desktop_observe` 阶段对 UIA 控件树与 WinRT OCR 文本做 28px 空间 NMS 融合：自动用 OCR 补全无名 UIA 按钮标签并剔除重叠 OCR 锚点，削减 30%–50% 上下文冗余与句柄歧义。
2. **Anthropic MCP 2025-06 规范 → 纯 Rust 13 工具原生服务（`mcp_server.rs`）**
   - 原生输出 1,586 字节 `instructions`、`serverInfo.title/description`、13/13 工具 `title` 与标准 `annotations`（`readOnlyHint` / `destructiveHint` / `idempotentHint` / `openWorldHint`），以及强类型 **`structuredContent`**，彻底零 Node 代理依赖。
3. **UFO2 App-Aware Verification → 原子闭环工具 `desktop_act_and_verify`**
   - 将“句柄解析 → 高危门禁 → 执行 → 界面结算 → DINOv2 局部 `3×3` + Mini-JEPA 惊奇度 + OOD 门控”压进单次 MCP 调用，返回结构化 `verdict`（`verified_change | ood_local_verified | anomalous_surprise | no_visual_change | dry_run_ok`），将外部 Agent 的 MCP 往返次数直接砍半。
4. **Meta V-JEPA 2 → 局部 `3×3` Patch 泛化通道（`--feature-space patch`）**
   - 零额外推理开销采集点击点 `3×3` Patch 特征，支持一键训练跨布局局部预测器 `latent_patch_predictor.onnx`，持续向 G2 零样本泛化演进。
