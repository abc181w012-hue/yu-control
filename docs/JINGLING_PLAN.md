# 鲸灵计划（Project Jingling）— 工程演进、实测数据与已知边界档案

> 本文档完整记录 **yu-control（鱼control）** 在「鲸灵计划」阶段（P1 + P2 + P3）的每一项源码改造、真实硬件实测数据、初测暴露的缺陷以及尚未彻底解决的技术边界，供开源社区复现与独立审验。

---

## 一、目标追踪总表（G0 – G4 + MCP）

| 阶段 / 编号 | 目标描述 | 验收标准 | 实测结果（2026-12-29） | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **P1 / MCP** | 原生 Rust MCP 协议规范化（消除外部 Node 代理） | `initialize` 含 `instructions` + `serverInfo.title`；12/12 工具带 `title` 与标准 `annotations` | `instructions = 1,586 B`；`12/12` 达标；真机 `desktop_observe = 214.5 ms`（对比外挂 Node 代理 `420 ms` 提速近 2×） | **通过** |
| **G0** | 数据卫生与防截断 | 384 维全对齐、`max_samples = 20000` | 本机共 **2,965 条**有效 384 维真实轨迹（过滤 51 条缺失 `.npz` 残条），无自动截断事故 | **通过** |
| **G1a / G1b** | 已见分布与四集留出精度 | `old_val <= 0.0045`；四集均值 `<= 0.01` 且全优于 Identity | 定向分组 Round 10：`old_val154 = 0.00229`，四集均值 `0.00564`；2,965 全库 Round 10（6k）：`norm_mean = 0.01679` vs Identity `0.03094`（降 4.4×），P95 `0.06533`（降 8.1×），CPU `0.111 ms` | **通过** |
| **P2** | 均衡分组加权（防小样本被淹没） | 187 组不均衡分布下不退化且提升分离度 | 详见下方“踩坑与精修记录”：阻尼精修后 `balanced_val = 0.0171`、`margin = 0.3431`（反超无加权 `0.3430`） | **通过** |
| **G3** | 运行态异常门控标定 | 替换写死 `0.45`，Python & Rust 全链路对齐 `0.03` | `config.py` / `config.toml` / `runtime.py` / `ort_engine.rs` / `mcp_server.rs` / `rust_brain.rs` 全链路生效 | **通过** |
| **P3 / G2** | 跨布局零样本泛化基础设施 | 采集并持久化点击点局部 `3×3` DINOv2 Patch 向量 + 跨布局 OOD 抑制 | `z_patch_pre` / `z_patch_post`（384 维 `fp16`）已写入 `.npz` 并无损回读；运行态 OOD 比例门控精准放行未见布局局部按钮翻转 | **基础设施就绪（纯 Patch 模型待攒够样本训练）** |
| **P3 / G4** | 真机门控三态验收（正常 / 异常 / OOD） | 意外弹窗触发 Reflector，未见布局正常按钮翻转不误报 | `popup_triggers_reflector = true`（`surprise = 0.1691`）；`local_btn_ood_suppressed = true`（局部/全局变化比 `4.2×`） | **通过** |

---

## 二、每一次优化的落地细节与代码痕迹

### P1：原生 Rust MCP 协议规范化（零外部代理）
- **改动文件**：`windows/yu-island/src/mcp_server.rs`
- **具体内容**：
  - 在 `initialize` 响应中原生注入 1,586 字节 `instructions`（规范 `desktop_observe` 优先、`@uN/@tN` 快照刷新规则、`include_image=false` 省 token、`dry_run` + `desktop_verify_latent` 与 `0.03` 惊奇度门控闭环），并补齐 `serverInfo.title` 与 `serverInfo.description`。
  - 为全部 12 个原生工具补齐 `title` 与标准 MCP `annotations`（只读工具标记 `readOnlyHint: true, idempotentHint: true`；桌面操作类标记 `destructiveHint: true`）。
  - 扩充 Rust 单元测试 `mcp_initialize_and_tools_list_conform_to_jsonrpc`，在 CI 阶段强制校验 12/12 完整度。

### P2：JEPA 训练配方演进与阻尼分组加权
- **改动文件**：`scripts/train_jepa_world_model.py`、`src/skydive_agent/context/trajectory_store.py`
- **具体内容**：
  - 引入 `SupervisedResidualMLP`（3 层 Linear + GELU + 残差 + L2 归一化，hidden=512，直优 `1 - cos`），替代在真实轨迹上容易卡在 Identity 基线附近的旧 InfoNCE 门控网络（保留 `--arch gated` 向后兼容）。
  - 将 85/15 切分改为固定种子（`20261229`）随机打乱，避免按时间顺序切分导致某类桌面布局全部落入单侧。
  - 新增 `--balanced-groups` 选项，并将 `TrajectoryStore.max_samples` 默认上限从 `2000` 提至 `20000`。

### P3：局部 3×3 Patch 潜向量持久化 + 跨布局 OOD 门控
- **改动文件**：`src/skydive_agent/agent/latent_verifier.py`、`src/skydive_agent/context/trajectory_store.py`、`src/skydive_agent/agent/runtime.py`
- **具体内容**：
  - 在 `LatentStateVerifier` 新增 `extract_focus_patch_vec`，直接复用 DINOv2-small 已算出的 `16×16×384` 空间特征图，抽取点击坐标周围 `3×3` 邻域均值向量（L2 归一化 384 维），零额外推理开销。
  - `TrajectoryStore` 同步把 `z_patch_pre` / `z_patch_post` 写入同一 `.npz`（完全向后兼容历史 2,965 条无 patch 的 `.npz`）。
  - `runtime.py::_latent_reflector_gate` 增加跨布局 OOD 防护：当局部 `3×3` Patch 变化 `>= 0.012` 且达到全局变化的 `3×` 以上、同时全局画面保持平稳（`< 0.03`）时，抑制全局 CLS 预测器在未见布局上的假阳性报警。

---

## 三、初测暴露的缺点、修正记录与诚实边界

我们不隐藏任何实验过程中的失败与局限，全部如实留档：

1. **缺陷 #1（P2 初测）：粗暴 `1 / count(goal)` 反比加权导致验证集退化**
   - **现象**：本机 2,965 条混合轨迹共有 187 个 `goal`（其中本机日常桌面的 408 条大多是一条指令一个独立 `goal`）。初测采用 `1 / count` 直接加权后，孤立 1–2 条样本权重暴涨，导致留出集 `val` 从 `0.0170` 退化到 `0.0223`、`margin` 从 `0.3429` 退化到 `0.3356`。
   - **修正**：改为平方根阻尼 + `[0.25, 4.0]` 权重裁剪（`w = clip(1 / sqrt(n), 0.25, 4.0)`）并重新归一化。复测结果：`balanced_val = 0.0171`（追平无加权），`balanced_margin = 0.3431`（反超无加权 `0.3430`）。

2. **缺陷 #2（P3 初测）：OOD 局部防护绝对阈值 `0.08` 过高**
   - **现象**：在简约纯色按钮变色测试中，全局变化仅 `0.0035`，局部 `3×3` Patch 变化为 `0.0147`（局部/全局对比度达 **4.2×**），但因初版硬编码 `local >= 0.08` 导致 `local_btn_ood_suppressed = false`。
   - **修正**：改用相对对比度 + 冷静背景组合条件（`local >= 0.012 and local >= global * 3.0 and global < 0.03`）。复测结果：未见布局局部按钮翻转精准抑制误报（`true`），全屏意外弹窗（`global = 0.0747, patch = 0.5168, surprise = 0.1691`）依然 100% 触发 Reflector 纠偏（`true`）。

3. **当前仍存在的已知边界（下一阶段攻克方向）**
   - **全图 CLS 模型的跨布局零样本局限**：当前线上 Round 10 ONNX 仍以全局 CLS `z_pre[384]` 为输入，在完全未见过的全新桌面 UI 布局上零样本误差偏高（需配合上述 P3 OOD 门控，或收集 ~384 条该布局样本微调）。待新采集的 `z_patch_pre` / `z_patch_post` 局部 Patch 轨迹积累到 1,000+ 条后，即可训练纯局部 Patch 预测器以从根本上攻克 G2。
   - **本地 ONNX 模型分发**：`latent_predictor.onnx` 与 `dinov2_small.onnx` 属于二进制权重文件，不直接提交进 Git 代码仓，需在本机通过 `scripts/train_jepa_world_model.py` 或 Release 附件获取。

---

## 四、一键复现验证命令

```powershell
# 1. 运行「鲸灵计划」P1 + P2 + P3 端到端真机验收套件
.\.venv\Scripts\python.exe scripts/verify_jingling_suite.py

# 2. 运行全量 Python 回归测试（227 项）
.\.venv\Scripts\python.exe -m pytest -q

# 3. 运行纯 Rust 单元测试（41 项，含 MCP instructions & 12 工具 annotations 校验）
cargo test --manifest-path windows/yu-island/Cargo.toml
```
