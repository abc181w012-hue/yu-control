# Outcome Lab — 操作结果判断（从零试点）

目标：判断**这一步操作是否达成意图**（success / no_effect / unexpected），而不是只判断界面有没有变化，也不再用旧的动作→潜向量预测器分数直接决定重试。

状态：完成四款 Windows 软件的受控采集与逐软件审计——计算器试点（41 步）、画图（run05，91 步）、字符映射表（run01，74 步）、WinRAR 文件选择（run01，50 步），共 256 步。仍只是采集→标注→基线→评估的纵切片，**不是**多软件 gold 集，也不得据此启用自动重试。

## 当前结论

- 「界面变了」≠「做成了」。UIA 变化在这 41 步里 32/32 抓到成功，但把 3/3 个异常结果也当成成功；像素任一微差则把 4/6 个焦点/悬停假变化误报为成功。
- 像素均值 > 0.5 的固定规则在试点里 27/32 召回、0/6 no_effect 误报，但把 9÷0 的「除数不能为零」和 √(-1) 的「无效输入」都判成成功。
- 像素分数与 success-vs-所有非成功的 AUC 只有 0.75～0.76：像素高分集中在错误结果上，单靠变化幅度无法区分对错。
- 因此下一步必须把「动作的预期后置条件」和「观察到的状态」对齐，再谈小模型；在此之前保留无训练基线。

## 目录

```
outcome-lab/
  lab/winapi.py             Win32 SendInput 输入、前台窗口、UIA 读取
  lab/snapshot.py           受控 UIA 快照、前台校验、仅窗口裁剪截图
  lab/outcome_baseline.py   像素/UIA 变化信号与 B0–B4 规则
  pilot/collect_calculator_pilot.py   41 步真实鼠标试点采集
  pilot/evaluate_pilot.py             生成评估 JSON 与基线报告
  pilot/runs/calc-pilot-20261229-01/  真实截图、UIA、steps.jsonl、steps.csv、报告
  collect_paint.py                     画图 91 步采集（调色板/笔画/错色/白笔画空白对照）
  data/runs/paint-standard-20261229-05/ 有效画图 run，含 91 步 before/after PNG+UIA
  audit_paint_run05.json               独立重算标签/遮挡的审计结果
  collect_charmap.py                   字符映射表 74 步采集（控制对照、62 正确追加、10 错格）
  charmap_cell_map.json                字符网格 5×20 的真实点击→UIA文本映射
  data/runs/charmap-standard-20261229-01/ 有效字符映射表 run
  audit_charmap_run.py / audit_charmap_run01.json  独立的标签/像素/UIA审计
  collect_winrar.py                     WinRAR 沙箱 50 步选择/修饰键采集（不建压缩包）
  winrar-sandbox/                       仅自建的 4 个 10/20/30/40 字节文本文件与空目录
  data/runs/winrar-selection-20261229-01/ 有效 WinRAR run，50 步 PNG+UIA+记录
  audit_winrar_run.py / audit_winrar_run01.json  独立重算像素/UIA状态/标签与遮挡审计
  aggregate_baselines.py / BASELINE-ALL.md       四软件 B0–B4 汇总、AUC 与逐软件/标签明细
  build_review_pack.py / review/                固定种子分层44条盲复核图与空白CSV
  score_review.py                               给真人填好的 review_completed.csv 评分
  pilot/loso_outcome_probe.py / LOSO-PROBE.md   小型MLP通用变化探针的留一软件测试（失败，仅诊断）
  action_conditioned_verifier.py / POSTCONDITION-VERIFIER.md  动作条件化后置条件上界诊断（人工adapter，不部署）
```

## 安全边界（强制）

1. 只对白名单进程 + 窗口标题 + 指定 hwnd 操作；Calculator 使用 `ApplicationFrameHost.exe` + 标题含 `计算器`，绝不仅按进程名放行。
2. 截图只保存前台允许窗口的 rect 裁剪，**不允许全桌面落盘**。初版错误地抓过全屏，相关探测图已删除，之后全部由裁剪版重建。
3. UIA 遇密码字段或标题/控件关键词（密码、验证码、token、银行卡、身份证、聊天、微信等）立即抛 `CollectionGuardError`。
4. `capture_state` 截图前后核对前台 hwnd/PID，发现抢焦点立即拒绝；入库 `windows` 只保留白名单窗口。`uia_state` 的原始全窗口列表只用于内存检查，不入库。
5. Notepad 会恢复个人标签页，已停止使用该用户窗口；禁止对其采集或发键。
6. 不修改 yu-control 源码，不启用自动重试，不改旧模型分数阈值。旧 `latent_predictor.onnx` 与本项目无关，保持原样。

## 数据结构

- 每步：`step_NN_before.png`、`step_NN_after.png`（仅前台允许窗口的裁图，如计算器 418×675、字符映射表 556×528，不带桌面）；`before/after.uia.json`（已过滤窗口）；`steps.jsonl` 一行完整记录；`steps.csv` 便于人工抽查。
- `gold_label` ∈ `{success,no_effect,unexpected}`；`gold_source` 为 `controlled_expected_state`、`manual_unexpected` 或 `manual_no_effect`、`preflight_clear`。这是受控预期标签，不是独立双人金标。
- `signals`：RGB 平均绝对差、最大通道差>10/>30 的像素比例、p99、最大差、变化像素数、UIA 签名变化/节点数。UIA 签名含 type/automation_id/class/name/value/toggle/enabled/offscreen。

## 标签定义

- success：受控预期后置状态达成（显示值/表达式与预期一致）。
- no_effect：动作合法但前后显示、表达式与 UIA 可见状态均未变（含空退格、空记忆、标题栏空白，以及已清零再点清除/CE 等）。
- unexpected：有可观察状态变化，但结果不是目标（出错提示或输错值）。

## 无训练基线

| 规则 | 判据 |
|---|---|
| B0_pixel_any_tiny | 任意一个像素有非零 RGB 差 |
| B1_pixel_mean_gt_0.5 | 平均绝对差 > 0.5 |
| B2_pixel_frac_gt10_gt_0.005 | 最大通道差 > 10 的像素占比 > 0.5% |
| B3_uia_changed | UIA 可见状态签名有变化 |
| B4_pixel_frac_or_uia | B2 或 B3 任一为真 |

阈值是采集前写好的固定常用小阈值，没有在试点上搜索。B0–B4 都只输出“变了/没变”二分类，报告中的 3 类准确率把 unexpected 计为非成功。

## 41 步试点结果

| 标签 | 步数 | 像素均值绝对差 min/中位/max | frac>10 min/中位/max | UIA 变化 |
|---|---:|---|---|---:|
| success | 32 | 0.36548 / 0.85399 / 9.05777 | 0.00022 / 0.00279 / 0.25454 | 32/32 |
| no_effect | 6 | 0.0 / 0.26724 / 0.36053 | 0 / 0 / 0 | 0/6 |
| unexpected | 3 | 0.71395 / 6.29151 / 9.01948 | 0.00222 / 0.22196 / 0.25426 | 3/3 |

| 规则 | success 召回 | 非成功误报 (n=9) | no_effect 误报 | unexpected 误收 | 3 类准确率 |
|---|---:|---:|---:|---:|---:|
| B0 | 32/32 | 7/9 | 4/6 | 3/3 | 0.829 |
| B1 | 27/32 | 3/9 | 0/6 | 3/3 | 0.805 |
| B2 | 9/32 | 2/9 | 0/6 | 2/3 | 0.366 |
| B3 | 32/32 | 3/9 | 0/6 | 3/3 | 0.927 |
| B4 | 32/32 | 3/9 | 0/6 | 3/3 | 0.927 |

详见 `pilot/runs/calc-pilot-20261229-01/BASELINE-REPORT.md` 与 `evaluation.json`。

## 字符映射表 run01（74 步）

- 只读已验证的字符网格（5 行×20 列）映射，真实鼠标「点字符格→点选择」；62 个数字/大小写字母全追加正确 → success；10 个故意点错格追加成别的字符 → unexpected；初始 Copy 禁用时点击无变化 → no_effect（1）；未选格直接点选择被 app 默认追加 `!` → natural unexpected（1，另计在 11 个 unexpected 中）。
- 独立审计重算像素差（0 误差）、从 UIA JSON 重读文本/按钮状态、核对每个追加字符与网格映射一致；74 步截图只含字符映射表窗口，0 处标签不一致。
- B0–B4 全部把 62 success 与 11 unexpected 判为「变了」，不能分辨正确/错误字符；唯一 no_effect 被激进的 B0 误报。结论仍是需要动作预期与后置状态对齐。

## WinRAR selection run01（50 步）

- 只在专用沙箱目录里操作自建的 4 个文本文件（10/20/30/40 字节），不创建/解压/删除压缩包，不接触用户文件。动作包括普通点选、重复点已选文件、点空白取消、Ctrl 追加/移除，以及 6 个故意修饰键错误。后置语义状态取自状态栏 UIA「已经选择 N 字节(K 个文件)」及地址栏沙箱路径。
- 36 success / 8 no_effect / 6 unexpected；独立审计重算每步 PNG 像素信号与 UIA 状态、标签，0 处不一致；50 步均为 1440×875 纯窗口裁图，空白列表区全为 RGB(255,255,255)，无 overlay 或外部通知污染。
- B0–B4 把 36 success 与 6 unexpected 全判为“变了”，无法分辨选择正确还是选错/多选；B0/B3/B4 还把 5/8 个 no_effect（重复点击/空白处焦点变化）误报。WinRAR 上再次证明仅靠变化量不够。

## 四软件基线汇总（256 步）

`BASELINE-ALL.md` / `BASELINE-ALL.json`：总计 success195 / no_effect26 / unexpected35。B3(UIA变化) 抓到195/195 success，却也收下35/35 unexpected，并误报11/26 no_effect；B1像素均值>0.5只召回125/195 success，却仍收下20/35 unexpected。AUC(success vs unexpected) 对像素均值0.464、frac>10 0.461，跨软件验证了「错误结果的变化量往往不比成功小」。因此不能把二值变化规则当成功检测器。

## 盲审材料（待真人复核）

`review/` 含固定种子20261229分层抽样的44条前后对照图和CSV。复核者只读 `review_blind.csv` 与 `contact_sheets/REV-xxx_<app>.jpg`（文件名/标题不含gold；每张图写明动作意图）。填好后的CSV交给 `score_review.py` 与原受控gold计算一致率、混淆和缺失。当前尚未有人填写，不能把自动受控标签当人工金标。详见 `review/README.md`。

## 复现

```powershell
# 在仓库根目录执行；需先打开计算器标准模式并保持为前台，会真实点击鼠标 41 次，约 66 秒
python -m pip install -r outcome-lab/requirements.txt
python outcome-lab/pilot/collect_calculator_pilot.py
python outcome-lab/pilot/evaluate_pilot.py
```

评估只读现有 run，不再操作桌面。

## 小型留一软件探针（失败，不部署）

`pilot/loso_outcome_probe.py` 训练 16 隐藏层 MLP（5 seeds），只用通用像素/UIA变化信号与动作类型，不含软件ID/expected_state/gold；每次留出整款软件。signal_only 留一软件 accuracy **0.554±0.042**、unexpected 误当 success 0.600；加动作类型后 accuracy **0.620±0.111**、unexpected 误当 success 0.629。两者都低于「永远猜 success」的 accuracy 0.762，且没实质降低 unexpected 误收。详见 `pilot/LOSO-PROBE.md`。因此**未通过未见软件测试，不接入 yu-control 自动重试**；下一步必须利用动作的预期后置条件并扩充新软件数据。

## 动作条件化验证器（上界诊断，不部署）

`action_conditioned_verifier.py` 用每步给出的 `expected_state` 对照观察到的 `after_state`，逐软件手写后置条件适配器（计算器显示/表达式及报错、画图前景色/笔画像素、字符映射表文本/复制状态、WinRAR 选择字节/数量/路径），不读 gold_label 做预测。256 步 accuracy **1.000**、与受控 gold 0 不一致。但这只是**已见 schema + 给定正确动作预期的 oracle 条件化上界**，适配器不能自动迁移到新软件，不是未见测试结果，不能接入重试。详见 `POSTCONDITION-VERIFIER.md`。

## 已知限制与下一步

- 局限：单一软件、单一主题、单一会话、41 步、受控样本，非最终评测；像素差对主题/缩放/字体/窗口尺寸敏感；即时计算器的显示与表达式只是当前软件的后置条件，不能直接当所有软件的通用语义。
- 下一步 1：扩充到至少 10 个日常软件、约 2000 步真实操作；当前 256/约 2000 步（4 款），CMD因UIA空节点未入库、Edge待建自建HTML沙箱。每软件独立分组并按采集日期留出时间外测试，人工抽查金标，保留失败/异常样本而不是只留成功。
- 下一步 2：按软件留出未见软件测试；报告按软件、标签、日期分层，不只报均值。
- 下一步 3：构造通用后置条件特征（UIA 语义差、文本/数值/选中/勾选/窗口标题、局部变化），或训练小型结果分类器；必须同时报告 success 召回、unexpected 误收、no_effect 误报，以及新软件/新布局表现。
- 只有通过未见软件测试，才讨论是否接入 yu-control 的重试/反思决策；当前不接。


## 公开复现范围

本目录只包含可公开的 4 个受控 run、采集/审计代码与盲审模板；本机 quarantine 中的无效 Paint run、临时探测图和内部日志不随仓库发布。公开仓库只记录这一独立实验切片，不修改 `src/`、`windows/` 的核心运行时，也不启用重试。
