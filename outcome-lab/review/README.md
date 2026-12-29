# 独立人工复核包（待人工填写）

本目录由 `build_review_pack.py` 生成，目的是给已采集的有效 run 做**盲抽查**，不是把
`gold_label` 换名当成人工金标。当前 44 条结果尚待真人复核，`reviewer_*` 列全为空。

## 抽样方法

- 来源：四个已独立审计的有效 run：计算器 41、画图 run05 91、字符映射表 74、WinRAR 50。
- 分层：按 `app × gold_label` 分层；每层最多随机抽 4 条；`random.Random(20261229)` 固定种子，因此可复现。
- 共 44 条：success 16、no_effect 13、unexpected 15（capped sampling，非自然分布，不能直接当准确率）。

## 复核步骤

1. 只打开 `review_blind.csv`；不要先看 `review_master.csv` / `review_pack.json`，其中含原 gold。
2. 逐行按 `sheet_image` 查看 `review/contact_sheets/REV-xxx_*.jpg`。每张图上方写明 **review_id、软件/动作类型、操作意图**，下方是受控窗口的操作前/后截图。图上的标题故意不写 gold。
3. 对每一步独立判断并填入 `reviewer_label`，取值只用 `success` / `no_effect` / `unexpected` / `unsure`：
   - `success`：操作后状态达到“操作意图”描述的目标。
   - `no_effect`：动作本身合法，但操作前后在意图相关的可见/业务状态上没有变化（或按意图预期本应保持不变）。
   - `unexpected`：发生了响应/状态变化，但结果与目标不符、选错、输错、多选/少选或报错。
   - `unsure`：截图信息不足，无法判断；不要硬猜。
4. `reviewer_confidence` 填 `high|medium|low`；`reviewer_notes` 写看到的关键证据（如显示值、表达式、选中文件名、追加字符）。可留空但不影响评分。
5. 保存为 `review_blind.csv` 的 UTF-8 副本（不要覆盖原始空白模板；建议另存 `review_completed.csv`），然后运行：

```powershell
python outcome-lab/score_review.py --completed outcome-lab/review/review_completed.csv
```

## 注意事项

- 这是**受控预期标签的独立复核**，不是双人盲评金标：多数步骤的正确/错误状态由预先写好的 UIA/像素断言自动判定（`gold_source` 在 master 中）。人工复核若与原标签不同，应记录冲突并回查软件状态，不得自动把原 gold 改成 reviewer 的标签。
- 接触图与复核包仅来自专用受控窗口/自建沙箱文件；不含个人聊天、Notepad 标签、邮件等。
- 计算器某些 success 只有表达式新增运算符而主显示值不变；请结合意图与界面细节判断，拿不准填 `unsure`，不要只看大号数字。
- 画图题请观察操作前后新增的笔画（颜色/位置是否实现意图）。字符映射表请看复制字符框追加的字符及动作文字。WinRAR 请看选中高亮/底部状态是否与意图一致。
- 若某层不足 4 条就全取；因分层上限，各软件各标签数量并不等于原始 run 的分布。

## 文件

- `review_blind.csv`：给复核者的空白表（不含 gold）。
- `review_master.csv`：含原 `gold_label/gold_source/label_note` 和原图路径，复核完成前不要看。
- `review_pack.json`：抽样种子、各层数量、抽样目的。
- `contact_sheets/`：44 张前后对照 JPG。
