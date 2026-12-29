# 无训练基线：四款软件汇总

总步数 256；各软件标签数：calculator 41，paint 91，charmap 74，winrar 50

| 软件 | 标签 | B0 | B1 | B2 | B3 | B4 |
|---|---|---|---|---|---|---|
| calculator | success (n=32) | 32 | 27 | 9 | 32 | 32 |
| calculator | no_effect (n=6) | 4 | 0 | 0 | 0 | 0 |
| calculator | unexpected (n=3) | 3 | 3 | 2 | 3 | 3 |
| paint | success (n=65) | 65 | 0 | 0 | 65 | 65 |
| paint | no_effect (n=11) | 6 | 0 | 0 | 6 | 6 |
| paint | unexpected (n=15) | 15 | 0 | 0 | 15 | 15 |
| charmap | success (n=62) | 62 | 62 | 62 | 62 | 62 |
| charmap | no_effect (n=1) | 1 | 0 | 0 | 0 | 0 |
| charmap | unexpected (n=11) | 11 | 11 | 11 | 11 | 11 |
| winrar | success (n=36) | 36 | 36 | 36 | 36 | 36 |
| winrar | no_effect (n=8) | 5 | 0 | 0 | 5 | 5 |
| winrar | unexpected (n=6) | 6 | 6 | 6 | 6 | 6 |

单元格数字 = 该规则在这些步骤上预测“有影响/变了”的条数。success 越高越好；no_effect 与 unexpected 越低越好。

| 规则 | success 召回 | no_effect 误报 | unexpected 误收 | 三类准确率 |
|---|---|---|---|---|
| B0_pixel_any_tiny | 195/195 | 16/26 | 35/35 | 0.801 |
| B1_pixel_mean_gt_0.5 | 125/195 | 0/26 | 20/35 | 0.590 |
| B2_pixel_frac_gt10_gt_0.005 | 107/195 | 0/26 | 19/35 | 0.520 |
| B3_uia_changed | 195/195 | 11/26 | 35/35 | 0.820 |
| B4_pixel_frac_or_uia | 195/195 | 11/26 | 35/35 | 0.820 |

分离度 AUC（仅看分数排序，不含动作预期）：
- pixel_mean_abs: success vs no_effect = 0.911；success vs unexpected = 0.464
- pixel_frac_gt10: success vs no_effect = 0.964；success vs unexpected = 0.461

结论：所有 B0–B4 只回答“是否变化”，对错两类都有变化时必然混淆；不能作为自动重试门。下一步需动作条件化的后置条件验证或学习模型，并按软件留出测试。
