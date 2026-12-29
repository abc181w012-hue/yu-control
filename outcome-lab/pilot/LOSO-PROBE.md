# 小型结果判别探针：留一软件测试（仅诊断，不部署）

数据：四软件 256 步。模型：小型MLP（16隐藏，加权交叉熵，5个随机种子）。特征是通用像素/UIA变化信号，**无软件ID、无expected_state、无标签**；标准化只在训练折拟合。

## signal_only（14维）

- 留一软件 out-of-fold accuracy = **0.554 ± 0.042**（5 seeds）
- success recall = 0.607；no_effect recall = 0.362；unexpected recall = 0.400
- unexpected 被误当 success = 0.600；no_effect 被误当 success = 0.215

| 留出软件 | n | accuracy均值 | std | success recall | unexpected→success |
|---|---:|---:|---:|---:|---:|
| calculator | 41 | 0.863 | 0.053 | 0.938 | 1.000 |
| paint | 91 | 0.213 | 0.097 | 0.083 | 0.067 |
| charmap | 74 | 0.838 | 0.017 | 0.984 | 1.000 |
| winrar | 50 | 0.500 | 0.000 | 0.611 | 1.000 |

## signal_plus_action_type（22维）

- 留一软件 out-of-fold accuracy = **0.620 ± 0.111**（5 seeds）
- success recall = 0.662；no_effect recall = 0.654；unexpected recall = 0.366
- unexpected 被误当 success = 0.629；no_effect 被误当 success = 0.315

| 留出软件 | n | accuracy均值 | std | success recall | unexpected→success |
|---|---:|---:|---:|---:|---:|
| calculator | 41 | 0.820 | 0.101 | 0.881 | 0.933 |
| paint | 91 | 0.556 | 0.261 | 0.600 | 0.600 |
| charmap | 74 | 0.781 | 0.102 | 0.890 | 0.855 |
| winrar | 50 | 0.336 | 0.046 | 0.183 | 0.133 |

## 参考

- 永远猜 success：accuracy=0.762，success recall=1.000，unexpected误当success=1.000，no_effect误当success=1.000。

## 结论

若留一软件的效果没有超过/接近永远猜 success，且 unexpected 误收没有实质下降，则这种通用变化信号探针未通过未见软件测试；不得加载进 yu-control，也不得据此做重试。下一步需动作条件化的预期状态对照与更多独立软件数据。
