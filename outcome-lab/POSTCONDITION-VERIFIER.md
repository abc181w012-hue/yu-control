# 动作条件化后置条件验证器（上界诊断，不部署）

总计 256 步，准确率 **1.000**，与受控 gold 不一致 0 处。

它读取每步提供的 `expected_state`（动作意图对应的后置条件），再用人工适配器核对观测 after-state。它**不读取 gold_label 做预测**，但适配器是逐软件手写的，且 `expected_state` 本身由同一任务规格产生，所以 100% 只是**已见 schema 的 oracle 条件化上界**，不是通用结果模型，也没有通过未见软件测试。

| 软件 | n | accuracy | gold计数 | pred计数 | 不一致 |
|---|---:|---:|---|---|---:|
| calculator | 41 | 1.000 | {'success': 32, 'no_effect': 6, 'unexpected': 3} | {'success': 32, 'no_effect': 6, 'unexpected': 3} | 0 |
| paint | 91 | 1.000 | {'success': 65, 'no_effect': 11, 'unexpected': 15} | {'success': 65, 'no_effect': 11, 'unexpected': 15} | 0 |
| charmap | 74 | 1.000 | {'no_effect': 1, 'unexpected': 11, 'success': 62} | {'no_effect': 1, 'unexpected': 11, 'success': 62} | 0 |
| winrar | 50 | 1.000 | {'success': 36, 'no_effect': 8, 'unexpected': 6} | {'success': 36, 'no_effect': 8, 'unexpected': 6} | 0 |

## 含义

- B0–B4 与 LOSO-MLP 都只看通用变化，未通过；本验证器说明：当提供正确的动作预期后置条件并有该软件的状态抽取器时，逐软件规则可以无误判对/错。
- 但脱离 `expected_state` 或遇到新软件/新 schema，它没有自动生成后置条件或适配器的能力，因此当前不能接入 yu-control 自动重试；下一步是可学习的语义状态抽取与后置条件模型，以及更多未见软件数据。
