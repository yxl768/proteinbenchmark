# 配置与冻结协议

本目录 JSON 是原始配置；`experiments/` 联接提供各实验协议、冻结清单和分组，实体仍位于项目根目录的隐藏 `experiments/`。整个实验目录包含评估答案，不能整目录作为模型输入。

| 功能入口 | 实体存储位置（相对项目根） |
|---|---|
| [experiments](experiments/) | `experiments` |

## 按实验查找

| 实验 | 文件 |
|---|---|
| diagnostic_v2 | [request_set.lock.json](experiments/diagnostic_v2/request_set.lock.json) |
| dplm2_native_probes_dev_v1 | [protocol.json](experiments/dplm2_native_probes_dev_v1/protocol.json) |
| dplm2_native_representation_smoke_v1 | [protocol.json](experiments/dplm2_native_representation_smoke_v1/protocol.json) |
| esm3_reconstruction_dev_v1 | [protocol.json](experiments/esm3_reconstruction_dev_v1/protocol.json) |
| esm3_reconstruction_smoke_v1 | [protocol.json](experiments/esm3_reconstruction_smoke_v1/protocol.json) |
| gating_distance_dev_v1 | [protocol.json](experiments/gating_distance_dev_v1/protocol.json) |
| gating_distance_dev_v1 | [request_set.lock.json](experiments/gating_distance_dev_v1/request_set.lock.json) |
| gating_native_dev_v1 | [request_set.lock.json](experiments/gating_native_dev_v1/request_set.lock.json) |
| holdout_candidate_v2 | [request_set.lock.json](experiments/holdout_candidate_v2/request_set.lock.json) |
| native_extension_20261027 | [extension.lock.json](experiments/native_extension_20261027/extension.lock.json) |
| paper_core_v2_20261026 | [cohorts.json](experiments/paper_core_v2_20261026/cohorts.json) |
| paper_core_v2_20261026 | [experiment.lock.json](experiments/paper_core_v2_20261026/experiment.lock.json) |
| paper_core_v2_20261026 | [protocol.json](experiments/paper_core_v2_20261026/protocol.json) |
| prot2chat_native_v1 | [request_set.lock.json](experiments/prot2chat_native_v1/request_set.lock.json) |
| training_ablation_dev_v1 | [protocol.json](experiments/training_ablation_dev_v1/protocol.json) |
| week1_gating_followup_20261023 | [protocol.json](experiments/week1_gating_followup_20261023/protocol.json) |
| week1_interface_followup_20261023 | [protocol.json](experiments/week1_interface_followup_20261023/protocol.json) |

分类入口通过目录联接访问原文件；冻结数据与清单保留原位。旧存储目录设为隐藏，仍可通过原路径访问。
