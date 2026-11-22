# 模型可见问题

本目录直属 `pilot_requests.jsonl` 是先导请求。后续请求按实验冻结；下方只索引requests文件，不引入标准答案。

| 功能入口 | 实体存储位置（相对项目根） |
|---|---|
| [versions/expanded_v2](versions/expanded_v2/) | `datasets/expanded_v2/questions` |

## 按实验查找

| 实验 | 文件 |
|---|---|
| diagnostic_v2 | [requests.jsonl](../configs/experiments/diagnostic_v2/requests.jsonl) |
| gating_distance_dev_v1 | [requests.jsonl](../configs/experiments/gating_distance_dev_v1/requests.jsonl) |
| gating_native_dev_v1 | [requests.jsonl](../configs/experiments/gating_native_dev_v1/requests.jsonl) |
| holdout_candidate_v2 | [requests.jsonl](../configs/experiments/holdout_candidate_v2/requests.jsonl) |
| native_extension_20261027 | [requests.jsonl](../configs/experiments/native_extension_20261027/requests.jsonl) |
| paper_core_v1_20261026 | [contact_requests.jsonl](../configs/experiments/paper_core_v1_20261026/contact_requests.jsonl) |
| paper_core_v2_20261026 | [contact_requests.jsonl](../configs/experiments/paper_core_v2_20261026/contact_requests.jsonl) |
| prot2chat_native_v1 | [requests.jsonl](../configs/experiments/prot2chat_native_v1/requests.jsonl) |
| week1_gating_followup_20261023 | [requests.jsonl](../configs/experiments/week1_gating_followup_20261023/requests.jsonl) |

分类入口通过目录联接访问原文件；冻结数据与清单保留原位。旧存储目录设为隐藏，仍可通过原路径访问。
