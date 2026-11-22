# 评分器侧真值

本目录直属文件是先导真值；`versions/` 索引各数据集真值。实验的evaluator_only/private答案仅在下方引用，不复制到questions。

| 功能入口 | 实体存储位置（相对项目根） |
|---|---|
| [versions/expanded_v2](versions/expanded_v2/) | `datasets/expanded_v2/labels_private` |
| [versions/rcsb_release_20261025](versions/rcsb_release_20261025/) | `datasets/rcsb_release_20261025/labels_private` |
| [versions/rcsb_release_r6_20261026](versions/rcsb_release_r6_20261026/) | `datasets/rcsb_release_r6_20261026/labels_private` |
| [versions/rcsb_release_v3_20261025](versions/rcsb_release_v3_20261025/) | `datasets/rcsb_release_v3_20261025/labels_private` |
| [versions/release_expansion_20261025](versions/release_expansion_20261025/) | `datasets/release_expansion_20261025/labels_private` |

独立复算入口：[第2周复算说明](../docs/week2/reproduction.md)、[定义与方法](../docs/week2/methods.md)、[标签目录](../results/review/week2_20261025/label_catalog.json)。

## 按实验查找

| 实验 | 文件 |
|---|---|
| diagnostic_v2 | [targets_private.jsonl](../configs/experiments/diagnostic_v2/targets_private.jsonl) |
| dplm2_native_probes_dev_v1 | [features_private.jsonl](../configs/experiments/dplm2_native_probes_dev_v1/features_private.jsonl) |
| dplm2_native_representation_smoke_v1 | [features_private.jsonl](../configs/experiments/dplm2_native_representation_smoke_v1/features_private.jsonl) |
| esm3_encoder_probes_dev_v1 | [features_private.jsonl](../configs/experiments/esm3_encoder_probes_dev_v1/features_private.jsonl) |
| esm3_encoder_smoke_v1 | [features_private.jsonl](../configs/experiments/esm3_encoder_smoke_v1/features_private.jsonl) |
| gating_distance_dev_v1 | [targets_private.jsonl](../configs/experiments/gating_distance_dev_v1/targets_private.jsonl) |
| gating_distance_dev_v1 | [truths_private.jsonl](../configs/experiments/gating_distance_dev_v1/truths_private.jsonl) |
| gating_native_dev_v1 | [targets_private.jsonl](../configs/experiments/gating_native_dev_v1/targets_private.jsonl) |
| holdout_candidate_v2 | [targets_private.jsonl](../configs/experiments/holdout_candidate_v2/targets_private.jsonl) |
| paper_core_v1_20261026 | [auxiliary_cases_evaluator_only.jsonl](../configs/experiments/paper_core_v1_20261026/auxiliary_cases_evaluator_only.jsonl) |
| paper_core_v1_20261026 | [contact_targets_evaluator_only.jsonl](../configs/experiments/paper_core_v1_20261026/contact_targets_evaluator_only.jsonl) |
| paper_core_v2_20261026 | [auxiliary_cases_evaluator_only.jsonl](../configs/experiments/paper_core_v2_20261026/auxiliary_cases_evaluator_only.jsonl) |
| paper_core_v2_20261026 | [contact_targets_evaluator_only.jsonl](../configs/experiments/paper_core_v2_20261026/contact_targets_evaluator_only.jsonl) |
| probe_controls_dev_v1 | [samples_private.jsonl](../configs/experiments/probe_controls_dev_v1/samples_private.jsonl) |
| probe_controls_esm_runtime_v1 | [samples_private.jsonl](../configs/experiments/probe_controls_esm_runtime_v1/samples_private.jsonl) |
| prot2chat_native_v1 | [targets_private.jsonl](../configs/experiments/prot2chat_native_v1/targets_private.jsonl) |
| training_ablation_dev_v1 | [paired_evidence_private.jsonl](../configs/experiments/training_ablation_dev_v1/paired_evidence_private.jsonl) |
| training_ablation_dev_v1 | [paired_invariance_private.jsonl](../configs/experiments/training_ablation_dev_v1/paired_invariance_private.jsonl) |
| training_ablation_dev_v1 | [paired_private.jsonl](../configs/experiments/training_ablation_dev_v1/paired_private.jsonl) |
| training_ablation_dev_v1 | [single_state_private.jsonl](../configs/experiments/training_ablation_dev_v1/single_state_private.jsonl) |
| week1_gating_followup_20261023 | [truths_private.jsonl](../configs/experiments/week1_gating_followup_20261023/truths_private.jsonl) |

分类入口通过目录联接访问原文件；冻结数据与清单保留原位。旧存储目录设为隐藏，仍可通过原路径访问。
