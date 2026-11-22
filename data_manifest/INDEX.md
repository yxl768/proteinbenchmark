# 来源与数据版本

本目录直属文件对应初始先导集；后续版本通过 `versions/` 目录联接打开。冻结数据集完整保留在项目根目录的隐藏 `datasets/`，维护各版本的内部边界和校验关系。来源、候选和排除日志以各版本清单为准。

| 功能入口 | 实体存储位置（相对项目根） |
|---|---|
| [versions/expanded_v2](versions/expanded_v2/) | `datasets/expanded_v2/data_manifest` |
| [versions/rcsb_release_20261025](versions/rcsb_release_20261025/) | `datasets/rcsb_release_20261025/data_manifest` |
| [versions/rcsb_release_r6_20261026](versions/rcsb_release_r6_20261026/) | `datasets/rcsb_release_r6_20261026/data_manifest` |
| [versions/rcsb_release_v3_20261025](versions/rcsb_release_v3_20261025/) | `datasets/rcsb_release_v3_20261025/data_manifest` |
| [versions/release_expansion_20261025](versions/release_expansion_20261025/) | `datasets/release_expansion_20261025/data_manifest` |

分类入口通过目录联接访问原文件；冻结数据与清单保留原位。旧存储目录设为隐藏，仍可通过原路径访问。
