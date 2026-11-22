# 原始与标准化结构

`raw/` 保存原始结构，`normalized/` 保存标准化结构。`versions/` 按数据集版本索引原有结构；冻结版本保持完整，联接不复制文件。校验和以相应来源元数据和版本锁为准。

| 功能入口 | 实体存储位置（相对项目根） |
|---|---|
| [versions/expanded_v2](versions/expanded_v2/) | `datasets/expanded_v2/structures` |
| [versions/rcsb_release_20261025](versions/rcsb_release_20261025/) | `datasets/rcsb_release_20261025/structures` |
| [versions/rcsb_release_r6_20261026](versions/rcsb_release_r6_20261026/) | `datasets/rcsb_release_r6_20261026/structures` |
| [versions/rcsb_release_v3_20261025](versions/rcsb_release_v3_20261025/) | `datasets/rcsb_release_v3_20261025/structures` |
| [versions/release_expansion_20261025](versions/release_expansion_20261025/) | `datasets/release_expansion_20261025/structures` |

分类入口通过目录联接访问原文件；冻结数据与清单保留原位。旧存储目录设为隐藏，仍可通过原路径访问。
