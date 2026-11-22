# 开发与留出划分

保留pilot_family_v1、family_holdout_v2、family_domain_quarantine_v1。release_joint_v3链接发布阶段联合分组；不同划分版本不能混用。

| 功能入口 | 实体存储位置（相对项目根） |
|---|---|
| [release_joint_v3](release_joint_v3/) | `review/release_completion_20261025/joint_split_v3` |

分类入口通过目录联接访问原文件；冻结数据与清单保留原位。旧存储目录设为隐藏，仍可通过原路径访问。
