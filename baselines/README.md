# 模型与基线入口

这里集中模型适配、固定工具、提示式 agent、集群脚本、模型输入与资源。运行实现位于 `../conformation_grounding/`；CLI 转发原模块，模型、提示词、阈值和预算沿用原实验。

| 命令 | 实现模块 | 用途 |
|---|---|---|
| `python -m baselines.run --help` | `conformation_grounding.paper_run` | 论文核心实验；旧固定工具分支存在已知兼容问题，固定工具使用下面的 week3 入口 |
| `python -m baselines.week3 --help` | `conformation_grounding.week3` | 第3周坐标、固定工具、strict JSON agent 运行 |
| `python -m baselines.pilot_run --help` | `conformation_grounding.run` | 历史先导运行 |
| `python -m baselines.gating_run --help` | `conformation_grounding.gating_run` | 门控辅助实验 |

| 入口 | 内容 | 实体存储位置（相对项目根） |
|---|---|---|
| [cluster/](cluster/) | 集群部署、Slurm 提交与回收脚本 | `cluster/` |
| [model_inputs/](model_inputs/) | 原生模型专用输入 | `model_inputs/` |
| [resources/](resources/) | 模型权重、编码器、工具、来源缓存与文献资源 | `resources/` |

在项目根目录运行命令。上述三个目录是 Windows 目录联接，访问同一份原文件；旧存储目录设为隐藏，仍供冻结清单和代码使用。模型资源和运行环境属于项目依赖，未因占用空间大而删除。各运行包的准入与资源预算继续适用。
