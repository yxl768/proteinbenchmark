# S 轨 480 条答卷的归档与复算

`evaluation/sequence_controls_results.py` 独立复算 216 条距离答卷与 264 条接触答卷。原有注册表包含22,579条答卷，各配置完整返回并通过来源核验后计入新增完成数；五路全部完成时合计23,059条。

当前已接入27B CPU FP32的54条答卷，状态为`partially_completed`，合计22,633条。归档SHA和214个成员核验通过，严格拒答54/54。[当前来源索引](../data_manifest/sequence_controls_20261210.json)指向已收回的原字节快照。

## 结果归档

将整个远端 `sequence_controls_20261210/` 目录归档为 `results/evidence/sequence_controls_results_20261210.zip`，保留两个冻结包的目录名和所有输入文件。

- 距离：各 worker 的 `results/<arm>_<device>/`、`submissions/job-*.json` 和 `slurm-*.log`。结果目录应包含 54 个响应文件、每个作业的 `runtime-*.json`、`input_preflight-*.json` 与最终 `completion.json`。
- 接触：`runs/qwen35_27b_bf16_sequence/`、包根目录的 `job-*.json` 和 `slurm-*.log`。结果目录应包含 `responses.jsonl`、`run_config.json`、`preflight.json`、`runtime.json` 和 `completion.json`。续跑前将本次 runtime、preflight 另存为带作业号的快照。
- 调度：目录根保存 `sacct.tsv`，纳入本批全部提交及续跑作业。生成命令为 `sacct -X -nP -j <逗号分隔的作业号> -o JobID,State,ExitCode,AllocCPUS,ElapsedRaw,AllocTRES`。

既有监控入口将原始调度输出保存为 `sacct.txt`，同目录 `scheduler.json` 保存命令、列顺序、返回码与原文。导入器也支持这组绑定记录，按实际列名读取CPU数与耗时。

## 离线入口

在包含 NumPy 的评估环境中运行：

```text
python evaluation/sequence_controls_results.py --output results
python -m unittest discover -s evaluation -p test_sequence_controls_results.py -v
```

统一复算可导入 `sequence_controls_results.compute(base, output)`。入口写入 `sequence_controls_results.json` 和 `sequence_controls_records.jsonl`。前者含状态、逐配置指标、接触同题 C/S 对照和调度资源用量；后者保留每条答卷的问题、父请求、提示哈希、原始响应哈希、归档成员与严格评分。

缺少归档时返回 `pending`，新增完成答卷为0。已有配置完整返回且来源齐全时返回 `partially_completed`，计入该配置完成数；其余输入齐全但答卷或来源记录尚缺时返回 `pending_results_or_provenance`。具体缺项逐项列出。冻结输入、缓存绑定或运行配置不匹配时停止导入。当前归档及SHA由 `data_manifest/sequence_controls_20261210.json` 指定。

## 核验与统计单位

归档输入逐字节匹配公开冻结包；同时核对父子请求、指令、序列、查询原子及无坐标的 S 输入。运行核验覆盖权重清单、预检、设备、精度、token 预算、响应缓存绑定、完成记录和调度回执。距离 runtime 记录加载精度与实际参数设备；接触冻结控制入口还逐参数检查 BF16 精度。

距离沿用 `frozen.distance.score`：六个字段完整，距离、差值与见证为 null，变化为 `insufficient_evidence`。每配置 54 题，以当前联合图中的 40 个家族计算等权 Macro，并报告题级 Micro。

接触沿用 `frozen.parse.extract_json` 与 `frozen.contact.score`：报告 264 个状态的拒答成功率及 132 题的双状态拒答成功率。原评分器将缺失的 answer 或 evidence.distance_angstrom 当作 null，因此另报显式 null 字段完整率。132 组使用原冻结同源分组口径。

Macro 区间按组均值进行 10,000 次 bootstrap，种子为 20261129；双状态成功率报告 Wilson 95% 区间。所有冻结请求进入分母，格式失败与执行失败得 0。C/S 同题表分别报告 C 的几何标签、证据准确率与 S 的适当拒答率。

## 验证

专属测试覆盖完整 480 条临时夹具、无归档、缺完成记录或调度记录、冻结输入篡改、错误精度、缓存绑定、重复 JSON 键、非有限值、严格 null、双状态分母与 ZIP 路径检查。临时夹具由测试创建并删除。
