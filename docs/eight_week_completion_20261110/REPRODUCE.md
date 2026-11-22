# 八周交付版本的运行和离线复算

本版内部包为 `deliverables/eight_week_completion_20261110.zip`，逐文件指纹在压缩包中的 `MANIFEST.sha256.json`。独立解压执行记录、整包 SHA-256 和检查计数写在 `deliverables/eight_week_completion_20261110.manifest.json`。包含评分端真值，仅用于研究复核；本次未公开上传或投稿。

## 从完整项目验证

在项目根目录执行：

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.eight_week_package_20261110 verify
.\.encoder_venv\Scripts\python.exe -B -m evaluation.eight_week_package_20261110 isolated
```

`verify` 检查文件清单、重复或越界路径及所有 SHA-256。`isolated` 解压到新的临时目录，在禁用用户 Python 导入路径、禁用模型在线下载的环境中依次运行旧主评测复算、新增任务复算、全部冻结表示探针重评分及独立审计。原项目结果不被这些隔离执行改写。

## 压缩包单独使用

使用 Python 3.12，解压至空目录，安装与本次一致的依赖后运行：

```powershell
python -m pip install -r docs/contact_paper_20261109/requirements-replay.txt
python -B -m evaluation.replay_contact_paper --report previous_replay.json
python -B -m evaluation.replay_week8_completion_20261110 --full-pocket --report nov10_replay.json
python -B -m evaluation.score_heldout_representations_20261106 --input experiments/heldout_representations_20261106 --output new_probe_scores --kind all
python -B -m evaluation.audit_heldout_representations_20261106 --input experiments/heldout_representations_20261106 --scored new_probe_scores --output new_probe_audit
```

后两条要求使用尚不存在的新输出目录。`--full-pocket` 从包内 mmCIF 重算 8 对新候选及所有已入选侧链补全界限网格，并与保存的逐条结果核对；省略该参数时只审计已有参数记录、原子表和命名位点。

| 复算范围 | 从什么重算 | 预期验证 |
|---|---|---|
| 旧接触与工具主结果 | 冻结提示、4,012 条 9B 回答、27B 工具轨迹、Prot2Chat 原文 | 保持原接触、工具和格式失败计数；不重新生成模型答案 |
| 新门控与界面 | 原始 mmCIF、装配算符、命名位点、实际模型题面 | 7／62 道题、138 个状态数值及坐标映射一致 |
| Nov 10 GPU | 原始归档及 SHA-256 | 601 条生成；基础 19/64、Fold2Reason 14/64；门控及界面分开评分 |
| Nov 10 CPU | 原始归档、调度回执、冻结 156 条请求 | 完整性、输入／执行代码哈希和实际响应逐项匹配；坐标／事实配对差分开计算 |
| 新口袋 | 原始原子、完整序列、固定网格及补全界限 | 原第一轮严格通过 0；补充相对几何 3 对、1 个独立组；36 条界限条件 |
| E5 全留出表示 | 保存特征、28 个冻结头、开发标准化参数与独立评分器 | 112,336 次状态预测、126 个宏平均核对；15 道不支持题保留 |

开发探针、Prot2Chat 位置／边界对照及片段重建的既有小包也收录于 `deliverables/`：`offline_experiments_20261105.zip`、`local_followup_20261107.zip`、`local_completion_20261108.zip`、`ai_followup_20261109.zip`。分别沿各包说明解压至空目录重算；主复算入口不把这些历史实际模型前向重新执行一遍。

## 模型运行与算力

基础 9B 固定修订为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。GPU 补跑由 `cluster/original_tasks_20261110.py` 执行，CPU 追加由 `cluster/week8_cpu_20261110.py` 执行。包内保存运行前冻结的请求、执行代码哈希、分词输入哈希、原始输出 token、设备、精度和模型版本。评分器只读取实际生成，不代写正确答案充当模型输出。

本次 GPU 作业 `20520403` 消耗 1,944 GPU 秒，累计 107,721／108,000 GPU 秒。CPU 作业 `20521011` 使用免费 `freecpuQ`，32 核、96 GB 内存、限时 2 小时，GPU 请求为 0。重新执行语言模型需使用相同权重并重新核对算力预算；离线评分和几何复算不需要 CUDA，也不训练新模型。E6 四组训练仍未执行。

[新增评分程序](../../evaluation/score_week8_completion_20261110.py) · [独立原始结构复算](../../evaluation/replay_week8_completion_20261110.py) · [打包和隔离执行入口](../../evaluation/eight_week_package_20261110.py) · [最终结果与未完成项](REPORT.md)
