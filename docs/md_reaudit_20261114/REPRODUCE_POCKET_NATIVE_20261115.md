# 新增口袋与原生多链实验复现说明

本文件描述首批 Fab 口袋和血红蛋白 72 条。后续新增匹配对照 36 条、CRABP／Fab 原生问答 68 条及严格口袋隔离筛查的独立复现入口见 [11 月 16 日复现说明](REPRODUCE_NATIVE_SUPPLEMENT_20261116.md)。不同批次不互相覆盖。

在项目根目录执行。原方案、冻结请求、真值和科学评分器不因结果变化而修改。口袋与原生多链分别报告；不同条件不能合并为单个模型准确率。

## 已固定的实验

| 项目 | 范围 | 固定文件 |
|---|---|---|
| 新增 Fab 口袋 | 4YHM/4YHL，一题、六条件；完整已观测重原子输入 | `experiments/fab_pocket_qa_20261115/packet.lock.json` |
| EvoLlama 原生多链 | 1HHO/1HGC，完整四链、574 残基；九题、八条件、72 请求 | `experiments/evolllama_native_20261115/packet.lock.json` |
| CPU v2 执行修订 | 同步官方投影层融合开关；不改变题目、权重或评分 | `experiments/evolllama_native_cpu_v2_20261115/native_cpu_v2.lock.json` |

EvoLlama 为固定官方 projection-tuning 版本，ProteinMPNN＋ESM2＋公开训练投影接 Meta-Llama-3-8B-Instruct；无新增任务训练。CPU FP32、贪心、batch 1、输入上限 4096、输出上限 256、种子 20261115。54 条含原生结构，18 条为事实／仅序列控制；72 条不是 72 个独立结构样本。

固定源码位于 `resources/native_multichain_20261115/evolllama/upstream`；准确修订及所有 17 个权重文件的来源、字节数与哈希位于 `experiments/evolllama_native_20261115/model_manifest.json`。模型总字节数 18,843,262,041。完整离线权重包为 `deliverables/evolllama_fixed_weights_20261115.zip`，18,843,264,747 字节，SHA-256 为 `44fcfec3f71ffbba894b7c754ea35529df931f0fe5f1b7205473a7a0def5a0ef`。

## 远端执行证据

本轮由 `deliverables/ew.py` 检查完整 ZIP、逐文件哈希与写入后回读，再以成功依赖提交问答。权重校验作业 20551679；问答数组 20551680，三个分片各 24 请求、32 CPU、96 GB、六小时墙限，使用 `freecpuQ`，GPU 0。每片在生成前再次核对全部固定文件并执行原生输入审计。历史准备失败、失败的依赖数组及 CPU v2 修订均保留。

权重校验取回证据可以独立复核：

```powershell
.\.encoder_venv\Scripts\python.exe -m evaluation.verify_evolllama_weight_receipt_20261115 `
  review/experiments_20261115/received_2048/experiments_snapshot_v5.zip `
  --snapshot-sha256 ce6c781d330b79afc0ebfd7e7659ebbec6a330517384772688f234060985746e `
  --output review/experiments_20261115/reproduced_weights.json
```

该命令只证明传输和权重校验，不能代替问答结果。不可重复运行提交安装器来制造重复作业；历史作业 ID 仅供查账，不用于新复现实验。

## 完整快照的核验与评分流程

先从算力中心终端记录最终快照的字节数和 SHA-256，再从已登录文件管理下载。核对本机文件的 SHA-256 与 ZIP CRC；保存接收回执及原始包。若浏览器仍保留临时扩展名，必须先验证全部字节确已收到，保留原临时文件，只将验证通过的副本作为输入。不得用哈希不符、截断或混合不同执行版本的结果。

对实际收到的完整包执行以下命令，将占位路径与哈希替换成接收回执的值。首批部分快照不应添加 `--require-complete` 或称为完整结果。

```powershell
.\.encoder_venv\Scripts\python.exe -m evaluation.score_new_experiments_20261115 `
  <完整快照.zip> --sha256 <独立远端SHA256> `
  --output <新的评分目录> --require-complete

.\.encoder_venv\Scripts\python.exe -m evaluation.summarize_evolllama_run_20261115 `
  <完整快照.zip> --sha256 <独立远端SHA256> `
  --scored <新的评分目录>/evolllama --output <新的审计目录>
```

第一步核验请求与提示、运行程序、科学评分器、模型清单、原生路径记录和三份完成回执，分别调用未改动的口袋和界面科学评分函数。第二步要求 72 条齐全、三片调度状态均 `COMPLETED / 0:0`，审计交换／SE(3) 的正确性与一致性、格式失败、输出上限及分配核时。它不修复回答，也不改变科学评分。

成本包括本批 Fab 重试和原生准备／环境／校验／问答的失败与成功分配；不重复计 `.batch`／`.extern`，也不与此前 298 条组合题或历史全部项目核时混合。CPU 核时不是现金费用、模型优化时间或实测进程利用率。

## 结论范围

完整运行只覆盖一个血红蛋白家族，不建立新的多家族盲测。严格口袋现有三个保守组的整理后诊断也不等于训练／开发集外的新家族评估。格式错误、拒答、重复生成和输出上限按冻结规则保留；输入资格通过不等于几何问答能力通过。结果及仍缺内容见 [运行报告](POCKET_NATIVE_RESULTS_20261115.md)。

## 本批最终取回文件与新发现的限制

最终原始包为 review/experiments_20261115/received_complete/experiments_snapshot_v5.zip，160,287 字节；SHA-256 为 4b35924f7ec834c1375cc75f8bac18c6721f8146399f98b3f89992839dcdc3e0。完整评分目录为 review/experiments_20261115/scored_complete；运行及成本审计为 review/experiments_20261115/audit_complete。上述占位命令使用这些实值即可复算，输出指定一个新的目录。

输入重复审计可单独复算：

```powershell
.\.encoder_venv\Scripts\python.exe -m evaluation.audit_native_input_diversity_20261115 review/experiments_20261115/received_complete/experiments_snapshot_v5.zip --sha256 4b35924f7ec834c1375cc75f8bac18c6721f8146399f98b3f89992839dcdc3e0 --output review/experiments_20261115/reproduced_input_diversity.json
```

结果确认九次序列输入完全相同且未保留各题查询位置。它们是真实重复生成，不能称为九道严格匹配序列消融；补充逐题序列对照应另行冻结，不得修改本次请求、原始回答或分数。
