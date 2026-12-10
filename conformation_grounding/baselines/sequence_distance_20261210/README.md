# 同配置距离 S 序列对照补测包

状态：已冻结并通过本地校验；未提交作业，模型回答 0 条。

复用现有隔离主集的54题／40联合家族，四个原模型配置各54条，共216次计划调用。题目由原主分析资格与当前E6家族隔离字段选择，不读取模型成绩。

原坐标题面不含序列。S把每态的coordinates替换为原始问题记录中的完整序列，序列SHA-256与当前家族登记一致；两态query_patches、任务指令、输出字段和判定阈值保持原文。模型实际接收的Data仅含sequence与query_patches，不含结构、几何真值、家族或来源标识。

| 配置 | 精度／设备 | batch | 输入上限 | 输出上限 |
|---|---|---:|---:|---:|
| Qwen3.5-9B | BF16 GPU | 4 | 8192 | 1024 |
| Fold2Reason | BF16 GPU | 4 | 8192 | 1024 |
| Llama3-8B | FP16 GPU | 4 | 7168 | 1024 |
| Qwen3.5-27B | FP32 CPU | 2 | 8192 | 1024 |

四路维持原权重锁、模型加载、chat template、贪心解码和seed=20261129。复用原runner，仅修改调度作业名前缀以区分本批。原程序在运行前逐文件核对权重，并保存输入token哈希、原始回答、作业号、预算和完成回执。27B CPU沿用原GPU队列中的纯CPU资源申请，不申请GPU GRES。

在解压目录运行本地验证（仅Python标准库，不加载模型）：

```bash
python control.py verify
```

上传完整目录后，在原算力中心使用既有环境逐配置提交：

```bash
~/proteinvlm_smoke/.venv/bin/python control.py submit --model qwen9b --minutes 120
~/proteinvlm_smoke/.venv/bin/python control.py submit --model fold2reason --minutes 120
~/proteinvlm_smoke/.venv/bin/python control.py submit --model llama3 --minutes 120
~/proteinvlm_smoke/.venv/bin/python control.py submit --model qwen27b --minutes 120
```

`--resume`沿用原runner的终态检查和逐请求续跑。`run --model ...`仅用于已获得Slurm分配的作业；不能改变设备或精度。结果保存在`workers/<model>/results/<arm>_<device>/`。四路完成后运行`python control.py score`，要求216份回答与四份完成回执齐全；输出每题严格拒答结果、micro和家族等权macro。严格拒答要求change=insufficient_evidence，距离、差值及witness均为null。未完成时不会生成完整成绩。

`requests.jsonl`记录216项模型配置×请求映射；`selection.jsonl`保存54题、父请求、提示哈希、序列哈希和联合家族；`protocol.json`记录来源文件与原runner哈希；`packet.lock.json`锁定全部执行输入。

此包仅覆盖距离54题，不覆盖功能距离的9B／Fold2Reason／Llama3 CPU FP32配置及其全部功能扩展题，也不覆盖主接触27B BF16；后者另见`../sequence_contact27b_20261210/`。既有CPU9B和历史27B开发诊断中的S条件需按各自协议引用。请求冻结尚未增加S答卷或补齐上述模型成绩。
