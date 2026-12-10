# 主接触27B同配置S对照补测包

状态：已冻结并通过本地校验；未提交作业，模型回答0条。

在原132个homology_component_id组中，各取`SHA256(sequence_contact27b_20261210|question_id)`最小的一题，保留A/B两态，得到132题／264次调用。选题仅读取公开问题，不读取标签或模型回答；这132组沿用原分组。

从父坐标请求仅移除coordinates；序列、查询原子、8 Å定义、指令和输出格式均保持原值。两态S提示完全相同。每条记录保留父请求ID与提示哈希，条件为sequence_only。预期拒答为abstain=true、answer=null、evidence.distance_angstrom=null。

复用原主接触27B的权重清单和全部推理代码，BF16双GPU、单请求推理、输入4096 token、输出512 token、贪心、thinking=false。要求原torch 2.6.0+cu118与transformers 5.19.0；运行前验证全部权重哈希。仅将原runner的input_track元数据改为sequence_only。

```bash
python control.py verify
~/proteinvlm_smoke/.venv/bin/python control.py submit --minutes 180
```

`--resume`核对上一作业已进入终态，再读取原runner的逐请求缓存续跑。`run`仅在本批Slurm分配中执行。结果目录为`runs/qwen35_27b_bf16_sequence/`，原runner保存回答、输入哈希、权重预检、配置与完成回执。`python control.py collect`只在264条全部完成后导出。此包尚无模型结果，不能并入当前22,579条回答计数。

`packet.lock.json`锁定请求与执行代码，`protocol.json`保存父包及继承代码哈希，`selection.jsonl`保存父子请求映射。另一个`../sequence_distance_20261210/`包提供四配置216条距离S请求。
