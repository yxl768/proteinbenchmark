# 离线复现

从交付目录运行。使用 Python 3.10 或更新版本。本次使用 Python 3.13。

~~~sh
python -m pip install -r configs/requirements-replay.txt
python evaluation/reproduce.py --verify-only
python evaluation/reproduce.py --output ../reproduced
python evaluation/verify_claims.py --results ../reproduced --output ../reproduced/claims_verification.json
~~~

回放从保存的原始模型响应重算 18,892 条答卷、28 个探针头和 85 项主稿／补充材料计数。评分器通过注册表中的路径和逐行标签键关联答卷与真值。接触和距离按冻结分组重新计算区间。探针与训练区间使用冻结统计，点估计和逐题预测重新核对。新结果写到交付目录以外。

## 从原始结构独立复核

获取 [冻结原始结构归档](https://github.com/yxl768/proteinbenchmark/releases/download/v2026.12.03/proteinbenchmark_contact_mmcif_20261203.zip)。结构索引包含 PDB 条目、归档成员名、大小和内容 SHA-256。提取工具逐项核对哈希。

~~~sh
python structures/restore_raw.py ../proteinbenchmark_contact_mmcif_20261203.zip ../raw_contact
python evaluation/reproduce.py --raw-structures ../raw_contact --output ../reproduced_full
~~~

Gemmi 和 Biopython 分别解析 438 份沉积 mmCIF，核对 223 对结构的完整化学序列，重算 4,012 个状态的 Cα 距离与接触标记。[标准化接触坐标](../structures/contact_normalized_ca.jsonl)保存模型题面使用的 Cα 位点。[正向映射](../mapping/contact_states.json)和[原始编号反查](../mapping/contact_reverse_lookup.jsonl)连接原始链与查询残基。距离、门控和组合任务还使用各自冻结的题面坐标复核。另见[BSA 标准化原子](../structures/bsa_normalized_atoms.jsonl)和[独立核对记录](../labels_private/evidence)。

## 重绘

~~~sh
python -m pip install -r configs/requirements-figures.txt
python evaluation/make_figures.py --output ../reproduced_figures
~~~

重新生成用于主稿的两张图。重新运行模型及获取权重见 [模型接入说明](MODEL_ADAPTERS.md)。
