# 重现实验说明

以下命令从conformation_grounding目录运行，使用Python 3.10及以上版本。本次使用Python 3.13。

## 重新评分

~~~sh
python -m pip install -r configs/requirements-replay.txt
python evaluation/reproduce.py --verify-only
python evaluation/reproduce.py --output ../reproduced
python evaluation/verify_claims.py --results ../reproduced --output ../reproduced/claims_verification.json
~~~

程序按文件SHA-256核对交付内容，再从19,342条原始回答重新解析、评分和汇总，重算28个探针的预测。verify_claims.py核对主稿与补充材料中的125项计数、分母和比例，输出到所指定的目录。

接触与距离实验重新按分组bootstrap计算置信区间。探针和训练实验重新计算点估计及逐题预测，置信区间读取原实验保存的统计结果。结果表中的n记录该项分母，groups记录分组数。

原生多链的450条回答随主入口重新评分。程序复算207条自由问答、216条选择题及27条区域计数，核对存档逐题分数，并从相同题目和选项顺序重建双态交换对照。输出的native_results.json保存各体系的读出与交换结果。

## 从原始结构独立复算

原始结构归档包含438份mmCIF，raw_index.json记录PDB条目、归档成员名、文件大小与SHA-256。restore_raw.py提取时逐文件核对校验和。

[原始结构归档](https://github.com/yxl768/proteinbenchmark/releases/download/v2026.12.03/proteinbenchmark_contact_mmcif_20261203.zip) · [结构索引](../structures/raw_index.json)

~~~sh
python structures/restore_raw.py ../proteinbenchmark_contact_mmcif_20261203.zip ../raw_contact
python evaluation/reproduce.py --raw-structures ../raw_contact --output ../reproduced_full
~~~

Gemmi与Biopython分别解析原始mmCIF，核对223对完整化学序列及4,012个状态的Cα距离与接触标签。标准化接触坐标保存题面中的Cα位点，双向映射连接原始链、作者残基号、插入码与规范序列位置。

[标准化接触坐标](../structures/contact_normalized_ca.jsonl) · [规范编号到原始编号](../mapping/contact_states.json) · [原始编号到规范编号](../mapping/contact_reverse_lookup.jsonl)

距离变化与组合推理题还从题面坐标复算。界面面积变化的原子输入与口袋开放程度的独立核验记录保存在对应目录。

[界面原子坐标](../structures/bsa_normalized_atoms.jsonl) · [独立复算记录](../labels_private/evidence)

## 重新绘图

~~~sh
python -m pip install -r configs/requirements-figures.txt
python evaluation/make_figures.py --output ../reproduced_figures
~~~

两张图读取接触评分、距离结果和训练结果，输出PNG、SVG及数据来源索引。模型重新推理、工具调用和训练入口见模型接入说明。

[模型接入说明](MODEL_ADAPTERS.md)
