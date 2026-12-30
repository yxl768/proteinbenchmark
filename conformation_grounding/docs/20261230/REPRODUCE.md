# 重现实验

在 `conformation_grounding` 目录运行。校验使用 Python 3.10+ 标准库。评分依赖沿用公开重放环境，重建结构表使用 Gemmi 0.7.5。[评分依赖](../../configs/requirements-replay.txt)

```text
python evaluation/20261230/verify_delivery.py
```

校验覆盖文件 SHA-256、题面、问题对应关系、家族划分、结构及双向映射。持有本地评测器归档时，可进一步核对逐请求标签。这里的 `<labels.jsonl>` 指归档中的 `独立判分记录.jsonl`。

```text
python evaluation/20261230/verify_delivery.py --evaluator-root <evaluator-conformation_grounding>
python evaluation/20261230/score.py --labels "<labels.jsonl>" --responses results/20261230/t4_model_responses_2048.jsonl
```

T1 两态标签均正确才计配对正确。评分按已提交的问题统计，单列缺少配对响应、技术失败和主动拒答。归档的工具及开发对照区间按家族重采样 10,000 次，先在每个家族内求配对差值，再对家族等权。[失败统计与区间](../../evaluation/20261230)

结构重建读取冻结索引指向的 mmCIF，核对每份原件的 SHA-256，并重建坐标、映射和序列组。固定几何脚本可对任意冻结 T2 C 轨请求生成一条待评分答卷。

```text
python structures/20261230/build_structure_tables.py --source-root <original-project-root>
python baselines/20261230/t2_fixed_geometry.py <request-id>
```

历史运行使用对应版本的重放流程，重新推理时使用原权重和模型服务。[12 月 10 日重现说明](../REPRODUCE.md)
