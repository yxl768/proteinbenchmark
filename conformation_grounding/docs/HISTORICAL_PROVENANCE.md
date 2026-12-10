# 历史运行来源追溯

2026年12月10日从原始归档补回9B全部4,012条及27B早期128条答卷的运行前权重预检记录。

| 批次 | 权重记录 | 答卷核对 | 状态 |
|---|---|---|---|
| Qwen3.5-9B，作业20458916，2026年10月29日 | 13个文件，包含全部4个权重分片的SHA-256；预检时间为北京时间13:10:25，早于推理 | 4,012条与公开答卷逐字段一致，输入哈希、缓存标识及完成回执一致 | 历史来源链已恢复，44项核验通过 |
| Qwen3.5-27B，作业20503582，2026年11月7日 | 23文件预检清单，包含全部11个权重分片；8个运行配置哈希吻合 | 早期128条与公开答卷逐字段一致，响应和配置哈希与完成记录一致 | 历史来源链已恢复 |

## 9B的完整来源链

原始结果归档保留`preflight.json`、`runtime.json`、`run_config.json`、`completion.json`和全部原始响应。`preflight.json/checkpoint`记录13个文件逐项校验通过，检查点身份与运行配置中的`revision`一致。冻结程序在载入模型前调用`verify_checkpoint`，逐块读取各权重文件并计算SHA-256。

此前“当次完整权重哈希未保存”的判断漏查了这份预检记录。`runtime.json`中的`weight_sha256_status=not_computed`由通用HF适配器写入；本批次另有前置的完整权重校验，结果保存在`preflight.json`。

| 环节 | 交付文件与核验 |
|---|---|
| 原输入与程序 | [原始冻结包](../baselines/packets/provenance_9b_original_20261029.zip)：13个受锁定文件及packet.lock；4,012条请求，4096输入／512输出token，关闭thinking |
| 完整权重校验 | [预检原件](../configs/delivery_20261210/provenance_9b/preflight.json) · [权重清单](../configs/delivery_20261210/provenance_9b/checkpoint_expected.json)：4个分片与9个配置／分词文件全部匹配 |
| 实际运行 | [运行记录](../configs/delivery_20261210/provenance_9b/runtime.json) · [推理配置](../configs/delivery_20261210/provenance_9b/run_config.json)：Qwen3.5-9B完整条件生成模型，单V100S，GPU BF16 |
| 原始输出 | [当年结果归档](../results/evidence/delivery_20261210/provenance_9b_results_20261029.zip) · [归档清单](../configs/delivery_20261210/provenance_9b/results.manifest.json)：六个成员的字节与哈希逐项一致 |
| 完成及导入 | [完成回执](../configs/delivery_20261210/provenance_9b/completion.json) · [当年导入记录](../configs/delivery_20261210/provenance_9b/import_receipt.json)：4,012条输出完整，回答与配置SHA-256一致 |
| 公开答卷 | [三模型原始回答](../results/responses/contact.jsonl)：其中9B的4,012条与当年归档逐字段完全一致 |
| 可重复核验 | [交付索引](../data_manifest/historical_9b_20261210.json) · [核验程序](../evaluation/verify_9b_provenance.py) · [逐项结果](../results/historical_provenance.json) |

来源核验已接入统一复算，也可在`conformation_grounding`目录单独执行：

```sh
python evaluation/verify_9b_provenance.py
```

这次历史证据恢复未新增推理，涉及原注册表22,579条中的历史记录，9B接触PairAcc为659/2,006。独立重跑未提交；[重跑入口](../baselines/replay_9b_provenance.py)和[4,012条冻结请求包](../baselines/packets/provenance_9b_frozen_20261210.zip)继续随包提供。后续新S对照已收回54条，项目已核验答卷合计22,633条，见[补测记录](SEQUENCE_CONTROLS_STATUS.md)。

## 27B的早期128条答卷

27B校验清单SHA-256为`ff5ed1739e55bd4f4483d11f79eee57817e974a22a87fa69e2dd370db78f70de`。当年预检收据记录23个文件校验完成，包含全部11个权重分片。清单、预检收据、运行配置与完成记录共同关联这128条答卷。

[完整清单](../configs/delivery_20261210/provenance_27b/checkpoint_expected.json) · [当年预检收据](../configs/delivery_20261210/provenance_27b/modelscope_weights_verified.json) · [运行记录](../configs/delivery_20261210/provenance_27b/runtime.json) · [原始128条答卷](../configs/delivery_20261210/provenance_27b/responses.jsonl)
