# 原生补充对照与口袋隔离筛查复现说明

在 `E:/proteinbenchmark` 使用现有 `.encoder_venv`。原始研究 MD、旧 72 条请求与结果、口袋几何函数和科学评分器保持原样。以下评分和审计读取已完成结果，不会提交新作业或启动训练。

## 已归档结果的核验与评分

原始包为 `review/native_supplement_20261115/received_complete/native_supplement_snapshot.zip`，157,279 字节、149 个 ZIP 成员。独立远端 SHA-256 为 `8ae2db3e726868cc70aca3eb8f7a109312bb51b9c6f41467fcb24817df77a62a`。接收回执记录了浏览器临时文件、本机副本和 CRC 核验。

```powershell
.\.encoder_venv\Scripts\python.exe -m evaluation.score_native_supplement_20261115 --test-oracles
.\.encoder_venv\Scripts\python.exe -m evaluation.score_native_supplement_20261115 --archive review/native_supplement_20261115/received_complete/native_supplement_snapshot.zip --sha256 8ae2db3e726868cc70aca3eb8f7a109312bb51b9c6f41467fcb24817df77a62a
.\.encoder_venv\Scripts\python.exe -m evaluation.audit_native_supplement_20261116
```

第一条验证全部 104 个标准答案、禁止输出格式修复，并检查同源界面不能返回同链见证。第二条要求两批分别 36/36 和 68/68、三个分片完成且调度状态为 `COMPLETED / 0:0`；核验请求、提示、程序、模型清单、输入审计和运行参数后调用冻结科学评分器。第三条独立复算提交 PDB 的几何、查询与见证映射，按家族与条件统计输出，审计重编号／匿名化成对结果、核时和口袋规格去重。

输出分别位于 `review/native_supplement_20261115/scored` 与 `review/native_supplement_20261115/audit`。无效 JSON 计入固定分母；不能加 `--allow-partial` 后仍宣称完整结果，也不能提取回答中的片段 JSON 替换原答案。目标真值文件哈希在本轮事后审计记录，报告明确标为事后哈希；几何真值另由已提交的不可变 PDB 独立验证，不将该哈希伪称事前远端锁。

## 输入、模型与远端执行

| 批次 | 冻结请求与输入 | 运行代码 | 数组 |
|---|---|---|---|
| 血红蛋白四条件 36 条 | `experiments/native_controls_20261115/packet.lock.json` | `cluster/native_controls_cpu_20261115.py` | 20552149 |
| CRABP／Fab 四条件 68 条 | `experiments/native_family_qa_20261115/packet.lock.json` | `cluster/native_family_cpu_20261115.py` | 20552231 |

模型与共享加载器由两个包的锁文件引用：17 个固定模型文件合计 18,843,262,041 字节，清单 SHA-256 为 `2bccb36f1bb6ad4f370b78cabfaa88f094e976db0eb3917f835208aade0533b1`。官方源码修订 `d76ecb4ec1fd20f2977c9c0921021d20febcaf79`；CPU 移植共享加载器与旧已核验版本相同。模型不重新训练，远端只引用已核验权重目录。

CPU FP32、batch 1、贪心、种子 20261115、输入上限 4096、输出上限 256。每个分片生成前再次校验模型／包文件，并对完整多链输入做实际编码器前向和标识变换审计。新问题来自冻结筛查，私有真值未上传给模型。

`deliverables/nc.py` 与 `nf.py` 是提交安装器，不应为核验结果而再次执行。新家族首次提交因并发数量限制未获 ID，`cluster/native_capacity_dispatch_20261115.py` 等前批正常结束后才提交一次；运行 `python -m cluster.slurm_result_snapshot native-supplement` 导出 `native_supplement_snapshot.zip`。重跑模型需新的独立执行目录与回执，不能覆盖本次原始结果。

## 严格口袋筛查与边界

| 阶段 | 冻结输入／协议 | 已有结果 | 复算入口 |
|---|---|---|---|
| 家族排除与域覆盖 | `experiments/pocket_family_blind_20261115` | `review/pocket_family_blind_20261115` | `evaluation/pocket_family_blind_20261115.py`、`pocket_blind_geometry_20261115.py` |
| 首批同序列存档扩展 | `experiments/pocket_blind_siblings_20261115` | `review/pocket_blind_siblings_20261115` | `evaluation/pocket_blind_siblings_20261115.py` |
| 其余参考位点 | `experiments/pocket_blind_remaining_references_20261115` | `review/pocket_blind_remaining_references_20261115` | `evaluation/pocket_blind_remaining_references_20261115.py` |
| 四次网络错误的五规格修复 | `experiments/pocket_blind_metadata_retry_20261116` | `review/pocket_blind_metadata_retry_20261116` | `evaluation/pocket_blind_metadata_retry_20261116.py` |

补查后的三个参考位点输入质量检查可用 `python -m evaluation.pocket_blind_reference_qc_20261116` 复算；它不运行模型，也不把自配对计作自然构象样本。

APObind 初始 1,080 个规格及排除登记保持冻结；元数据修复另存补充记录，不回写旧审计。RCSB／PDBe 原始响应、mmCIF、CCD、序列搜索快照与哈希均保留。在线数据库会更新，重新获取的不同响应应另建版本，不覆盖本次缓存。

几何函数 `evaluation/crossfamily_pockets_20261110.py` SHA-256 保持 `488f789d749f64a985cd74bc4fcce0fb784e52a282cc7a5619708507d2031baf`；局部缺原子、配体歧义、锚点不足、入口差不足直接排除。完整算法使用原固定 ROI、装配、配准、网格／探针、端点和蒙特卡洛方向一致性规则。只有通过所有科学条件且目标和伙伴家族审查也通过的样本，才可冻结新的盲测模型题。

保留四批 135、64、192、3 个规格的分母；仅一个案例做了 24 组完整敏感性计算。参考与自身配对的 138 次检查仅用于输入资格，不计自然构象对或问答。四批合计 394 个规格、379 对无序 PDB 对，严格阳性和新增盲测模型回答均为 0；不能将必要条件预筛等同于全网格测量或完成盲测。

[分项结果与八周状态](NATIVE_CONTROLS_BLIND_POCKET_RESULTS_20261116.md)
