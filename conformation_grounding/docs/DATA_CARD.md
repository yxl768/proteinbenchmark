# 数据卡

本版本汇总残基接触与距离变化、口袋开放程度、界面几何、结构表示探针和配对监督实验。任务和指标沿用原研究方案。

[原研究方案](reference/同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md)

## 数据来源与划分

接触测试集包含223个精确序列组、223对构象、2,006道配对题。按同源关系和数据复用情况合并后得到132组，统计时先在构象对内平均，再在组内平均，最后对组等权。

候选来自PDB直接筛选、ProMiSE和CryptoBench。完整化学序列按mmCIF的entity_poly_seq核对。438份原始mmCIF按SHA-256登记，结构索引记录构象对、来源、链、实体及查询残基映射。

[结构索引](../mapping/contact_states.json) · [原始结构引用与校验和](../structures/raw_index.json)

接触开发集与测试集的序列组、同源组和数据依赖组标识均不重叠。E6使用100对开发结构，92对训练、8对验证。14道功能注释位点题中，9题／8组与E6训练和验证家族分离，5题／2组与其重叠。

12月9日功能扩展保留人核糖激酶与T4溶菌酶两个新增隔离家族，共三道题。所有新提名与既有家族合并后重新检查PDB、序列、Pfam、CATH、官方ECOD H及MMseqs边；历史口袋筛查经历保留为来源字段。来源、逐项排除与联合家族图见[扩展证据](../data_manifest/family_extension_20261209.json)。

[接触开发／测试划分](../splits/contact_members.json) · [E6训练／验证／测试划分](../splits/e6_train_dev_test.jsonl)

准入与排除日志按问题ID关联几何判定，入选题号文件记录接触测试集的2,006道题。

[准入与排除日志](../data_manifest/selection/paper_core_v2_20261026/admission_index.jsonl) · [几何判定](../labels_private/admission_geometry.jsonl) · [入选题号](../data_manifest/contact/selected_question_ids.jsonl)

## 任务与评分

| 原方案任务 | 测量定义 | 输出数值容差 | 统计单位 |
|---|---|---|---|
| 残基接触 | 指定Cα距离d<8 Å，选入状态满足d≤7 Å或d≥9 Å | 距离0.5 Å | 配对题，按构象对与分组平均 |
| 距离变化 | 预先指定两组Cα的质心距离，Δd=dB−dA，变化阈值±0.5 Å | 两态距离及差值各0.5 Å | 配对题，按组平均 |
| 界面面积变化 | BSA_total=SASA(chain 1)+SASA(chain 2)−SASA(complex) | 已知面积及差值各50 Å² | 构象对／分组 |
| 证据一致的口袋开放程度 | 入口距离、固定位点可容纳空间、入口通达性 | 入口0.1 Å，空间max(1 Å³, 2%)，通达终点计数精确匹配 | PPT、PRPP各一个构象对 |

配对正确率PairAcc要求A、B两态答案均正确。有证据配对正确率还要求原方案规定的必需证据字段通过核验。接触题的证据包括距离和原子引用，距离变化题还检查差值及变化方向。格式错误、空白输出和错误拒答均计入固定分母。

原始模型回答保存于results/responses，评测器从labels_private读取标签与必需证据，以request_id及prompt_sha256关联。模型运行时读取questions中的相应输入条件。

[模型题面](../questions) · [原始模型响应](../results/responses) · [评测器标签](../labels_private)

## 模型与生成预算

| 实验 | 模型与精度 | 生成预算 |
|---|---|---|
| 残基接触 | Qwen3.5-9B BF16、Qwen3.5-27B BF16、GPT-OSS-20B MXFP4 | 512输出token |
| 86道距离变化题 | Qwen3.5-9B BF16、Qwen3.5-9B＋Fold2Reason BF16、Llama3-8B FP16、Qwen3.5-27B CPU FP32 | 1,024输出token |
| 14道功能注释位点题 | 同上四种模型，全部CPU FP32 | 1,024输出token |
| GPT-OSS距离变化对照 | GPT-OSS-20B MXFP4，SYCL b12757 | 1,024输出token |
| 局部／完整结构输入 | Qwen3.5-9B FP16 | 按保存的配置运行 |
| E6迁移与改进 | Qwen3.5-9B FP32，四种监督方式，种子7／17／27 | 每次64次参数更新，评测128输出token |
| 六组界面面积变化题 | GPT-OSS-20B MXFP4 | 按保存的BSA配置运行 |

模型修订版本、精度、种子与运行参数保存在configs。9B接触实验及27B的128条早期回答缺少当次完整权重SHA-256，重跑时依据归档的模型修订版本和配置定位。

[运行配置](../configs) · [模型接入说明](MODEL_ADAPTERS.md)


原生多链问答采用EvoLlama CPU FP32，覆盖四个复合物体系、30道几何题和450条回答。历史三体系为207条自由问答与216条选择题，FKBP12–FRB为27条区域计数回答。自由问答输出上限为160或256 token，选择题生成1 token并保存五类候选分数。三体系的共同实测位置和缺失掩码见补充材料S10。

Prot2Chat原生单链问答保留16对构象、146道题，原结构、替代构象、SE(3)和仅序列各292条回答。重原子接触、历史异源界面、门控距离及ATCase共744条答卷随包保存。各任务的输入条件、分组和分母见实验注册表。

## 独立复算

复现程序从21,254条原始模型回答重新解析、评分和汇总，从保存的特征与参数重算28个探针的预测。Gemmi与Biopython分别读取438份主集mmCIF，核对223对完整化学序列及4,012个状态的接触标签。距离变化与组合推理题还从题面坐标重算。界面面积与口袋开放程度保存计算协议及独立几何复核记录。

原方案安排的人工抽查尚待完成，现有核验包括确定性几何程序、两套独立实现与AI复核。重新运行模型或编码器需要按保存的版本取得相应权重。

[重现实验说明](REPRODUCE.md)

## 来源署名

PDB结构保留条目身份、来源和校验和。CryptoBench的数据与代码MIT通知随项目保存，来源文献见主稿参考文献。

[数据MIT通知](reference/publication_candidate_20261025/release_audit/CryptoBench_DATA_LICENSE_MIT.txt) · [代码MIT通知](reference/publication_candidate_20261025/release_audit/CryptoBench_CODE_LICENSE_MIT.txt) · [主稿](MANUSCRIPT.md)
