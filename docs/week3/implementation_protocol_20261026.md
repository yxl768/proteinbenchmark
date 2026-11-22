# 后续实验实施协议：任务状态、AI评审与计分

日期：2026-10-26。适用版本：`experiments/paper_core_v2_20261026`。

依据用户本轮提供的研究方案。附件与工作区原方案SHA256均为
`e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d`。
本文件落实方案中的配对实验、输入对照、固定分母、分组统计、复现和预算要求。
按用户“AI代替人工评审”的明确要求，新实验层使用AI技术准入评审，不要求真人签字。

## 任务与状态

| 范围 | 数据入口 | 用途 |
|---|---|---|
| 接触开发集 | 57对、606题 | 提示词、接口、预算及诊断流程联调 |
| 接触留出核心 | 223对、2,006题 | 冻结配置后的主要模型实验 |
| 辅助距离和界面 | 开发侧660题、留出侧19题 | 按定义层和划分分别报告，描述性验证 |
| 口袋开放 | 0条可信开闭真值、64项隔离协议 | 未评估；保留数据质量分析 |

开发、留出、暴露关联隔离和未知结构域隔离分别处理。公开全量6,122道接触题不等于正式测试题。
辅助题不并入接触主分数，门控距离代理不改名为功能性通道开放。工程分组数不等于已确认的天然家族数。

| 状态 | JSON准确率 | 展示 | 计分规则 |
|---|---|---|---|
| `not_evaluated` | `null` | 未评估，— | 缺少可信真值、指定划分无合格样本，或输入适配器未准备 |
| `not_run` | `null` | 未运行，— | 有可用任务，尚无任何运行尝试记录 |
| `incomplete` | `null` | 运行未完成，— | 报告已冻结分母、尝试数及未尝试数；可另给明确标注的临时结果 |
| `completed`，全部答错 | `0.0` | 已完成，0.00% | 真实零分保留，不转成未评估 |
| `completed`，部分或全部正确 | 数值 | 已完成，对应百分比 | 全部计划请求都有输出或明确技术错误记录 |

技术错误按预先确定的分母计为错误；中断或预算耗尽后未尝试的请求不冒充模型技术错误。
缺少A/B任一状态时，不得作为完整配对结果发布。重复ID、未知ID、错误提示词哈希、篡改的完成文件均拒绝。

## 指标含义

主任务报告A/B共同正确的PairAcc、证据PairAcc、变化/稳定子集和各类技术失败。
同时提供问题微平均、构象对宏平均、保守统计组宏平均。置信区间以同源或依赖关系连接后的组为重采样单位。
只有一个重采样组时CI为`null`，不伪造零宽区间；组数和经验bootstrap的解释限制必须保留。

`sequence_only`和`missing_atom`是证据不足诊断：报告拒答协议正确率，其几何准确率保持`null`。
因此，诊断中的“100%”指正确拒答，不指从序列推断两态几何全部正确。
`facts`是提供准确事实的诊断条件，不是原始坐标理解结果。
几何程序和固定工具的结果标为确定性对照，不能写成LLM内部能力。

重原子界面使用4.5 Å接触阈值；Cα界面与主接触使用各自定义。
辅助数值评分要求两态数值、变化标签以及数值所暗示的方向一致，不能只接受流畅解释。

## AI评审的实际范围

`ai_pair_review.jsonl`含704项按任务/构象对的技术准入意见；
`ai_quarantine_review.jsonl`含112项隔离意见：64口袋、34距离定义、14接触质量项。
审查依据为已独立复算的坐标证据、完整序列与原子身份、联合分组、来源许可及对应哈希。
这些记录是AI依据证据规则作出的技术评审，不声称逐对查看了结构图、电子密度或进行独立生物学盲审。

新流程记录`reviewer_type=AI`、`human_signature_required=false`，可以据此完成技术准入。
原始`human_approved`字段保持真实身份含义；没有写入真人签名。
AI评审不能补出缺失原子或真实口袋开闭证据。证据不充分的条目继续隔离，且不计为模型失败。

## 新入口与可运行命令

从项目根目录运行。使用Python及项目已锁定依赖，不使用`python -O`。
新入口为`paper_run`、`paper_evaluate`；历史pilot命令及结果仍属于其原版本。

只查看任务状态，不调用模型：

```powershell
.\.venv\Scripts\python.exe -m conformation_grounding.paper_evaluate --plan experiments/paper_core_v2_20261026 --output review/my_readiness_status
```

开发集确定性联调，每次使用新名称：

```powershell
.\.venv\Scripts\python.exe -m conformation_grounding.paper_run --name my_geometry_dev --backend geometry --max-questions 5 --conditions coordinates,facts,se3,sequence_only,missing_atom
.\.venv\Scripts\python.exe -m conformation_grounding.paper_evaluate --plan experiments/paper_core_v2_20261026 --run runs/paper_core_v2/my_geometry_dev --output review/my_geometry_dev
```

在明确模型检查点/修订和资源配置后，模型调用使用相同入口，例如`--backend hf`或`--backend http`，
并提供`--model`、必要的`--revision`/`--base-url`和正的`--max-wall-seconds`。
本轮未执行这些模型命令。启动预算在请求之间检查，不能替代集群作业的硬时间限制；单次在途请求可能超出剩余额度。
固定工具/agent后端也支持；agent使用`strict_json_v2`，必须依据真实`tool_trace`和`tool_calls`报告工具使用情况。

Prot2Chat原生完整结构输入与当前文本局部Cα轨不同；在本协议尚未准备原生输入适配器时，
新入口返回`INPUT_ADAPTER_NOT_PREPARED`和`null`，不加载权重，也不把它算成模型零分。
原生轨后续应建立独立的输入覆盖和信息预算说明。

口袋状态检查：

```powershell
.\.venv\Scripts\python.exe -m conformation_grounding.paper_evaluate --plan experiments/paper_core_v2_20261026 --tier pocket_opening --output review/my_pocket_status
```

辅助任务可用`--tier`、`--pool auxiliary_development`或`auxiliary_heldout`分别评分。
`--aux-responses`接受JSONL，每行包含`question_id`、`prediction`和可选`error`。
预测包含`abstain`、`confidence`、`change`、`evidence.distance_A_angstrom`和`distance_B_angstrom`。
传入`--completed`必须覆盖该定义层、该划分的全部已冻结合格问题。
外部响应的模型版本、输入适配和原始输出需另外保存；辅助评分器不会据此认证模型身份或允许广泛跨家族结论。

## 控制条件和预算

已准备11种条件、49,628条请求。它们是可执行请求库，不代表本轮发生了模型调用。
裁剪固定为查询残基序列位置±2的并集，A/B可见范围相同；坐标提示不包含评测答案或状态名称。
全序列、坐标、原子编号、准确事实及对应真值均通过哈希与原始独立核验记录绑定。

`cohorts.json`在观察模型结果前冻结诊断子集：留出32对/64题，开发12对/24题，
每个所选构象对包含一题变化与一题稳定对照，按保守同源组和固定哈希选择。
32对是本版本预算控制选择，不是跨家族或统计功效的通用标准。
使用`--cohort diagnostic`运行已冻结子集；主评测使用`--cohort full`。
留出集不接受临时`--max-questions`截取，开发集可做小规模联调。

每个单态条件每题有A/B两条请求，双态条件每题一条请求。
主集仅`coordinates`就有4,012条请求；模型、事实及多种对照的调用预算应先在开发集测量后确定。
运行配置、请求集合和提示词在开始时锁定；断点续跑核对原配置及每条提示词哈希。

## 后续阶段

第3周在开发集完成模型/适配器、文件路由、输出格式和实际成本联调；
第4周冻结拟运行的模型条件、正式对照集合与统计方案，并沿用当前数据划分；
第5周运行接触主评测和事实/工具对照；第6周做瓶颈诊断和辅助案例；
第7周完成错误复核、分组区间及必要消融，训练按结果与资源决定；第8周整理论文与复现材料。

口袋扩充与更广泛门控/界面覆盖是独立扩展，不作为接触主线启动的依赖。
新数据或新适配器使用新版本，不能按留出模型结果反向调提示词、阈值或样本筛选。

## 本轮验证入口

- [技术验收与证据](../../review/paper_readiness_20261026/acceptance_report.md)
- [全量回归](../../review/paper_readiness_20261026/validation/tests.json)
- [初始未运行状态](../../review/paper_readiness_20261026/before_run/metrics.json)
- [开发集11条件确定性对照](../../review/paper_readiness_20261026/geometry_development/metrics.json)
- [主集坐标确定性对照](../../review/paper_readiness_20261026/geometry_heldout/metrics.json)
- [原生适配器预检](../../review/paper_readiness_20261026/native_preflight/metrics.json)
- [口袋未评估状态](../../review/paper_readiness_20261026/pocket_not_evaluated/metrics.json)
