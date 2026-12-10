# 模型接入说明

已归档模型配置与原始答卷见[完整实验索引](EXPERIMENT_INDEX.md)。非模型的标签频率／恒定预测及题面几何程序由`evaluation/reference_baselines.py`复算，运行不调用模型；其原始代码、输入与输出由[来源索引](../data_manifest/reference_baselines_20261210.json)关联。

运行模型时，从questions读取相应输入条件的JSONL，以request_id记录回答，保留prompt与prompt_sha256。评分器从labels_private读取标准答案，通过请求ID和提示哈希关联模型响应。

原方案定义单态隔离协议和双态比较协议，并按可见信息划分S序列与问题、C显式坐标、E结构编码器、V结构图像、F派生几何特征、T工具agent。当前接触实验采用单态隔离协议，距离变化实验采用双态比较协议。

[原研究方案](reference/同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md) · [模型题面](../questions)

## 输入与输出

| 原方案中的输入或方法 | 本项目的执行方式 | 保存的条件字段 |
|---|---|---|
| 序列单独输入 | 给定序列、编号与任务定义 | sequence、sequence_only |
| 显式坐标 | 给定查询位点及可见坐标 | coordinates、paired |
| 结构编码器 | 从实际输入结构提取表示，在开发集训练探针 | 结构特征与探针参数 |
| 派生几何特征 | 给定已计算的距离或表面积 | facts、surface_facts |
| 固定几何工具工作流 | 程序按任务确定测量及调用顺序 | 确定性程序直接生成JSON |
| 预设测距后由模型作答 | 程序先测量，模型再读取返回值并作答 | fixed_tools |
| 几何工具agent | 模型决定是否调用测量工具并使用返回值 | agent |

每条回答保存原始生成文本、结束原因、模型修订版本、精度、生成预算、工具调用及返回值。运行后核对请求全集及prompt_sha256，再使用evaluation中的评分程序。

[模型和运行配置](../configs/inference_packets.json) · [数据卡](DATA_CARD.md)

## 冻结运行入口

| 实验 | 入口 |
|---|---|
| 残基接触 | questions/contact.jsonl、configs/evidence/scale_extension_20261129/strong_protocol.json、baselines/source/experiments/scale_extension_20261129 |
| 距离变化 | baselines/packets/distance_common_20261129.zip、distance_llama3_fp16_20261130.zip、distance_qwen27b_cpu_20261130.zip |
| 功能注释位点的距离变化 | baselines/packets中三个functional_all_*_cpu_20261201.zip及四个Qwen27B CPU分批运行包 |
| 完整结构输入与接触工具实验 | baselines/packets/fullchain_contact_20261202.pyz、heldout_tools_20261109.pyz |
| E6迁移与改进 | baselines/packets/e6flo27v2.zip |
| PPT、PRPP口袋开放程度 | baselines/packets/prospective_ppt_blind_20261125.zip、prpp_transfer_20261127.zip |
| 组合推理与模拟压力测试 | baselines/packets/compositional_qa_20261114.zip、atlas_contact_qa_20261121.zip |

在独立运行目录解压相应文件，依据packet.lock.json与base.lock.json取得模型、分词器及适配器权重。原运行环境采用Linux Slurm，距离实验中的Qwen3.5-9B示例命令如下。

~~~sh
python runner.py submit --arm qwen9b --device gpu --minutes 120
python runner.py collect
~~~

E6训练使用dispatch.py的submit与collect子命令。先执行运行包中的计算量测量和数值检查，再运行四种监督方式、三个种子的12次训练。更换平台时记录硬件、运行时与精度，沿用冻结题目、模型版本及生成设置。

接触工具实验的128个单态请求由题目子集列出，按ID从接触题面读取共同输入，再按保存的工具协议组装消息。

[接触工具实验题目子集](../questions/contact_tools_request_ids.json)

原生多链题面位于questions/native_interface_json.jsonl、native_interface_choice.jsonl和native_regional_count.jsonl。pdb_files逐项连接structures/native中的实际输入；results/archives保留原始回答归档，configs/evidence保存协议和模型文件指纹。自由问答沿用接触及区域计数评分器，选择题从保存的候选分数复算五类读出。


## Prot2Chat与历史补充问答

Prot2Chat使用官方代码提交c6817c855cdae60074577425e4733f3219c634c2、权重修订4fc1786068e775cb1bf176521932ab42c55724f2、FP32、贪心生成、512输出token。questions/prot2chat.jsonl保存原始提示及transport.pdb_path，后者相对于conformation_grounding目录。原始输出见results/responses/prot2chat.jsonl。运行配置、权重文件指纹和完成回执位于configs/evidence/prot2chat_20261209。

重原子接触、历史异源界面、门控与ATCase题面使用legacy_前缀；对应原始答卷、标签及配置分别位于results/responses、labels_private和configs/evidence/legacy_qa_20261209。全部任务沿用原评分函数，由evaluation/reproduce.py统一重算。

[新增归档来源与SHA-256](../data_manifest/public_evidence_20261209.json)


## 完整视觉模型与天然对照

本轮使用完整`Qwen3_5ForConditionalGeneration`及其`Qwen3_5VisionModel`，未丢弃视觉编码器。CPU FP32、8线程、batch4、贪心，输入上限8,192 token且超限报错，主实验输出上限128 token。每次运行校验完整检查点文件、提示和PNG哈希，保存输入token、像素张量及图像网格哈希、视觉模块调用次数。

[主实验运行包](../baselines/packets/visual_natural_batch4_20261210.zip)包含480次请求和128张PNG；[单字母补测包](../baselines/packets/visual_choice_20261210.zip)包含512次请求、64张PNG，输出上限1 token并保存选项概率。两包均含`base.lock.json`和`packet.lock.json`。运行回执与18条校准记录保存在[原生归档](../results/evidence/completion_responses_20261210.zip)。GPU校准任务在排队阶段取消，没有生成回答；正式结果全部来自CPU FP32配置。

[β-cinnamomin运行包](../baselines/packets/functional_cinnamomin_20261210.zip)沿用功能面板四个模型、七个条件、CPU FP32和1,024输出token。
