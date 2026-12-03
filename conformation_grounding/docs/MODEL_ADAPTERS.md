# 模型接入说明

模型只读 questions 中的 JSONL。每条请求保留原 request_id、prompt、prompt_sha256 和条件。模型读取题目文本和当前条件允许的输入。固定工具和 facts 条件按原协议提供测量信息。真值及独立复核留在 labels_private，仅评分器可以读取。将测试真值、逐题评分、模型原响应和工具轨迹留在模型可见目录之外。

新适配器按 request_id 原样返回每条回答，并保存原始生成文本、完成原因、预算、版本、精度及工具调用轨迹。正式比较须核对请求全集和 prompt SHA-256。运行配置见 [锁定配置索引](../configs/inference_packets.json)。

| 实验 | 冻结入口 |
| --- | --- |
| 接触主集 | questions/contact.jsonl、configs/evidence/scale_extension_20261129/strong_protocol.json、baselines/source/experiments/scale_extension_20261129 |
| 固定距离 | baselines/packets/distance_common_20261129.zip、distance_llama3_fp16_20261130.zip、distance_qwen27b_cpu_20261130.zip |
| 功能门控 | baselines/packets 中三个 functional_all_*_cpu_20261201.zip 和四个 Qwen27B CPU 分轮包 |
| 全链和接触工具对照 | baselines/packets/fullchain_contact_20261202.pyz、heldout_tools_20261109.pyz |
| 四目标训练 | baselines/packets/e6flo27v2.zip |
| PPT 和 PRPP 前瞻口袋 | baselines/packets/prospective_ppt_blind_20261125.zip、prpp_transfer_20261127.zip |
| 组合推理和 ATLAS | baselines/packets/compositional_qa_20261114.zip、atlas_contact_qa_20261121.zip |

在独立运行目录解压执行包，参考包内的 packet.lock.json、base.lock.json 以及 [数据卡](DATA_CARD.md)。模型、分词器和适配器权重按原锁匹配。原集群入口使用 Linux Slurm。以距离 9B 为例，配置对应环境后执行：

~~~sh
python runner.py submit --arm qwen9b --device gpu --minutes 120
python runner.py collect
~~~

等 FLOPs 训练包使用 dispatch.py 的 submit 和 collect 子命令。在正式 12 个训练单元前完成自带的 profiling 和数值检查。更换平台时记录硬件与运行时，保持冻结配置及输入哈希一致。已存答卷可以完整离线评分。

接触工具对照的 128 个单态请求 ID 见 [题目子集](../questions/contact_tools_request_ids.json)。按 ID 从主接触题面读取共同输入，由原工具流程组装各条件消息。
