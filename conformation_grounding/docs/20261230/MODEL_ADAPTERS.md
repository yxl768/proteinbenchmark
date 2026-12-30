# 模型接入

逐行读取 `questions/20261230/C.jsonl` 或 `F.jsonl`，把 `prompt` 原文送入独立会话，使用 `id` 保存答卷。T1 的两个单态请求各自独立，评分时通过请求索引合并。每次实验固定权重、模板、seed、上下文和最大生成长度，不同输入轨或预算各自保存。

答卷采用 JSONL，每条至少有 `request_id` 和 `raw_response`。可附加 `model`、`prompt_sha256`、`finish_reason`、`error`、`usage` 和运行时长。评分器可按 `model` 区分多个模型。

T2 固定流程按 A、B 各执行一次 `centroid_distance`，以 B 减 A 得到变化。自主工具实验每次调用测一态，最多三次调用和四轮，总生成上限为 512 token。[固定几何实现](../../baselines/20261230/t2_fixed_geometry.py) · [冻结工具协议](../../configs/20261230/t2_tool_protocol.json)

本地 GPT-OSS-20B MXFP4 的冻结配置随结果提供。Qwen、GPT-OSS、Prot2Chat 等历史接入方法仍可查看。[运行配置](../../configs/20261230) · [历史模型适配](../MODEL_ADAPTERS.md)
