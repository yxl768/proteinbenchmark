# 本地结果分析复算说明

本分析复用已保存的模型响应，不产生模型推理、GPU作业或API费用。工作目录为项目根目录 `E:/proteinbenchmark`。保留本次产物，复算时选择新的输出目录：

```powershell
.\.venv\Scripts\python.exe -m conformation_grounding.cpu_paper_progress_20261031 --output review/cpu_paper_progress_20261031_recheck
.\.venv\Scripts\python.exe -m conformation_grounding.write_cpu_paper_report_20261031 --analysis review/cpu_paper_progress_20261031_recheck --docs docs/paper_progress_20261031_recheck
```

第一步校验冻结计划、源数据与65项文本验收文件；从冻结配置选取4012条请求，独立计算可见查询坐标的欧氏距离，并逐条重解析原始回答。主分数必须与历史评分相同，才生成派生表与图。新目录中包含正式留出标签和原始回答，不可整体上传给待跑模型。

## 文件与统计定义

| 项目 | 正式留出记录 |
|---|---|
| 检查点身份摘要 | 452f94126f5fab63f3b623c2bf3781e30600740d8b733b5f622ed618332ea46e |
| GPU | Tesla V100S-PCIE-32GB |
| 实际记录精度 | torch.bfloat16 |
| Torch / Transformers / CUDA | 2.6.0+cu118 / 5.19.0 / 11.8 |
| 实际最长输入 / 输入上限 / 输出上限 | 1112 / 4096 / 512 |
| 逐条输入长度核对 | 4012 |
| 正式输入token ID另行重分词 | 本轮未执行 |

检查点完整性采用独立preflight中的逐文件SHA256与all_matched=true记录。旧backend元数据中的weight_sha256_status文本不作为此项核验证据。正式留出输入长度逐条与运行记录一致；本轮没有另外重分词生成正式输入token ID，不能把长度一致写成独立token张量重建。实际记录的精度照录，不据此推断硬件是否原生加速该精度。

- `summary.json`：历史主分数、解析参照和事后错误描述。
- `private_state_analysis.jsonl`、`private_paired_analysis.jsonl`：逐单态与逐配对题的可追溯派生记录。
- `tables/protein_macro.json`：223个构象对的结果。
- `tables/conservative_blocks.json`：132个保守统计块，先平均构象对，再对统计块等权。
- `tables/data_inventory.json`：冻结准入集合按任务层汇总。
- `private_auditable_cases.json`：按明确谓词和ID排序确定的示例，非随机代表性抽样。
- `figures/`：3幅图各含300dpi PNG与矢量PDF、SVG。

主PairAcc及区间复用冻结评分器；模型减恒定接触参照的事后差异使用同一批保守统计块配对重采样，seed=20261031、10000次。错误比例的分母分别列明，拒答不当作有效分类。恒定策略不读取坐标，坐标校准参照直接复算查询距离；二者都不是额外LLM。

本次没有改变模型、阈值、划分或评分器，不以事后错误选择未来测试题。依赖本机既有Python、NumPy和Matplotlib。强模型与Prot2Chat实际运行，以及最终论文模型覆盖验收仍另行完成。
