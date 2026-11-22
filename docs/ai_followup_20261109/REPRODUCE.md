# 复算本轮实验

内部评测包保留原问答、原子坐标及留出真值。将压缩包解到空目录，用装有 NumPy 的 Python 执行以下命令。本机验证环境为 Python 3.12、NumPy 1.26.4。[内部复算包](../../deliverables/ai_followup_20261109.zip) · [归档大小、SHA-256 与隔离复算记录](../../review/ai_followup_20261109/package_receipt.json)

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -I -B evaluation/replay_ai_followup.py
```

脚本校验包内每项 SHA-256，按匿名判定、原始 Qwen 回答、Prot2Chat 残基特征与开发集读出头、ESM3 重建坐标及 Prot2Chat 原始字母 logits 重算数值。复算时逐题穷举所有同间隔替代位置，并独立重算组宏平均及区间。包中的 16 个全链 ESM3 结果是上一版的原始参照，32 个片段是本轮新计算的原始输出。

## 从完整工作区和本地权重重做

在项目根目录执行。ESM3 命令会校验并复用已完成的本版推理。若要从头检验一轮片段前向，可另指定新的输出目录。该命令也会重新生成并锁定选取清单。Prot2Chat 的二选一命令每次实际执行模型，不需要把完整 32 层 FP32 权重同时载入内存。六题的匿名裁定和揭晓前摘要是既成评审记录，复算程序核对其内容及哈希。

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
.\.encoder_venv\Scripts\python.exe -B -m evaluation.ai_review_qwen
.\.encoder_venv\Scripts\python.exe -B -m evaluation.ai_probe_transfer
.\.encoder_venv\Scripts\python.exe -B -m evaluation.ai_esm3_fragments
.\.encoder_venv\Scripts\python.exe -B -m evaluation.ai_score_fragments
.\.encoder_venv\Scripts\python.exe -B -m evaluation.ai_prot2chat_choice
.\.encoder_venv\Scripts\python.exe -B -m evaluation.ai_score_choice
.\.encoder_venv\Scripts\python.exe -B -m evaluation.ai_choice_precision_check
.\.encoder_venv\Scripts\python.exe -B -m evaluation.package_ai_followup
```

单独重跑片段前向可以使用 `-m evaluation.ai_esm3_fragments --output experiments/esm3_fragments_recheck`。两条路径的 `pairs/*.npz` 保存按状态排列的离散 token 与主链坐标。若 CPU 或数学库不同，可先核对逐题距离、判定和贪心 token，再核对浮点数组。完整工作区包含原 mmCIF、历史冻结协议、作者源代码及本地权重，本次小包提供独立数值复算所需的输入。[总体设计](../../experiments/ai_followup_20261109/protocol.json) · [二选一设计及校验规则](../../experiments/ai_followup_20261109/choice_protocol.json)
