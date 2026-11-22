# 本地复算和提交文件

本轮包括两个独立的 ZIP。[模型输入包](../../deliverables/boundary_inputs_20261108.zip)含开发和留出两份 JSONL，各行只有匿名请求 ID 和提示。序列与坐标按单个构象提供。[内部复算包](../../deliverables/local_completion_20261108.zip)面向评测者，含本轮数据卡、论文补充结果、评分代码、输入指纹、数表及复核材料。内部包也保存对齐状态和真值所需的信息。[包哈希及干净目录复算记录](../../review/local_completion_20261108/package_receipt.json)

## 从内部包重建数表

把内部包解压到空目录，在该目录用 Python 3.12 和 NumPy 1.26.4 执行。可直接使用仓库已有的 CPU Python 环境。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B replay.py
```

程序逐项校验包内输入，重新拟合 4 个线性和 3 个 MLP 读出头，重建 146 道留出题的逐态预测，从坐标复算 7,673 道新题的参考标签及 430 道重建题的结果，再按相同的组、阈值及种子重算区间。还会重算 38,114 条几何观察的标签与距离一致性、4 种冻结读出在各年代的表现，并将生成结果与包内参考数表核对。新输出写在解压目录的 `replayed/`。

## 从工作区的原始结构和权重重跑

在项目根目录使用下列命令。实验输出目录可整体归档后在仓库副本内重建。原始问答与已冻结的探针分数可沿各自的历史复现说明从源记录核对。

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$conditions='coordinates,facts,se3,renumber,anonymized,sequence_only,missing_atom,structure_replaced,dual,dual_swapped,identical'
.\.venv\Scripts\python.exe -B -m conformation_grounding.paper_run --backend geometry --split heldout --cohort full --name geometry_heldout_all_20261108 --conditions $conditions
.\.venv\Scripts\python.exe -B -m conformation_grounding.paper_evaluate --plan experiments/paper_core_v2_20261026 --run runs/paper_core_v2/geometry_heldout_all_20261108 --output review/local_completion_20261108/geometry_recheck
.\.encoder_venv\Scripts\python.exe -B -m evaluation.local_native_probe --output experiments/local_native_probe_replay_20261109
.\.encoder_venv\Scripts\python.exe -B -m evaluation.local_candidate_followup select
.\.encoder_venv\Scripts\python.exe -B -m evaluation.local_candidate_followup decode
.\.encoder_venv\Scripts\python.exe -B -m evaluation.local_boundary_verify
.\.encoder_venv\Scripts\python.exe -B -m evaluation.local_completion_inputs
.\.encoder_venv\Scripts\python.exe -B -m evaluation.local_completion_replay
.\.encoder_venv\Scripts\python.exe -B -m evaluation.local_completion_audit
.\.venv\Scripts\python.exe -B -m evaluation.plot_local_completion
```

以上命令适用于已有结果的工作区。官方评分器需要新的输出目录。探针编码器在新的 `--output` 中实际重做 1,584 次前向，可将新输出中的特征数组与本版比对。后续数表复算命令从本版数据目录取数。若在只带历史资产的仓库副本首次构建本版，将上述两处新输出目录分别改为 `review/local_completion_20261108/geometry` 和 `experiments/local_completion_20261108/native_probe`。完整 ESM3 解码的准备步骤见先前的本地复现说明。[ESM3 原始权重与运行方法](../local_followup_20261107/REPRODUCE.md) · [冻结问题与评分配置](../../experiments/paper_core_v2_20261026/protocol.json)

本次数据卡、图、数表及内部复算包构成第 8 周的本地提交材料。人工审阅者可领取只含盲审题的版本，在独立记录判定后再核对评测端映射。[六道分歧题盲审表](../../review/local_completion_20261108/human_review_blind.md) · [只含题目的模型输入包](../../deliverables/boundary_inputs_20261108.zip)
